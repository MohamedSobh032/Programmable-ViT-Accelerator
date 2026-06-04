// =============================================================================
// softmax_chunked_engine
// =============================================================================
// Streaming INT8 softmax for a VECTOR_DIM-wide attention row, processed in
// SA_DIM-wide chunks.  Implements numerically stable softmax:
//   out_i = exp((x_i - max) * scale) / sum_j exp((x_j - max) * scale)
//
// Three-state FSM:
//
//   SM_CAPTURE:
//     Receives score_valid_i beats (one SA_DIM-wide chunk per cycle).
//     On each beat: applies attention mask (attnmask_chunk) and computes
//     per-chunk max (binary tree), stores masked row in masked_row_q[].
//     Tracks running row_max across all chunks (capture_row_max_q).
//     On last chunk beat: latches row_max into active_row_max_q,
//     transitions to SM_EXP, and re-issues the entire row through
//     softmax_scale_pipeline + exp_lut to accumulate the exp sum.
//
//   SM_EXP:
//     Issues all CEIL(VECTOR_DIM / SA_DIM) chunks through softmax_scale_pipeline
//     (5-cycle pipeline: diff = x_i - max, scale, multiply M, right-shift).
//     exp_lut applies the LUT: exp_i = exp_lut[scaled_diff[MSBs]].
//     Per-chunk exp partial sums are accumulated into row_sum_q via a
//     parallel binary sum-tree (exp_sum_tree).
//     On scale_out_last: row_sum_q holds total exp sum; transition SM_DRAIN.
//
//   SM_DRAIN:
//     Re-issues all stored exp values through sigma_lut for the final
//     division: out_i = sigma_lut[{MSBs(sum), MSBs(exp_i)}].
//     Emits (out_valid_o, out_row_o, out_col_o, out_data_o) per chunk.
//     After CEIL(VECTOR_DIM / SA_DIM) drain beats: increment drained_row_count_q.
//     After all rows of the window: assert matrix_done_o, return SM_CAPTURE.
//
// busy_window_o:
//   High whenever a softmax window is in-flight (SM_EXP, SM_DRAIN) or the
//   final capture beat of SM_CAPTURE is being presented.  Controller waits
//   for ~busy_window_o before starting the next attention window.
//
// Upstream: systolic_array_controller (P_S tile drain --> score_valid_i)
// Downstream: activation_buffer (out_data_o written back per row chunk)
// =============================================================================
module softmax_chunked_engine #(
    parameter int DATA_WIDTH = 8,
    parameter int SA_DIM = 16,
    parameter int VECTOR_DIM = 49,
    parameter int ROW_LEN_W = $clog2(VECTOR_DIM + 1),
    parameter int WINDOW_SIZE_M = 7,
    parameter int SHIFT_SIZE_S = 3,
    parameter int EXP_ADDR_WIDTH = 6,
    parameter int SIGMA_ADDR1_WIDTH = 6,
    parameter int SIGMA_ADDR2_WIDTH = 8,
    parameter int SUM_WIDTH = DATA_WIDTH + $clog2(VECTOR_DIM) + 1,
    parameter string EXP_ROM_FILE = "exp_lut.mem",
    parameter string SIGMA_ROM_FILE = "sigma_lut.mem"
) (
    input  logic                             clk,
    input  logic                             rst_n,
    input  logic                             start_mat_i,
    input  logic                             use_shift_win_i,
    input  logic                             is_last_row_win_i,
    input  logic                             is_last_col_win_i,
    input  logic                             score_valid_i,
    input  logic [ROW_LEN_W-1:0]             score_row_i,
    input  logic [ROW_LEN_W-1:0]             score_col_i,
    input  logic signed [DATA_WIDTH-1:0]     score_data_i [SA_DIM],
    input  logic signed [31:0]               input_scale_m_i,
    input  logic signed [7:0]                input_scale_shift_i,
    output logic                             busy_window_o,
    output logic                             matrix_done_o,
    output logic                             out_valid_o,
    output logic [ROW_LEN_W-1:0]             out_row_o,
    output logic [ROW_LEN_W-1:0]             out_col_o,
    output logic signed [DATA_WIDTH-1:0]     out_data_o [SA_DIM]
);

    typedef enum logic [1:0] {
        SM_CAPTURE = 2'd0,
        SM_EXP     = 2'd1,
        SM_DRAIN   = 2'd2
    } sm_state_e;

    localparam logic signed [DATA_WIDTH-1:0] MIN_VAL = {1'b1, {(DATA_WIDTH-1){1'b0}}};
    localparam logic [ROW_LEN_W-1:0] LAST_COL = (VECTOR_DIM > SA_DIM) ? ROW_LEN_W'(VECTOR_DIM - SA_DIM) : '0;
    localparam int DRAINED_ROW_COUNT_W = $clog2(VECTOR_DIM + 1);
    localparam int SUM_TREE_LEVELS = $clog2(SA_DIM);
    localparam int SUM_TREE_SIZE = 1 << SUM_TREE_LEVELS;

    sm_state_e                    state_q;
    logic [ROW_LEN_W-1:0]         active_row_q;
    logic signed [DATA_WIDTH-1:0] capture_row_max_q;
    logic signed [DATA_WIDTH-1:0] active_row_max_q;
    logic [ROW_LEN_W-1:0]         req_col_q;
    logic                         exp_req_done_q;
    logic                         drain_req_done_q;
    logic [SUM_WIDTH-1:0]         row_sum_q;
    logic [DRAINED_ROW_COUNT_W-1:0] drained_row_count_q;
    logic                         use_shift_win_q;
    logic                         is_last_row_win_q;
    logic                         is_last_col_win_q;
    logic signed [31:0]           input_scale_m_q;
    logic signed [7:0]            input_scale_shift_q;

    logic signed [DATA_WIDTH-1:0] masked_row_q [VECTOR_DIM];
    logic                         pass_row_q [VECTOR_DIM];
    logic [DATA_WIDTH-1:0]        xabs_row_q [VECTOR_DIM];

    logic signed [DATA_WIDTH-1:0] masked_chunk_data [SA_DIM];
    logic                         masked_chunk_pass [SA_DIM];
    logic signed [DATA_WIDTH-1:0] masked_chunk_max;

    logic                         capture_stage_valid_q;
    logic [ROW_LEN_W-1:0]         capture_stage_row_q;
    logic [ROW_LEN_W-1:0]         capture_stage_col_q;
    logic signed [DATA_WIDTH-1:0] capture_stage_data_q [SA_DIM];
    logic                         capture_stage_pass_q [SA_DIM];
    logic signed [DATA_WIDTH-1:0] capture_stage_chunk_max_q;
    logic signed [DATA_WIDTH-1:0] capture_next_row_max;

    logic                         scale_req_valid;
    logic                         scale_req_capture_launch;
    logic [ROW_LEN_W-1:0]         scale_req_col;
    logic signed [DATA_WIDTH-1:0] scale_req_row_max;
    logic                         scale_out_valid;
    logic                         scale_out_last;
    logic [ROW_LEN_W-1:0]         scale_out_col;
    logic [DATA_WIDTH-1:0]        scale_out_chunk [SA_DIM];
    logic                         scale_out_pass [SA_DIM];

    logic                         exp_scale_valid;
    logic                         exp_scale_last;
    logic [ROW_LEN_W-1:0]         exp_scale_col;
    logic [DATA_WIDTH-1:0]        exp_lut_in [SA_DIM];
    logic [DATA_WIDTH-1:0]        exp_lut_out [SA_DIM];
    logic [SUM_WIDTH-1:0]         exp_sum_tree [0:SUM_TREE_LEVELS][0:SUM_TREE_SIZE-1];
    logic [SUM_WIDTH-1:0]         exp_chunk_sum;

    logic                         drain_emit_valid;
    logic                         drain_emit_last;
    logic [ROW_LEN_W-1:0]         drain_emit_col;
    logic                         drain_pass [SA_DIM];
    logic [DATA_WIDTH-1:0]        sigma_lut_in [SA_DIM];
    logic [DATA_WIDTH-1:0]        sigma_lut_out [SA_DIM];

    function automatic logic last_col(input logic [ROW_LEN_W-1:0] col);
        begin
            last_col = (col >= LAST_COL);
        end
    endfunction

    function automatic logic [ROW_LEN_W-1:0] next_col(input logic [ROW_LEN_W-1:0] col);
        begin
            if (last_col(col))
                next_col = '0;
            else
                next_col = col + ROW_LEN_W'(SA_DIM);
        end
    endfunction

    // still capturing, or captured & draining but not last beat, or capturing last beat.
    assign busy_window_o = ((state_q != SM_CAPTURE) && !(drain_emit_valid && drain_emit_last))
                        || ((state_q == SM_CAPTURE) && score_valid_i && last_col(score_col_i))
                        || ((state_q == SM_CAPTURE) && capture_stage_valid_q && last_col(capture_stage_col_q));

    // scale at the SM_CAPTURE && last col.
    assign scale_req_capture_launch = (state_q == SM_CAPTURE) && capture_stage_valid_q && last_col(capture_stage_col_q);
    assign scale_req_valid = scale_req_capture_launch || ((state_q == SM_EXP) && !exp_req_done_q);
    assign scale_req_col = scale_req_capture_launch ? '0 : req_col_q;
    assign scale_req_row_max = scale_req_capture_launch ? capture_next_row_max : active_row_max_q;

    // bypass exp scaling output directly
    assign exp_scale_valid = scale_out_valid;
    assign exp_scale_last = scale_out_last;
    assign exp_scale_col = scale_out_col;

    assign drain_emit_valid = (state_q == SM_DRAIN) && !drain_req_done_q;
    assign drain_emit_col = req_col_q;
    assign drain_emit_last = last_col(drain_emit_col);

    // for each chunk in, mhtgen n4of myn el max bt3hom
    always_comb begin
        if ((capture_stage_col_q == '0) || !capture_stage_valid_q)
            capture_next_row_max = capture_stage_chunk_max_q;
        else if (capture_stage_chunk_max_q > capture_row_max_q)
            capture_next_row_max = capture_stage_chunk_max_q;
        else
            capture_next_row_max = capture_row_max_q;
    end

    // sum of the current chunk
    always_comb begin
        for (int lane = 0; lane < SUM_TREE_SIZE; lane++) begin
            if ((lane < SA_DIM) && exp_scale_valid && scale_out_pass[lane])
                exp_sum_tree[0][lane] = SUM_WIDTH'(exp_lut_out[lane]);
            else
                exp_sum_tree[0][lane] = '0;
        end

        for (int level = 0; level < SUM_TREE_LEVELS; level++) begin
            for (int node = 0; node < SUM_TREE_SIZE; node++) begin
                if (node < (SUM_TREE_SIZE >> (level + 1)))
                    exp_sum_tree[level + 1][node] = exp_sum_tree[level][2*node] + exp_sum_tree[level][2*node + 1];
                else
                    exp_sum_tree[level + 1][node] = '0;
            end
        end

        exp_chunk_sum = exp_sum_tree[SUM_TREE_LEVELS][0];
    end

    // pass data into sigma and exp luts.
    always_comb begin
        for (int lane = 0; lane < SA_DIM; lane++) begin
            automatic int lane_idx;

            lane_idx = int'(drain_emit_col) + lane;
            exp_lut_in[lane] = scale_out_chunk[lane];
            if (drain_emit_valid && (lane_idx < VECTOR_DIM) && pass_row_q[lane_idx]) begin
                sigma_lut_in[lane] = xabs_row_q[lane_idx];
                drain_pass[lane] = 1'b1;
            end else begin
                sigma_lut_in[lane] = '0;
                drain_pass[lane] = 1'b0;
            end
        end
    end

    softmax_chunk_mask_stage #(
        .DATA_WIDTH    (DATA_WIDTH),
        .SA_DIM        (SA_DIM),
        .VECTOR_DIM    (VECTOR_DIM),
        .ROW_LEN_W     (ROW_LEN_W),
        .WINDOW_SIZE_M (WINDOW_SIZE_M),
        .SHIFT_SIZE_S  (SHIFT_SIZE_S),
        .MIN_VAL       (MIN_VAL)
    ) u_chunk_mask_stage (
        .use_shift_win_i   (use_shift_win_q),
        .is_last_row_win_i (is_last_row_win_q),
        .is_last_col_win_i (is_last_col_win_q),
        .row_i             (score_row_i),
        .col_i             (score_col_i),
        .data_i            (score_data_i),
        .data_o            (masked_chunk_data),
        .pass_o            (masked_chunk_pass),
        .chunk_max_o       (masked_chunk_max)
    );

    softmax_scale_pipeline #(
        .DATA_WIDTH (DATA_WIDTH),
        .SA_DIM     (SA_DIM),
        .VECTOR_DIM (VECTOR_DIM),
        .ROW_LEN_W  (ROW_LEN_W)
    ) u_scale_pipeline (
        .clk                 (clk),
        .rst_n               (rst_n),
        .clear_i             (start_mat_i),
        .req_valid_i         (scale_req_valid),
        .req_col_i           (scale_req_col),
        .req_row_max_i       (scale_req_row_max),
        .masked_row_i        (masked_row_q),
        .pass_row_i          (pass_row_q),
        .input_scale_m_i     (input_scale_m_q),
        .input_scale_shift_i (input_scale_shift_q),
        .out_valid_o         (scale_out_valid),
        .out_last_o          (scale_out_last),
        .out_col_o           (scale_out_col),
        .out_chunk_o         (scale_out_chunk),
        .out_pass_o          (scale_out_pass)
    );

    exp_lut #(
        .DATA_WIDTH  (DATA_WIDTH),
        .ADDR_WIDTH  (EXP_ADDR_WIDTH),
        .VECTOR_SIZE (SA_DIM),
        .ROM_FILE    (EXP_ROM_FILE)
    ) u_exp_lut (
        .in_vector  (exp_lut_in),
        .out_vector (exp_lut_out)
    );

    sigma_lut #(
        .DATA_WIDTH  (DATA_WIDTH),
        .SUM_WIDTH   (SUM_WIDTH),
        .ADDR1_WIDTH (SIGMA_ADDR1_WIDTH),
        .ADDR2_WIDTH (SIGMA_ADDR2_WIDTH),
        .VECTOR_SIZE (SA_DIM),
        .ROM_FILE    (SIGMA_ROM_FILE)
    ) u_sigma_lut (
        .in_vector  (sigma_lut_in),
        .sum_in     (row_sum_q),
        .out_vector (sigma_lut_out)
    );

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state_q <= SM_CAPTURE;
            active_row_q <= '0;
            capture_row_max_q <= MIN_VAL;
            active_row_max_q <= MIN_VAL;
            req_col_q <= '0;
            exp_req_done_q <= 1'b1;
            drain_req_done_q <= 1'b1;
            row_sum_q <= '0;
            drained_row_count_q <= '0;
            use_shift_win_q <= 1'b0;
            is_last_row_win_q <= 1'b0;
            is_last_col_win_q <= 1'b0;
            input_scale_m_q <= '0;
            input_scale_shift_q <= '0;
            capture_stage_valid_q <= 1'b0;
            capture_stage_row_q <= '0;
            capture_stage_col_q <= '0;
            capture_stage_chunk_max_q <= MIN_VAL;
            matrix_done_o <= 1'b0;
            out_valid_o <= 1'b0;
            out_row_o <= '0;
            out_col_o <= '0;

            for (int idx = 0; idx < VECTOR_DIM; idx++) begin
                masked_row_q[idx] <= MIN_VAL;
                pass_row_q[idx] <= 1'b0;
                xabs_row_q[idx] <= '0;
            end

            for (int lane = 0; lane < SA_DIM; lane++) begin
                capture_stage_data_q[lane] <= MIN_VAL;
                capture_stage_pass_q[lane] <= 1'b0;
                out_data_o[lane] <= '0;
            end
        end else if (start_mat_i) begin
            state_q <= SM_CAPTURE;
            active_row_q <= '0;
            capture_row_max_q <= MIN_VAL;
            active_row_max_q <= MIN_VAL;
            req_col_q <= '0;
            exp_req_done_q <= 1'b1;
            drain_req_done_q <= 1'b1;
            row_sum_q <= '0;
            drained_row_count_q <= '0;
            use_shift_win_q <= use_shift_win_i;
            is_last_row_win_q <= is_last_row_win_i;
            is_last_col_win_q <= is_last_col_win_i;
            input_scale_m_q <= input_scale_m_i;
            input_scale_shift_q <= input_scale_shift_i;
            capture_stage_valid_q <= 1'b0;
            capture_stage_row_q <= '0;
            capture_stage_col_q <= '0;
            capture_stage_chunk_max_q <= MIN_VAL;
            matrix_done_o <= 1'b0;
            out_valid_o <= 1'b0;
            out_row_o <= '0;
            out_col_o <= '0;

            for (int idx = 0; idx < VECTOR_DIM; idx++) begin
                masked_row_q[idx] <= MIN_VAL;
                pass_row_q[idx] <= 1'b0;
                xabs_row_q[idx] <= '0;
            end
        end else begin
            matrix_done_o <= 1'b0;
            out_valid_o <= drain_emit_valid;
            if (drain_emit_valid) begin
                out_row_o <= active_row_q;
                out_col_o <= drain_emit_col;
                for (int lane = 0; lane < SA_DIM; lane++) begin
                    if (drain_pass[lane])
                        out_data_o[lane] <= $signed(sigma_lut_out[lane]);
                    else
                        out_data_o[lane] <= '0;
                end
            end

            capture_stage_valid_q <= ((state_q == SM_CAPTURE) || (drain_emit_valid && drain_emit_last)) && score_valid_i;
            capture_stage_row_q <= score_row_i;
            capture_stage_col_q <= score_col_i;
            capture_stage_chunk_max_q <= masked_chunk_max;
            for (int lane = 0; lane < SA_DIM; lane++) begin
                capture_stage_data_q[lane] <= masked_chunk_data[lane];
                capture_stage_pass_q[lane] <= masked_chunk_pass[lane];
            end

            if ((state_q == SM_CAPTURE) && capture_stage_valid_q) begin
                for (int lane = 0; lane < SA_DIM; lane++) begin
                    automatic int lane_idx;

                    lane_idx = int'(capture_stage_col_q) + lane;
                    if (lane_idx < VECTOR_DIM) begin
                        masked_row_q[lane_idx] <= capture_stage_data_q[lane];
                        pass_row_q[lane_idx] <= capture_stage_pass_q[lane];
                    end
                end

                capture_row_max_q <= capture_next_row_max;

                if (last_col(capture_stage_col_q)) begin
                    state_q <= SM_EXP;
                    active_row_q <= capture_stage_row_q;
                    active_row_max_q <= capture_next_row_max;
                    req_col_q <= next_col('0);
                    exp_req_done_q <= last_col('0);
                    drain_req_done_q <= 1'b0;
                    row_sum_q <= '0;
                    capture_row_max_q <= MIN_VAL;
                end
            end

            if (exp_scale_valid) begin
                row_sum_q <= row_sum_q + exp_chunk_sum;
                for (int lane = 0; lane < SA_DIM; lane++) begin
                    automatic int lane_idx;

                    lane_idx = int'(exp_scale_col) + lane;
                    if (lane_idx < VECTOR_DIM) begin
                        if (scale_out_pass[lane])
                            xabs_row_q[lane_idx] <= scale_out_chunk[lane];
                        else
                            xabs_row_q[lane_idx] <= '0;
                    end
                end
            end

            unique case (state_q)
                // computing exponential LUT
                SM_EXP: begin
                    if (!exp_req_done_q) begin
                        req_col_q <= next_col(req_col_q);
                        if (last_col(req_col_q))
                            exp_req_done_q <= 1'b1;
                    end

                    if (exp_scale_valid && exp_scale_last) begin
                        state_q <= SM_DRAIN;
                        req_col_q <= '0;
                    end
                end

                // draining the output of the stored 49 elements (row score)
                SM_DRAIN: begin
                    if (drain_emit_valid) begin
                        if (drain_emit_last) begin
                            state_q <= SM_CAPTURE;
                            req_col_q <= '0;
                            exp_req_done_q <= 1'b1;
                            drain_req_done_q <= 1'b1;
                            capture_row_max_q <= MIN_VAL;

                            if (drained_row_count_q == DRAINED_ROW_COUNT_W'(VECTOR_DIM - 1)) begin
                                drained_row_count_q <= '0;
                                matrix_done_o <= 1'b1;
                            end else begin
                                drained_row_count_q <= drained_row_count_q + 1'b1;
                            end
                        end else begin
                            req_col_q <= next_col(req_col_q);
                        end
                    end
                end

                default: begin
                end
            endcase
        end
    end

endmodule