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
    parameter string EXP_ROM_FILE = "./rtl/softmax/lut_based/exp_lut.mem",
    parameter string SIGMA_ROM_FILE = "./rtl/softmax/lut_based/sigma_lut.mem"
) (
    input  logic                             clk,
    input  logic                             rst_n,
    input  logic                             start_mat_i,
    input  logic                             use_shift_win_i,
    input  logic                             is_last_row_win_i,
    input  logic                             is_last_col_win_i,
    input  logic                             chunk_valid_i,
    input  logic [ROW_LEN_W-1:0]             chunk_row_i,
    input  logic [ROW_LEN_W-1:0]             chunk_col_i,
    input  logic signed [DATA_WIDTH-1:0]     chunk_data_i [SA_DIM],
    input  logic signed [31:0]               input_scale_m_i,
    input  logic signed [7:0]                input_scale_shift_i,
    output logic                             chunk_ready_o,
    output logic                             busy_window_o,
    output logic                             matrix_done_o,
    output logic                             out_valid_o,
    output logic [ROW_LEN_W-1:0]             out_row_o,
    output logic [ROW_LEN_W-1:0]             out_col_o,
    output logic signed [DATA_WIDTH-1:0]     out_data_o [SA_DIM]
);

    localparam int SM_CTX_COUNT = VECTOR_DIM;
    localparam int CHUNK_COUNT = (VECTOR_DIM + SA_DIM - 1) / SA_DIM;
    localparam int CHUNK_CNT_W = $clog2(CHUNK_COUNT + 1);
    localparam int MAX_CODE = (1 << DATA_WIDTH) - 1;
    localparam logic [ROW_LEN_W-1:0] SM_LAST_COL =
        (VECTOR_DIM > SA_DIM) ? ROW_LEN_W'(VECTOR_DIM - SA_DIM) : '0;
    localparam logic signed [DATA_WIDTH-1:0] MIN_VAL = {1'b1, {(DATA_WIDTH-1){1'b0}}};

    localparam logic [1:0] PROC_IDLE  = 2'd0;
    localparam logic [1:0] PROC_MAX   = 2'd1;
    localparam logic [1:0] PROC_SUM   = 2'd2;
    localparam logic [1:0] PROC_DRAIN = 2'd3;

    logic signed [DATA_WIDTH-1:0] row_data_q [SM_CTX_COUNT-1:0][VECTOR_DIM-1:0];
    logic                         row_pass_q [SM_CTX_COUNT-1:0][VECTOR_DIM-1:0];
    logic                         row_ready_q [SM_CTX_COUNT-1:0];

    logic                         capture_lane_active [SA_DIM];
    logic signed [DATA_WIDTH-1:0] capture_masked_data [SA_DIM];
    logic                         capture_pass_mask [SA_DIM];

    logic                         launch_valid;
    logic [ROW_LEN_W-1:0]         launch_row;

    logic [1:0]                   proc_state_q;
    logic [ROW_LEN_W-1:0]         proc_row_q;
    logic [ROW_LEN_W-1:0]         proc_col_q;
    logic [SUM_WIDTH-1:0]         proc_sum_q;
    logic signed [DATA_WIDTH-1:0] proc_row_max_q;
    logic [CHUNK_CNT_W-1:0]       proc_max_feed_q;
    logic [$clog2(VECTOR_DIM + 1)-1:0] drained_row_count_q;

    logic signed [DATA_WIDTH-1:0] max_feed_data [SA_DIM];
    logic                         max_feed_mask [SA_DIM];
    logic signed [DATA_WIDTH-1:0] max_chunk_comb;

    logic signed [DATA_WIDTH-1:0] sum_raw_chunk [SA_DIM];
    logic                         sum_pass_chunk [SA_DIM];
    logic [DATA_WIDTH-1:0]        sum_scaled_chunk [SA_DIM];
    logic [DATA_WIDTH-1:0]        sum_exp_chunk [SA_DIM];
    logic [SUM_WIDTH-1:0]         sum_chunk_sum;

    logic signed [DATA_WIDTH-1:0] drain_raw_chunk [SA_DIM];
    logic                         drain_pass_chunk [SA_DIM];
    logic [DATA_WIDTH-1:0]        drain_scaled_chunk [SA_DIM];
    logic [DATA_WIDTH-1:0]        drain_sigma_chunk [SA_DIM];

    function automatic logic [DATA_WIDTH-1:0] scale_to_lut_domain(
        input int x_abs_raw
    );
        longint signed scaled;
        longint signed half;
        int signed shift_amt;
        begin
            scaled = longint'(x_abs_raw) * longint'(input_scale_m_i);
            shift_amt = int'(input_scale_shift_i);
            if (shift_amt > 0) begin
                half = 64'sd1 <<< (shift_amt - 1);
                scaled = (scaled + half) >>> shift_amt;
            end else if (shift_amt < 0) begin
                scaled = scaled <<< (-shift_amt);
            end

            if (scaled < 0)
                scale_to_lut_domain = '0;
            else if (scaled > longint'(MAX_CODE))
                scale_to_lut_domain = DATA_WIDTH'(MAX_CODE);
            else
                scale_to_lut_domain = DATA_WIDTH'(scaled);
        end
    endfunction

    assign chunk_ready_o = 1'b1;
    assign busy_window_o = (proc_state_q != PROC_IDLE);
    assign out_valid_o = (proc_state_q == PROC_DRAIN);
    assign out_row_o = proc_row_q;
    assign out_col_o = proc_col_q;

    always_comb begin
        for (int i = 0; i < SA_DIM; i++) begin
            automatic int lane_idx;

            lane_idx = int'(chunk_col_i) + i;
            capture_lane_active[i] = (lane_idx < VECTOR_DIM);
        end
    end

    attnmask_chunk #(
        .VECTOR_SIZE   (SA_DIM),
        .DATA_WIDTH    (DATA_WIDTH),
        .INDEX_WIDTH   (ROW_LEN_W),
        .WINDOW_SIZE_M (WINDOW_SIZE_M),
        .SHIFT_SIZE_S  (SHIFT_SIZE_S),
        .MIN_VAL       (MIN_VAL)
    ) u_attnmask_chunk (
        .use_shift_win  (use_shift_win_i),
        .is_last_row_win(is_last_row_win_i),
        .is_last_col_win(is_last_col_win_i),
        .row_idx_i      (chunk_row_i),
        .col_base_i     (chunk_col_i),
        .lane_active_i  (capture_lane_active),
        .data_in        (chunk_data_i),
        .data_out       (capture_masked_data),
        .pass_mask_o    (capture_pass_mask)
    );

    exp_lut #(
        .DATA_WIDTH  (DATA_WIDTH),
        .ADDR_WIDTH  (EXP_ADDR_WIDTH),
        .VECTOR_SIZE (SA_DIM),
        .ROM_FILE    (EXP_ROM_FILE)
    ) u_sum_exp (
        .in_vector  (sum_scaled_chunk),
        .out_vector (sum_exp_chunk)
    );

    sigma_lut #(
        .DATA_WIDTH  (DATA_WIDTH),
        .SUM_WIDTH   (SUM_WIDTH),
        .ADDR1_WIDTH (SIGMA_ADDR1_WIDTH),
        .ADDR2_WIDTH (SIGMA_ADDR2_WIDTH),
        .VECTOR_SIZE (SA_DIM),
        .ROM_FILE    (SIGMA_ROM_FILE)
    ) u_drain_sigma (
        .in_vector  (drain_scaled_chunk),
        .sum_in     (proc_sum_q),
        .out_vector (drain_sigma_chunk)
    );

    always_comb begin
        launch_valid = 1'b0;
        launch_row = '0;
        for (int row = 0; row < SM_CTX_COUNT; row++) begin
            if (!launch_valid && row_ready_q[row]) begin
                launch_valid = 1'b1;
                launch_row = ROW_LEN_W'(row);
            end
        end
    end

    always_comb begin
        max_chunk_comb = MIN_VAL;
        for (int i = 0; i < SA_DIM; i++) begin
            automatic int lane_idx;
            automatic int base_col;

            base_col = int'(proc_max_feed_q) * SA_DIM;
            lane_idx = base_col + i;
            if (lane_idx < VECTOR_DIM) begin
                max_feed_data[i] = row_data_q[proc_row_q][lane_idx];
                max_feed_mask[i] = !row_pass_q[proc_row_q][lane_idx];
            end else begin
                max_feed_data[i] = MIN_VAL;
                max_feed_mask[i] = 1'b1;
            end

            if (!max_feed_mask[i] && (max_feed_data[i] > max_chunk_comb))
                max_chunk_comb = max_feed_data[i];
        end
    end

    always_comb begin
        sum_chunk_sum = '0;
        for (int i = 0; i < SA_DIM; i++) begin
            automatic int lane_idx;
            automatic int abs_diff;

            lane_idx = int'(proc_col_q) + i;
            if (lane_idx < VECTOR_DIM) begin
                sum_raw_chunk[i] = row_data_q[proc_row_q][lane_idx];
                sum_pass_chunk[i] = row_pass_q[proc_row_q][lane_idx];
            end else begin
                sum_raw_chunk[i] = '0;
                sum_pass_chunk[i] = 1'b0;
            end

            if (sum_pass_chunk[i]) begin
                abs_diff = int'(proc_row_max_q) - int'(sum_raw_chunk[i]);
                sum_scaled_chunk[i] = scale_to_lut_domain(abs_diff);
                sum_chunk_sum = sum_chunk_sum + SUM_WIDTH'(sum_exp_chunk[i]);
            end else begin
                sum_scaled_chunk[i] = '0;
            end
        end
    end

    always_comb begin
        for (int i = 0; i < SA_DIM; i++) begin
            automatic int lane_idx;
            automatic int abs_diff;

            lane_idx = int'(proc_col_q) + i;
            if (lane_idx < VECTOR_DIM) begin
                drain_raw_chunk[i] = row_data_q[proc_row_q][lane_idx];
                drain_pass_chunk[i] = row_pass_q[proc_row_q][lane_idx];
            end else begin
                drain_raw_chunk[i] = '0;
                drain_pass_chunk[i] = 1'b0;
            end

            if (drain_pass_chunk[i]) begin
                abs_diff = int'(proc_row_max_q) - int'(drain_raw_chunk[i]);
                drain_scaled_chunk[i] = scale_to_lut_domain(abs_diff);
                out_data_o[i] = (proc_state_q == PROC_DRAIN) ? $signed(drain_sigma_chunk[i]) : '0;
            end else begin
                drain_scaled_chunk[i] = '0;
                out_data_o[i] = '0;
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            proc_state_q <= PROC_IDLE;
            proc_row_q <= '0;
            proc_col_q <= '0;
            proc_sum_q <= '0;
            proc_row_max_q <= MIN_VAL;
            proc_max_feed_q <= '0;
            drained_row_count_q <= '0;
            matrix_done_o <= 1'b0;
            for (int row = 0; row < SM_CTX_COUNT; row++) begin
                row_ready_q[row] <= 1'b0;
                for (int idx = 0; idx < VECTOR_DIM; idx++) begin
                    row_data_q[row][idx] <= '0;
                    row_pass_q[row][idx] <= 1'b0;
                end
            end
        end else if (start_mat_i) begin
            proc_state_q <= PROC_IDLE;
            proc_row_q <= '0;
            proc_col_q <= '0;
            proc_sum_q <= '0;
            proc_row_max_q <= MIN_VAL;
            proc_max_feed_q <= '0;
            drained_row_count_q <= '0;
            matrix_done_o <= 1'b0;
            for (int row = 0; row < SM_CTX_COUNT; row++) begin
                row_ready_q[row] <= 1'b0;
                for (int idx = 0; idx < VECTOR_DIM; idx++) begin
                    row_data_q[row][idx] <= '0;
                    row_pass_q[row][idx] <= 1'b0;
                end
            end
        end else begin
            matrix_done_o <= 1'b0;

            if (chunk_valid_i) begin
                for (int i = 0; i < SA_DIM; i++) begin
                    automatic int lane_idx;

                    lane_idx = int'(chunk_col_i) + i;
                    if (lane_idx < VECTOR_DIM) begin
                        row_data_q[chunk_row_i][lane_idx] <= capture_masked_data[i];
                        row_pass_q[chunk_row_i][lane_idx] <= capture_pass_mask[i];
                    end
                end

                if (chunk_col_i >= SM_LAST_COL)
                    row_ready_q[chunk_row_i] <= 1'b1;
            end

            case (proc_state_q)
                PROC_IDLE: begin
                    if (launch_valid) begin
                        proc_state_q <= PROC_MAX;
                        proc_row_q <= launch_row;
                        proc_col_q <= '0;
                        proc_sum_q <= '0;
                        proc_row_max_q <= MIN_VAL;
                        proc_max_feed_q <= '0;
                    end
                end

                PROC_MAX: begin
                    automatic logic signed [DATA_WIDTH-1:0] next_max;

                    next_max = (max_chunk_comb > proc_row_max_q) ? max_chunk_comb : proc_row_max_q;
                    proc_row_max_q <= next_max;

                    if (proc_max_feed_q == CHUNK_CNT_W'(CHUNK_COUNT - 1)) begin
                        proc_state_q <= PROC_SUM;
                        proc_col_q <= '0;
                        proc_sum_q <= '0;
                        proc_max_feed_q <= '0;
                    end else begin
                        proc_max_feed_q <= proc_max_feed_q + 1'b1;
                    end
                end

                PROC_SUM: begin
                    if (proc_col_q >= SM_LAST_COL) begin
                        proc_state_q <= PROC_DRAIN;
                        proc_col_q <= '0;
                        proc_sum_q <= proc_sum_q + sum_chunk_sum;
                    end else begin
                        proc_col_q <= proc_col_q + ROW_LEN_W'(SA_DIM);
                        proc_sum_q <= proc_sum_q + sum_chunk_sum;
                    end
                end

                PROC_DRAIN: begin
                    if (proc_col_q >= SM_LAST_COL) begin
                        proc_state_q <= PROC_IDLE;
                        row_ready_q[proc_row_q] <= 1'b0;
                        proc_col_q <= '0;
                        if (drained_row_count_q == $clog2(VECTOR_DIM + 1)'(VECTOR_DIM - 1)) begin
                            drained_row_count_q <= '0;
                            matrix_done_o <= 1'b1;
                        end else begin
                            drained_row_count_q <= drained_row_count_q + 1'b1;
                        end
                    end else begin
                        proc_col_q <= proc_col_q + ROW_LEN_W'(SA_DIM);
                    end
                end

                default: begin
                    proc_state_q <= PROC_IDLE;
                end
            endcase
        end
    end

endmodule