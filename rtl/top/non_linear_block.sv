// Modes (ctrl_nl_mode):
//   3'd0 : Passthrough INT8   (requant->INT8, 1-cycle)
//   3'd1 : LayerNorm          (requant->INT8 -> LN -> INT8, multi-cycle)
//   3'd2 : ReLU               (requant->INT8 -> clamp -ve -> INT8, 1-cycle)
//   3'd3 : GELU               (requant->INT8 -> LUT GELU -> INT8, 2-cycle)
//   3'd4 : SoftMax            (requant->INT8 -> AttnMask -> SoftMax, multi)
// All outputs are INT8 (DATA_WIDTH). Latency is mode-dependent; nl_out_valid
// tracks the active path.

module non_linear_block #(
    // General type shii
    parameter int DATA_WIDTH      = 8,           // narrow (INT8) datapath width
    parameter int ACC_WIDTH       = 32,          // accumulator/INT32 width
    parameter int SA_DIM          = 16,

    // layer norm type shii
    parameter int LN_MAX_CHUNKS   = 96,
    parameter int LN_CHUNK_CNT_W  = $clog2(LN_MAX_CHUNKS + 1),

    // softmax/attnmask type shii
    parameter int SM_VECTOR_DIM = 49,
    parameter int SM_ROW_LEN_W  = $clog2(SM_VECTOR_DIM + 1)
) (
    input  logic                             clk,
    input  logic                             rst_n,

    // ---- Datapath input (INT32 from two_way_adder) ----
    input  logic signed [ACC_WIDTH-1:0]      nl_src_data [SA_DIM],
    input  logic                             ctrl_nl_valid,
    input  logic [2:0]                       ctrl_nl_mode,
    input  logic                             ctrl_nl_direct,
    input  logic [SM_ROW_LEN_W-1:0]          ctrl_nl_row,
    input  logic [SM_ROW_LEN_W-1:0]          ctrl_nl_col,

    // ---- Quantization control (shared by both requant paths) ----
    input  logic [7:0]                       ctrl_requant_shift,

    // ---- LayerNorm runtime config ----
    input  logic [LN_CHUNK_CNT_W-1:0]        ctrl_ln_num_chunks,
    input  logic [15:0]                      ctrl_ln_recip_c,
    output logic [LN_CHUNK_CNT_W-1:0]        ln_param_rd_addr,
    input  logic signed [DATA_WIDTH-1:0]     ln_param_gamma [SA_DIM],
    input  logic signed [DATA_WIDTH-1:0]     ln_param_beta  [SA_DIM],

    // ---- GELU runtime config ----
    // Retained for register-map compatibility; LUT-based GELU ignores q_scale.
    input  logic signed [15:0]               ctrl_gelu_q_scale,

    // ---- AttnMask runtime config ----
    input  logic                             ctrl_am_start_mat,
    input  logic                             ctrl_am_use_shift_win,
    input  logic                             ctrl_am_is_last_row_win,
    input  logic                             ctrl_am_is_last_col_win,

    // ---- Status / output ----
    output logic                             nl_busy,
    output logic                             nl_out_valid,
    output logic signed [DATA_WIDTH-1:0]     nl_out_data [SA_DIM]
);

    // Shared requantizers: INT32 -> INT8
    // Always-on (combinational valid_in feeds), output mux selects per mode.
    logic signed [DATA_WIDTH-1:0]    requant8_out  [SA_DIM];
    logic                            requant8_valid;










    requantizer #(
        .NUM_ELEMENTS (SA_DIM),
        .IN_WIDTH     (ACC_WIDTH),
        .OUT_WIDTH    (DATA_WIDTH)
    ) u_requant8 (
        .clk         (clk),
        .rst_n       (rst_n),
        .right_shift (ctrl_requant_shift),
        .data_in     (nl_src_data),
        .valid_in    (ctrl_nl_valid),
        .data_out    (requant8_out),
        .valid_out   (requant8_valid)
    );










    // --------------------------------------- RELU ---------------------------------------
    logic signed [DATA_WIDTH-1:0] relu_out [SA_DIM];

    relu_vector #(
        .VECTOR_SIZE (SA_DIM),
        .DATA_WIDTH  (DATA_WIDTH)
    ) u_relu (
        .data_in   (requant8_out),
        .data_out  (relu_out)
    );
    // ------------------------------------------------------------------------------------








    // --------------------------------------- GELU ---------------------------------------
    logic                         gelu_path_active;
    logic signed [DATA_WIDTH-1:0] gelu_out [SA_DIM];
    logic                         gelu_valid;

    assign gelu_path_active = requant8_valid && (ctrl_nl_mode == 3'd3);

    gelu_vector #(
        .VECTOR_SIZE (SA_DIM),
        .DATA_WIDTH  (DATA_WIDTH)
    ) u_gelu (
        .clk       (clk),
        .rst_n     (rst_n),
        .valid_in  (gelu_path_active),
        .data_in   (requant8_out),
        .data_out  (gelu_out),
        .valid_out (gelu_valid)
    );
    // ------------------------------------------------------------------------------------








    // ------------------------------------ Layer Norm ------------------------------------
    logic                         ln_chunk_valid;
    logic                         ln_ready;
    logic                         ln_valid_out;
    logic signed [DATA_WIDTH-1:0] ln_out [SA_DIM];

    assign ln_chunk_valid = requant8_valid && (ctrl_nl_mode == 3'd1);

    layer_norm #(
        .DATA_W      (DATA_WIDTH),
        .CHUNK_SIZE  (SA_DIM),
        .MAX_CHUNKS  (LN_MAX_CHUNKS),
        .CHUNK_CNT_W (LN_CHUNK_CNT_W)
    ) u_ln (
        .clk             (clk),
        .rst_n           (rst_n),
        .num_chunks      (ctrl_ln_num_chunks),
        .recip_c         (ctrl_ln_recip_c),
        .chunk_valid     (ln_chunk_valid),
        .ready           (ln_ready),
        .chunk_in        (requant8_out),
        .valid_out       (ln_valid_out),
        .data_out        (ln_out),
        .param_rd_addr   (ln_param_rd_addr),
        .param_gamma     (ln_param_gamma),
        .param_beta      (ln_param_beta)
    );
    // ------------------------------------------------------------------------------------








    // -------------------------------- Attnmask & Softmax --------------------------------
    logic signed [DATA_WIDTH-1:0] svb_buf [SM_VECTOR_DIM];
    logic signed [DATA_WIDTH-1:0] svb_dispatch_data [SM_VECTOR_DIM];
    logic [SM_ROW_LEN_W-1:0]      svb_count;
    logic                         svb_row_ready;
    logic                         svb_dispatched;
    logic                         am_row_valid_in;
    logic signed [DATA_WIDTH-1:0] am_data_out  [SM_VECTOR_DIM];
    logic [SM_VECTOR_DIM-1:0]     am_gating_mask;
    logic                         am_row_valid_out;
    logic                         softmax_mode_active;

    localparam int SM_OUT_CHUNKS = (SM_VECTOR_DIM + SA_DIM - 1) / SA_DIM;
    localparam int SM_OUT_CHUNK_W = (SM_OUT_CHUNKS > 1) ? $clog2(SM_OUT_CHUNKS) : 1;
    localparam int SM_DIRECT_BANKS = (SM_VECTOR_DIM + SA_DIM - 1) / SA_DIM;
    localparam int SM_DIRECT_BANK_W = (SM_DIRECT_BANKS > 1) ? $clog2(SM_DIRECT_BANKS) : 1;

    logic [DATA_WIDTH-1:0]        sm_stream_buf [SM_VECTOR_DIM];
    logic [SM_OUT_CHUNK_W-1:0]    sm_stream_chunk;
    logic                         sm_stream_active;
    logic                         sm_row_inflight;
    logic                         sm_row_accept;

    logic                         softmax_direct_q;
    logic [SM_ROW_LEN_W-1:0]      softmax_row_q;
    logic [SM_ROW_LEN_W-1:0]      softmax_col_q;
    logic signed [DATA_WIDTH-1:0] svb_direct_buf [SM_DIRECT_BANKS][SA_DIM][SM_VECTOR_DIM];
    logic [SM_ROW_LEN_W-1:0]      svb_direct_count [SM_DIRECT_BANKS][SA_DIM];
    logic [SM_ROW_LEN_W-1:0]      svb_direct_dispatch_row;
    logic                         svb_direct_ready;
    logic                         svb_direct_input;
    logic                         svb_row_input;
    logic                         svb_row_dispatched;
    logic                         svb_direct_dispatched;
    logic [SM_DIRECT_BANK_W-1:0]  svb_direct_write_bank;
    logic [SM_DIRECT_BANK_W-1:0]  svb_direct_dispatch_bank;
    logic [$clog2(SA_DIM)-1:0]    svb_direct_write_slot;
    logic [$clog2(SA_DIM)-1:0]    svb_direct_dispatch_slot;
    logic [SM_ROW_LEN_W:0]        svb_direct_count_next;

    assign softmax_mode_active    = (ctrl_nl_mode == 3'd4);
    assign svb_row_ready          = softmax_mode_active
                                 && (svb_count == SM_VECTOR_DIM);
    assign sm_row_accept = !sm_stream_active && !sm_row_inflight;
    assign svb_direct_write_bank    = SM_DIRECT_BANK_W'(softmax_row_q >> $clog2(SA_DIM));
    assign svb_direct_dispatch_bank = SM_DIRECT_BANK_W'(svb_direct_dispatch_row >> $clog2(SA_DIM));
    assign svb_direct_write_slot    = softmax_row_q[$clog2(SA_DIM)-1:0];
    assign svb_direct_dispatch_slot = svb_direct_dispatch_row[$clog2(SA_DIM)-1:0];
    assign svb_direct_ready         = softmax_mode_active
                                   && (svb_direct_dispatch_row < SM_ROW_LEN_W'(SM_VECTOR_DIM))
                                   && (svb_direct_count[svb_direct_dispatch_bank][svb_direct_dispatch_slot] == SM_ROW_LEN_W'(SM_VECTOR_DIM));
    assign svb_direct_input         = requant8_valid && softmax_direct_q && softmax_mode_active;
    assign svb_row_input            = requant8_valid && !softmax_direct_q && softmax_mode_active;
    assign svb_row_dispatched       = svb_dispatched && svb_row_ready;
    assign svb_direct_dispatched    = svb_dispatched && svb_direct_ready;
    assign svb_dispatched           = sm_row_accept && (svb_row_ready || svb_direct_ready);

    always_comb begin
        for (int i = 0; i < SM_VECTOR_DIM; i++) begin
            if (svb_direct_ready)
                svb_dispatch_data[i] = svb_direct_buf[svb_direct_dispatch_bank][svb_direct_dispatch_slot][i];
            else
                svb_dispatch_data[i] = svb_buf[i];
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            softmax_direct_q <= 1'b0;
            softmax_row_q    <= '0;
            softmax_col_q    <= '0;
        end else begin
            softmax_direct_q <= ctrl_nl_valid && ctrl_nl_direct && softmax_mode_active;
            softmax_row_q    <= ctrl_nl_row;
            softmax_col_q    <= ctrl_nl_col;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sm_row_inflight <= 1'b0;
        end else if (!softmax_mode_active) begin
            sm_row_inflight <= 1'b0;
        end else begin
            if (am_row_valid_out)
                sm_row_inflight <= 1'b0;
            if (svb_dispatched)
                sm_row_inflight <= 1'b1;
        end
    end

    // SVB accumulation: collect SA_DIM-wide beats into SM_VECTOR_DIM-wide row.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            svb_count               <= '0;
            svb_direct_dispatch_row <= '0;
            for (int bank = 0; bank < SM_DIRECT_BANKS; bank++) begin
                for (int row = 0; row < SA_DIM; row++) begin
                    svb_direct_count[bank][row] <= '0;
                end
            end
        end else if (softmax_mode_active) begin
            if (svb_direct_dispatched) begin
                svb_direct_count[svb_direct_dispatch_bank][svb_direct_dispatch_slot] <= '0;
                svb_direct_dispatch_row <= svb_direct_dispatch_row + SM_ROW_LEN_W'(1);
            end

            if (svb_direct_input) begin
                svb_direct_count_next = {1'b0, svb_direct_count[svb_direct_write_bank][svb_direct_write_slot]};
                for (int i = 0; i < SA_DIM; i++) begin
                    if ((int'(softmax_col_q) + i) < SM_VECTOR_DIM) begin
                        svb_direct_buf[svb_direct_write_bank][svb_direct_write_slot][int'(softmax_col_q) + i] <= requant8_out[i];
                        if (svb_direct_count_next < (SM_ROW_LEN_W+1)'(SM_VECTOR_DIM))
                            svb_direct_count_next = svb_direct_count_next + (SM_ROW_LEN_W+1)'(1);
                    end
                end
                svb_direct_count[svb_direct_write_bank][svb_direct_write_slot] <= SM_ROW_LEN_W'(svb_direct_count_next);
            end

            if (svb_row_dispatched) begin
                // Row dispatched to AttnMask. The next row can reuse the
                // existing storage because svb_count gates when the buffer is
                // considered full/valid.
                if (svb_row_input) begin
                    for (int i = 0; i < SA_DIM; i++) begin
                        if (i < SM_VECTOR_DIM)
                            svb_buf[i] <= requant8_out[i];
                    end
                    if (SA_DIM >= SM_VECTOR_DIM)
                        svb_count <= SM_ROW_LEN_W'(SM_VECTOR_DIM);
                    else
                        svb_count <= SM_ROW_LEN_W'(SA_DIM);
                end else begin
                    svb_count <= '0;
                end
            end else if (svb_row_input && !svb_row_ready) begin
                // Accumulate: write up to SA_DIM elements starting at svb_count.
                // Partial last chunk handled by the (< ctrl_sm_row_len) guard.
                for (int i = 0; i < SA_DIM; i++) begin
                    if ((int'(svb_count) + i) < SM_VECTOR_DIM)
                        svb_buf[int'(svb_count) + i] <= requant8_out[i];
                end
                if ((int'(svb_count) + SA_DIM) >= SM_VECTOR_DIM)
                    svb_count <= SM_ROW_LEN_W'(SM_VECTOR_DIM);
                else
                    svb_count <= svb_count + SM_ROW_LEN_W'(SA_DIM);
            end
        end else begin
            // Not in softmax mode — reset SVB.
            svb_count               <= '0;
            svb_direct_dispatch_row <= '0;
            for (int bank = 0; bank < SM_DIRECT_BANKS; bank++) begin
                for (int row = 0; row < SA_DIM; row++) begin
                    svb_direct_count[bank][row] <= '0;
                end
            end
        end
    end

    // SVB feeds attnmask when a full row is ready. Attnmask is always ready
    // (no setup phase) since M and s are compile-time parameters.
    assign am_row_valid_in = svb_dispatched;

    attnmask #(
        .VECTOR_SIZE   (SM_VECTOR_DIM),
        .DATA_WIDTH    (DATA_WIDTH),
        .WINDOW_SIZE_M (7),    // compile-time config for 7x7 windows
        .SHIFT_SIZE_S  (3)     // compile-time config for 3x3 shift
    ) u_attnmask (
        .clk              (clk),
        .rst_n            (rst_n),
        .start_mat        (ctrl_am_start_mat),
        .use_shift_win    (ctrl_am_use_shift_win),
        .is_last_row_win  (ctrl_am_is_last_row_win),
        .is_last_col_win  (ctrl_am_is_last_col_win),
        .row_valid_in     (am_row_valid_in),
        .data_in          (svb_dispatch_data),
        .data_out         (am_data_out),
        .gating_mask      (am_gating_mask),
        .row_valid_out    (am_row_valid_out)
    );

    logic [DATA_WIDTH-1:0]        sm_out_unsigned [SM_VECTOR_DIM-1:0];
    logic                         sm_mask_in      [SM_VECTOR_DIM-1:0];

    always_comb begin
        for (int i = 0; i < SM_VECTOR_DIM; i++) begin
            // attnmask gating_mask: 1 = pass/valid; softmax_top mask: 1 = mask out.
            sm_mask_in[i]   = ~am_gating_mask[i];
        end
    end

    softmax_top #(
        .VECTOR_DIM (SM_VECTOR_DIM),
        .DATA_WIDTH (DATA_WIDTH)
    ) u_softmax (
        .in_data  (am_data_out),
        .mask     (sm_mask_in),
        .out_data (sm_out_unsigned)
    );

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sm_stream_active <= 1'b0;
            sm_stream_chunk  <= '0;
        end else if (!softmax_mode_active) begin
            sm_stream_active <= 1'b0;
            sm_stream_chunk  <= '0;
        end else if (sm_stream_active) begin
            if (sm_stream_chunk == SM_OUT_CHUNK_W'(SM_OUT_CHUNKS - 1)) begin
                // Last chunk of current row: check if next row already valid
                if (am_row_valid_out) begin
                    // Immediately start next row — no idle gap
                    sm_stream_active <= 1'b1;
                    sm_stream_chunk  <= '0;
                    for (int i = 0; i < SM_VECTOR_DIM; i++)
                        sm_stream_buf[i] <= sm_out_unsigned[i];
                end else begin
                    sm_stream_active <= 1'b0;
                    sm_stream_chunk  <= '0;
                end
            end else begin
                sm_stream_chunk <= sm_stream_chunk + SM_OUT_CHUNK_W'(1);
            end
        end else if (am_row_valid_out) begin
            sm_stream_active <= 1'b1;
            sm_stream_chunk  <= '0;
            for (int i = 0; i < SM_VECTOR_DIM; i++)
                sm_stream_buf[i] <= sm_out_unsigned[i];
        end
    end
    // ------------------------------------------------------------------------------------

    // ------------------------------------- Final MUX ------------------------------------
    always_comb begin
        unique case (ctrl_nl_mode)
            3'd0: begin                       // Passthrough INT8
                for (int i = 0; i < SA_DIM; i++) nl_out_data[i] = requant8_out[i];
                nl_out_valid = requant8_valid;
            end
            3'd1: begin                       // LayerNorm
                for (int i = 0; i < SA_DIM; i++) nl_out_data[i] = ln_out[i];
                nl_out_valid = ln_valid_out;
            end
            3'd2: begin                       // ReLU
                for (int i = 0; i < SA_DIM; i++) nl_out_data[i] = relu_out[i];
                nl_out_valid = requant8_valid;
            end
            3'd3: begin                       // GELU
                for (int i = 0; i < SA_DIM; i++) nl_out_data[i] = gelu_out[i];
                nl_out_valid = gelu_valid;
            end
            3'd4: begin                       // SoftMax (via AttnMask)
                for (int i = 0; i < SA_DIM; i++) begin
                    automatic int sm_idx = int'(sm_stream_chunk) * SA_DIM + i;
                    if (sm_idx < SM_VECTOR_DIM)
                        nl_out_data[i] = DATA_WIDTH'(sm_stream_buf[sm_idx]);
                    else
                        nl_out_data[i] = '0;
                end
                nl_out_valid = sm_stream_active;
            end
            default: begin
                for (int i = 0; i < SA_DIM; i++) nl_out_data[i] = '0;
                nl_out_valid = 1'b0;
            end
        endcase
    end

    // Back-pressure to controller: held high while a sequential unit selected
    // by ctrl_nl_mode cannot accept a fresh beat.
    //
    // Mode 1 (LayerNorm): also assert busy while requant8_valid=1, meaning a
    // beat is currently in the requantizer pipeline stage. This covers the
    // second of two pipeline cycles between the controller firing and LN
    // seeing data (first cycle covered by ctrl_nl_valid_q in processing_core).
    always_comb begin
        case (ctrl_nl_mode)
            3'd1:    nl_busy = ~ln_ready || requant8_valid;
            3'd4:    nl_busy = 1'b0;
            default: nl_busy = 1'b0;
        endcase
    end
    // ------------------------------------------------------------------------------------

endmodule
