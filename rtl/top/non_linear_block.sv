// Modes (ctrl_nl_mode):
//   3'd0 : Passthrough INT8   (requant->INT8, 1-cycle)
//   3'd1 : LayerNorm          (requant->INT8 -> LN -> INT8, multi-cycle)
//   3'd2 : ReLU               (requant->INT8 -> clamp -ve -> INT8, 1-cycle)
//   3'd3 : GELU               (GELU on INT32 -> requant->INT8, 4-cycle)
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

    // ---- Quantization control (shared by both requant paths) ----
    input  logic [7:0]                       ctrl_requant_shift,

    // ---- LayerNorm runtime config ----
    input  logic [LN_CHUNK_CNT_W-1:0]        ctrl_ln_num_chunks,
    input  logic [15:0]                      ctrl_ln_recip_c,
    output logic [LN_CHUNK_CNT_W-1:0]        ln_param_rd_addr,
    input  logic signed [DATA_WIDTH-1:0]     ln_param_gamma [SA_DIM],
    input  logic signed [DATA_WIDTH-1:0]     ln_param_beta  [SA_DIM],

    // ---- GELU runtime config ----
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
    logic signed [ACC_WIDTH-1:0]  gelu_raw_out [SA_DIM];
    logic                         gelu_raw_valid;

    assign gelu_path_active = ctrl_nl_valid && (ctrl_nl_mode == 3'd3);

    i_gelu_vector #(
        .VECTOR_SIZE (SA_DIM),
        .DATA_W      (ACC_WIDTH)
    ) u_gelu (
        .clk       (clk),
        .rst_n     (rst_n),
        .q_scale   (ctrl_gelu_q_scale),
        .valid_in  (gelu_path_active),
        .data_in   (nl_src_data),
        .data_out  (gelu_raw_out),
        .valid_out (gelu_raw_valid)
    );

    logic signed [DATA_WIDTH-1:0] gelu_out [SA_DIM];
    logic                         gelu_valid;

    requantizer #(
        .NUM_ELEMENTS (SA_DIM),
        .IN_WIDTH     (ACC_WIDTH),
        .OUT_WIDTH    (DATA_WIDTH)
    ) u_gelu_requant (
        .clk         (clk),
        .rst_n       (rst_n),
        .right_shift (ctrl_requant_shift),
        .data_in     (gelu_raw_out),
        .valid_in    (gelu_raw_valid),
        .data_out    (gelu_out),
        .valid_out   (gelu_valid)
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
    logic [SM_ROW_LEN_W-1:0]      svb_count;
    logic                         svb_row_ready;
    logic                         svb_dispatched;

    assign svb_row_ready  = (ctrl_nl_mode == 3'd4)
                          && (svb_count == SM_VECTOR_DIM);

    // SVB accumulation: collect SA_DIM-wide beats into SM_VECTOR_DIM-wide row.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            svb_count <= '0;
            for (int i = 0; i < SM_VECTOR_DIM; i++)
                svb_buf[i] <= '0;
        end else if (ctrl_nl_mode == 3'd4) begin
            if (svb_dispatched) begin
                // Row dispatched to AttnMask — clear buffer for next row.
                // If a new beat arrives simultaneously, start accumulating it.
                for (int i = 0; i < SM_VECTOR_DIM; i++)
                    svb_buf[i] <= '0;
                if (requant8_valid) begin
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
            end else if (requant8_valid && !svb_row_ready) begin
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
            svb_count <= '0;
        end
    end

    logic                         am_row_valid_in;
    logic signed [DATA_WIDTH-1:0] am_data_in   [SM_VECTOR_DIM];
    logic signed [DATA_WIDTH-1:0] am_data_out  [SM_VECTOR_DIM];
    logic [SM_VECTOR_DIM-1:0]     am_gating_mask;
    logic                         am_row_valid_out;

    // SVB feeds attnmask when a full row is ready. Attnmask is always ready
    // (no setup phase) since M and s are compile-time parameters.
    assign svb_dispatched  = svb_row_ready;
    assign am_row_valid_in = svb_dispatched;

    always_comb begin
        for (int i = 0; i < SM_VECTOR_DIM; i++)
            am_data_in[i] = svb_buf[i];
    end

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
        .data_in          (am_data_in),
        .data_out         (am_data_out),
        .gating_mask      (am_gating_mask),
        .row_valid_out    (am_row_valid_out)
    );

    logic [DATA_WIDTH-1:0]        sm_out_unsigned [SM_VECTOR_DIM-1:0];
    logic                         sm_mask_in      [SM_VECTOR_DIM-1:0];
    logic signed [DATA_WIDTH-1:0] sm_in_signed    [SM_VECTOR_DIM-1:0];

    always_comb begin
        for (int i = 0; i < SM_VECTOR_DIM; i++) begin
            sm_in_signed[i] = am_data_out[i];
            // attnmask gating_mask: 1 = pass/valid; softmax_top mask: 1 = mask out.
            sm_mask_in[i]   = ~am_gating_mask[i];
        end
    end

    softmax_top #(
        .VECTOR_DIM (SM_VECTOR_DIM),
        .DATA_WIDTH (DATA_WIDTH)
    ) u_softmax (
        .in_data  (sm_in_signed),
        .mask     (sm_mask_in),
        .out_data (sm_out_unsigned)
    );

    localparam int SM_OUT_CHUNKS = (SM_VECTOR_DIM + SA_DIM - 1) / SA_DIM;
    localparam int SM_OUT_CHUNK_W = (SM_OUT_CHUNKS > 1) ? $clog2(SM_OUT_CHUNKS) : 1;

    logic [DATA_WIDTH-1:0] sm_stream_buf [SM_VECTOR_DIM];
    logic [SM_OUT_CHUNK_W-1:0] sm_stream_chunk;
    logic sm_stream_active;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sm_stream_active <= 1'b0;
            sm_stream_chunk  <= '0;
            for (int i = 0; i < SM_VECTOR_DIM; i++)
                sm_stream_buf[i] <= '0;
        end else if (ctrl_nl_mode != 3'd4) begin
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
        // Defaults
        for (int i = 0; i < SA_DIM; i++) nl_out_data[i] = '0;
        nl_out_valid = 1'b0;

        case (ctrl_nl_mode)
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
                    nl_out_data[i] = '0;
                    if (sm_idx < SM_VECTOR_DIM)
                        nl_out_data[i] = DATA_WIDTH'(sm_stream_buf[sm_idx]);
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
            3'd4:    nl_busy = sm_stream_active;
            default: nl_busy = 1'b0;
        endcase
    end
    // ------------------------------------------------------------------------------------

endmodule
