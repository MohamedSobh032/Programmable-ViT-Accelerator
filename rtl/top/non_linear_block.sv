// Modes (ctrl_nl_mode):
//   3'd0 : Passthrough INT8   (INT8 ingress, 1-cycle)
//   3'd1 : LayerNorm          (INT8 ingress -> LN -> INT8, multi-cycle)
//   3'd2 : ReLU               (INT8 ingress -> clamp -ve -> INT8, 1-cycle)
//   3'd3 : GELU               (INT8 ingress -> LUT GELU -> INT8, 2-cycle)
//   3'd4 : SoftMax            (INT8 ingress -> AttnMask -> SoftMax, multi)
// All outputs are INT8 (DATA_WIDTH). Latency is mode-dependent; nl_out_valid
// tracks the active path.

module non_linear_block #(
    // General type shii
    parameter int DATA_WIDTH      = 8,           // narrow (INT8) datapath width
    parameter int SA_DIM          = 16,
    parameter int GELU_LUT_LOAD_W = 64,

    // layer norm type shii
    parameter int LN_MAX_CHUNKS   = 96,
    parameter int LN_CHUNK_CNT_W  = $clog2(LN_MAX_CHUNKS + 1),

    // softmax/attnmask type shii
    parameter int SM_VECTOR_DIM = 49,
    parameter int SM_ROW_LEN_W  = $clog2(SM_VECTOR_DIM + 1)
) (
    input  logic                             clk,
    input  logic                             rst_n,

    // ---- Datapath input (INT8 from processing_core / OB) ----
    input  logic signed [DATA_WIDTH-1:0]     nl_src_data [SA_DIM],
    input  logic                             ctrl_nl_valid,
    input  logic [2:0]                       ctrl_nl_mode,
    input  logic                             ctrl_nl_direct,
    input  logic [SM_ROW_LEN_W-1:0]          ctrl_nl_row,
    input  logic [SM_ROW_LEN_W-1:0]          ctrl_nl_col,

    // ---- LayerNorm runtime config (C2 datapath) ----
    input  logic [LN_CHUNK_CNT_W-1:0]        ctrl_ln_num_chunks,
    input  logic signed [7:0]                ctrl_ln_z_x,
    input  logic signed [7:0]                ctrl_ln_z_y,
    input  logic        [4:0]                ctrl_ln_n_gamma,
    output logic [LN_CHUNK_CNT_W-1:0]        ln_param_rd_addr,
    input  logic signed [DATA_WIDTH-1:0]     ln_param_gamma [SA_DIM],
    input  logic signed [15:0]               ln_param_beta  [SA_DIM],

    // ---- GELU runtime config ----
    // Retained for register-map compatibility; LUT-based GELU ignores q_scale.
    input  logic                             gelu_lut_wr_en,
    input  logic [DATA_WIDTH-1:0]            gelu_lut_wr_beat_idx,
    input  logic [GELU_LUT_LOAD_W-1:0]       gelu_lut_wr_data,

    // ---- AttnMask runtime config ----
    input  logic                             ctrl_am_start_mat,
    input  logic                             ctrl_am_use_shift_win,
    input  logic                             ctrl_am_is_last_row_win,
    input  logic                             ctrl_am_is_last_col_win,

    // ---- Softmax LUT-domain runtime scale ----
    input  logic signed [31:0]               ctrl_softmax_input_scale_m,
    input  logic signed [7:0]                ctrl_softmax_input_scale_shift,

    // ---- Status / output ----
    output logic                             nl_busy,
    output logic                             nl_out_valid,
    output logic signed [DATA_WIDTH-1:0]     nl_out_data [SA_DIM],
    output logic                             softmax_stream_active_o
);

    localparam logic [2:0] NL_MODE_PASSTHROUGH = 3'd0;
    localparam logic [2:0] NL_MODE_LAYER_NORM  = 3'd1;
    localparam logic [2:0] NL_MODE_RELU        = 3'd2;
    localparam logic [2:0] NL_MODE_GELU        = 3'd3;
    localparam logic [2:0] NL_MODE_SOFTMAX     = 3'd4;

    logic mode_is_passthrough;
    logic mode_is_ln;
    logic mode_is_relu;
    logic mode_is_gelu;
    logic mode_is_softmax;

    assign mode_is_passthrough = (ctrl_nl_mode == NL_MODE_PASSTHROUGH);
    assign mode_is_ln          = (ctrl_nl_mode == NL_MODE_LAYER_NORM);
    assign mode_is_relu        = (ctrl_nl_mode == NL_MODE_RELU);
    assign mode_is_gelu        = (ctrl_nl_mode == NL_MODE_GELU);
    assign mode_is_softmax     = (ctrl_nl_mode == NL_MODE_SOFTMAX);

    // Keep the original ingress latency while the requantizer itself now
    // lives in processing_core ahead of the OB write path.
    logic signed [DATA_WIDTH-1:0]    nl_pipe_data_q [SA_DIM];
    logic                            nl_pipe_valid_q;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            nl_pipe_valid_q <= 1'b0;
            for (int i = 0; i < SA_DIM; i++)
                nl_pipe_data_q[i] <= '0;
        end else begin
            nl_pipe_valid_q <= ctrl_nl_valid;
            for (int i = 0; i < SA_DIM; i++)
                nl_pipe_data_q[i] <= nl_src_data[i];
        end
    end










    // --------------------------------------- RELU ---------------------------------------
    logic signed [DATA_WIDTH-1:0] relu_out [SA_DIM];

    relu_vector #(
        .VECTOR_SIZE (SA_DIM),
        .DATA_WIDTH  (DATA_WIDTH)
    ) u_relu (
        .data_in   (nl_pipe_data_q),
        .data_out  (relu_out)
    );
    // ------------------------------------------------------------------------------------








    // --------------------------------------- GELU ---------------------------------------
    logic                         gelu_path_active;
    logic signed [DATA_WIDTH-1:0] gelu_out [SA_DIM];
    logic                         gelu_valid;

    assign gelu_path_active = nl_pipe_valid_q && mode_is_gelu;

    gelu_vector #(
        .VECTOR_SIZE (SA_DIM),
        .DATA_WIDTH  (DATA_WIDTH),
        .LOAD_BUS_W  (GELU_LUT_LOAD_W)
    ) u_gelu (
        .clk                  (clk),
        .rst_n                (rst_n),
        .valid_in             (gelu_path_active),
        .gelu_lut_wr_en       (gelu_lut_wr_en),
        .gelu_lut_wr_beat_idx (gelu_lut_wr_beat_idx),
        .gelu_lut_wr_data     (gelu_lut_wr_data),
        .data_in              (nl_pipe_data_q),
        .data_out             (gelu_out),
        .valid_out            (gelu_valid)
    );
    // ------------------------------------------------------------------------------------








    // ------------------------------------ Layer Norm ------------------------------------
    logic                         ln_chunk_valid;
    logic                         ln_ready;
    logic                         ln_valid_out;
    logic signed [DATA_WIDTH-1:0] ln_out [SA_DIM];

    assign ln_chunk_valid = nl_pipe_valid_q && mode_is_ln;

    layer_norm #(
        .DATA_W      (DATA_WIDTH),
        .CHUNK_SIZE  (SA_DIM),
        .MAX_CHUNKS  (LN_MAX_CHUNKS),
        .CHUNK_CNT_W (LN_CHUNK_CNT_W)
    ) u_ln (
        .clk             (clk),
        .rst_n           (rst_n),
        .num_chunks      (ctrl_ln_num_chunks),
        .cfg_z_x         (ctrl_ln_z_x),
        .cfg_z_y         (ctrl_ln_z_y),
        .cfg_n_gamma     (ctrl_ln_n_gamma),
        .chunk_valid     (ln_chunk_valid),
        .ready           (ln_ready),
        .chunk_in        (nl_pipe_data_q),
        .valid_out       (ln_valid_out),
        .data_out        (ln_out),
        .param_rd_addr   (ln_param_rd_addr),
        .param_gamma     (ln_param_gamma),
        .param_beta      (ln_param_beta)
    );
    // ------------------------------------------------------------------------------------








    // -------------------------------- Attnmask & Softmax --------------------------------
    logic signed [DATA_WIDTH-1:0] svb_dispatch_data [SM_VECTOR_DIM-1:0];
    logic [SM_ROW_LEN_W-1:0]      svb_count;
    logic                         svb_row_ready;
    logic                         am_row_valid_in;
    logic signed [DATA_WIDTH-1:0] am_data_out  [SM_VECTOR_DIM-1:0];
    logic [SM_VECTOR_DIM-1:0]     am_gating_mask;
    logic                         am_row_valid_out;
    logic                         softmax_mode_active;

    localparam int SM_OUT_CHUNKS = (SM_VECTOR_DIM + SA_DIM - 1) / SA_DIM;
    localparam int SM_OUT_CHUNK_W = (SM_OUT_CHUNKS > 1) ? $clog2(SM_OUT_CHUNKS) : 1;
    localparam int SM_DIRECT_BANKS = (SM_VECTOR_DIM + SA_DIM - 1) / SA_DIM;
    localparam int SM_DIRECT_BANK_W = (SM_DIRECT_BANKS > 1) ? $clog2(SM_DIRECT_BANKS) : 1;
    localparam logic [SM_ROW_LEN_W-1:0] SM_DIRECT_LAST_COL =
        (SM_VECTOR_DIM > SA_DIM) ? SM_ROW_LEN_W'(SM_VECTOR_DIM - SA_DIM) : '0;

    typedef enum logic [2:0] {
        SOFTMAX_IDLE,
        SOFTMAX_WAIT_ROW,
        SOFTMAX_LATCH,
        SOFTMAX_CAPTURE,
        SOFTMAX_STREAM
    } softmax_state_t;

    logic [DATA_WIDTH-1:0]        sm_stream_buf [SM_VECTOR_DIM-1:0];
    logic signed [DATA_WIDTH-1:0] sm_eval_data  [SM_VECTOR_DIM-1:0];
    logic                         sm_eval_mask  [SM_VECTOR_DIM-1:0];
    logic [SM_OUT_CHUNK_W-1:0]    sm_stream_chunk;
    logic                         sm_stream_active;
    softmax_state_t               softmax_state_q;
    logic                         softmax_dispatch_ready;
    logic                         softmax_last_chunk;
    logic                         softmax_stream_active;

    logic                         softmax_direct_q;
    logic [SM_ROW_LEN_W-1:0]      softmax_row_q;
    logic [SM_ROW_LEN_W-1:0]      softmax_col_q;
    logic signed [DATA_WIDTH-1:0] svb_direct_buf [SM_DIRECT_BANKS][SA_DIM][SM_VECTOR_DIM-1:0];
    logic                         svb_direct_row_ready [SM_DIRECT_BANKS][SA_DIM];
    logic [SM_ROW_LEN_W-1:0]      svb_direct_dispatch_row;
    logic                         svb_direct_input;
    logic                         svb_direct_input_last_chunk;
    logic [SM_DIRECT_BANK_W-1:0]  svb_direct_write_bank;
    logic [SM_DIRECT_BANK_W-1:0]  svb_direct_dispatch_bank;
    logic [$clog2(SA_DIM)-1:0]    svb_direct_write_slot;
    logic [$clog2(SA_DIM)-1:0]    svb_direct_dispatch_slot;

    assign softmax_mode_active      = mode_is_softmax;
    assign softmax_stream_active    = (softmax_state_q == SOFTMAX_STREAM);
    assign sm_stream_active         = softmax_stream_active;
    assign softmax_stream_active_o  = softmax_stream_active;
    assign softmax_last_chunk       = (sm_stream_chunk == SM_OUT_CHUNK_W'(SM_OUT_CHUNKS - 1));
    assign svb_count                = '0;
    assign svb_row_ready            = 1'b0;
    assign svb_direct_write_bank    = SM_DIRECT_BANK_W'(softmax_row_q >> $clog2(SA_DIM));
    assign svb_direct_dispatch_bank = SM_DIRECT_BANK_W'(svb_direct_dispatch_row >> $clog2(SA_DIM));
    assign svb_direct_write_slot    = softmax_row_q[$clog2(SA_DIM)-1:0];
    assign svb_direct_dispatch_slot = svb_direct_dispatch_row[$clog2(SA_DIM)-1:0];
    assign svb_direct_input_last_chunk = (softmax_col_q >= SM_DIRECT_LAST_COL);
    assign softmax_dispatch_ready = softmax_mode_active
                                 && (softmax_state_q == SOFTMAX_IDLE)
                                 && (svb_direct_dispatch_row < SM_ROW_LEN_W'(SM_VECTOR_DIM))
                                 && svb_direct_row_ready[svb_direct_dispatch_bank][svb_direct_dispatch_slot];
    assign svb_direct_input         = nl_pipe_valid_q && softmax_direct_q && softmax_mode_active;

    always_comb begin
        for (int i = 0; i < SM_VECTOR_DIM; i++)
            svb_dispatch_data[i] = svb_direct_buf[svb_direct_dispatch_bank][svb_direct_dispatch_slot][i];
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

    // SVB accumulation: collect SA_DIM-wide beats into SM_VECTOR_DIM-wide row.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            svb_direct_dispatch_row <= '0;
            for (int bank = 0; bank < SM_DIRECT_BANKS; bank++) begin
                for (int row = 0; row < SA_DIM; row++) begin
                    svb_direct_row_ready[bank][row] <= 1'b0;
                end
            end
        end else if (softmax_mode_active) begin
            if (softmax_dispatch_ready) begin
                svb_direct_row_ready[svb_direct_dispatch_bank][svb_direct_dispatch_slot] <= 1'b0;
                svb_direct_dispatch_row <= svb_direct_dispatch_row + SM_ROW_LEN_W'(1);
            end

            if (svb_direct_input) begin
                for (int i = 0; i < SA_DIM; i++) begin
                    if ((int'(softmax_col_q) + i) < SM_VECTOR_DIM)
                        svb_direct_buf[svb_direct_write_bank][svb_direct_write_slot][int'(softmax_col_q) + i] <= nl_pipe_data_q[i];
                end

                if (svb_direct_input_last_chunk)
                    svb_direct_row_ready[svb_direct_write_bank][svb_direct_write_slot] <= 1'b1;
            end
        end else begin
            // Not in softmax mode — reset direct-row dispatch tracking.
            svb_direct_dispatch_row <= '0;
            for (int bank = 0; bank < SM_DIRECT_BANKS; bank++) begin
                for (int row = 0; row < SA_DIM; row++) begin
                    svb_direct_row_ready[bank][row] <= 1'b0;
                end
            end
        end
    end

    // SVB feeds attnmask when a full row is ready. Attnmask is always ready
    // (no setup phase) since M and s are compile-time parameters.
    assign am_row_valid_in = softmax_dispatch_ready;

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
        .in_data           (sm_eval_data),
        .mask              (sm_eval_mask),
        .input_scale_m     (ctrl_softmax_input_scale_m),
        .input_scale_shift (ctrl_softmax_input_scale_shift),
        .out_data          (sm_out_unsigned)
    );

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            softmax_state_q <= SOFTMAX_IDLE;
            sm_stream_chunk <= '0;
            for (int i = 0; i < SM_VECTOR_DIM; i++) begin
                sm_eval_data[i] <= '0;
                sm_eval_mask[i] <= 1'b1;
            end
        end else if (!softmax_mode_active) begin
            softmax_state_q <= SOFTMAX_IDLE;
            sm_stream_chunk <= '0;
            for (int i = 0; i < SM_VECTOR_DIM; i++) begin
                sm_eval_data[i] <= '0;
                sm_eval_mask[i] <= 1'b1;
            end
        end else begin
            unique case (softmax_state_q)
                SOFTMAX_IDLE: begin
                    sm_stream_chunk <= '0;
                    if (softmax_dispatch_ready)
                        softmax_state_q <= SOFTMAX_WAIT_ROW;
                end
                SOFTMAX_WAIT_ROW: begin
                    sm_stream_chunk <= '0;
                    if (am_row_valid_out)
                        softmax_state_q <= SOFTMAX_LATCH;
                end
                SOFTMAX_LATCH: begin
                    sm_stream_chunk <= '0;
                    for (int i = 0; i < SM_VECTOR_DIM; i++) begin
                        sm_eval_data[i] <= am_data_out[i];
                        sm_eval_mask[i] <= sm_mask_in[i];
                    end
                    softmax_state_q <= SOFTMAX_CAPTURE;
                end
                SOFTMAX_CAPTURE: begin
                    sm_stream_chunk <= '0;
                    softmax_state_q <= SOFTMAX_STREAM;
                    for (int i = 0; i < SM_VECTOR_DIM; i++)
                        sm_stream_buf[i] <= sm_out_unsigned[i];
                end
                SOFTMAX_STREAM: begin
                    if (softmax_last_chunk) begin
                        softmax_state_q <= SOFTMAX_IDLE;
                        sm_stream_chunk <= '0;
                    end else begin
                        sm_stream_chunk <= sm_stream_chunk + SM_OUT_CHUNK_W'(1);
                    end
                end
                default: begin
                    softmax_state_q <= SOFTMAX_IDLE;
                    sm_stream_chunk <= '0;
                end
            endcase
        end
    end

    // ------------------------------------------------------------------------------------

    // ------------------------------------- Final MUX ------------------------------------
    always_comb begin
        unique case (1'b1)
            mode_is_passthrough: begin       // Passthrough INT8
                for (int i = 0; i < SA_DIM; i++) nl_out_data[i] = nl_pipe_data_q[i];
                nl_out_valid = nl_pipe_valid_q;
            end
            mode_is_ln: begin                 // LayerNorm
                for (int i = 0; i < SA_DIM; i++) nl_out_data[i] = ln_out[i];
                nl_out_valid = ln_valid_out;
            end
            mode_is_relu: begin               // ReLU
                for (int i = 0; i < SA_DIM; i++) nl_out_data[i] = relu_out[i];
                nl_out_valid = nl_pipe_valid_q;
            end
            mode_is_gelu: begin               // GELU
                for (int i = 0; i < SA_DIM; i++) nl_out_data[i] = gelu_out[i];
                nl_out_valid = gelu_valid;
            end
            mode_is_softmax: begin            // SoftMax (via AttnMask)
                for (int i = 0; i < SA_DIM; i++) begin
                    automatic int sm_idx = int'(sm_stream_chunk) * SA_DIM + i;
                    if (sm_idx < SM_VECTOR_DIM)
                        nl_out_data[i] = DATA_WIDTH'(sm_stream_buf[sm_idx]);
                    else
                        nl_out_data[i] = '0;
                end
                nl_out_valid = softmax_stream_active;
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
    // Mode 1 (LayerNorm): also assert busy while nl_pipe_valid_q=1, meaning a
    // beat is currently in the NLB ingress pipeline stage. This covers the
    // second of two pipeline cycles between the controller firing and LN
    // seeing data (first cycle covered by ctrl_nl_valid_q in processing_core).
    always_comb begin
        nl_busy = mode_is_ln && (~ln_ready || nl_pipe_valid_q);
    end
    // ------------------------------------------------------------------------------------

endmodule
