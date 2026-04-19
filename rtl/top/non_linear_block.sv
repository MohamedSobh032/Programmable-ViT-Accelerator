// Modes (ctrl_nl_mode):
//   3'd0 : Passthrough INT32  (raw accumulator, 0-cycle)
//   3'd1 : Requant -> INT8    (sign-extended to ACC_WIDTH, 1-cycle)
//   3'd2 : Requant -> INT16   (sign-extended to ACC_WIDTH, 1-cycle)
//   3'd3 : LayerNorm          (requant->INT8 -> LN -> INT8, multi-cycle)
//   3'd4 : ReLU               (requant->INT8 -> clamp -ve -> INT8, 1-cycle)
//   3'd5 : GELU               (GELU on INT32 -> requant->INT8, 4-cycle)
//   3'd6 : SoftMax            (requant->INT8 -> AttnMask -> SoftMax, multi)
// Latency is mode-dependent; nl_out_valid tracks the active path.

module non_linear_block #(
    // General type shii
    parameter int DATA_WIDTH      = 8,           // narrow (INT8) datapath width
    parameter int ACC_WIDTH       = 32,          // accumulator/INT32 width
    parameter int SA_DIM          = 16,

    // layer norm type shii
    parameter int LN_CHUNK_SZ     = SA_DIM,
    parameter int LN_MAX_CHUNKS   = 96,
    parameter int LN_PARAM_DEPTH  = 1024,
    parameter int LN_CHUNK_CNT_W  = $clog2(LN_MAX_CHUNKS + 1),

    // softmax/attnmask type shii
    parameter int SM_VECTOR_DIM   = SA_DIM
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
    input  logic [9:0]                       ctrl_ln_param_base_addr,
    input  logic                             ln_cfg_wen,
    input  logic [9:0]                       ln_cfg_addr,
    input  logic signed [DATA_WIDTH-1:0]     ln_cfg_gamma [LN_CHUNK_SZ],
    input  logic signed [DATA_WIDTH-1:0]     ln_cfg_beta  [LN_CHUNK_SZ],

    // ---- GELU runtime config ----
    input  logic signed [15:0]               ctrl_gelu_q_scale,

    // ---- AttnMask runtime config ----
    input  logic                             ctrl_am_config_valid,
    input  logic [3:0]                       ctrl_am_window_M,
    input  logic [3:0]                       ctrl_am_shift_s,
    input  logic                             ctrl_am_start_mat,
    input  logic                             ctrl_am_is_last_row_win,
    input  logic                             ctrl_am_is_last_col_win,

    // ---- Status / output ----
    output logic                             nl_busy,
    output logic                             nl_out_valid,
    output logic signed [ACC_WIDTH-1:0]      nl_out_data [SA_DIM]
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
        .DATA_W      (DATA_WIDTH)
    ) u_relu (
        .data_in   (requant8_out),
        .data_out  (relu_out)
    );

    // --------------------------------------- GELU ---------------------------------------
    logic                         gelu_path_active;
    logic signed [ACC_WIDTH-1:0]  gelu_raw_out [SA_DIM];
    logic                         gelu_raw_valid;

    assign gelu_path_active = ctrl_nl_valid && (ctrl_nl_mode == 3'd5);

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

    // =========================================================================
    // Path: LayerNorm = requant->INT8 -> LN -> INT8 chunk stream
    // Driven by requant8 outputs; ready handshake feeds nl_busy.
    // =========================================================================
    logic                         ln_chunk_valid;
    logic                         ln_ready;
    logic                         ln_valid_out;
    logic signed [DATA_WIDTH-1:0] ln_out [LN_CHUNK_SZ];

    assign ln_chunk_valid = requant8_valid && (ctrl_nl_mode == 3'd3);

    layer_norm #(
        .DATA_W      (DATA_WIDTH),
        .CHUNK_SIZE  (LN_CHUNK_SZ),
        .MAX_CHUNKS  (LN_MAX_CHUNKS),
        .CHUNK_CNT_W (LN_CHUNK_CNT_W),
        .PARAM_DEPTH (LN_PARAM_DEPTH)
    ) u_ln (
        .clk             (clk),
        .rst_n           (rst_n),
        .num_chunks      (ctrl_ln_num_chunks),
        .recip_c         (ctrl_ln_recip_c),
        .param_base_addr (ctrl_ln_param_base_addr),
        .chunk_valid     (ln_chunk_valid),
        .ready           (ln_ready),
        .chunk_in        (requant8_out),
        .valid_out       (ln_valid_out),
        .data_out        (ln_out),
        .cfg_wen         (ln_cfg_wen),
        .cfg_addr        (ln_cfg_addr),
        .cfg_gamma       (ln_cfg_gamma),
        .cfg_beta        (ln_cfg_beta)
    );

    // =========================================================================
    // Path: SoftMax = requant->INT8 -> AttnMask -> SoftMax
    // AttnMask DATA_WIDTH must match SoftMax DATA_WIDTH (= INT8 here).
    // SoftMax LUT mems are sized for 8-bit, so DATA_WIDTH path is used.
    // =========================================================================
    logic                         am_row_valid_in;
    logic                         am_unit_ready;
    logic signed [DATA_WIDTH-1:0] am_data_in   [SM_VECTOR_DIM];
    logic signed [DATA_WIDTH-1:0] am_data_out  [SM_VECTOR_DIM];
    logic [SM_VECTOR_DIM-1:0]     am_gating_mask;
    logic                         am_row_valid_out;

    always_comb begin
        for (int i = 0; i < SM_VECTOR_DIM; i++)
            am_data_in[i] = (i < SA_DIM) ? requant8_out[i] : '0;
    end

    assign am_row_valid_in = requant8_valid && (ctrl_nl_mode == 3'd6);

    attnmask #(
        .VECTOR_SIZE (SM_VECTOR_DIM),
        .DATA_WIDTH  (DATA_WIDTH)
    ) u_attnmask (
        .clk              (clk),
        .rst_n            (rst_n),
        .config_valid     (ctrl_am_config_valid),
        .window_size_M    (ctrl_am_window_M),
        .shift_size_s     (ctrl_am_shift_s),
        .mask_unit_ready  (am_unit_ready),
        .start_mat        (ctrl_am_start_mat),
        .is_last_row_win  (ctrl_am_is_last_row_win),
        .is_last_col_win  (ctrl_am_is_last_col_win),
        .row_valid_in     (am_row_valid_in),
        .data_in          (am_data_in),
        .data_out         (am_data_out),
        .gating_mask      (am_gating_mask),
        .row_valid_out    (am_row_valid_out)
    );

    // SoftMax — purely combinational on AttnMask output.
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

    // Output mux & valid generator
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
                for (int i = 0; i < SA_DIM; i++) nl_out_data[i] = sm_out_unsigned[i];
                nl_out_valid = am_row_valid_out;
            end
            default: begin
                for (int i = 0; i < SA_DIM; i++) nl_out_data[i] = '0;
                nl_out_valid = 1'b0;
            end
        endcase
    end

    // Back-pressure to controller: held high while a sequential unit selected
    // by ctrl_nl_mode cannot accept a fresh beat.
    always_comb begin
        case (ctrl_nl_mode)
            3'd3:    nl_busy = ~ln_ready;
            3'd6:    nl_busy = ~am_unit_ready;
            default: nl_busy = 1'b0;
        endcase
    end

endmodule
