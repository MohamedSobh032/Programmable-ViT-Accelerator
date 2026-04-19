// processing_core_temp
// ----------------------------------------------------------------------------
// Iteration 6: Integration of the Non-Linear Processing Block.
//
// Adds five non-linear units fed from the SA Output Buffer read port and
// muxed onto a single non-linear (NL) output bus:
//
//   ctrl_nl_mode (3'b):
//     3'd0 — passthrough  (ob_rd_data, ACC_WIDTH per lane)
//     3'd1 — layer_norm   (8-bit chunks, sign-extended back to ACC_WIDTH)
//     3'd2 — relu_vector  (ACC_WIDTH per lane, combinational)
//     3'd3 — i_gelu_vector(ACC_WIDTH per lane, 3-cycle pipelined)
//     3'd4 — softmax      (attnmask → softmax_top, 8-bit, sign-extended)
//
// Width-handling notes:
//   • ReLU / GELU operate at ACC_WIDTH so the SA result enters them with
//     no truncation (i_gelu uses DATA_W=32 natively).
//   • LayerNorm and the AttnMask→SoftMax chain are INT8 designs.  The NL
//     source bus is therefore truncated to DATA_WIDTH (the lower bits of
//     ob_rd_data are taken as the activation byte, matching what a real
//     requantizer would emit just upstream).  The 8-bit mux outputs are
//     sign-extended to ACC_WIDTH on the way out.
//
// Handshake:
//   • ctrl_nl_valid pulses to inject one beat (SA_DIM lanes) into the
//     selected NL unit.
//   • nl_out_valid asserts the cycle the chosen unit produces a result.
//     – Passthrough / ReLU: 1-cycle registered for clean timing.
//     – AttnMask: 1-cycle pipelined.
//     – GELU: 3-cycle pipelined.
//     – LayerNorm: streaming (LOAD_ACC → MATH_PIPE → STREAM_OUT).
//   • nl_busy is high while LayerNorm / AttnMask are not ready to accept
//     a new beat (controller back-pressure signal).
//
// Port cleanup:
//   • twa_res_data is now an internal signal (no longer a top-level port).
//   • ob_rd_data is RETAINED for buffer-read debugging visibility.
// ============================================================================

module processing_core_temp #(
    parameter int DATA_WIDTH,
    parameter int ACC_WIDTH,
    parameter int DIM_WIDTH,

    parameter int SA_DIM,

    parameter int FMIB_DEPTH,
    parameter int WT_DEPTH,
    parameter int OB_DEPTH,
    parameter int FMIB_ADDR_W = $clog2(FMIB_DEPTH),
    parameter int WT_ADDR_W   = $clog2(WT_DEPTH),
    parameter int OB_ADDR_W   = $clog2(OB_DEPTH),

    // Row stride for FMIB Port A (SA-input, column-major-per-M-tile layout).
    // Port B uses the same stride — it reads the same physical memory.
    parameter int FMIB_ROW_STRIDE = SA_DIM,
    parameter int WT_ROW_STRIDE   = SA_DIM,
    parameter int OB_ROW_STRIDE   = SA_DIM,

    // ---- Non-linear block parameters ----
    // LayerNorm processes CHUNK_SIZE elements per beat.  We re-use SA_DIM
    // here so the OB read port (SA_DIM lanes) maps 1:1 onto a LN chunk.
    parameter int LN_CHUNK_SZ    = SA_DIM,
    parameter int LN_MAX_CHUNKS  = 96,
    parameter int LN_PARAM_DEPTH = 1024,
    parameter int LN_CHUNK_CNT_W = $clog2(LN_MAX_CHUNKS + 1),
    // SoftMax / AttnMask vector dimension (== row-wise vector length).
    parameter int SM_VECTOR_DIM  = SA_DIM
) (
    input  logic                             clk,
    input  logic                             rst_n,

    // ---- Controller-style command interface ----
    input  logic                             ctrl_sa_start,
    input  logic [DIM_WIDTH-1:0]             ctrl_sa_m,
    input  logic [DIM_WIDTH-1:0]             ctrl_sa_n,
    input  logic [DIM_WIDTH-1:0]             ctrl_sa_k,
    input  logic [1:0]                       ctrl_si_mode,
    input  logic [1:0]                       ctrl_twa_mode,

    // ---- AGU base addresses ----
    input  logic [FMIB_ADDR_W-1:0]           agu_fmib_base,        // SA-input read (Port A)
    input  logic [WT_ADDR_W-1:0]             agu_wt_base,
    input  logic [FMIB_ADDR_W-1:0]           agu_fmib_resid_base,  // residual-1 read (Port B)

    // ---- FMIB preload (Port A write) ----
    input  logic                             fmib_wr_en,
    input  logic [FMIB_ADDR_W-1:0]           fmib_wr_base_addr,
    input  logic [FMIB_ADDR_W-1:0]           fmib_wr_row_addr,
    input  logic [FMIB_ADDR_W-1:0]           fmib_wr_col_addr,
    input  logic signed [DATA_WIDTH-1:0]     fmib_wr_data [SA_DIM],

    // ---- Weights buffer preload ----
    input  logic                             wt_wr_en,
    input  logic [WT_ADDR_W-1:0]             wt_wr_base_addr,
    input  logic [WT_ADDR_W-1:0]             wt_wr_row_addr,
    input  logic [WT_ADDR_W-1:0]             wt_wr_col_addr,
    input  logic signed [DATA_WIDTH-1:0]     wt_wr_data [SA_DIM],

    // ---- Activation / bias inputs ----
    // activation_input[0:SA_DIM-1] is used as residual_2 inside the core.
    // activation_input[SA_DIM:SA_DIM*2-1] feeds the systolic input selector.
    input  logic signed [DATA_WIDTH-1:0]     activation_input [SA_DIM*2],
    input  logic signed [DATA_WIDTH-1:0]     bias_in          [SA_DIM],

    // ---- Raw SA status (kept for scheduling / downstream synchronisation) ----
    output logic                             sa_busy,
    output logic                             sa_res_valid,
    output logic                             sa_res_last,

    // ---- SA Output Buffer read port (debug visibility) ----
    input  logic [OB_ADDR_W-1:0]             ob_rd_base_addr,
    input  logic [OB_ADDR_W-1:0]             ob_rd_row_addr,
    input  logic [OB_ADDR_W-1:0]             ob_rd_col_addr,
    output logic signed [ACC_WIDTH-1:0]      ob_rd_data       [SA_DIM],

    // ---- Non-Linear Block control / config ----
    input  logic [2:0]                       ctrl_nl_mode,
    input  logic                             ctrl_nl_valid,

    // LayerNorm runtime config
    input  logic [LN_CHUNK_CNT_W-1:0]        ctrl_ln_num_chunks,
    input  logic [15:0]                      ctrl_ln_recip_c,
    input  logic [9:0]                       ctrl_ln_param_base_addr,
    input  logic                             ln_cfg_wen,
    input  logic [9:0]                       ln_cfg_addr,
    input  logic signed [DATA_WIDTH-1:0]     ln_cfg_gamma [LN_CHUNK_SZ],
    input  logic signed [DATA_WIDTH-1:0]     ln_cfg_beta  [LN_CHUNK_SZ],

    // GELU runtime config
    input  logic signed [15:0]               ctrl_gelu_q_scale,

    // AttnMask runtime config
    input  logic                             ctrl_am_config_valid,
    input  logic [3:0]                       ctrl_am_window_M,
    input  logic [3:0]                       ctrl_am_shift_s,
    input  logic                             ctrl_am_start_mat,
    input  logic                             ctrl_am_is_last_row_win,
    input  logic                             ctrl_am_is_last_col_win,

    // ---- Non-Linear Block status / output ----
    output logic                             nl_busy,        // back-pressure to controller
    output logic                             nl_out_valid,
    output logic signed [ACC_WIDTH-1:0]      nl_out_data      [SA_DIM]
);

    // ===================================================================
    // Internal SA / TWA / OB signals
    // ===================================================================
    logic signed [DATA_WIDTH-1:0]  fmib_row_rd_data   [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  fmib_resid_rd_data [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  wt_row_rd_data     [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  sa_a_mux_data      [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  sa_b_mux_data      [SA_DIM];
    logic        [DIM_WIDTH-1:0]   sa_a_row_addr;
    logic        [DIM_WIDTH-1:0]   sa_a_col_addr;
    logic        [DIM_WIDTH-1:0]   sa_b_row_addr;
    logic        [DIM_WIDTH-1:0]   sa_b_col_addr;
    logic                          sa_a_rd_en;
    logic                          sa_b_rd_en;
    logic        [DIM_WIDTH-1:0]   sa_res_row_addr;
    logic        [DIM_WIDTH-1:0]   sa_res_col_addr;
    logic signed [ACC_WIDTH-1:0]   sa_res_data [SA_DIM];

    // twa_res_data is now internal (was a top-level port pre-iter-6).
    logic signed [ACC_WIDTH-1:0]   twa_res_data [SA_DIM];

    // residual_2 = activation_input[0:SA_DIM-1]
    logic signed [DATA_WIDTH-1:0]  residual_2 [SA_DIM];
    always_comb begin
        for (int i = 0; i < SA_DIM; i++)
            residual_2[i] = activation_input[i];
    end

    // ===================================================================
    // FMIB / Weights / SA / TWA / OB (unchanged from iter-5)
    // ===================================================================
    bram_dp_top #(
        .DEPTH          (FMIB_DEPTH),
        .WIDTH_ELEMENTS (SA_DIM),
        .DATA_WIDTH     (DATA_WIDTH),
        .ROW_STRIDE     (FMIB_ROW_STRIDE)
    ) u_fmib (
        .clk             (clk),
        .rst_n           (rst_n),
        .wr_en           (fmib_wr_en),
        .base_wr_addr    (fmib_wr_base_addr),
        .row_wr_addr     (fmib_wr_row_addr),
        .col_wr_addr     (fmib_wr_col_addr),
        .wr_data         (fmib_wr_data),
        .base_rd_a_addr  (FMIB_ADDR_W'(agu_fmib_base)),
        .row_rd_a_addr   (FMIB_ADDR_W'(sa_a_row_addr)),
        .col_rd_a_addr   (FMIB_ADDR_W'(sa_a_col_addr)),
        .rd_a_data       (fmib_row_rd_data),
        .base_rd_b_addr  (agu_fmib_resid_base),
        .row_rd_b_addr   (FMIB_ADDR_W'(sa_res_row_addr)),
        .col_rd_b_addr   (FMIB_ADDR_W'(sa_res_col_addr)),
        .rd_b_data       (fmib_resid_rd_data)
    );

    bram_sp_top #(
        .DEPTH          (WT_DEPTH),
        .WIDTH_ELEMENTS (SA_DIM),
        .ROW_STRIDE     (WT_ROW_STRIDE),
        .DATA_WIDTH     (DATA_WIDTH)
    ) u_wt (
        .clk          (clk),
        .rst_n        (rst_n),
        .wr_en        (wt_wr_en),
        .base_wr_addr (wt_wr_base_addr),
        .row_wr_addr  (wt_wr_row_addr),
        .col_wr_addr  (wt_wr_col_addr),
        .wr_data      (wt_wr_data),
        .base_rd_addr (WT_ADDR_W'(agu_wt_base)),
        .row_rd_addr  (WT_ADDR_W'(sa_b_row_addr)),
        .col_rd_addr  (WT_ADDR_W'(sa_b_col_addr)),
        .rd_data      (wt_row_rd_data)
    );

    systolic_input_selector #(
        .SA_DIM(SA_DIM), .DATA_WIDTH(DATA_WIDTH)
    ) u_si_sel (
        .mode             (ctrl_si_mode),
        .fmib_input       (fmib_row_rd_data),
        .weights_input    (wt_row_rd_data),
        .activation_input (activation_input),
        .a_out            (sa_a_mux_data),
        .b_out            (sa_b_mux_data)
    );

    systolic_array_driver #(
        .ROW(SA_DIM), .COL(SA_DIM), .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH(ACC_WIDTH), .DIM_WIDTH(DIM_WIDTH)
    ) u_sa_driver (
        .clk          (clk),
        .rst_n        (rst_n),
        .start_mul    (ctrl_sa_start),
        .M_size       (ctrl_sa_m),
        .N_size       (ctrl_sa_n),
        .K_size       (ctrl_sa_k),
        .a_row_addr   (sa_a_row_addr),
        .a_col_addr   (sa_a_col_addr),
        .a_rd_en      (sa_a_rd_en),
        .a_row_data   (sa_a_mux_data),
        .b_row_addr   (sa_b_row_addr),
        .b_col_addr   (sa_b_col_addr),
        .b_rd_en      (sa_b_rd_en),
        .b_col_data   (sa_b_mux_data),
        .res_row_addr (sa_res_row_addr),
        .res_col_addr (sa_res_col_addr),
        .res_data     (sa_res_data),
        .res_valid    (sa_res_valid),
        .res_last     (sa_res_last),
        .busy         (sa_busy)
    );

    two_way_adder #(
        .SA_DIM    (SA_DIM),
        .ACC_WIDTH (ACC_WIDTH),
        .BIAS_WIDTH(DATA_WIDTH),
        .RES_WIDTH (DATA_WIDTH)
    ) u_two_way_adder (
        .mode      (ctrl_twa_mode),
        .sa_output (sa_res_data),
        .bias      (bias_in),
        .residual_1(fmib_resid_rd_data),
        .residual_2(residual_2),
        .result    (twa_res_data)
    );

    bram_sp_top #(
        .DEPTH          (OB_DEPTH),
        .WIDTH_ELEMENTS (SA_DIM),
        .DATA_WIDTH     (ACC_WIDTH),
        .ADDR_WIDTH     (OB_ADDR_W),
        .ROW_STRIDE     (OB_ROW_STRIDE)
    ) u_sa_ob (
        .clk          (clk),
        .rst_n        (rst_n),
        .wr_en        (sa_res_valid),
        .base_wr_addr ('0),
        .row_wr_addr  (OB_ADDR_W'(sa_res_row_addr)),
        .col_wr_addr  (OB_ADDR_W'(sa_res_col_addr)),
        .wr_data      (twa_res_data),
        .base_rd_addr (ob_rd_base_addr),
        .row_rd_addr  (ob_rd_row_addr),
        .col_rd_addr  (ob_rd_col_addr),
        .rd_data      (ob_rd_data)
    );


    // ===================================================================
    // Non-Linear Block
    // ===================================================================
    // NL source bus = current OB read port output (combinational).  The
    // controller drives ob_rd_* and pulses ctrl_nl_valid on the cycle the
    // chosen unit should consume the beat.
    non_linear_block #(
        .DATA_WIDTH     (DATA_WIDTH),
        .ACC_WIDTH      (ACC_WIDTH),
        .SA_DIM         (SA_DIM),
        .LN_CHUNK_SZ    (LN_CHUNK_SZ),
        .LN_MAX_CHUNKS  (LN_MAX_CHUNKS),
        .LN_PARAM_DEPTH (LN_PARAM_DEPTH),
        .LN_CHUNK_CNT_W (LN_CHUNK_CNT_W),
        .SM_VECTOR_DIM  (SM_VECTOR_DIM)
    ) u_nl_block (
        .clk                     (clk),
        .rst_n                   (rst_n),
        .nl_src_data             (ob_rd_data),
        .ctrl_nl_mode            (ctrl_nl_mode),
        .ctrl_nl_valid           (ctrl_nl_valid),
        .ctrl_ln_num_chunks      (ctrl_ln_num_chunks),
        .ctrl_ln_recip_c         (ctrl_ln_recip_c),
        .ctrl_ln_param_base_addr (ctrl_ln_param_base_addr),
        .ln_cfg_wen              (ln_cfg_wen),
        .ln_cfg_addr             (ln_cfg_addr),
        .ln_cfg_gamma            (ln_cfg_gamma),
        .ln_cfg_beta             (ln_cfg_beta),
        .ctrl_gelu_q_scale       (ctrl_gelu_q_scale),
        .ctrl_am_config_valid    (ctrl_am_config_valid),
        .ctrl_am_window_M        (ctrl_am_window_M),
        .ctrl_am_shift_s         (ctrl_am_shift_s),
        .ctrl_am_start_mat       (ctrl_am_start_mat),
        .ctrl_am_is_last_row_win (ctrl_am_is_last_row_win),
        .ctrl_am_is_last_col_win (ctrl_am_is_last_col_win),
        .nl_busy                 (nl_busy),
        .nl_out_valid            (nl_out_valid),
        .nl_out_data             (nl_out_data)
    );

endmodule
