// processing_core_temp
// ----------------------------------------------------------------------------
// Iteration 8b: Activation Buffer upgraded to triple-port (bram_tp_top).
//
// Replaces the legacy streaming ports `bias_in` and `activation_input` with
// dedicated on-chip BRAM interfaces:
//
//   • Bias Buffer      (bram_sp_top) — single-port, preloaded via external
//     write interface, read internally by the Two-Way Adder.
//   • Activation Buffer (bram_tp_top) — triple-read-port, fully internal:
//       Write Port  → driven by Non-Linear Block output (nl_out_data /
//                     nl_out_valid).  Address comes from the AGU.
//       Read Port A → Systolic Array input A (sa_a_row/col_addr).
//       Read Port B → Residual / Systolic Array input B (sa_b_row/col_addr).
//       Read Port C → External readback (agu_ab_rd_c_base/row/col → ab_out_data).
//
// Interface cleanup:
//   • `bias_in` and `activation_input` ports REMOVED.
//   • `nl_out_data` port REMOVED (NL block output is internal only).
//   • `agu_ab_rd_a_row`/`col` ports REMOVED (Port A is always SA-driven).
//   • `ab_out_data` output ADDED — taps Activation Buffer Read Port C
//     (dedicated external readback, no address contention with SA).
//
// ctrl_nl_mode, handshake, NL sub-units unchanged from Iteration 6/6b.
// ============================================================================

module processing_core_temp #(
    // ---- Global parameters ----
    parameter int DATA_WIDTH,
    parameter int ACC_WIDTH,
    parameter int DIM_WIDTH,

    // ---- Systolic Array parameters ----
    parameter int SA_DIM,

    // ---- Layer Normalization parameters ----
    parameter int LN_CHUNK_SZ    = SA_DIM,
    parameter int LN_MAX_CHUNKS  = 96,
    parameter int LN_PARAM_DEPTH = 1024,
    parameter int LN_CHUNK_CNT_W = $clog2(LN_MAX_CHUNKS + 1),

    // ---- SoftMax / AttnMask parameters ----
    parameter int SM_VECTOR_DIM,
    parameter int SM_ROW_LEN_W = $clog2(SM_VECTOR_DIM + 1),

    // ---- Feature Map Input Buffer parameters ----
    parameter int FMIB_DEPTH,
    parameter int FMIB_ADDR_W     = $clog2(FMIB_DEPTH),
    parameter int FMIB_ROW_STRIDE = SA_DIM,

    // ---- Weights Buffer parameters ----
    parameter int WT_DEPTH,
    parameter int WT_ADDR_W     = $clog2(WT_DEPTH),
    parameter int WT_ROW_STRIDE = SA_DIM,

    // ---- Bias Buffer parameters ----
    parameter int BIAS_DEPTH,
    parameter int BIAS_ADDR_W     = $clog2(BIAS_DEPTH),
    parameter int BIAS_ROW_STRIDE = SA_DIM,

    // ---- SA Output Buffer parameters ----
    parameter int OB_DEPTH,
    parameter int OB_ADDR_W     = $clog2(OB_DEPTH),
    parameter int OB_ROW_STRIDE = SA_DIM,

    // ---- Activation Buffer parameters ----
    parameter int AB_DEPTH,
    parameter int AB_ADDR_W     = $clog2(AB_DEPTH),
    parameter int AB_ROW_STRIDE = SA_DIM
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

    // ---- Bias Buffer preload (write port) ----
    input  logic                             bias_wr_en,
    input  logic [BIAS_ADDR_W-1:0]           bias_wr_base_addr,
    input  logic [BIAS_ADDR_W-1:0]           bias_wr_row_addr,
    input  logic [BIAS_ADDR_W-1:0]           bias_wr_col_addr,
    input  logic signed [DATA_WIDTH-1:0]     bias_wr_data     [SA_DIM],

    // ---- AGU addresses for internalized buffers ----
    input  logic [BIAS_ADDR_W-1:0]           agu_bias_base,
    input  logic [AB_ADDR_W-1:0]             agu_ab_rd_a_base,   // Port A base (SA input A)
    input  logic [AB_ADDR_W-1:0]             agu_ab_rd_b_base,   // Port B base (SA input B)
    input  logic [AB_ADDR_W-1:0]             agu_ab_rd_c_base,   // Port C base (external readback)
    input  logic [AB_ADDR_W-1:0]             agu_ab_rd_c_row,    // Port C row  (external readback)
    input  logic [AB_ADDR_W-1:0]             agu_ab_rd_c_col,    // Port C col  (external readback)
    input  logic [AB_ADDR_W-1:0]             agu_ab_wr_base,     // NL→AB write base
    input  logic [AB_ADDR_W-1:0]             agu_ab_wr_row,      // NL→AB write row
    input  logic [AB_ADDR_W-1:0]             agu_ab_wr_col,      // NL→AB write col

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

    // Quantization control (shared INT32->INT8 requantizer inside NL block)
    input  logic [7:0]                       ctrl_requant_shift,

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

    // Softmax row-length config (M² from control register file)
    input  logic [SM_ROW_LEN_W-1:0]          ctrl_sm_row_len,

    // ---- Non-Linear Block status / output ----
    output logic                             nl_busy,        // back-pressure to controller
    output logic                             nl_out_valid,

    // ---- Activation Buffer output (Read Port A tap) ----
    output logic signed [DATA_WIDTH-1:0]     ab_out_data      [SA_DIM]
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

    // ---- Internalized buffer read-data buses ----
    logic signed [DATA_WIDTH-1:0]  bias_rd_data      [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  ab_rd_a_data      [SA_DIM];  // Port A (SA input A)
    logic signed [DATA_WIDTH-1:0]  ab_rd_b_data      [SA_DIM];  // Port B (residual_2 / SA input B)
    logic signed [DATA_WIDTH-1:0]  ab_rd_c_data      [SA_DIM];  // Port C (external readback)

    // NL block data output (internal only; nl_out_data port removed iter-8).
    logic signed [DATA_WIDTH-1:0]  nl_out_data        [SA_DIM];

    // Reconstruct the SA_DIM*2-wide activation bus from the two BRAM read
    // ports so the existing systolic_input_selector can be re-used as-is.
    logic signed [DATA_WIDTH-1:0]  activation_internal [SA_DIM*2];
    always_comb begin
        for (int i = 0; i < SA_DIM; i++) begin
            activation_internal[i]          = ab_rd_a_data[i]; // Port A
            activation_internal[SA_DIM + i] = ab_rd_b_data[i]; // Port B
        end
    end

    // residual_2 = Activation Buffer Read Port B (now also routed as SA
    // input B; the TWA still taps the Port-B read bus when ctrl_twa_mode==11,
    // but be aware its address timing tracks the SA driver, not a separate
    // AGU stream).
    logic signed [DATA_WIDTH-1:0]  residual_2 [SA_DIM];
    always_comb begin
        for (int i = 0; i < SA_DIM; i++)
            residual_2[i] = ab_rd_b_data[i];
    end

    // ab_out_data taps Activation Buffer Read Port C — dedicated external
    // readback port with no address contention against the SA driver.
    assign ab_out_data = ab_rd_c_data;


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

    bram_sp_top #(
        .DEPTH          (BIAS_DEPTH),
        .WIDTH_ELEMENTS (SA_DIM),
        .DATA_WIDTH     (DATA_WIDTH),
        .ADDR_WIDTH     (BIAS_ADDR_W),
        .ROW_STRIDE     (BIAS_ROW_STRIDE)
    ) u_bias_buf (
        .clk          (clk),
        .rst_n        (rst_n),
        .wr_en        (bias_wr_en),
        .base_wr_addr (bias_wr_base_addr),
        .row_wr_addr  (bias_wr_row_addr),
        .col_wr_addr  (bias_wr_col_addr),
        .wr_data      (bias_wr_data),
        .base_rd_addr (agu_bias_base),
        .row_rd_addr  (BIAS_ADDR_W'('0)),
        .col_rd_addr  (BIAS_ADDR_W'(sa_res_col_addr)),
        .rd_data      (bias_rd_data)
    );

    systolic_input_selector #(
        .SA_DIM(SA_DIM), .DATA_WIDTH(DATA_WIDTH)
    ) u_si_sel (
        .mode             (ctrl_si_mode),
        .fmib_input       (fmib_row_rd_data),
        .weights_input    (wt_row_rd_data),
        .activation_input (activation_internal),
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
        .bias      (bias_rd_data),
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

    non_linear_block #(
        .DATA_WIDTH     (DATA_WIDTH),
        .ACC_WIDTH      (ACC_WIDTH),
        .SA_DIM         (SA_DIM),
        .LN_CHUNK_SZ    (LN_CHUNK_SZ),
        .LN_MAX_CHUNKS  (LN_MAX_CHUNKS),
        .LN_PARAM_DEPTH (LN_PARAM_DEPTH),
        .LN_CHUNK_CNT_W (LN_CHUNK_CNT_W),
        .SM_VECTOR_DIM  (SM_VECTOR_DIM),
        .SM_ROW_LEN_W   (SM_ROW_LEN_W)
    ) u_nl_block (
        .clk                     (clk),
        .rst_n                   (rst_n),
        .nl_src_data             (ob_rd_data),
        .ctrl_nl_mode            (ctrl_nl_mode),
        .ctrl_nl_valid           (ctrl_nl_valid),
        .ctrl_requant_shift      (ctrl_requant_shift),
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
        .ctrl_sm_row_len         (ctrl_sm_row_len),
        .nl_busy                 (nl_busy),
        .nl_out_valid            (nl_out_valid),
        .nl_out_data             (nl_out_data)
    );

    bram_tp_top #(
        .DEPTH          (AB_DEPTH),
        .WIDTH_ELEMENTS (SA_DIM),
        .DATA_WIDTH     (DATA_WIDTH),
        .ADDR_WIDTH     (AB_ADDR_W),
        .ROW_STRIDE     (AB_ROW_STRIDE)
    ) u_act_buf (
        .clk             (clk),
        .rst_n           (rst_n),
        // Write port: NL block output → AB.
        .wr_en           (nl_out_valid),
        .base_wr_addr    (agu_ab_wr_base),
        .row_wr_addr     (agu_ab_wr_row),
        .col_wr_addr     (agu_ab_wr_col),
        .wr_data         (nl_out_data),
        // Read Port A: SA input A (always SA-driven).
        .base_rd_a_addr  (agu_ab_rd_a_base),
        .row_rd_a_addr   (AB_ADDR_W'(sa_a_row_addr)),
        .col_rd_a_addr   (AB_ADDR_W'(sa_a_col_addr)),
        .rd_a_data       (ab_rd_a_data),
        // Read Port B: SA input B / residual_2.
        .base_rd_b_addr  (agu_ab_rd_b_base),
        .row_rd_b_addr   (AB_ADDR_W'(sa_b_row_addr)),
        .col_rd_b_addr   (AB_ADDR_W'(sa_b_col_addr)),
        .rd_b_data       (ab_rd_b_data),
        // Read Port C: external readback → ab_out_data.
        .base_rd_c_addr  (agu_ab_rd_c_base),
        .row_rd_c_addr   (agu_ab_rd_c_row),
        .col_rd_c_addr   (agu_ab_rd_c_col),
        .rd_c_data       (ab_rd_c_data)
    );

endmodule
