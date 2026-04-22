// ============================================================================
// via_top
// ----------------------------------------------------------------------------
// Top-level wrapper: instantiates controller_core + agu_core + processing_core
// and exposes the buffer-preload write ports plus a single host readback path
// (AB read port C).
// ============================================================================

module via_top #(
    parameter int DATA_WIDTH = 8,
    parameter int ACC_WIDTH  = 32,
    parameter int DIM_WIDTH  = 16,

    parameter int SA_DIM         = 16,
    parameter int LN_CHUNK_SZ    = SA_DIM,
    parameter int LN_MAX_CHUNKS  = 96,
    parameter int LN_PARAM_DEPTH = 1024,
    parameter int LN_CHUNK_CNT_W = $clog2(LN_MAX_CHUNKS + 1),

    parameter int SM_VECTOR_DIM = 49,
    parameter int SM_ROW_LEN_W  = $clog2(SM_VECTOR_DIM + 1),

    parameter int FMIB_DEPTH = 4096,
    parameter int WT_DEPTH   = 4096,
    parameter int BIAS_DEPTH = 64,
    parameter int OB_DEPTH   = 4096,
    parameter int AB_DEPTH   = 8192,

    parameter int FMIB_ADDR_W = $clog2(FMIB_DEPTH),
    parameter int WT_ADDR_W   = $clog2(WT_DEPTH),
    parameter int BIAS_ADDR_W = $clog2(BIAS_DEPTH),
    parameter int OB_ADDR_W   = $clog2(OB_DEPTH),
    parameter int AB_ADDR_W   = $clog2(AB_DEPTH)
) (
    input  logic                              clk,
    input  logic                              rst_n,

    // ==== Run handshake ====
    input  logic                              start,
    output logic                              busy,
    output logic                              done,

    // ==== Runtime configuration (programmed externally) ====
    input  logic [DIM_WIDTH-1:0]              cfg_M,
    input  logic [DIM_WIDTH-1:0]              cfg_C,
    input  logic [DIM_WIDTH-1:0]              cfg_C_mlp,
    input  logic                              cfg_use_relu,

    input  logic [7:0]                        cfg_requant_shift,
    input  logic [LN_CHUNK_CNT_W-1:0]         cfg_ln_num_chunks,
    input  logic [15:0]                       cfg_ln_recip_c,
    input  logic [9:0]                        cfg_ln_param_base,
    input  logic signed [15:0]                cfg_gelu_q_scale,
    input  logic [3:0]                        cfg_am_window_M,
    input  logic [3:0]                        cfg_am_shift_s,
    input  logic                              cfg_am_is_last_row_win,
    input  logic                              cfg_am_is_last_col_win,
    input  logic [SM_ROW_LEN_W-1:0]           cfg_sm_row_len,

    // ==== FMIB pre-load (X) ====
    input  logic                              fmib_wr_en,
    input  logic [FMIB_ADDR_W-1:0]            fmib_wr_base_addr,
    input  logic [FMIB_ADDR_W-1:0]            fmib_wr_row_addr,
    input  logic [FMIB_ADDR_W-1:0]            fmib_wr_col_addr,
    input  logic signed [DATA_WIDTH-1:0]      fmib_wr_data [SA_DIM],

    // ==== Weights pre-load ====
    input  logic                              wt_wr_en,
    input  logic [WT_ADDR_W-1:0]              wt_wr_base_addr,
    input  logic [WT_ADDR_W-1:0]              wt_wr_row_addr,
    input  logic [WT_ADDR_W-1:0]              wt_wr_col_addr,
    input  logic signed [DATA_WIDTH-1:0]      wt_wr_data [SA_DIM],

    // ==== Bias pre-load ====
    input  logic                              bias_wr_en,
    input  logic [BIAS_ADDR_W-1:0]            bias_wr_base_addr,
    input  logic [BIAS_ADDR_W-1:0]            bias_wr_row_addr,
    input  logic [BIAS_ADDR_W-1:0]            bias_wr_col_addr,
    input  logic signed [DATA_WIDTH-1:0]      bias_wr_data [SA_DIM],

    // ==== LayerNorm parameter pre-load (loaded via weight DMA + dma_ln_dest) ====
    input  logic                                                              ln_param_wr_en,
    input  logic [$clog2((SA_COL + LN_CHUNK_SZ - 1)/LN_CHUNK_SZ)-1:0]         ln_param_wr_addr,
    input  logic [2*LN_CHUNK_SZ*DATA_WIDTH-1:0]                               ln_param_wr_data,

    // ==== Activation Buffer host readback (Port C) ====
    input  logic [AB_ADDR_W-1:0]              ab_rd_base,
    input  logic [AB_ADDR_W-1:0]              ab_rd_row,
    input  logic [AB_ADDR_W-1:0]              ab_rd_col,
    output logic signed [DATA_WIDTH-1:0]      ab_rd_data [SA_DIM]
);

    // ------------------------------- internal nets -------------------------------
    logic [3:0]                       phase_id;

    logic                             ctrl_sa_start;
    logic [DIM_WIDTH-1:0]             ctrl_sa_m;
    logic [DIM_WIDTH-1:0]             ctrl_sa_n;
    logic [DIM_WIDTH-1:0]             ctrl_sa_k;
    logic [1:0]                       ctrl_si_mode;
    logic [1:0]                       ctrl_twa_mode;
    logic                             ctrl_ob_skip_fmib;
    logic [2:0]                       ctrl_nl_mode;
    logic                             ctrl_nl_valid;
    logic [7:0]                       ctrl_requant_shift;
    logic [LN_CHUNK_CNT_W-1:0]        ctrl_ln_num_chunks;
    logic [15:0]                      ctrl_ln_recip_c;
    logic [9:0]                       ctrl_ln_param_base_addr;
    logic signed [15:0]               ctrl_gelu_q_scale;
    logic                             ctrl_am_config_valid;
    logic [3:0]                       ctrl_am_window_M;
    logic [3:0]                       ctrl_am_shift_s;
    logic                             ctrl_am_start_mat;
    logic                             ctrl_am_is_last_row_win;
    logic                             ctrl_am_is_last_col_win;
    logic [SM_ROW_LEN_W-1:0]          ctrl_sm_row_len;

    logic                             sa_busy;
    logic                             sa_res_valid;
    logic                             sa_res_last;
    logic                             nl_busy;
    logic                             nl_out_valid;

    logic [FMIB_ADDR_W-1:0]           agu_rd_fmib_base;
    logic [FMIB_ADDR_W-1:0]           agu_rd_fmib_resid_base;
    logic [WT_ADDR_W-1:0]             agu_rd_wt_base;
    logic [BIAS_ADDR_W-1:0]           agu_rd_bias_base;
    logic [OB_ADDR_W-1:0]             agu_wr_ob_base;
    logic [OB_ADDR_W-1:0]             agu_rd_ob_base_addr;
    logic [OB_ADDR_W-1:0]             agu_rd_ob_row_addr;
    logic [OB_ADDR_W-1:0]             agu_rd_ob_col_addr;
    logic [AB_ADDR_W-1:0]             agu_wr_ab_base;
    logic [AB_ADDR_W-1:0]             agu_wr_ab_row;
    logic [AB_ADDR_W-1:0]             agu_wr_ab_col;
    logic [AB_ADDR_W-1:0]             agu_rd_ab_base_a;
    logic [AB_ADDR_W-1:0]             agu_rd_ab_base_b;
    logic [AB_ADDR_W-1:0]             agu_rd_ab_base_c;
    logic [AB_ADDR_W-1:0]             agu_rd_ab_row_c;
    logic [AB_ADDR_W-1:0]             agu_rd_ab_col_c;
    logic                             agu_nl_done;

    // ------------------------------- controller -------------------------------
    controller_core #(
        .DIM_WIDTH      (DIM_WIDTH),
        .SA_DIM         (SA_DIM),
        .LN_CHUNK_CNT_W (LN_CHUNK_CNT_W),
        .SM_ROW_LEN_W   (SM_ROW_LEN_W)
    ) u_controller (
        .clk                     (clk),
        .rst_n                   (rst_n),
        .start                   (start),
        .busy                    (busy),
        .done                    (done),
        .cfg_M                   (cfg_M),
        .cfg_C                   (cfg_C),
        .cfg_C_mlp               (cfg_C_mlp),
        .cfg_use_relu            (cfg_use_relu),
        .cfg_requant_shift       (cfg_requant_shift),
        .cfg_ln_num_chunks       (cfg_ln_num_chunks),
        .cfg_ln_recip_c          (cfg_ln_recip_c),
        .cfg_ln_param_base       (cfg_ln_param_base),
        .cfg_gelu_q_scale        (cfg_gelu_q_scale),
        .cfg_am_window_M         (cfg_am_window_M),
        .cfg_am_shift_s          (cfg_am_shift_s),
        .cfg_am_is_last_row_win  (cfg_am_is_last_row_win),
        .cfg_am_is_last_col_win  (cfg_am_is_last_col_win),
        .cfg_sm_row_len          (cfg_sm_row_len),
        .sa_busy                 (sa_busy),
        .sa_res_valid            (sa_res_valid),
        .sa_res_last             (sa_res_last),
        .nl_busy                 (nl_busy),
        .nl_out_valid            (nl_out_valid),
        .agu_nl_done             (agu_nl_done),
        .phase_id                (phase_id),
        .ctrl_sa_start           (ctrl_sa_start),
        .ctrl_sa_m               (ctrl_sa_m),
        .ctrl_sa_n               (ctrl_sa_n),
        .ctrl_sa_k               (ctrl_sa_k),
        .ctrl_si_mode            (ctrl_si_mode),
        .ctrl_twa_mode           (ctrl_twa_mode),
        .ctrl_ob_skip_fmib       (ctrl_ob_skip_fmib),
        .ctrl_nl_mode            (ctrl_nl_mode),
        .ctrl_nl_valid           (ctrl_nl_valid),
        .ctrl_requant_shift      (ctrl_requant_shift),
        .ctrl_ln_num_chunks      (ctrl_ln_num_chunks),
        .ctrl_ln_recip_c         (ctrl_ln_recip_c),
        .ctrl_ln_param_base_addr (ctrl_ln_param_base_addr),
        .ctrl_gelu_q_scale       (ctrl_gelu_q_scale),
        .ctrl_am_config_valid    (ctrl_am_config_valid),
        .ctrl_am_window_M        (ctrl_am_window_M),
        .ctrl_am_shift_s         (ctrl_am_shift_s),
        .ctrl_am_start_mat       (ctrl_am_start_mat),
        .ctrl_am_is_last_row_win (ctrl_am_is_last_row_win),
        .ctrl_am_is_last_col_win (ctrl_am_is_last_col_win),
        .ctrl_sm_row_len         (ctrl_sm_row_len)
    );

    // ------------------------------- AGU -------------------------------
    agu_core #(
        .FMIB_ADDR_W (FMIB_ADDR_W),
        .WT_ADDR_W   (WT_ADDR_W),
        .BIAS_ADDR_W (BIAS_ADDR_W),
        .OB_ADDR_W   (OB_ADDR_W),
        .AB_ADDR_W   (AB_ADDR_W),
        .DIM_WIDTH   (DIM_WIDTH),
        .SA_DIM      (SA_DIM)
    ) u_agu (
        .clk                    (clk),
        .rst_n                  (rst_n),
        .phase_id               (phase_id),
        .nl_out_valid           (nl_out_valid),
        .cfg_M                  (cfg_M),
        .cfg_C                  (cfg_C),
        .cfg_C_mlp              (cfg_C_mlp),
        .ext_ab_rd_base         (ab_rd_base),
        .ext_ab_rd_row          (ab_rd_row),
        .ext_ab_rd_col          (ab_rd_col),
        .agu_rd_fmib_base       (agu_rd_fmib_base),
        .agu_rd_fmib_resid_base (agu_rd_fmib_resid_base),
        .agu_rd_wt_base         (agu_rd_wt_base),
        .agu_rd_bias_base       (agu_rd_bias_base),
        .agu_wr_ob_base         (agu_wr_ob_base),
        .agu_rd_ob_base_addr    (agu_rd_ob_base_addr),
        .agu_rd_ob_row_addr     (agu_rd_ob_row_addr),
        .agu_rd_ob_col_addr     (agu_rd_ob_col_addr),
        .agu_wr_ab_base         (agu_wr_ab_base),
        .agu_wr_ab_row          (agu_wr_ab_row),
        .agu_wr_ab_col          (agu_wr_ab_col),
        .agu_rd_ab_base_a       (agu_rd_ab_base_a),
        .agu_rd_ab_base_b       (agu_rd_ab_base_b),
        .agu_rd_ab_base_c       (agu_rd_ab_base_c),
        .agu_rd_ab_row_c        (agu_rd_ab_row_c),
        .agu_rd_ab_col_c        (agu_rd_ab_col_c),
        .agu_nl_done            (agu_nl_done)
    );

    // ------------------------------- Processing core -------------------------------
    processing_core #(
        .DATA_WIDTH     (DATA_WIDTH),
        .ACC_WIDTH      (ACC_WIDTH),
        .DIM_WIDTH      (DIM_WIDTH),
        .SA_DIM         (SA_DIM),
        .LN_CHUNK_SZ    (LN_CHUNK_SZ),
        .LN_MAX_CHUNKS  (LN_MAX_CHUNKS),
        .LN_PARAM_DEPTH (LN_PARAM_DEPTH),
        .LN_CHUNK_CNT_W (LN_CHUNK_CNT_W),
        .SM_VECTOR_DIM  (SM_VECTOR_DIM),
        .SM_ROW_LEN_W   (SM_ROW_LEN_W),
        .FMIB_DEPTH     (FMIB_DEPTH),
        .WT_DEPTH       (WT_DEPTH),
        .BIAS_DEPTH     (BIAS_DEPTH),
        .OB_DEPTH       (OB_DEPTH),
        .AB_DEPTH       (AB_DEPTH)
    ) u_processing_core (
        .clk                     (clk),
        .rst_n                   (rst_n),

        // FMIB / WT / Bias preload
        .fmib_wr_en              (fmib_wr_en),
        .fmib_wr_base_addr       (fmib_wr_base_addr),
        .fmib_wr_row_addr        (fmib_wr_row_addr),
        .fmib_wr_col_addr        (fmib_wr_col_addr),
        .fmib_wr_data            (fmib_wr_data),
        .wt_wr_en                (wt_wr_en),
        .wt_wr_base_addr         (wt_wr_base_addr),
        .wt_wr_row_addr          (wt_wr_row_addr),
        .wt_wr_col_addr          (wt_wr_col_addr),
        .wt_wr_data              (wt_wr_data),
        .bias_wr_en              (bias_wr_en),
        .bias_wr_base_addr       (bias_wr_base_addr),
        .bias_wr_row_addr        (bias_wr_row_addr),
        .bias_wr_col_addr        (bias_wr_col_addr),
        .bias_wr_data            (bias_wr_data),

        // AGU base addresses
        .agu_rd_fmib_base        (agu_rd_fmib_base),
        .agu_rd_fmib_resid_base  (agu_rd_fmib_resid_base),
        .agu_rd_wt_base          (agu_rd_wt_base),
        .agu_rd_bias_base        (agu_rd_bias_base),
        .agu_wr_ob_base          (agu_wr_ob_base),
        .agu_rd_ob_base_addr     (agu_rd_ob_base_addr),
        .agu_rd_ob_row_addr      (agu_rd_ob_row_addr),
        .agu_rd_ob_col_addr      (agu_rd_ob_col_addr),
        .agu_wr_ab_base          (agu_wr_ab_base),
        .agu_wr_ab_row           (agu_wr_ab_row),
        .agu_wr_ab_col           (agu_wr_ab_col),
        .agu_rd_ab_base_a        (agu_rd_ab_base_a),
        .agu_rd_ab_base_b        (agu_rd_ab_base_b),
        .agu_rd_ab_base_c        (agu_rd_ab_base_c),
        .agu_rd_ab_row_c         (agu_rd_ab_row_c),
        .agu_rd_ab_col_c         (agu_rd_ab_col_c),
        .ab_out_data             (ab_rd_data),

        // Controller commands
        .ctrl_sa_start           (ctrl_sa_start),
        .ctrl_sa_m               (ctrl_sa_m),
        .ctrl_sa_n               (ctrl_sa_n),
        .ctrl_sa_k               (ctrl_sa_k),
        .ctrl_si_mode            (ctrl_si_mode),
        .ctrl_twa_mode           (ctrl_twa_mode),
        .ctrl_ob_skip_fmib       (ctrl_ob_skip_fmib),
        .ctrl_nl_mode            (ctrl_nl_mode),
        .ctrl_nl_valid           (ctrl_nl_valid),

        // Status back to controller
        .sa_busy                 (sa_busy),
        .sa_res_valid            (sa_res_valid),
        .sa_res_last             (sa_res_last),
        .nl_busy                 (nl_busy),
        .nl_out_valid            (nl_out_valid),

        // NL configuration
        .ctrl_requant_shift      (ctrl_requant_shift),
        .ctrl_ln_num_chunks      (ctrl_ln_num_chunks),
        .ctrl_ln_recip_c         (ctrl_ln_recip_c),
        .ctrl_ln_param_base_addr (ctrl_ln_param_base_addr),
        .ctrl_ln_param_wr_en     (ln_param_wr_en),
        .ctrl_ln_param_wr_addr   (ln_param_wr_addr),
        .ctrl_ln_param_wr_data   (ln_param_wr_data),
        .ctrl_gelu_q_scale       (ctrl_gelu_q_scale),
        .ctrl_am_config_valid    (ctrl_am_config_valid),
        .ctrl_am_window_M        (ctrl_am_window_M),
        .ctrl_am_shift_s         (ctrl_am_shift_s),
        .ctrl_am_start_mat       (ctrl_am_start_mat),
        .ctrl_am_is_last_row_win (ctrl_am_is_last_row_win),
        .ctrl_am_is_last_col_win (ctrl_am_is_last_col_win),
        .ctrl_sm_row_len         (ctrl_sm_row_len)
    );

endmodule
