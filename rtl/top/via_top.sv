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
    parameter int LN_MAX_CHUNKS  = 96,
    parameter int LN_PARAM_DEPTH = 1024,
    parameter int LN_CHUNK_CNT_W = $clog2(LN_MAX_CHUNKS + 1),

    parameter int SM_VECTOR_DIM = 49,
    parameter int SM_ROW_LEN_W  = $clog2(SM_VECTOR_DIM + 1),

    parameter int FMIB_DEPTH = 384,
    parameter int WT_DEPTH   = 576,
    parameter int BIAS_DEPTH = 96,
    parameter int OB_DEPTH   = 294,
    parameter int AB_DEPTH   = 882,

    parameter int FMIB_ADDR_W = $clog2(FMIB_DEPTH),
    parameter int WT_ADDR_W   = $clog2(WT_DEPTH),
    parameter int BIAS_ADDR_W = $clog2(BIAS_DEPTH),
    parameter int OB_ADDR_W   = $clog2(OB_DEPTH),
    parameter int AB_ADDR_W   = $clog2(AB_DEPTH),

    parameter int FMIB_ROW_STRIDE = SA_DIM,
    parameter int WT_ROW_STRIDE   = SA_DIM,
    parameter int BIAS_ROW_STRIDE = SA_DIM,
    parameter int OB_ROW_STRIDE   = SA_DIM,
    parameter int AB_ROW_STRIDE   = SA_DIM,

    parameter int LN_PARAM_ADDR_W = $clog2(LN_MAX_CHUNKS),
    parameter int LN_PARAM_ROW_W  = 2 * SA_DIM * DATA_WIDTH,

    // AXI DMA interface widths (must match mem_controller and system_top)
    parameter int AXI_ADDR_W      = 32,
    parameter int BUF_ADDR_W      = 12
) (
    input  logic                              clk,
    input  logic                              rst_n,

    // ==== Run handshake ====
    input  logic                              start,
    output logic                              busy,
    output logic                              done,

    // ==== Runtime configuration (driven from system_top CRF) ====
    input  logic [DIM_WIDTH-1:0]              cfg_M,
    input  logic [DIM_WIDTH-1:0]              cfg_C,
    input  logic [DIM_WIDTH-1:0]              cfg_C_mlp,
    input  logic [DIM_WIDTH-1:0]              cfg_num_heads,
    input  logic [DIM_WIDTH-1:0]              cfg_head_dim,
    input  logic                              cfg_use_relu,
    input  logic [7:0]                        cfg_requant_shift,
    input  logic signed [15:0]                cfg_gelu_q_scale,
    input  logic [LN_CHUNK_CNT_W-1:0]         cfg_ln_num_chunks,
    input  logic [15:0]                       cfg_ln_recip_c,
    input  logic                              cfg_am_is_last_row_win,
    input  logic                              cfg_am_is_last_col_win,

    // ==== FMIB pre-load (X) ====
    input  logic                              fmib_wr_en,
    input  logic [FMIB_ADDR_W-1:0]            fmib_wr_row_addr,
    input  logic [FMIB_ADDR_W-1:0]            fmib_wr_col_addr,
    input  logic signed [DATA_WIDTH-1:0]      fmib_wr_data [SA_DIM],

    // ==== Weights pre-load ====
    input  logic                              wt_wr_en,
    input  logic [WT_ADDR_W-1:0]              wt_wr_row_addr,
    input  logic [WT_ADDR_W-1:0]              wt_wr_col_addr,
    input  logic signed [DATA_WIDTH-1:0]      wt_wr_data [SA_DIM],

    // ==== Bias pre-load ====
    input  logic                              bias_wr_en,
    input  logic [BIAS_ADDR_W-1:0]            bias_wr_row_addr,
    input  logic [BIAS_ADDR_W-1:0]            bias_wr_col_addr,
    input  logic signed [DATA_WIDTH-1:0]      bias_wr_data [SA_DIM],

    // ==== LayerNorm parameter pre-load (loaded via weight DMA + dma_ln_dest) ====
    input  logic                             ln_param_wr_en,
    input  logic [LN_PARAM_ADDR_W-1:0]       ln_param_wr_addr,
    input  logic [LN_PARAM_ROW_W-1:0]        ln_param_wr_data,

    // ==== Activation Buffer host readback (Port C) ====
    // ab_rd_base is driven internally from agu_rd_ab_out_base (AB_OUT_BASE).
    input  logic [AB_ADDR_W-1:0]              ab_rd_row,
    input  logic [AB_ADDR_W-1:0]              ab_rd_col,
    output logic signed [DATA_WIDTH-1:0]      ab_rd_data [SA_DIM],

    // ==== Memory controller interface (controller-driven DMA) ====
    output logic                              xfer_start,
    output logic [2:0]                        xfer_type,
    output logic [AXI_ADDR_W-1:0]            xfer_addr,
    output logic [BUF_ADDR_W-1:0]            xfer_len,
    input  logic                              xfer_done,
    input  logic                              xfer_busy,

    // ==== Per-phase DRAM bases (supplied by system_top CRF, words 25..37) ====
    input  logic [AXI_ADDR_W-1:0]            cfg_dram_wt_q,
    input  logic [AXI_ADDR_W-1:0]            cfg_dram_wt_k,
    input  logic [AXI_ADDR_W-1:0]            cfg_dram_wt_v,
    input  logic [AXI_ADDR_W-1:0]            cfg_dram_wt_proj,
    input  logic [AXI_ADDR_W-1:0]            cfg_dram_wt_m1,
    input  logic [AXI_ADDR_W-1:0]            cfg_dram_wt_m2,
    input  logic [AXI_ADDR_W-1:0]            cfg_dram_bias_q,
    input  logic [AXI_ADDR_W-1:0]            cfg_dram_bias_k,
    input  logic [AXI_ADDR_W-1:0]            cfg_dram_bias_v,
    input  logic [AXI_ADDR_W-1:0]            cfg_dram_bias_m1,
    input  logic [AXI_ADDR_W-1:0]            cfg_dram_bias_m2,
    input  logic [AXI_ADDR_W-1:0]            cfg_dram_ln_norm1,
    input  logic [AXI_ADDR_W-1:0]            cfg_dram_ln_norm2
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
    logic                             ctrl_am_start_mat;

    // ------------------------------- status -------------------------------
    logic                             sa_busy;
    logic                             sa_res_valid;
    logic                             sa_res_last;
    logic                             nl_busy;
    logic                             nl_out_valid;

    logic [FMIB_ADDR_W-1:0]           agu_rd_fmib_base;
    logic [FMIB_ADDR_W-1:0]           agu_rd_fmib_resid_base;
    logic                             agu_rd_fmib_mode;
    logic                             agu_rd_fmib_resid_mode;
    logic [WT_ADDR_W-1:0]             agu_rd_wt_base;
    logic                             agu_rd_wt_mode;
    logic [BIAS_ADDR_W-1:0]           agu_rd_bias_base;
    logic [BIAS_ADDR_W-1:0]           agu_rd_bias_row_addr;
    logic                             agu_rd_bias_mode;
    logic [OB_ADDR_W-1:0]             agu_wr_ob_base;
    logic [OB_ADDR_W-1:0]             agu_rd_ob_base_addr;
    logic [OB_ADDR_W-1:0]             agu_rd_ob_row_addr;
    logic [OB_ADDR_W-1:0]             agu_rd_ob_col_addr;
    logic                             agu_rd_ob_mode;
    logic [AB_ADDR_W-1:0]             agu_wr_ab_base;
    logic [AB_ADDR_W-1:0]             agu_wr_ab_row;
    logic [AB_ADDR_W-1:0]             agu_wr_ab_col;
    logic [AB_ADDR_W-1:0]             agu_rd_ab_base_a;
    logic [AB_ADDR_W-1:0]             agu_rd_ab_base_b;
    logic [AB_ADDR_W-1:0]             agu_rd_ab_a_col_offset;
    logic [AB_ADDR_W-1:0]             agu_rd_ab_b_col_offset;
    logic                             agu_rd_ab_b_transpose;
    logic                             agu_rd_ab_b_use_res_addr;
    logic                             agu_rd_ab_mode_a;
    logic                             agu_rd_ab_mode_b;

    // ---- AGU-driven DMA destination bases (forwarded to processing_core) ----
    logic [WT_ADDR_W-1:0]             agu_wr_wt_base;
    logic [BIAS_ADDR_W-1:0]           agu_wr_bias_base;
    logic [FMIB_ADDR_W-1:0]           agu_wr_fmib_base;
    logic [AB_ADDR_W-1:0]             agu_rd_ab_out_base;

    // ---- NL row/col addresses driven by controller_core, consumed by agu_core ----
    logic [DIM_WIDTH-1:0]             ctrl_nl_in_row;
    logic [DIM_WIDTH-1:0]             ctrl_nl_in_col;
    logic [DIM_WIDTH-1:0]             ctrl_nl_out_row;
    logic [DIM_WIDTH-1:0]             ctrl_nl_out_col;
    logic [DIM_WIDTH-1:0]             active_head_id;
    logic [DIM_WIDTH-1:0]             active_head_col;
    logic                             nl_phase_done_dbg;

    // ---- MEM-FSM phase tracking (routed from controller_core) ----
    logic [3:0]                       ctrl_mem_target_phase;
    logic                             ctrl_is_ln_load;

    // ---- xfer_addr / xfer_len computation intermediate ----
    // via_xfer_len_wide holds the 32-bit beat count; xfer_len truncates to BUF_ADDR_W.
    // Length formula: total_elements / SA_DIM (INT8, 128-bit beats → 16 elems/beat = SA_DIM).
    logic [31:0]                      via_xfer_len_wide;
    assign xfer_len = BUF_ADDR_W'(via_xfer_len_wide);

    // Phase encoding — duplicated from controller_core localparams.
    localparam logic [3:0] VT_P_QKV_Q     = 4'd1;
    localparam logic [3:0] VT_P_QKV_K     = 4'd2;
    localparam logic [3:0] VT_P_QKV_V     = 4'd3;
    localparam logic [3:0] VT_P_PROJ      = 4'd7;
    localparam logic [3:0] VT_P_NORM1     = 4'd8;
    localparam logic [3:0] VT_P_MLP_GEMM1 = 4'd9;
    localparam logic [3:0] VT_P_MLP_GEMM2 = 4'd11;
    localparam logic [3:0] VT_P_NORM2     = 4'd12;

    // ------------------------------- controller -------------------------------
    // The control_register_file lives at system_top level. via_top consumes
    // the unpacked cfg_* signals directly via its input ports.

    controller_core #(
        .DIM_WIDTH      (DIM_WIDTH),
        .SA_DIM         (SA_DIM),
        .LN_CHUNK_CNT_W (LN_CHUNK_CNT_W),
        .SM_VECTOR_DIM  (SM_VECTOR_DIM),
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
        .cfg_num_heads           (cfg_num_heads),
        .cfg_head_dim            (cfg_head_dim),
        .cfg_use_relu            (cfg_use_relu),
        .cfg_ln_num_chunks       (cfg_ln_num_chunks),
        .sa_busy                 (sa_busy),
        .sa_res_valid            (sa_res_valid),
        .sa_res_last             (sa_res_last),
        .nl_busy                 (nl_busy),
        .nl_out_valid            (nl_out_valid),
        .phase_id                (phase_id),
        .active_head_id          (active_head_id),
        .active_head_col         (active_head_col),
        .ctrl_nl_in_row          (ctrl_nl_in_row),
        .ctrl_nl_in_col          (ctrl_nl_in_col),
        .ctrl_nl_out_row         (ctrl_nl_out_row),
        .ctrl_nl_out_col         (ctrl_nl_out_col),
        .nl_phase_done_dbg       (nl_phase_done_dbg),
        .ctrl_sa_start           (ctrl_sa_start),
        .ctrl_sa_m               (ctrl_sa_m),
        .ctrl_sa_n               (ctrl_sa_n),
        .ctrl_sa_k               (ctrl_sa_k),
        .ctrl_si_mode            (ctrl_si_mode),
        .ctrl_twa_mode           (ctrl_twa_mode),
        .ctrl_ob_skip_fmib       (ctrl_ob_skip_fmib),
        .ctrl_nl_mode            (ctrl_nl_mode),
        .ctrl_nl_valid           (ctrl_nl_valid),
        .ctrl_am_start_mat       (ctrl_am_start_mat),
        .xfer_start              (xfer_start),
        .xfer_type               (xfer_type),
        .xfer_done               (xfer_done),
        .xfer_busy               (xfer_busy),
        .mem_target_phase        (ctrl_mem_target_phase),
        .is_ln_load              (ctrl_is_ln_load)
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
        .active_head_col        (active_head_col),
        .nl_in_row              (ctrl_nl_in_row),
        .nl_in_col              (ctrl_nl_in_col),
        .nl_out_row             (ctrl_nl_out_row),
        .nl_out_col             (ctrl_nl_out_col),
        .cfg_M                  (cfg_M),
        .cfg_C                  (cfg_C),
        .cfg_C_mlp              (cfg_C_mlp),
        .agu_rd_fmib_base       (agu_rd_fmib_base),
        .agu_rd_fmib_resid_base (agu_rd_fmib_resid_base),
        .agu_rd_fmib_mode       (agu_rd_fmib_mode),
        .agu_rd_fmib_resid_mode (agu_rd_fmib_resid_mode),
        .agu_rd_wt_base         (agu_rd_wt_base),
        .agu_rd_wt_mode         (agu_rd_wt_mode),
        .agu_rd_bias_base       (agu_rd_bias_base),
        .agu_rd_bias_row_addr   (agu_rd_bias_row_addr),
        .agu_rd_bias_mode       (agu_rd_bias_mode),
        .agu_wr_ob_base         (agu_wr_ob_base),
        .agu_rd_ob_base_addr    (agu_rd_ob_base_addr),
        .agu_rd_ob_row_addr     (agu_rd_ob_row_addr),
        .agu_rd_ob_col_addr     (agu_rd_ob_col_addr),
        .agu_rd_ob_mode         (agu_rd_ob_mode),
        .agu_wr_ab_base         (agu_wr_ab_base),
        .agu_wr_ab_row          (agu_wr_ab_row),
        .agu_wr_ab_col          (agu_wr_ab_col),
        .agu_rd_ab_base_a       (agu_rd_ab_base_a),
        .agu_rd_ab_base_b       (agu_rd_ab_base_b),
        .agu_rd_ab_a_col_offset (agu_rd_ab_a_col_offset),
        .agu_rd_ab_b_col_offset (agu_rd_ab_b_col_offset),
        .agu_rd_ab_b_transpose  (agu_rd_ab_b_transpose),
        .agu_rd_ab_b_use_res_addr(agu_rd_ab_b_use_res_addr),
        .agu_rd_ab_mode_a       (agu_rd_ab_mode_a),
        .agu_rd_ab_mode_b       (agu_rd_ab_mode_b),
        .agu_wr_wt_base         (agu_wr_wt_base),
        .agu_wr_bias_base       (agu_wr_bias_base),
        .agu_wr_fmib_base       (agu_wr_fmib_base),
        .agu_rd_ab_out_base     (agu_rd_ab_out_base)
    );

    // ------------------------------- Processing core -------------------------------
    processing_core #(
        .DATA_WIDTH     (DATA_WIDTH),
        .ACC_WIDTH      (ACC_WIDTH),
        .DIM_WIDTH      (DIM_WIDTH),
        .SA_DIM         (SA_DIM),
        .LN_MAX_CHUNKS  (LN_MAX_CHUNKS),
        .LN_PARAM_DEPTH (LN_PARAM_DEPTH),
        .LN_CHUNK_CNT_W (LN_CHUNK_CNT_W),
        .SM_VECTOR_DIM  (SM_VECTOR_DIM),
        .SM_ROW_LEN_W   (SM_ROW_LEN_W),
        .FMIB_DEPTH     (FMIB_DEPTH),
        .FMIB_ROW_STRIDE(FMIB_ROW_STRIDE),
        .WT_DEPTH       (WT_DEPTH),
        .WT_ROW_STRIDE  (WT_ROW_STRIDE),
        .BIAS_DEPTH     (BIAS_DEPTH),
        .BIAS_ROW_STRIDE(BIAS_ROW_STRIDE),
        .OB_DEPTH       (OB_DEPTH),
        .OB_ROW_STRIDE  (OB_ROW_STRIDE),
        .AB_DEPTH       (AB_DEPTH),
        .AB_ROW_STRIDE  (AB_ROW_STRIDE)
    ) u_processing_core (
        .clk                     (clk),
        .rst_n                   (rst_n),

        // FMIB / WT / Bias preload
        .fmib_wr_en              (fmib_wr_en),
        .fmib_wr_base_addr       (agu_wr_fmib_base),
        .fmib_wr_row_addr        (fmib_wr_row_addr),
        .fmib_wr_col_addr        (fmib_wr_col_addr),
        .fmib_wr_data            (fmib_wr_data),

        .wt_wr_en                (wt_wr_en),
        .wt_wr_base_addr         (agu_wr_wt_base),
        .wt_wr_row_addr          (wt_wr_row_addr),
        .wt_wr_col_addr          (wt_wr_col_addr),
        .wt_wr_data              (wt_wr_data),

        .bias_wr_en              (bias_wr_en),
        .bias_wr_base_addr       (agu_wr_bias_base),
        .bias_wr_row_addr        (bias_wr_row_addr),
        .bias_wr_col_addr        (bias_wr_col_addr),
        .bias_wr_data            (bias_wr_data),

        .ln_param_wr_en          (ln_param_wr_en),
        .ln_param_wr_addr        (ln_param_wr_addr),
        .ln_param_wr_data        (ln_param_wr_data),

        // AGU base addresses
        .agu_rd_fmib_base        (agu_rd_fmib_base),
        .agu_rd_fmib_resid_base  (agu_rd_fmib_resid_base),
        .agu_rd_fmib_mode        (agu_rd_fmib_mode),
        .agu_rd_fmib_resid_mode  (agu_rd_fmib_resid_mode),
        .agu_rd_wt_base          (agu_rd_wt_base),
        .agu_rd_wt_mode          (agu_rd_wt_mode),
        .agu_rd_bias_base        (agu_rd_bias_base),
        .agu_rd_bias_row_addr    (agu_rd_bias_row_addr),
        .agu_rd_bias_mode        (agu_rd_bias_mode),
        .agu_wr_ob_base          (agu_wr_ob_base),
        .agu_rd_ob_base_addr     (agu_rd_ob_base_addr),
        .agu_rd_ob_row_addr      (agu_rd_ob_row_addr),
        .agu_rd_ob_col_addr      (agu_rd_ob_col_addr),
        .agu_rd_ob_mode          (agu_rd_ob_mode),
        .agu_wr_ab_base          (agu_wr_ab_base),
        .agu_wr_ab_row           (agu_wr_ab_row),
        .agu_wr_ab_col           (agu_wr_ab_col),
        .agu_rd_ab_base_a        (agu_rd_ab_base_a),
        .agu_rd_ab_base_b        (agu_rd_ab_base_b),
        .agu_rd_ab_a_col_offset  (agu_rd_ab_a_col_offset),
        .agu_rd_ab_b_col_offset  (agu_rd_ab_b_col_offset),
        .agu_rd_ab_b_transpose   (agu_rd_ab_b_transpose),
        .agu_rd_ab_b_use_res_addr(agu_rd_ab_b_use_res_addr),
        .agu_rd_ab_base_c        (agu_rd_ab_out_base),
        .agu_rd_ab_row_c         (ab_rd_row),
        .agu_rd_ab_col_c         (ab_rd_col),
        .agu_rd_ab_mode_a        (agu_rd_ab_mode_a),
        .agu_rd_ab_mode_b        (agu_rd_ab_mode_b),
        .agu_rd_ab_mode_c        (1'b0),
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
        .ctrl_requant_shift      (cfg_requant_shift),
        .ctrl_ln_num_chunks      (cfg_ln_num_chunks),
        .ctrl_ln_recip_c         (cfg_ln_recip_c),
        .ctrl_gelu_q_scale       (cfg_gelu_q_scale),
        .ctrl_am_start_mat       (ctrl_am_start_mat),
        .ctrl_am_is_last_row_win (cfg_am_is_last_row_win),
        .ctrl_am_is_last_col_win (cfg_am_is_last_col_win)
    );

    // ------------------------------- DMA address / length selector -------------------------------
    // Drives xfer_addr and via_xfer_len_wide based on xfer_type and ctrl_mem_target_phase.
    // These are valid whenever the MEM-FSM is in an *_ISSUE state (xfer_start is high).
    always_comb begin
        xfer_addr         = '0;
        via_xfer_len_wide = '0;

        case (xfer_type)
            3'b001: begin // WT load — address
                case (ctrl_mem_target_phase)
                    VT_P_QKV_Q    : xfer_addr = cfg_dram_wt_q;
                    VT_P_QKV_K    : xfer_addr = cfg_dram_wt_k;
                    VT_P_QKV_V    : xfer_addr = cfg_dram_wt_v;
                    VT_P_PROJ     : xfer_addr = cfg_dram_wt_proj;
                    VT_P_MLP_GEMM1: xfer_addr = cfg_dram_wt_m1;
                    VT_P_MLP_GEMM2: xfer_addr = cfg_dram_wt_m2;
                    default       : xfer_addr = '0;
                endcase
                case (ctrl_mem_target_phase) // WT load — length
                    VT_P_QKV_Q,
                    VT_P_QKV_K,
                    VT_P_QKV_V,
                    VT_P_PROJ     : via_xfer_len_wide = (32'(cfg_C) * 32'(cfg_C))     / 32'(SA_DIM);
                    VT_P_MLP_GEMM1: via_xfer_len_wide = (32'(cfg_C) * 32'(cfg_C_mlp)) / 32'(SA_DIM);
                    VT_P_MLP_GEMM2: via_xfer_len_wide = (32'(cfg_C_mlp) * 32'(cfg_C)) / 32'(SA_DIM);
                    default       : via_xfer_len_wide = '0;
                endcase
            end

            3'b010: begin // BIAS load — address
                case (ctrl_mem_target_phase)
                    VT_P_QKV_Q    : xfer_addr = cfg_dram_bias_q;
                    VT_P_QKV_K    : xfer_addr = cfg_dram_bias_k;
                    VT_P_QKV_V    : xfer_addr = cfg_dram_bias_v;
                    VT_P_MLP_GEMM1: xfer_addr = cfg_dram_bias_m1;
                    VT_P_MLP_GEMM2: xfer_addr = cfg_dram_bias_m2;
                    default       : xfer_addr = '0;
                endcase
                case (ctrl_mem_target_phase) // BIAS load — length (1D vector / SA_DIM beats)
                    VT_P_QKV_Q,
                    VT_P_QKV_K,
                    VT_P_QKV_V,
                    VT_P_MLP_GEMM2: via_xfer_len_wide = 32'(cfg_C)     / 32'(SA_DIM);
                    VT_P_MLP_GEMM1: via_xfer_len_wide = 32'(cfg_C_mlp) / 32'(SA_DIM);
                    default       : via_xfer_len_wide = '0;
                endcase
            end

            3'b011: begin // LN load — each row = 2*SA_DIM bytes = 2 x 128-bit beats
                case (ctrl_mem_target_phase)
                    VT_P_NORM1: xfer_addr = cfg_dram_ln_norm1;
                    VT_P_NORM2: xfer_addr = cfg_dram_ln_norm2;
                    default   : xfer_addr = '0;
                endcase
                via_xfer_len_wide = 32'(cfg_ln_num_chunks) << 1;
            end

            default: begin
                xfer_addr         = '0;
                via_xfer_len_wide = '0;
            end
        endcase
    end

endmodule
