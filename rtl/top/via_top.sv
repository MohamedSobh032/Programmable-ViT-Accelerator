// ============================================================================
// via_top
// ----------------------------------------------------------------------------
// Top-level wrapper: instantiates controller_core + agu_core + processing_core
// and exposes the buffer-preload write ports plus a single host readback path
// (shared AB read port B).
// ============================================================================

module via_top #(
    parameter int DATA_WIDTH      = 8,
    parameter int ACC_WIDTH       = 32,
    parameter int DIM_WIDTH       = 16,
    parameter int BIAS_WIDTH      = 32,
    parameter int REQUANT_CHANNELS = 384,

    parameter int SA_DIM          = 16,
    parameter int LN_MAX_CHUNKS   = 96,
    parameter int LN_PARAM_DEPTH  = 1024,
    parameter int LN_CHUNK_CNT_W  = $clog2(LN_MAX_CHUNKS + 1),

    parameter int SM_VECTOR_DIM   = 49,
    parameter int SM_ROW_LEN_W    = $clog2(SM_VECTOR_DIM + 1),

    parameter int FMIB_DEPTH      = 384,
    parameter int WT_DEPTH        = 768,
    parameter int BIAS_DEPTH      = 196,
    parameter int OB_DEPTH        = 1176,
    parameter int AB_C_SLOT_WORDS = 294,
    parameter int AB_H_SLOT_WORDS = 1176,
    parameter int AB_DEPTH        = AB_H_SLOT_WORDS + AB_C_SLOT_WORDS,

    parameter int FMIB_ROW_STRIDE = SA_DIM,
    parameter int WT_ROW_STRIDE   = SA_DIM,
    parameter int BIAS_ROW_STRIDE = 64,
    parameter int OB_ROW_STRIDE   = 384,
    parameter int AB_ROW_STRIDE   = 96,
    parameter int AB_H_ROW_STRIDE = 384,

    parameter int FMIB_ADDR_W     = $clog2(FMIB_DEPTH),
    parameter int WT_ADDR_W       = $clog2(WT_DEPTH),
    parameter int BIAS_COORD_W    = (REQUANT_CHANNELS > BIAS_ROW_STRIDE)
                                  ? ((REQUANT_CHANNELS > 1) ? $clog2(REQUANT_CHANNELS) : 1)
                                  : ((BIAS_ROW_STRIDE > 1) ? $clog2(BIAS_ROW_STRIDE) : 1),
    parameter int BIAS_ADDR_W     = BIAS_COORD_W,
    parameter int OB_ADDR_W       = $clog2(OB_DEPTH),
    parameter int AB_ADDR_W       = $clog2(AB_DEPTH),

    parameter int LN_PARAM_ADDR_W = $clog2(LN_MAX_CHUNKS),
    parameter int LN_GAMMA_W      = 8,
    parameter int LN_BETA_W       = 16,
    parameter int LN_PARAM_ROW_W  = SA_DIM * (LN_GAMMA_W + LN_BETA_W),
    parameter int REQUANT_SLOT_DEPTH = SA_DIM,
    parameter int REQUANT_ADDR_W     = (REQUANT_SLOT_DEPTH > 1) ? $clog2(REQUANT_SLOT_DEPTH) : 1,
    parameter int REQUANT_ROW_W      = SA_DIM * (32 + 8 + DATA_WIDTH + 1),
    parameter int GELU_LUT_LOAD_W    = 64,
    parameter int NL_DSP_LANES       = SA_DIM,

    // AXI DMA interface widths
    parameter int AXI_ADDR_W      = 32,
    parameter int BUF_ADDR_W      = 12,

    // ---- AGU memory map ---- //
    // Feature Map Input Buffer
    parameter int FMIB_X_BASE     = 0,

    // Bias Buffer banks
    parameter int BIAS_Q_BASE     = 0,
    parameter int BIAS_K_BASE     = 6,
    parameter int BIAS_V_BASE     = 12,
    parameter int BIAS_PROJ_BASE  = 18,
    parameter int BIAS_M1_BASE    = 24,
    parameter int BIAS_M2_BASE    = 48,
    parameter int BIAS_RPB_BASE   = 64,

    // Output Buffer slots
    parameter int OB_BASE         = 0,
    parameter int OB_ATTN_BASE    = 0,

    // Activation Buffer slots
    parameter int AB_Q_BASE       = 0,
    parameter int AB_K_BASE       = AB_C_SLOT_WORDS,
    parameter int AB_V_BASE       = 2 * AB_C_SLOT_WORDS,
    parameter int AB_S_BASE       = 3 * AB_C_SLOT_WORDS,
    parameter int AB_Z_BASE       = AB_H_SLOT_WORDS,
    parameter int AB_N1_BASE      = AB_H_SLOT_WORDS,
    parameter int AB_H_BASE       = AB_Q_BASE,
    parameter int AB_OUT_BASE     = AB_H_SLOT_WORDS
) (
    input  logic                              clk,
    input  logic                              rst_n,
    input  logic                              soft_reset,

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
    input  logic                              cfg_new_block,
    input  logic                              cfg_residual_enable [0:1],
    input  logic signed [31:0]                cfg_residual_a_multiplier [0:1],
    input  logic [7:0]                        cfg_residual_a_shift [0:1],
    input  logic signed [DATA_WIDTH-1:0]      cfg_residual_a_zero_point [0:1],
    input  logic signed [31:0]                cfg_residual_b_multiplier [0:1],
    input  logic [7:0]                        cfg_residual_b_shift [0:1],
    input  logic signed [DATA_WIDTH-1:0]      cfg_residual_b_zero_point [0:1],
    input  logic signed [DATA_WIDTH-1:0]      cfg_residual_out_zero_point [0:1],
    input  logic [LN_CHUNK_CNT_W-1:0]         cfg_ln_num_chunks,
    input  logic signed [7:0]                 cfg_ln1_z_x,
    input  logic signed [7:0]                 cfg_ln1_z_y,
    input  logic        [4:0]                 cfg_ln1_n_gamma,
    input  logic signed [7:0]                 cfg_ln2_z_x,
    input  logic signed [7:0]                 cfg_ln2_z_y,
    input  logic        [4:0]                 cfg_ln2_n_gamma,
    input  logic                              cfg_am_use_shift_win,
    input  logic                              cfg_am_is_last_row_win,
    input  logic                              cfg_am_is_last_col_win,
    input  logic signed [31:0]                cfg_softmax_input_scale_m,
    input  logic signed [7:0]                 cfg_softmax_input_scale_shift,

    // ==== FMIB pre-load (X) ====
    input  logic                              fmib_wr_en,
    input  logic [FMIB_ADDR_W-1:0]            fmib_wr_row_addr,
    input  logic [FMIB_ADDR_W-1:0]            fmib_wr_col_addr,
    input  logic signed [DATA_WIDTH-1:0]      fmib_wr_data [SA_DIM],

    // ==== Weights pre-load ====
    input  logic                              wt_wr_en,
    input  logic [WT_ADDR_W-1:0]              wt_wr_row_addr,
    input  logic signed [DATA_WIDTH-1:0]      wt_wr_data [SA_DIM],

    // ==== Bias pre-load ====
    input  logic                              bias_wr_en,
    input  logic [BIAS_ADDR_W-1:0]            bias_wr_row_addr,
    input  logic [BIAS_ADDR_W-1:0]            bias_wr_col_addr,
    input  logic signed [BIAS_WIDTH-1:0]      bias_wr_data [SA_DIM],

    // ==== LayerNorm parameter pre-load (loaded via weight DMA + dma_ln_dest) ====
    input  logic                              ln_param_wr_en,
    input  logic [LN_PARAM_ADDR_W-1:0]        ln_param_wr_addr,
    input  logic [LN_PARAM_ROW_W-1:0]         ln_param_wr_data,

    // ==== Requant parameter pre-load ====
    input  logic                              requant_param_wr_en,
    input  logic                              requant_param_wr_slot,
    input  logic [REQUANT_ADDR_W-1:0]        requant_param_wr_addr,
    input  logic [REQUANT_ROW_W-1:0]         requant_param_wr_data,

    // ==== GELU LUT pre-load ====
    input  logic                              gelu_lut_wr_en,
    input  logic [DATA_WIDTH-1:0]             gelu_lut_wr_beat_idx,
    input  logic [GELU_LUT_LOAD_W-1:0]        gelu_lut_wr_data,

    // ==== Activation Buffer host readback (shared Port B) ====
    input  logic [AB_ADDR_W-1:0]              ab_rd_row,
    input  logic [AB_ADDR_W-1:0]              ab_rd_col,
    output logic signed [DATA_WIDTH-1:0]      ab_rd_data [SA_DIM],

    // ==== Memory controller interface (controller-driven DMA) ====
    output logic                              xfer_start,
    output logic [2:0]                        xfer_type,
    input  logic                              xfer_done,
    input  logic                              xfer_busy,
    output logic [3:0]                        ctrl_mem_target_phase,
    output logic [DIM_WIDTH-1:0]              ctrl_mem_wt_tile_col,
    output logic [DIM_WIDTH-1:0]              ctrl_mem_requant_row_base,
    output logic                              ctrl_mem_requant_wr_slot,
    output logic [DIM_WIDTH-1:0]              ctrl_active_head_id
);

    // ------------------------------- internal nets -------------------------------
    logic [3:0]                       phase_id;

    logic                             ctrl_sa_start;
    logic [DIM_WIDTH-1:0]             ctrl_sa_m;
    logic [DIM_WIDTH-1:0]             ctrl_sa_n;
    logic [DIM_WIDTH-1:0]             ctrl_sa_k;
    logic [1:0]                       ctrl_si_mode;
    logic                             ctrl_twa_add_bias;
    logic                             ctrl_norm_stage_is_mlp;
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
    logic [BIAS_ADDR_W-1:0]           agu_rd_bias_base;
    logic [BIAS_ADDR_W-1:0]           agu_rd_bias_row_addr;
    logic [OB_ADDR_W-1:0]             agu_wr_ob_base;
    logic [OB_ADDR_W-1:0]             agu_rd_ob_base_addr;
    logic [OB_ADDR_W-1:0]             agu_rd_ob_row_addr;
    logic [OB_ADDR_W-1:0]             agu_rd_ob_col_addr;
    logic [AB_ADDR_W-1:0]             agu_wr_ab_base;
    logic [AB_ADDR_W-1:0]             agu_wr_ab_row;
    logic [AB_ADDR_W-1:0]             agu_wr_ab_col;
    logic [AB_ADDR_W-1:0]             agu_wr_ab_col_offset;
    logic [AB_ADDR_W-1:0]             agu_rd_ab_base_a;
    logic [AB_ADDR_W-1:0]             agu_rd_ab_base_b;
    logic [AB_ADDR_W-1:0]             agu_rd_ab_a_col_offset;
    logic [AB_ADDR_W-1:0]             agu_rd_ab_b_col_offset;
    logic                             agu_rd_ab_b_transpose;
    logic                             agu_rd_ab_mode_a;
    logic                             agu_rd_ab_mode_b;

    // ---- AGU-driven write base addresses for DMA destinations ----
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
    logic                             ctrl_pv_read_softmax_a;
    logic                             ctrl_sa_output_enable;
    logic                             ctrl_sa_a_unsigned;
    logic                             ctrl_bias_row_from_sa;
    logic                             ctrl_ab_wr_use_h_layout;
    logic                             ctrl_ab_rd_a_use_h_layout;
    logic                             ctrl_ab_rd_b_use_h_layout;
    logic                             ctrl_epilogue_post_bias_add;
    logic [1:0]                       ctrl_epilogue_residual_sel;
    logic                             ctrl_sa_out_write_ob;
    logic                             ctrl_sa_out_write_fmib;
    logic [DIM_WIDTH-1:0]             pc_ctrl_sa_m_q;
    logic [DIM_WIDTH-1:0]             pc_ctrl_sa_n_q;
    logic [DIM_WIDTH-1:0]             pc_ctrl_sa_k_q;
    logic [1:0]                       pc_ctrl_si_mode_q;
    logic                             pc_ctrl_twa_add_bias_q;
    logic                             pc_ctrl_sa_output_enable_q;
    logic                             pc_ctrl_sa_a_unsigned_q;
    logic                             pc_ctrl_bias_row_from_sa_q;
    logic                             pc_ctrl_epilogue_post_bias_add_q;
    logic [1:0]                       pc_ctrl_epilogue_residual_sel_q;
    logic                             pc_ctrl_sa_out_write_ob_q;
    logic                             pc_ctrl_sa_out_write_fmib_q;
    logic                             pc_ctrl_pv_read_softmax_a_q;
    logic                             pc_ctrl_ab_wr_use_h_layout_q;
    logic                             pc_ctrl_ab_rd_a_use_h_layout_q;
    logic                             pc_ctrl_ab_rd_b_use_h_layout_q;
    logic [AB_ADDR_W-1:0]             pc_agu_rd_ab_base_a_q;
    logic [AB_ADDR_W-1:0]             pc_agu_rd_ab_base_b_q;
    logic [AB_ADDR_W-1:0]             pc_agu_rd_ab_a_col_offset_q;
    logic [AB_ADDR_W-1:0]             pc_agu_rd_ab_b_col_offset_q;
    logic [AB_ADDR_W-1:0]             pc_agu_wr_ab_base_q;
    logic [AB_ADDR_W-1:0]             pc_agu_wr_ab_col_offset_q;
    logic                             pc_agu_rd_ab_b_transpose_q;
    logic                             pc_agu_rd_ab_mode_a_q;
    logic                             pc_agu_rd_ab_mode_b_q;
    logic [1:0]                       pc_ctrl_wt_slot_valid_q;
    logic [DIM_WIDTH-1:0]             pc_ctrl_wt_slot0_col_q;
    logic [DIM_WIDTH-1:0]             pc_ctrl_wt_slot1_col_q;
    logic [1:0]                       pc_ctrl_requant_slot_valid_q;
    logic [1:0]                       pc_ctrl_requant_slot_active_q;
    logic [DIM_WIDTH-1:0]             pc_ctrl_requant_slot0_row_base_q;
    logic [DIM_WIDTH-1:0]             pc_ctrl_requant_slot1_row_base_q;
    logic [1:0]                       ctrl_wt_slot_valid;
    logic [DIM_WIDTH-1:0]             ctrl_wt_slot0_col;
    logic [DIM_WIDTH-1:0]             ctrl_wt_slot1_col;
    logic                             ctrl_wt_wr_slot;
    logic [1:0]                       ctrl_requant_slot_valid;
    logic [1:0]                       ctrl_requant_slot_active;
    logic [3:0]                       ctrl_requant_slot0_phase;
    logic [3:0]                       ctrl_requant_slot1_phase;
    logic [DIM_WIDTH-1:0]             ctrl_requant_slot0_row_base;
    logic [DIM_WIDTH-1:0]             ctrl_requant_slot1_row_base;
    logic                             ctrl_requant_wr_slot;
    logic                             wt_read_slot;
    logic                             wt_read_active;
    logic [DIM_WIDTH-1:0]             requant_req_row_base;
    logic                             requant_read_slot;
    logic                             requant_read_active;

    assign ctrl_active_head_id = active_head_id;
    assign agu_rd_bias_base = '0;
    assign agu_wr_bias_base = '0;

    // ------------------------------- controller -------------------------------
    controller_core #(
        .DIM_WIDTH      (DIM_WIDTH),
        .SA_DIM         (SA_DIM),
        .LN_CHUNK_CNT_W (LN_CHUNK_CNT_W),
        .SM_VECTOR_DIM  (SM_VECTOR_DIM),
        .SM_ROW_LEN_W   (SM_ROW_LEN_W)
    ) u_controller (
        .clk                         (clk),
        .rst_n                       (rst_n),
        .soft_reset                  (soft_reset),
        .start                       (start),
        .busy                        (busy),
        .done                        (done),
        .cfg_M                       (cfg_M),
        .cfg_C                       (cfg_C),
        .cfg_C_mlp                   (cfg_C_mlp),
        .cfg_num_heads               (cfg_num_heads),
        .cfg_head_dim                (cfg_head_dim),
        .cfg_use_relu                (cfg_use_relu),
        .cfg_ln_num_chunks           (cfg_ln_num_chunks),
        .cfg_new_block               (cfg_new_block),
        .sa_busy                     (sa_busy),
        .sa_res_valid                (sa_res_valid),
        .sa_res_last                 (sa_res_last),
        .nl_busy                     (nl_busy),
        .nl_out_valid                (nl_out_valid),
        .wt_read_slot                (wt_read_slot),
        .wt_read_active              (wt_read_active),
        .requant_req_row_base        (requant_req_row_base),
        .requant_read_slot           (requant_read_slot),
        .requant_read_active         (requant_read_active),
        .phase_id                    (phase_id),
        .active_head_id              (active_head_id),
        .active_head_col             (active_head_col),
        .ctrl_norm_stage_is_mlp      (ctrl_norm_stage_is_mlp),
        .ctrl_nl_in_row              (ctrl_nl_in_row),
        .ctrl_nl_in_col              (ctrl_nl_in_col),
        .ctrl_nl_out_row             (ctrl_nl_out_row),
        .ctrl_nl_out_col             (ctrl_nl_out_col),
        .ctrl_sa_start               (ctrl_sa_start),
        .ctrl_sa_m                   (ctrl_sa_m),
        .ctrl_sa_n                   (ctrl_sa_n),
        .ctrl_sa_k                   (ctrl_sa_k),
        .ctrl_si_mode                (ctrl_si_mode),
        .ctrl_twa_add_bias           (ctrl_twa_add_bias),
        .ctrl_nl_mode                (ctrl_nl_mode),
        .ctrl_nl_valid               (ctrl_nl_valid),
        .ctrl_pv_read_softmax_a      (ctrl_pv_read_softmax_a),
        .ctrl_sa_output_enable       (ctrl_sa_output_enable),
        .ctrl_sa_a_unsigned          (ctrl_sa_a_unsigned),
        .ctrl_bias_row_from_sa       (ctrl_bias_row_from_sa),
        .ctrl_ab_wr_use_h_layout     (ctrl_ab_wr_use_h_layout),
        .ctrl_ab_rd_a_use_h_layout   (ctrl_ab_rd_a_use_h_layout),
        .ctrl_ab_rd_b_use_h_layout   (ctrl_ab_rd_b_use_h_layout),
        .ctrl_epilogue_post_bias_add (ctrl_epilogue_post_bias_add),
        .ctrl_epilogue_residual_sel  (ctrl_epilogue_residual_sel),
        .ctrl_sa_out_write_ob        (ctrl_sa_out_write_ob),
        .ctrl_sa_out_write_fmib      (ctrl_sa_out_write_fmib),
        .ctrl_am_start_mat           (ctrl_am_start_mat),
        .ctrl_wt_slot_valid          (ctrl_wt_slot_valid),
        .ctrl_wt_slot0_col           (ctrl_wt_slot0_col),
        .ctrl_wt_slot1_col           (ctrl_wt_slot1_col),
        .ctrl_wt_wr_slot             (ctrl_wt_wr_slot),
        .ctrl_requant_slot_valid     (ctrl_requant_slot_valid),
        .ctrl_requant_slot_active    (ctrl_requant_slot_active),
        .ctrl_requant_slot0_phase    (ctrl_requant_slot0_phase),
        .ctrl_requant_slot1_phase    (ctrl_requant_slot1_phase),
        .ctrl_requant_slot0_row_base (ctrl_requant_slot0_row_base),
        .ctrl_requant_slot1_row_base (ctrl_requant_slot1_row_base),
        .ctrl_requant_wr_slot        (ctrl_requant_wr_slot),
        .ctrl_mem_wt_tile_col        (ctrl_mem_wt_tile_col),
        .ctrl_mem_requant_row_base   (ctrl_mem_requant_row_base),
        .xfer_start                  (xfer_start),
        .xfer_type                   (xfer_type),
        .xfer_done                   (xfer_done),
        .xfer_busy                   (xfer_busy),
        .mem_target_phase_out        (ctrl_mem_target_phase)
    );

    assign ctrl_mem_requant_wr_slot = ctrl_requant_wr_slot;

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            pc_ctrl_sa_m_q                  <= '0;
            pc_ctrl_sa_n_q                  <= '0;
            pc_ctrl_sa_k_q                  <= '0;
            pc_ctrl_si_mode_q               <= '0;
            pc_ctrl_twa_add_bias_q          <= 1'b0;
            pc_ctrl_sa_output_enable_q      <= 1'b0;
            pc_ctrl_sa_a_unsigned_q         <= 1'b0;
            pc_ctrl_bias_row_from_sa_q      <= 1'b0;
            pc_ctrl_epilogue_post_bias_add_q <= 1'b0;
            pc_ctrl_epilogue_residual_sel_q <= '0;
            pc_ctrl_sa_out_write_ob_q       <= 1'b0;
            pc_ctrl_sa_out_write_fmib_q     <= 1'b0;
            pc_ctrl_pv_read_softmax_a_q     <= 1'b0;
            pc_ctrl_ab_wr_use_h_layout_q    <= 1'b0;
            pc_ctrl_ab_rd_a_use_h_layout_q  <= 1'b0;
            pc_ctrl_ab_rd_b_use_h_layout_q  <= 1'b0;
            pc_agu_rd_ab_base_a_q           <= '0;
            pc_agu_rd_ab_base_b_q           <= '0;
            pc_agu_rd_ab_a_col_offset_q     <= '0;
            pc_agu_rd_ab_b_col_offset_q     <= '0;
            pc_agu_wr_ab_base_q             <= '0;
            pc_agu_wr_ab_col_offset_q       <= '0;
            pc_agu_rd_ab_b_transpose_q      <= 1'b0;
            pc_agu_rd_ab_mode_a_q           <= 1'b0;
            pc_agu_rd_ab_mode_b_q           <= 1'b0;
            pc_ctrl_wt_slot_valid_q         <= '0;
            pc_ctrl_wt_slot0_col_q          <= '0;
            pc_ctrl_wt_slot1_col_q          <= '0;
            pc_ctrl_requant_slot_valid_q    <= '0;
            pc_ctrl_requant_slot_active_q   <= '0;
            pc_ctrl_requant_slot0_row_base_q <= '0;
            pc_ctrl_requant_slot1_row_base_q <= '0;
        end else begin
            pc_ctrl_sa_m_q                  <= ctrl_sa_m;
            pc_ctrl_sa_n_q                  <= ctrl_sa_n;
            pc_ctrl_sa_k_q                  <= ctrl_sa_k;
            pc_ctrl_si_mode_q               <= ctrl_si_mode;
            pc_ctrl_twa_add_bias_q          <= ctrl_twa_add_bias;
            pc_ctrl_sa_output_enable_q      <= ctrl_sa_output_enable;
            pc_ctrl_sa_a_unsigned_q         <= ctrl_sa_a_unsigned;
            pc_ctrl_bias_row_from_sa_q      <= ctrl_bias_row_from_sa;
            pc_ctrl_epilogue_post_bias_add_q <= ctrl_epilogue_post_bias_add;
            pc_ctrl_epilogue_residual_sel_q <= ctrl_epilogue_residual_sel;
            pc_ctrl_sa_out_write_ob_q       <= ctrl_sa_out_write_ob;
            pc_ctrl_sa_out_write_fmib_q     <= ctrl_sa_out_write_fmib;
            pc_ctrl_pv_read_softmax_a_q     <= ctrl_pv_read_softmax_a;
            pc_ctrl_ab_wr_use_h_layout_q    <= ctrl_ab_wr_use_h_layout;
            pc_ctrl_ab_rd_a_use_h_layout_q  <= ctrl_ab_rd_a_use_h_layout;
            pc_ctrl_ab_rd_b_use_h_layout_q  <= ctrl_ab_rd_b_use_h_layout;
            pc_agu_rd_ab_base_a_q           <= agu_rd_ab_base_a;
            pc_agu_rd_ab_base_b_q           <= agu_rd_ab_base_b;
            pc_agu_rd_ab_a_col_offset_q     <= agu_rd_ab_a_col_offset;
            pc_agu_rd_ab_b_col_offset_q     <= agu_rd_ab_b_col_offset;
            pc_agu_wr_ab_base_q             <= agu_wr_ab_base;
            pc_agu_wr_ab_col_offset_q       <= agu_wr_ab_col_offset;
            pc_agu_rd_ab_b_transpose_q      <= agu_rd_ab_b_transpose;
            pc_agu_rd_ab_mode_a_q           <= agu_rd_ab_mode_a;
            pc_agu_rd_ab_mode_b_q           <= agu_rd_ab_mode_b;
            pc_ctrl_wt_slot_valid_q         <= ctrl_wt_slot_valid;
            pc_ctrl_wt_slot0_col_q          <= ctrl_wt_slot0_col;
            pc_ctrl_wt_slot1_col_q          <= ctrl_wt_slot1_col;
            pc_ctrl_requant_slot_valid_q    <= ctrl_requant_slot_valid;
            pc_ctrl_requant_slot_active_q   <= ctrl_requant_slot_active;
            pc_ctrl_requant_slot0_row_base_q <= ctrl_requant_slot0_row_base;
            pc_ctrl_requant_slot1_row_base_q <= ctrl_requant_slot1_row_base;
        end
    end

    // ------------------------------- AGU -------------------------------
    agu_core #(
        .FMIB_ADDR_W    (FMIB_ADDR_W),
        .WT_ADDR_W      (WT_ADDR_W),
        .BIAS_ADDR_W    (BIAS_ADDR_W),
        .OB_ADDR_W      (OB_ADDR_W),
        .AB_ADDR_W      (AB_ADDR_W),
        .AB_ROW_STRIDE  (AB_ROW_STRIDE),
        .DIM_WIDTH      (DIM_WIDTH),
        .SA_DIM         (SA_DIM),
        .FMIB_X_BASE    (FMIB_X_BASE),
        .WT_SLOT_DEPTH  (WT_DEPTH / 2),
        .BIAS_Q_BASE    (BIAS_Q_BASE),
        .BIAS_K_BASE    (BIAS_K_BASE),
        .BIAS_V_BASE    (BIAS_V_BASE),
        .BIAS_PROJ_BASE (BIAS_PROJ_BASE),
        .BIAS_M1_BASE   (BIAS_M1_BASE),
        .BIAS_M2_BASE   (BIAS_M2_BASE),
        .BIAS_RPB_BASE  (BIAS_RPB_BASE),
        .SM_VECTOR_DIM  (SM_VECTOR_DIM),
        .OB_BASE        (OB_BASE),
        .OB_ATTN_BASE   (OB_ATTN_BASE),
        .AB_Q_BASE      (AB_Q_BASE),
        .AB_K_BASE      (AB_K_BASE),
        .AB_V_BASE      (AB_V_BASE),
        .AB_S_BASE      (AB_S_BASE),
        .AB_Z_BASE      (AB_Z_BASE),
        .AB_N1_BASE     (AB_N1_BASE),
        .AB_H_BASE      (AB_H_BASE),
        .AB_OUT_BASE    (AB_OUT_BASE)
    ) u_agu (
        .phase_id               (phase_id),
        .wt_wr_slot             (ctrl_wt_wr_slot),
        .active_head_col        (active_head_col),
        .nl_in_row              (ctrl_nl_in_row),
        .nl_in_col              (ctrl_nl_in_col),
        .nl_out_row             (ctrl_nl_out_row),
        .nl_out_col             (ctrl_nl_out_col),
        .agu_rd_fmib_base       (agu_rd_fmib_base),
        .agu_rd_fmib_resid_base (agu_rd_fmib_resid_base),
        .agu_rd_fmib_mode       (agu_rd_fmib_mode),
        .agu_rd_fmib_resid_mode (agu_rd_fmib_resid_mode),
        .agu_rd_bias_row_addr   (agu_rd_bias_row_addr),
        .agu_wr_ob_base         (agu_wr_ob_base),
        .agu_rd_ob_base_addr    (agu_rd_ob_base_addr),
        .agu_rd_ob_row_addr     (agu_rd_ob_row_addr),
        .agu_rd_ob_col_addr     (agu_rd_ob_col_addr),
        .agu_wr_ab_base         (agu_wr_ab_base),
        .agu_wr_ab_row          (agu_wr_ab_row),
        .agu_wr_ab_col          (agu_wr_ab_col),
        .agu_wr_ab_col_offset   (agu_wr_ab_col_offset),
        .agu_rd_ab_base_a       (agu_rd_ab_base_a),
        .agu_rd_ab_base_b       (agu_rd_ab_base_b),
        .agu_rd_ab_a_col_offset (agu_rd_ab_a_col_offset),
        .agu_rd_ab_b_col_offset (agu_rd_ab_b_col_offset),
        .agu_rd_ab_b_transpose  (agu_rd_ab_b_transpose),
        .agu_rd_ab_mode_a       (agu_rd_ab_mode_a),
        .agu_rd_ab_mode_b       (agu_rd_ab_mode_b),
        .agu_wr_wt_base         (agu_wr_wt_base),
        .agu_wr_fmib_base       (agu_wr_fmib_base),
        .agu_rd_ab_out_base     (agu_rd_ab_out_base)
    );

    // ------------------------------- Processing core -------------------------------
    logic signed [7:0] ln_z_x_sel;
    logic signed [7:0] ln_z_y_sel;
    logic        [4:0] ln_n_gamma_sel;
    
    always_comb begin
        if (ctrl_norm_stage_is_mlp) begin
            ln_z_x_sel     = cfg_ln2_z_x;
            ln_z_y_sel     = cfg_ln2_z_y;
            ln_n_gamma_sel = cfg_ln2_n_gamma;
        end else begin
            ln_z_x_sel     = cfg_ln1_z_x;
            ln_z_y_sel     = cfg_ln1_z_y;
            ln_n_gamma_sel = cfg_ln1_n_gamma;
        end
    end

    processing_core #(
        .DATA_WIDTH       (DATA_WIDTH),
        .ACC_WIDTH        (ACC_WIDTH),
        .DIM_WIDTH        (DIM_WIDTH),
        .BIAS_WIDTH       (BIAS_WIDTH),
        .REQUANT_CHANNELS (REQUANT_CHANNELS),
        .SA_DIM           (SA_DIM),
        .LN_MAX_CHUNKS    (LN_MAX_CHUNKS),
        .LN_PARAM_DEPTH   (LN_PARAM_DEPTH),
        .LN_CHUNK_CNT_W   (LN_CHUNK_CNT_W),
        .SM_VECTOR_DIM    (SM_VECTOR_DIM),
        .SM_ROW_LEN_W     (SM_ROW_LEN_W),
        .FMIB_DEPTH       (FMIB_DEPTH),
        .FMIB_ADDR_W      (FMIB_ADDR_W),
        .FMIB_ROW_STRIDE  (FMIB_ROW_STRIDE),
        .WT_DEPTH         (WT_DEPTH),
        .WT_ADDR_W        (WT_ADDR_W),
        .WT_ROW_STRIDE    (WT_ROW_STRIDE),
        .BIAS_DEPTH       (BIAS_DEPTH),
        .BIAS_ADDR_W      (BIAS_ADDR_W),
        .BIAS_ROW_STRIDE  (BIAS_ROW_STRIDE),
        .OB_DEPTH         (OB_DEPTH),
        .OB_ADDR_W        (OB_ADDR_W),
        .OB_ROW_STRIDE    (OB_ROW_STRIDE),
        .AB_DEPTH         (AB_DEPTH),
        .AB_ADDR_W        (AB_ADDR_W),
        .AB_ROW_STRIDE    (AB_ROW_STRIDE),
        .AB_H_ROW_STRIDE  (AB_H_ROW_STRIDE),
        .GELU_LUT_LOAD_W  (GELU_LUT_LOAD_W),
        .NL_DSP_LANES     (NL_DSP_LANES)
    ) u_processing_core (
        .clk                     (clk),
        .rst_n                   (rst_n),
        .soft_reset              (soft_reset),

        // FMIB / WT / Bias preload
        .fmib_wr_en              (fmib_wr_en),
        .fmib_wr_base_addr       (agu_wr_fmib_base),
        .fmib_wr_row_addr        (fmib_wr_row_addr),
        .fmib_wr_col_addr        (fmib_wr_col_addr),
        .fmib_wr_data            (fmib_wr_data),
        .wt_wr_en                (wt_wr_en),
        .wt_wr_base_addr         (agu_wr_wt_base),
        .wt_wr_row_addr          (wt_wr_row_addr),
        .wt_wr_data              (wt_wr_data),
        .bias_wr_en              (bias_wr_en),
        .bias_wr_row_addr        (bias_wr_row_addr),
        .bias_wr_col_addr        (bias_wr_col_addr),
        .bias_wr_data            (bias_wr_data),
        .ln_param_wr_en          (ln_param_wr_en),
        .ln_param_wr_addr        (ln_param_wr_addr),
        .ln_param_wr_data        (ln_param_wr_data),
        .requant_param_wr_en     (requant_param_wr_en),
        .requant_param_wr_slot   (requant_param_wr_slot),
        .requant_param_wr_addr   (requant_param_wr_addr),
        .requant_param_wr_data   (requant_param_wr_data),
        .gelu_lut_wr_en          (gelu_lut_wr_en),
        .gelu_lut_wr_beat_idx    (gelu_lut_wr_beat_idx),
        .gelu_lut_wr_data        (gelu_lut_wr_data),

        // AGU base addresses
        .agu_rd_fmib_base        (agu_rd_fmib_base),
        .agu_rd_fmib_resid_base  (agu_rd_fmib_resid_base),
        .agu_rd_fmib_mode        (agu_rd_fmib_mode),
        .agu_rd_fmib_resid_mode  (agu_rd_fmib_resid_mode),
        .agu_rd_bias_row_addr    (agu_rd_bias_row_addr),
        .agu_wr_ob_base          (agu_wr_ob_base),
        .agu_rd_ob_base_addr     (agu_rd_ob_base_addr),
        .agu_rd_ob_row_addr      (agu_rd_ob_row_addr),
        .agu_rd_ob_col_addr      (agu_rd_ob_col_addr),
        .agu_wr_ab_base          (pc_agu_wr_ab_base_q),
        .agu_wr_ab_row           (agu_wr_ab_row),
        .agu_wr_ab_col           (agu_wr_ab_col),
        .agu_wr_ab_col_offset    (pc_agu_wr_ab_col_offset_q),
        .agu_rd_ab_base_a        (pc_agu_rd_ab_base_a_q),
        .agu_rd_ab_base_b        (pc_agu_rd_ab_base_b_q),
        .agu_rd_ab_a_col_offset  (pc_agu_rd_ab_a_col_offset_q),
        .agu_rd_ab_b_col_offset  (pc_agu_rd_ab_b_col_offset_q),
        .agu_rd_ab_b_transpose   (pc_agu_rd_ab_b_transpose_q),
        .agu_rd_ab_out_base      (agu_rd_ab_out_base),
        .agu_rd_ab_out_row       (ab_rd_row),
        .agu_rd_ab_out_col       (ab_rd_col),
        .agu_rd_ab_mode_a        (pc_agu_rd_ab_mode_a_q),
        .agu_rd_ab_mode_b        (pc_agu_rd_ab_mode_b_q),
        .agu_rd_ab_out_mode      (1'b0),
        .ab_out_data             (ab_rd_data),

        // Controller commands
        .ctrl_sa_start                (ctrl_sa_start),
        .ctrl_sa_m                    (pc_ctrl_sa_m_q),
        .ctrl_sa_n                    (pc_ctrl_sa_n_q),
        .ctrl_sa_k                    (pc_ctrl_sa_k_q),
        .ctrl_si_mode                 (pc_ctrl_si_mode_q),
        .ctrl_twa_add_bias            (pc_ctrl_twa_add_bias_q),
        .ctrl_sa_output_enable        (pc_ctrl_sa_output_enable_q),
        .ctrl_sa_a_unsigned           (pc_ctrl_sa_a_unsigned_q),
        .ctrl_bias_row_from_sa        (pc_ctrl_bias_row_from_sa_q),
        .ctrl_epilogue_post_bias_add  (pc_ctrl_epilogue_post_bias_add_q),
        .ctrl_epilogue_residual_sel   (pc_ctrl_epilogue_residual_sel_q),
        .ctrl_sa_out_write_ob         (pc_ctrl_sa_out_write_ob_q),
        .ctrl_sa_out_write_fmib       (pc_ctrl_sa_out_write_fmib_q),
        .ctrl_nl_mode                 (ctrl_nl_mode),
        .ctrl_nl_valid                (ctrl_nl_valid),
        .ctrl_pv_read_softmax_a       (ctrl_pv_read_softmax_a),
        .ctrl_mmu_pv_read_softmax_a   (pc_ctrl_pv_read_softmax_a_q),
        .ctrl_ab_wr_use_h_layout      (pc_ctrl_ab_wr_use_h_layout_q),
        .ctrl_ab_rd_a_use_h_layout    (pc_ctrl_ab_rd_a_use_h_layout_q),
        .ctrl_ab_rd_b_use_h_layout    (pc_ctrl_ab_rd_b_use_h_layout_q),
        .ctrl_wt_slot_valid           (pc_ctrl_wt_slot_valid_q),
        .ctrl_wt_slot0_col            (pc_ctrl_wt_slot0_col_q),
        .ctrl_wt_slot1_col            (pc_ctrl_wt_slot1_col_q),
        .wt_read_slot                 (wt_read_slot),
        .wt_read_active               (wt_read_active),

        // Status back to controller
        .sa_busy                 (sa_busy),
        .sa_res_valid            (sa_res_valid),
        .sa_res_last             (sa_res_last),
        .nl_busy                 (nl_busy),
        .nl_out_valid            (nl_out_valid),

        // NL configuration
        .ctrl_requant_slot_valid        (pc_ctrl_requant_slot_valid_q),
        .ctrl_requant_slot_active       (pc_ctrl_requant_slot_active_q),
        .ctrl_requant_slot0_row_base    (pc_ctrl_requant_slot0_row_base_q),
        .ctrl_requant_slot1_row_base    (pc_ctrl_requant_slot1_row_base_q),
        .requant_req_row_base           (requant_req_row_base),
        .requant_read_slot              (requant_read_slot),
        .requant_read_active            (requant_read_active),
        .ctrl_residual_enable           (cfg_residual_enable),
        .ctrl_residual_a_multiplier     (cfg_residual_a_multiplier),
        .ctrl_residual_a_shift          (cfg_residual_a_shift),
        .ctrl_residual_a_zero_point     (cfg_residual_a_zero_point),
        .ctrl_residual_b_multiplier     (cfg_residual_b_multiplier),
        .ctrl_residual_b_shift          (cfg_residual_b_shift),
        .ctrl_residual_b_zero_point     (cfg_residual_b_zero_point),
        .ctrl_residual_out_zero_point   (cfg_residual_out_zero_point),
        .ctrl_ln_num_chunks             (cfg_ln_num_chunks),
        .ctrl_ln_z_x                    (ln_z_x_sel),
        .ctrl_ln_z_y                    (ln_z_y_sel),
        .ctrl_ln_n_gamma                (ln_n_gamma_sel),
        .ctrl_am_start_mat              (ctrl_am_start_mat),
        .ctrl_am_use_shift_win          (cfg_am_use_shift_win),
        .ctrl_am_is_last_row_win        (cfg_am_is_last_row_win),
        .ctrl_am_is_last_col_win        (cfg_am_is_last_col_win),
        .ctrl_softmax_input_scale_m     (cfg_softmax_input_scale_m),
        .ctrl_softmax_input_scale_shift (cfg_softmax_input_scale_shift)
    );

endmodule
