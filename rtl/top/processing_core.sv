import pc_datapath_pkg::*;

// =============================================================================
// processing_core
// =============================================================================
// Complete on-chip compute cluster for a ViA² Swin Transformer block.
// Integrates all BRAM buffers, the systolic array (SA), and the non-linear
// block (NLB) with their address generation and data-routing fabric.
//
// On-chip memories:
//   FMIB  - Feature Map Input Buffer (C-layout linearized BRAM, holds X)
//   WT    - Weights PIPO (two-slot ping-pong for overlap DMA + compute)
//   BIAS  - Bias active cache (bias_active_cache for two_way_adder)
//   OB    - Output Buffer (activation_buffer_compact, holds SA tile rows)
//   AB    - Activation Buffer (skewed_bram_dp with C+H layouts)
//   RQ    - Requant param PIPO (per-channel M/S/Z per SA column)
//   LN    - LN param buffer (γ/β per chunk)
//
// SA datapath:
//   FMIB/AB --> systolic_input_selector --> triangular_buffer --> SA grid
//   --> two_way_adder (bias) --> matmul_epilogue_pipeline (requant + residual)
//   --> OB or FMIB write (via ctrl_sa_out_write_ob / ctrl_sa_out_write_fmib)
//
// NL datapath:
//   OB/FMIB/AB --> non_linear_block (LN/ReLU/GELU/Softmax) --> AB write
//
// All controller signals (ctrl_*) arrive from controller_core via via_top.
// All address signals (agu_*) arrive from agu_core via via_top.
//
// Upstream: controller_core (ctrl_*), agu_core (agu_*), buffer_subsystem (wr_*)
// Downstream: buffer_subsystem (ab_out_data for MWU readback), nl output valid
// =============================================================================
module processing_core #(
    // ---- Global parameters ----
    parameter int DATA_WIDTH,
    parameter int ACC_WIDTH,
    parameter int DIM_WIDTH,
    parameter int BIAS_WIDTH = 32,
    parameter int REQUANT_CHANNELS = 384,

    // ---- Systolic Array parameters ----
    parameter int SA_DIM,

    // ---- Layer Normalization parameters ----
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
    parameter int BIAS_ROW_STRIDE = SA_DIM,
    parameter int BIAS_COORD_W    = (BIAS_ROW_STRIDE > 1) ? $clog2(BIAS_ROW_STRIDE) : 1,
    parameter int BIAS_ADDR_W     = ($clog2(BIAS_DEPTH) > BIAS_COORD_W) ? $clog2(BIAS_DEPTH) : BIAS_COORD_W,

    // ---- SA Output Buffer parameters ----
    parameter int OB_DEPTH,
    parameter int OB_ADDR_W     = $clog2(OB_DEPTH),
    parameter int OB_ROW_STRIDE = SA_DIM,

    // ---- Activation Buffer parameters ----
    parameter int AB_DEPTH,
    parameter int AB_ADDR_W     = $clog2(AB_DEPTH),
    parameter int AB_ROW_STRIDE = SA_DIM,
    parameter int AB_H_ROW_STRIDE = AB_ROW_STRIDE,

    parameter int LN_PARAM_ADDR_W = $clog2(LN_MAX_CHUNKS),
    parameter int LN_GAMMA_W      = 8,
    parameter int LN_BETA_W       = 16,
    parameter int LN_PARAM_ROW_W  = SA_DIM * (LN_GAMMA_W + LN_BETA_W),
    parameter int REQUANT_SLOT_DEPTH = SA_DIM,
    parameter int REQUANT_ADDR_W     = (REQUANT_SLOT_DEPTH > 1) ? $clog2(REQUANT_SLOT_DEPTH) : 1,
    parameter int REQUANT_ROW_W      = SA_DIM * (32 + 8 + DATA_WIDTH + 1),
    parameter int GELU_LUT_LOAD_W    = 64
) (
    input  logic                             clk,
    input  logic                             rst_n,
    input  logic                             soft_reset,

    // ---- Feature Map Input Buffer write interface -----
    input  logic                             fmib_wr_en,
    input  logic [FMIB_ADDR_W-1:0]           fmib_wr_base_addr,
    input  logic [FMIB_ADDR_W-1:0]           fmib_wr_row_addr,
    input  logic [FMIB_ADDR_W-1:0]           fmib_wr_col_addr,
    input  logic signed [DATA_WIDTH-1:0]     fmib_wr_data [SA_DIM],

    // ---- Weights Buffer write interface ----
    input  logic                             wt_wr_en,
    input  logic [WT_ADDR_W-1:0]             wt_wr_base_addr,
    input  logic [WT_ADDR_W-1:0]             wt_wr_row_addr,
    input  logic signed [DATA_WIDTH-1:0]     wt_wr_data [SA_DIM],

    // ---- Bias Buffer write interface ----
    input  logic                             bias_wr_en,
    input  logic [BIAS_ADDR_W-1:0]           bias_wr_row_addr,
    input  logic [BIAS_ADDR_W-1:0]           bias_wr_col_addr,
    input  logic signed [BIAS_WIDTH-1:0]     bias_wr_data [SA_DIM],

    // ---- Layer Norm Buffer write interface ----
    input  logic                             ln_param_wr_en,
    input  logic [LN_PARAM_ADDR_W-1:0]       ln_param_wr_addr,
    input  logic [LN_PARAM_ROW_W-1:0]        ln_param_wr_data,

    // ---- Requant parameter buffer write interface ----
    input  logic                             requant_param_wr_en,
    input  logic                             requant_param_wr_slot,
    input  logic [REQUANT_ADDR_W-1:0]        requant_param_wr_addr,
    input  logic [REQUANT_ROW_W-1:0]         requant_param_wr_data,

    // ---- GELU LUT preload interface ----
    input  logic                             gelu_lut_wr_en,
    input  logic [DATA_WIDTH-1:0]            gelu_lut_wr_beat_idx,
    input  logic [GELU_LUT_LOAD_W-1:0]       gelu_lut_wr_data,

    // ---- Feature Map Input Buffer read interface ----
    input  logic [FMIB_ADDR_W-1:0]           agu_rd_fmib_base,          // SA Matrix A (FMIB read Port A)
    input  logic [FMIB_ADDR_W-1:0]           agu_rd_fmib_resid_base,    // TWA residual_1 (FMIB read Port B) 
    input  logic                             agu_rd_fmib_mode,          // 0=ROW, 1=COL
    input  logic                             agu_rd_fmib_resid_mode,    // 0=ROW, 1=COL

    // ---- Bias Buffer read interface ----
    input  logic [BIAS_ADDR_W-1:0]           agu_rd_bias_row_addr,      // Bias read row: 0 for 1-D GEMM bias, actual row for 2-D rel-pos bias

    // ---- SA Output Buffer write interface ----
    input  logic [OB_ADDR_W-1:0]             agu_wr_ob_base,            // SA Output Buffer (TWA result write)

    // --- SA Output Buffer read interface ----
    input  logic [OB_ADDR_W-1:0]             agu_rd_ob_base_addr,       // NL input (SA Output Buffer read)
    input  logic [OB_ADDR_W-1:0]             agu_rd_ob_row_addr,        // SA Output Buffer read row (NL input)
    input  logic [OB_ADDR_W-1:0]             agu_rd_ob_col_addr,        // SA Output Buffer read column (NL input)

    // ---- Activation Buffer write interface ----
    input  logic [AB_ADDR_W-1:0]             agu_wr_ab_base,            // Activation Buffer write (NL output)
    input  logic [AB_ADDR_W-1:0]             agu_wr_ab_row,             // Activation Buffer write row (NL output)
    input  logic [AB_ADDR_W-1:0]             agu_wr_ab_col,             // Activation Buffer write col (NL output)
    input  logic [AB_ADDR_W-1:0]             agu_wr_ab_col_offset,      // Phase-owned write column offset for delayed NL outputs

    // ---- Activation Buffer read interface ----
    input  logic [AB_ADDR_W-1:0]             agu_rd_ab_base_a,          // Activation Buffer read (SA input A)
    input  logic [AB_ADDR_W-1:0]             agu_rd_ab_base_b,          // Activation Buffer read (SA input B)
    input  logic [AB_ADDR_W-1:0]             agu_rd_ab_a_col_offset,    // Port A column offset for head-local slices
    input  logic [AB_ADDR_W-1:0]             agu_rd_ab_b_col_offset,    // Port B column offset for head-local slices
    input  logic                             agu_rd_ab_b_transpose,     // Port B: use SA-B col as row and SA-B row as col
    input  logic [AB_ADDR_W-1:0]             agu_rd_ab_out_base,        // Activation Buffer host readback base
    input  logic [AB_ADDR_W-1:0]             agu_rd_ab_out_row,         // Activation Buffer host readback row
    input  logic [AB_ADDR_W-1:0]             agu_rd_ab_out_col,         // Activation Buffer host readback col
    input  logic                             agu_rd_ab_mode_a,          // 0=ROW, 1=COL
    input  logic                             agu_rd_ab_mode_b,          // 0=ROW, 1=COL
    input  logic                             agu_rd_ab_out_mode,        // 0=ROW, 1=COL
    output logic signed [DATA_WIDTH-1:0]     ab_out_data [SA_DIM],      // Activation Buffer shared Port B

    // ---- Controller-style command interface ----
    input  logic                             ctrl_sa_start,             // Start matrix multiplication
    input  logic [DIM_WIDTH-1:0]             ctrl_sa_m,                 // SA M dimension (A rows)
    input  logic [DIM_WIDTH-1:0]             ctrl_sa_n,                 // SA N dimension (A cols / B rows)
    input  logic [DIM_WIDTH-1:0]             ctrl_sa_k,                 // SA K dimension (B cols)
    input  logic [1:0]                       ctrl_si_mode,              // Systolic Input mode
    input  logic                             ctrl_twa_add_bias,         // Add bias in the SA epilogue
    input  logic                             ctrl_sa_output_enable,
    input  logic                             ctrl_sa_a_unsigned,
    input  logic                             ctrl_bias_row_from_sa,
    input  logic                             ctrl_epilogue_post_bias_add,
    input  logic [1:0]                       ctrl_epilogue_residual_sel,
    input  logic                             ctrl_sa_out_write_ob,
    input  logic                             ctrl_sa_out_write_fmib,
    input  logic [2:0]                       ctrl_nl_mode,              // Non-Linear Block mode (selects sub-function)
    input  logic                             ctrl_nl_valid,             // Handshake valid for NL
    input  logic                             ctrl_pv_read_softmax_a,     // P_V: feed SA input A from softmax probabilities in AB
    input  logic                             ctrl_mmu_pv_read_softmax_a, // Parent-registered copy for matmul/feed control
    input  logic                             ctrl_ab_wr_use_h_layout,
    input  logic                             ctrl_ab_rd_a_use_h_layout,
    input  logic                             ctrl_ab_rd_b_use_h_layout,
    input  logic [1:0]                       ctrl_wt_slot_valid,
    input  logic [DIM_WIDTH-1:0]             ctrl_wt_slot0_col,
    input  logic [DIM_WIDTH-1:0]             ctrl_wt_slot1_col,
    output logic                             wt_read_slot,
    output logic                             wt_read_active,
    output logic [DIM_WIDTH-1:0]             requant_req_row_base,
    output logic                             requant_read_slot,
    output logic                             requant_read_active,

    // ---- SA status (scheduling synchronisation) ----
    output logic                             sa_busy,
    output logic                             sa_res_valid,
    output logic                             sa_res_last,

    // ---- Non-Linear status (scheduling synchronisation) ----
    output logic                             nl_busy,
    output logic                             nl_out_valid,

    // Requant slot metadata
    input  logic [1:0]                       ctrl_requant_slot_valid,
    input  logic [1:0]                       ctrl_requant_slot_active,
    input  logic [DIM_WIDTH-1:0]             ctrl_requant_slot0_row_base,
    input  logic [DIM_WIDTH-1:0]             ctrl_requant_slot1_row_base,

    // Residual branch requantization: 0=residual after PROJ, 1=residual after MLP2
    input  logic                             ctrl_residual_enable [0:1],
    input  logic signed [31:0]               ctrl_residual_a_multiplier [0:1],
    input  logic [7:0]                       ctrl_residual_a_shift [0:1],
    input  logic signed [DATA_WIDTH-1:0]     ctrl_residual_a_zero_point [0:1],
    input  logic signed [31:0]               ctrl_residual_b_multiplier [0:1],
    input  logic [7:0]                       ctrl_residual_b_shift [0:1],
    input  logic signed [DATA_WIDTH-1:0]     ctrl_residual_b_zero_point [0:1],
    input  logic signed [DATA_WIDTH-1:0]     ctrl_residual_out_zero_point [0:1],

    // LayerNorm runtime config (C2)
    input  logic [LN_CHUNK_CNT_W-1:0]        ctrl_ln_num_chunks,
    input  logic signed [7:0]                ctrl_ln_z_x,
    input  logic signed [7:0]                ctrl_ln_z_y,
    input  logic        [4:0]                ctrl_ln_n_gamma,

    // AttnMask runtime config
    input  logic                             ctrl_am_start_mat,
    input  logic                             ctrl_am_use_shift_win,
    input  logic                             ctrl_am_is_last_row_win,
    input  logic                             ctrl_am_is_last_col_win,

    // Softmax LUT-domain runtime scale
    input  logic signed [31:0]               ctrl_softmax_input_scale_m,
    input  logic signed [7:0]                ctrl_softmax_input_scale_shift
);

    localparam logic MODE_ROW = 1'b0;
    localparam logic MODE_COL = 1'b1;
    localparam int WT_SLOT_DEPTH = WT_DEPTH / 2;
    localparam int WT_SLOT_ADDR_W = (WT_SLOT_DEPTH > 1) ? $clog2(WT_SLOT_DEPTH) : 1;

    initial begin
        if ((SA_DIM <= 0) || ((SA_DIM & (SA_DIM - 1)) != 0))
            $error("processing_core requires power-of-two SA_DIM for requant slot shifts");
        if (REQUANT_SLOT_DEPTH != SA_DIM)
            $error("processing_core requires REQUANT_SLOT_DEPTH == SA_DIM for requant slot masking");
    end

    // Internal Signals
    logic signed [DATA_WIDTH-1:0]  fmib_row_rd_data   [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  fmib_resid_rd_data [SA_DIM];
    logic                          fmib_wr_en_mux;
    logic                          fmib_wr_mode_mux;
    logic        [FMIB_ADDR_W-1:0] fmib_wr_base_addr_mux;
    logic        [FMIB_ADDR_W-1:0] fmib_wr_row_addr_mux;
    logic        [FMIB_ADDR_W-1:0] fmib_wr_col_addr_mux;
    logic signed [DATA_WIDTH-1:0]  fmib_wr_data_mux [SA_DIM];
    logic                          proj_fmib_wr_en;
    logic signed [DATA_WIDTH-1:0]  wt_row_rd_data [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  sa_mat_a_data  [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  sa_mat_b_data  [SA_DIM];
    logic        [DIM_WIDTH-1:0]   sa_a_row_addr;
    logic        [DIM_WIDTH-1:0]   sa_a_col_addr;
    logic        [DIM_WIDTH-1:0]   sa_b_row_addr;
    logic        [DIM_WIDTH-1:0]   sa_b_col_addr;
    logic        [DIM_WIDTH-1:0]   sa_b_req_col_addr;
    logic        [DIM_WIDTH-1:0]   sa_res_row_addr;
    logic        [DIM_WIDTH-1:0]   sa_res_col_addr;
    logic signed [DATA_WIDTH-1:0]  ob_rd_data [SA_DIM];
    logic signed [BIAS_WIDTH-1:0]  bias_rd_data [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  ab_rd_a_data [SA_DIM];  // Port A (SA input A)
    logic signed [DATA_WIDTH-1:0]  ab_rd_b_data [SA_DIM];  // Port B (SA input B)
    logic        [FMIB_ADDR_W-1:0] fmib_rd_a_row_addr;
    logic        [FMIB_ADDR_W-1:0] fmib_rd_a_col_addr;
    logic        [FMIB_ADDR_W-1:0] fmib_rd_b_row_addr;
    logic        [FMIB_ADDR_W-1:0] fmib_rd_b_col_addr;
    logic        [AB_ADDR_W-1:0]   ab_rd_a_base_addr;
    logic        [AB_ADDR_W-1:0]   ab_rd_a_row_addr;
    logic        [AB_ADDR_W-1:0]   ab_rd_a_col_addr;
    logic        [AB_ADDR_W-1:0]   ab_rd_b_base_addr;
    logic        [AB_ADDR_W-1:0]   ab_rd_b_row_addr_int;
    logic        [AB_ADDR_W-1:0]   ab_rd_b_col_addr_int;
    logic        [AB_ADDR_W-1:0]   ab_rd_b_row_addr;
    logic        [AB_ADDR_W-1:0]   ab_rd_b_col_addr;
    logic                          ab_rd_b_mode_sel;
    logic                          wt_wr_slot_sel;
    logic                          wt_feed_valid;
    logic                          requant_feed_valid;
    logic signed [DATA_WIDTH-1:0]  nl_out_data [SA_DIM];
    logic                          nl_out_addr_valid;
    pc_meta_t                      nl_out_meta;
    logic signed [DATA_WIDTH-1:0]  nl_post_data_q [SA_DIM];
    logic                          nl_issue_valid_q;
    pc_meta_t                      nl_issue_q;
    logic                          nl_issue_reads_ob;
    nl_op_e                        nl_issue_op_q;
    layer_norm_cfg_t               nl_layer_norm_cfg;
    layer_norm_cfg_t               nl_layer_norm_cfg_q;
    softmax_cfg_t                  nl_softmax_cfg;
    softmax_cfg_t                  nl_softmax_cfg_q;
    logic                          nl_issue_reads_ob_d;
    logic                          nl_issue_reads_ob_q;
    logic                          nl_ln_issue_q;
    logic [LN_CHUNK_CNT_W-1:0]     ln_param_rd_addr;
    logic signed [DATA_WIDTH-1:0]  ln_param_gamma [SA_DIM];
    logic signed [LN_BETA_W-1:0]   ln_param_beta  [SA_DIM];
    logic        [OB_ADDR_W-1:0]   ob_wr_base_addr;
    logic        [OB_ADDR_W-1:0]   ob_wr_row_addr;
    logic        [OB_ADDR_W-1:0]   ob_wr_col_addr;
    logic        [OB_ADDR_W-1:0]   ob_result_base_q;
    logic        [OB_ADDR_W-1:0]   ob_result_row_q;
    logic        [OB_ADDR_W-1:0]   ob_result_col_q;
    logic        [AB_ADDR_W-1:0]   ab_wr_row_addr;
    logic        [AB_ADDR_W-1:0]   ab_wr_col_addr;
    logic                          sa_feed_valid;
    logic                          nl_sa_feed_overlap_stall;
    logic signed [DATA_WIDTH-1:0]  post_requant_data [SA_DIM];
    logic signed [31:0]            requant_multiplier_row [SA_DIM];
    logic [7:0]                    requant_shift_row [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  requant_zero_point_row [SA_DIM];
    logic                          requant_use_dyadic_row [SA_DIM];
    logic                          requant_rd_slot;
    logic [REQUANT_ADDR_W-1:0]     requant_rd_addr;
    logic                          post_result_write_ob;
    logic                          post_result_write_fmib;
    logic [BIAS_ADDR_W-1:0]        bias_rd_row_addr_sel;
    logic [BIAS_ADDR_W-1:0]        bias_rd_col_addr_sel;
    logic                          nl_busy_from_nlb;

    // nl issue registers
    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            nl_issue_valid_q     <= 1'b0;
            nl_issue_q           <= '0;
            nl_issue_op_q        <= nl_op_e'('0);
            nl_ln_issue_q        <= 1'b0;
            nl_issue_reads_ob_q  <= 1'b0;
            for (int i = 0; i < SA_DIM; i++)
                nl_post_data_q[i] <= '0;

        end else begin
            nl_issue_valid_q     <= ctrl_nl_valid;
            nl_issue_reads_ob_q  <= nl_issue_reads_ob_d;
            if (nl_issue_reads_ob_d) begin
                nl_issue_q.row <= PC_DIM_WIDTH'(agu_rd_ob_row_addr);
                nl_issue_q.col <= PC_DIM_WIDTH'(agu_rd_ob_col_addr);
            end else begin
                nl_issue_q.row <= PC_DIM_WIDTH'(ob_result_row_q);
                nl_issue_q.col <= PC_DIM_WIDTH'(ob_result_col_q);
            end

            if (ctrl_nl_valid) begin
                nl_issue_op_q <= nl_op_e'(ctrl_nl_mode);
            end

            nl_ln_issue_q <= ctrl_nl_valid && (ctrl_nl_mode == 3'd1);

            for (int i = 0; i < SA_DIM; i++)
                nl_post_data_q[i] <= post_requant_data[i];
        end
    end

    assign nl_issue_reads_ob_d = ctrl_nl_valid && ((ctrl_nl_mode == 3'd4) || ctrl_pv_read_softmax_a);
    assign nl_issue_reads_ob   = nl_issue_reads_ob_q;

    ln_param_buf #(
        .DATA_W     (DATA_WIDTH),
        .CHUNK_SIZE (SA_DIM),
        .MAX_CHUNKS (LN_MAX_CHUNKS),
        .GAMMA_W    (LN_GAMMA_W),
        .BETA_W     (LN_BETA_W),
        .ADDR_W     (LN_PARAM_ADDR_W),
        .ROW_W      (LN_PARAM_ROW_W)
    ) u_ln_param_buf (
        .clk       (clk),
        .wr_en     (ln_param_wr_en),
        .wr_addr   (ln_param_wr_addr),
        .wr_data   (ln_param_wr_data),
        .rd_addr   (LN_PARAM_ADDR_W'(ln_param_rd_addr)),
        .gamma_out (ln_param_gamma),
        .beta_out  (ln_param_beta)
    );

    requant_param_buf #(
        .SA_DIM           (SA_DIM),
        .DATA_WIDTH       (DATA_WIDTH),
        .REQUANT_CHANNELS (REQUANT_CHANNELS),
        .SLOT_DEPTH       (REQUANT_SLOT_DEPTH),
        .ADDR_W           (REQUANT_ADDR_W),
        .ROW_W            (REQUANT_ROW_W)
    ) u_requant_param_buf (
        .clk            (clk),
        .wr_en          (requant_param_wr_en),
        .wr_slot        (requant_param_wr_slot),
        .wr_addr        (requant_param_wr_addr),
        .wr_data        (requant_param_wr_data),
        .rd_slot        (requant_rd_slot),
        .rd_addr        (requant_rd_addr),
        .rd_multiplier  (requant_multiplier_row),
        .rd_shift       (requant_shift_row),
        .rd_zero_point  (requant_zero_point_row),
        .rd_use_dyadic  (requant_use_dyadic_row)
    );

    // proj fmib wr de post-attention output, 3shan n over-write 3la el original widnow data since we don't need it anymore 
    assign proj_fmib_wr_en = sa_res_valid && post_result_write_fmib;

    // port B for Systolic array in the residual path read. allignment happens inside matmul epilogue pipe.
    // port A read address is for layer normalization
    assign fmib_rd_a_row_addr = FMIB_ADDR_W'(agu_rd_ob_row_addr);
    assign fmib_rd_a_col_addr = FMIB_ADDR_W'(agu_rd_ob_col_addr);
    assign fmib_rd_b_row_addr = FMIB_ADDR_W'(sa_res_row_addr);
    assign fmib_rd_b_col_addr = FMIB_ADDR_W'(sa_res_col_addr);

    always_comb begin
        fmib_wr_en_mux        = fmib_wr_en || proj_fmib_wr_en;
        fmib_wr_mode_mux      = MODE_COL;
        fmib_wr_base_addr_mux = fmib_wr_base_addr;
        fmib_wr_row_addr_mux  = fmib_wr_row_addr;
        fmib_wr_col_addr_mux  = fmib_wr_col_addr;
        for (int i = 0; i < SA_DIM; i++)
            fmib_wr_data_mux[i] = fmib_wr_data[i];

        // in case enena projection fmib write y3ny post-attention, s3tha post requant data ely tl3a mel epilogue
        if (proj_fmib_wr_en) begin
            fmib_wr_mode_mux      = MODE_ROW;
            fmib_wr_base_addr_mux = FMIB_ADDR_W'(0);
            fmib_wr_row_addr_mux  = FMIB_ADDR_W'(ob_result_row_q);
            fmib_wr_col_addr_mux  = FMIB_ADDR_W'(ob_result_col_q);
            for (int i = 0; i < SA_DIM; i++)
                fmib_wr_data_mux[i] = post_requant_data[i];
        end
    end

    skewed_bram_dp #(
        .DEPTH          (FMIB_DEPTH),
        .WIDTH_ELEMENTS (SA_DIM),
        .DATA_WIDTH     (DATA_WIDTH),
        .ADDR_WIDTH     (FMIB_ADDR_W),
        .ROW_STRIDE     (FMIB_ROW_STRIDE),
        .WRITE_COL_MAJOR(1'b1)
    ) u_fmib (
        .clk             (clk),
        .wr_en           (fmib_wr_en_mux),
        .wr_mode         (fmib_wr_mode_mux),
        .base_wr_addr    (fmib_wr_base_addr_mux),
        .row_wr_addr     (fmib_wr_row_addr_mux),
        .col_wr_addr     (fmib_wr_col_addr_mux),
        .wr_data         (fmib_wr_data_mux),
        .rd_a_mode       (agu_rd_fmib_mode),
        .base_rd_a_addr  (agu_rd_fmib_base),
        .row_rd_a_addr   (fmib_rd_a_row_addr),
        .col_rd_a_addr   (fmib_rd_a_col_addr),
        .rd_a_data       (fmib_row_rd_data),
        .rd_b_mode       (agu_rd_fmib_resid_mode),
        .base_rd_b_addr  (agu_rd_fmib_resid_base),
        .row_rd_b_addr   (fmib_rd_b_row_addr),
        .col_rd_b_addr   (fmib_rd_b_col_addr),
        .rd_b_data       (fmib_resid_rd_data)
    );

    // pingpong technique
    assign wt_wr_slot_sel = (wt_wr_base_addr == WT_ADDR_W'(WT_SLOT_DEPTH));

    pipo_bram_sp #(
        .SLOT_DEPTH     (WT_SLOT_DEPTH),
        .WIDTH_ELEMENTS (SA_DIM),
        .DATA_WIDTH     (DATA_WIDTH),
        .ADDR_WIDTH     (WT_SLOT_ADDR_W)
    ) u_wt (
        .clk         (clk),
        .wr_en       (wt_wr_en),
        .wr_slot     (wt_wr_slot_sel),
        .wr_row_addr (WT_SLOT_ADDR_W'(wt_wr_row_addr)),
        .wr_data     (wt_wr_data),
        .rd_slot     (wt_read_slot),
        .rd_row_addr (WT_SLOT_ADDR_W'(sa_b_row_addr)),
        .rd_data     (wt_row_rd_data)
    );

    bias_active_cache #(
        .CACHE_DEPTH    (BIAS_DEPTH),
        .WIDTH_ELEMENTS (SA_DIM),
        .DATA_WIDTH     (BIAS_WIDTH),
        .COORD_ADDR_W   (BIAS_ADDR_W),
        .ROW_STRIDE     (BIAS_ROW_STRIDE)
    ) u_bias_buf (
        .clk          (clk),
        .wr_en        (bias_wr_en),
        .row_wr_addr  (bias_wr_row_addr),
        .col_wr_addr  (bias_wr_col_addr),
        .wr_data      (bias_wr_data),
        .row_rd_addr  (bias_rd_row_addr_sel),
        .col_rd_addr  (bias_rd_col_addr_sel),
        .rd_data      (bias_rd_data)
    );

    systolic_input_selector #(
        .SA_DIM     (SA_DIM),
        .DATA_WIDTH (DATA_WIDTH)
    ) u_si_sel (
        .mode               (ctrl_si_mode),
        .fmib_input         (fmib_row_rd_data),
        .weights_input      (wt_row_rd_data),
        .activation_input_1 (ab_rd_a_data),
        .activation_input_2 (ab_rd_b_data),
        .a_out              (sa_mat_a_data),
        .b_out              (sa_mat_b_data)
    );

    matrix_multiply_unit #(
        .DATA_WIDTH          (DATA_WIDTH),
        .ACC_WIDTH           (ACC_WIDTH),
        .DIM_WIDTH           (DIM_WIDTH),
        .BIAS_WIDTH          (BIAS_WIDTH),
        .SA_DIM              (SA_DIM),
        .WT_DEPTH            (WT_DEPTH),
        .WT_ADDR_W           (WT_ADDR_W),
        .BIAS_ADDR_W         (BIAS_ADDR_W),
        .OB_ADDR_W           (OB_ADDR_W),
        .REQUANT_SLOT_DEPTH  (REQUANT_SLOT_DEPTH),
        .REQUANT_ADDR_W      (REQUANT_ADDR_W)
    ) u_matmul (
        .clk                          (clk),
        .rst_n                        (rst_n),
        .soft_reset                   (soft_reset),
        .ctrl_sa_start                (ctrl_sa_start),
        .ctrl_sa_m                    (ctrl_sa_m),
        .ctrl_sa_n                    (ctrl_sa_n),
        .ctrl_sa_k                    (ctrl_sa_k),
        .ctrl_si_mode                 (ctrl_si_mode),
        .ctrl_twa_add_bias            (ctrl_twa_add_bias),
        .ctrl_sa_output_enable        (ctrl_sa_output_enable),
        .ctrl_sa_a_unsigned           (ctrl_sa_a_unsigned),
        .ctrl_bias_row_from_sa        (ctrl_bias_row_from_sa),
        .ctrl_epilogue_post_bias_add  (ctrl_epilogue_post_bias_add),
        .ctrl_epilogue_residual_sel   (ctrl_epilogue_residual_sel),
        .ctrl_sa_out_write_ob         (ctrl_sa_out_write_ob),
        .ctrl_sa_out_write_fmib       (ctrl_sa_out_write_fmib),
        .ctrl_pv_read_softmax_a       (ctrl_mmu_pv_read_softmax_a),
        .ctrl_wt_slot_valid           (ctrl_wt_slot_valid),
        .ctrl_wt_slot0_col            (ctrl_wt_slot0_col),
        .ctrl_wt_slot1_col            (ctrl_wt_slot1_col),
        .ctrl_requant_slot_valid      (ctrl_requant_slot_valid),
        .ctrl_requant_slot_active     (ctrl_requant_slot_active),
        .ctrl_requant_slot0_row_base  (ctrl_requant_slot0_row_base),
        .ctrl_requant_slot1_row_base  (ctrl_requant_slot1_row_base),
        .ctrl_residual_enable         (ctrl_residual_enable),
        .ctrl_residual_a_multiplier   (ctrl_residual_a_multiplier),
        .ctrl_residual_a_shift        (ctrl_residual_a_shift),
        .ctrl_residual_a_zero_point   (ctrl_residual_a_zero_point),
        .ctrl_residual_b_multiplier   (ctrl_residual_b_multiplier),
        .ctrl_residual_b_shift        (ctrl_residual_b_shift),
        .ctrl_residual_b_zero_point   (ctrl_residual_b_zero_point),
        .ctrl_residual_out_zero_point (ctrl_residual_out_zero_point),
        .agu_wr_ob_base               (agu_wr_ob_base),
        .agu_rd_bias_row_addr         (agu_rd_bias_row_addr),
        .mat_a_data_i                 (sa_mat_a_data),
        .mat_b_data_i                 (sa_mat_b_data),
        .bias_rd_data                 (bias_rd_data),
        .fmib_resid_rd_data           (fmib_resid_rd_data),
        .requant_multiplier_row       (requant_multiplier_row),
        .requant_shift_row            (requant_shift_row),
        .requant_zero_point_row       (requant_zero_point_row),
        .requant_use_dyadic_row       (requant_use_dyadic_row),
        .sa_feed_valid_i              (sa_feed_valid),
        .wt_feed_valid_o              (wt_feed_valid),
        .requant_feed_valid_o         (requant_feed_valid),
        .sa_a_row_addr                (sa_a_row_addr),
        .sa_a_col_addr                (sa_a_col_addr),
        .sa_b_row_addr                (sa_b_row_addr),
        .sa_b_col_addr                (sa_b_col_addr),
        .sa_b_req_col_addr            (sa_b_req_col_addr),
        .sa_res_row_addr              (sa_res_row_addr),
        .sa_res_col_addr              (sa_res_col_addr),
        .bias_rd_row_addr             (bias_rd_row_addr_sel),
        .bias_rd_col_addr             (bias_rd_col_addr_sel),
        .wt_read_slot                 (wt_read_slot),
        .wt_read_active               (wt_read_active),
        .requant_req_row_base         (requant_req_row_base),
        .requant_read_slot            (requant_read_slot),
        .requant_read_active          (requant_read_active),
        .requant_rd_slot              (requant_rd_slot),
        .requant_rd_addr              (requant_rd_addr),
        .sa_busy                      (sa_busy),
        .out_valid_o                  (sa_res_valid),
        .out_last_o                   (sa_res_last),
        .out_write_ob_o               (post_result_write_ob),
        .out_write_fmib_o             (post_result_write_fmib),
        .out_ob_base_o                (ob_result_base_q),
        .out_ob_row_o                 (ob_result_row_q),
        .out_ob_col_o                 (ob_result_col_q),
        .out_data_o                   (post_requant_data)
    );

    linearized_bram_dp #(
        .DEPTH          (OB_DEPTH),
        .WIDTH_ELEMENTS (SA_DIM),
        .DATA_WIDTH     (DATA_WIDTH),
        .ADDR_WIDTH     (OB_ADDR_W),
        .ROW_STRIDE     (OB_ROW_STRIDE)
    ) u_sa_ob (
        .clk           (clk),
        .wr_en         (sa_res_valid && post_result_write_ob),
        .base_wr_addr  (ob_result_base_q),
        .row_wr_addr   (ob_result_row_q),
        .col_wr_addr   (ob_result_col_q),
        .wr_data       (post_requant_data),
        .base_rd_addr  (agu_rd_ob_base_addr),
        .row_rd_addr   (agu_rd_ob_row_addr),
        .col_rd_addr   (agu_rd_ob_col_addr),
        .rd_data       (ob_rd_data)
    );

    // nonlinear configs
    always_comb begin
        nl_softmax_cfg.use_shift_win     = ctrl_am_use_shift_win;
        nl_softmax_cfg.is_last_row_win   = ctrl_am_is_last_row_win;
        nl_softmax_cfg.is_last_col_win   = ctrl_am_is_last_col_win;
        nl_softmax_cfg.input_scale_m     = ctrl_softmax_input_scale_m;
        nl_softmax_cfg.input_scale_shift = ctrl_softmax_input_scale_shift;
        nl_layer_norm_cfg.ln_num_chunks  = ctrl_ln_num_chunks;
        nl_layer_norm_cfg.ln_z_x         = ctrl_ln_z_x;
        nl_layer_norm_cfg.ln_z_y         = ctrl_ln_z_y;
        nl_layer_norm_cfg.ln_n_gamma     = ctrl_ln_n_gamma;
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            nl_softmax_cfg_q <= '0;
            nl_layer_norm_cfg_q <= '0;
        end else begin
            nl_softmax_cfg_q <= nl_softmax_cfg;
            nl_layer_norm_cfg_q <= nl_layer_norm_cfg;
        end
    end

    assign nl_busy = nl_busy_from_nlb || nl_ln_issue_q;

    non_linear_block #(
        .DATA_WIDTH      (DATA_WIDTH),
        .SA_DIM          (SA_DIM),
        .GELU_LUT_LOAD_W (GELU_LUT_LOAD_W),
        .LN_MAX_CHUNKS   (LN_MAX_CHUNKS),
        .LN_CHUNK_CNT_W  (LN_CHUNK_CNT_W),
        .SM_VECTOR_DIM   (SM_VECTOR_DIM),
        .SM_ROW_LEN_W    (SM_ROW_LEN_W)
    ) u_nl_block (
        .clk                     (clk),
        .rst_n                   (rst_n),
        .soft_reset              (soft_reset),
        .nl_in_valid             (nl_issue_valid_q),
        .nl_meta                 (nl_issue_q),
        .nl_op                   (nl_issue_op_q),
        .layer_norm_cfg          (nl_layer_norm_cfg_q),
        .nl_direct               (!nl_issue_reads_ob),
        .post_data               (nl_post_data_q),
        .fmib_data               (fmib_row_rd_data),
        .ob_data                 (ob_rd_data),
        .ln_param_rd_addr        (ln_param_rd_addr),
        .ln_param_gamma          (ln_param_gamma),
        .ln_param_beta           (ln_param_beta),
        .gelu_lut_wr_en          (gelu_lut_wr_en),
        .gelu_lut_wr_beat_idx    (gelu_lut_wr_beat_idx),
        .gelu_lut_wr_data        (gelu_lut_wr_data),
        .softmax_start           (ctrl_am_start_mat),
        .softmax_cfg             (nl_softmax_cfg_q),
        .nl_busy                 (nl_busy_from_nlb),
        .nl_out_valid            (nl_out_valid),
        .nl_out_addr_valid       (nl_out_addr_valid),
        .nl_out_meta             (nl_out_meta),
        .nl_out_data             (nl_out_data)
    );

    assign nl_sa_feed_overlap_stall = ctrl_si_mode[1] && nl_out_valid;
    assign sa_feed_valid            = wt_feed_valid && requant_feed_valid && !nl_sa_feed_overlap_stall;
    assign ab_wr_row_addr           = nl_out_addr_valid ? AB_ADDR_W'(nl_out_meta.row) : agu_wr_ab_row;
    assign ab_wr_col_addr           = agu_wr_ab_col_offset + (nl_out_addr_valid ? AB_ADDR_W'(nl_out_meta.col) : agu_wr_ab_col);

    always_comb begin
        if (ctrl_si_mode == 2'b10) begin
            ab_rd_b_base_addr = agu_rd_ab_base_b;
            ab_rd_b_row_addr  = ab_rd_b_row_addr_int;
            ab_rd_b_col_addr  = ab_rd_b_col_addr_int;
            ab_rd_b_mode_sel  = agu_rd_ab_mode_b;
        end else if (ctrl_si_mode == 2'b01) begin
            ab_rd_b_base_addr = agu_rd_ab_base_a;
            ab_rd_b_row_addr  = ab_rd_a_row_addr;
            ab_rd_b_col_addr  = ab_rd_a_col_addr;
            ab_rd_b_mode_sel  = agu_rd_ab_mode_a;
        end else begin
            ab_rd_b_base_addr = agu_rd_ab_out_base;
            ab_rd_b_row_addr  = agu_rd_ab_out_row;
            ab_rd_b_col_addr  = agu_rd_ab_out_col;
            ab_rd_b_mode_sel  = agu_rd_ab_out_mode;
        end
    end

    activation_buffer_compact #(
        .DEPTH          (AB_DEPTH),
        .WIDTH_ELEMENTS (SA_DIM),
        .DATA_WIDTH     (DATA_WIDTH),
        .ADDR_WIDTH     (AB_ADDR_W),
        .C_ROW_STRIDE   (AB_ROW_STRIDE),
        .H_ROW_STRIDE   (AB_H_ROW_STRIDE)
    ) u_act_buf (
        .clk               (clk),
        // Write port: NL block output --> AB.
        .wr_en             (nl_out_valid),
        .wr_mode           (MODE_ROW),
        .wr_use_h_layout   (ctrl_ab_wr_use_h_layout),
        .base_wr_addr      (agu_wr_ab_base),
        .row_wr_addr       (ab_wr_row_addr),
        .col_wr_addr       (ab_wr_col_addr),
        .wr_data           (nl_out_data),
        // Read Port A: SA input A.
        .rd_a_mode         (agu_rd_ab_mode_a),
        .rd_a_use_h_layout (ctrl_ab_rd_a_use_h_layout),
        .base_rd_a_addr    (ab_rd_a_base_addr),
        .row_rd_a_addr     (ab_rd_a_row_addr),
        .col_rd_a_addr     (ab_rd_a_col_addr),
        .rd_a_data         (ab_rd_a_data),
        // Read Port B: SA input B when needed, otherwise host readback.
        .rd_b_mode         (ab_rd_b_mode_sel),
        .rd_b_use_h_layout (ctrl_ab_rd_b_use_h_layout),
        .base_rd_b_addr    (ab_rd_b_base_addr),
        .row_rd_b_addr     (ab_rd_b_row_addr),
        .col_rd_b_addr     (ab_rd_b_col_addr),
        .rd_b_data         (ab_rd_b_data)
    );

    assign ab_rd_a_row_addr  = AB_ADDR_W'(sa_a_row_addr);
    assign ab_rd_a_base_addr = agu_rd_ab_base_a;
    assign ab_rd_a_col_addr  = AB_ADDR_W'(sa_a_col_addr) + agu_rd_ab_a_col_offset;

    // offset because: heads handling.
    always_comb begin
        if (agu_rd_ab_b_transpose) begin
            ab_rd_b_row_addr_int = AB_ADDR_W'(sa_b_col_addr);
            ab_rd_b_col_addr_int = AB_ADDR_W'(sa_b_row_addr) + agu_rd_ab_b_col_offset;
        end else begin
            ab_rd_b_row_addr_int = AB_ADDR_W'(sa_b_row_addr);
            ab_rd_b_col_addr_int = AB_ADDR_W'(sa_b_col_addr) + agu_rd_ab_b_col_offset;
        end
    end

    // final output a5iran!!!
    assign ab_out_data = ab_rd_b_data;

endmodule
