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
    input  logic [WT_ADDR_W-1:0]             wt_wr_col_addr,
    input  logic signed [DATA_WIDTH-1:0]     wt_wr_data [SA_DIM],

    // ---- Bias Buffer write interface ----
    input  logic                             bias_wr_en,
    input  logic [BIAS_ADDR_W-1:0]           bias_wr_base_addr,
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
    input  logic [REQUANT_ADDR_W-1:0]       requant_param_wr_addr,
    input  logic [REQUANT_ROW_W-1:0]        requant_param_wr_data,

    // ---- GELU LUT preload interface ----
    input  logic                             gelu_lut_wr_en,
    input  logic [DATA_WIDTH-1:0]           gelu_lut_wr_beat_idx,
    input  logic [GELU_LUT_LOAD_W-1:0]      gelu_lut_wr_data,

    // ---- Feature Map Input Buffer read interface ----
    input  logic [FMIB_ADDR_W-1:0]           agu_rd_fmib_base,          // SA Matrix A (FMIB read Port A)
    input  logic [FMIB_ADDR_W-1:0]           agu_rd_fmib_resid_base,    // TWA residual_1 (FMIB read Port B) 
    input  logic                             agu_rd_fmib_mode,          // 0=ROW, 1=COL
    input  logic                             agu_rd_fmib_resid_mode,    // 0=ROW, 1=COL
    
    // ----- Weights Buffer read interface ----
    input  logic [WT_ADDR_W-1:0]             agu_rd_wt_base,            // SA Matrix B (Weights Buffer read)
    input  logic                             agu_rd_wt_mode,            // 0=ROW, 1=COL

    // ---- Bias Buffer read interface ----
    input  logic [BIAS_ADDR_W-1:0]           agu_rd_bias_base,          // TWA bias (Bias Buffer read)
    input  logic [BIAS_ADDR_W-1:0]           agu_rd_bias_row_addr,      // Bias read row: 0 for 1-D GEMM bias, actual row for 2-D rel-pos bias
    input  logic                             agu_rd_bias_mode,          // 0=ROW, 1=COL

    // ---- SA Output Buffer write interface ----
    input  logic [OB_ADDR_W-1:0]             agu_wr_ob_base,            // SA Output Buffer (TWA result write)

    // --- SA Output Buffer read interface ----
    input  logic [OB_ADDR_W-1:0]             agu_rd_ob_base_addr,       // NL input (SA Output Buffer read)
    input  logic [OB_ADDR_W-1:0]             agu_rd_ob_base_addr_b,     // TWA residual_2 read
    input  logic [OB_ADDR_W-1:0]             agu_rd_ob_row_addr,        // SA Output Buffer read row (NL input)
    input  logic [OB_ADDR_W-1:0]             agu_rd_ob_col_addr,        // SA Output Buffer read column (NL input)
    input  logic                             agu_rd_ob_mode,            // 0=ROW, 1=COL

    // ---- Activation Buffer write interface ----
    input  logic [AB_ADDR_W-1:0]             agu_wr_ab_base,            // Activation Buffer write (NL output)
    input  logic [AB_ADDR_W-1:0]             agu_wr_ab_row,             // Activation Buffer write row (NL output)
    input  logic [AB_ADDR_W-1:0]             agu_wr_ab_col,             // Activation Buffer write col (NL output)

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
    input  logic [1:0]                       ctrl_twa_mode,             // Two-Way Adder mode
    input  logic                             ctrl_ob_load_valid,        // FMIB->OB prefill beat valid
    input  logic [3:0]                       ctrl_phase_id,             // Active controller phase for phase-scoped quantization
    input  logic                             ctrl_norm_stage_is_mlp,
    input  logic [2:0]                       ctrl_nl_mode,              // Non-Linear Block mode (selects sub-function)
    input  logic                             ctrl_nl_valid,             // Handshake valid for NL
    input  logic                             ctrl_sm_buf_write,         // Capture direct softmax rows locally instead of AB
    input  logic                             ctrl_sm_buf_read_a,        // Feed SA input A from local softmax score buffer
    input  logic [1:0]                       ctrl_wt_slot_valid,
    input  logic [DIM_WIDTH-1:0]             ctrl_wt_slot0_col,
    input  logic [DIM_WIDTH-1:0]             ctrl_wt_slot1_col,
    output logic                             wt_read_slot,
    output logic                             wt_read_active,
    output logic [DIM_WIDTH-1:0]             requant_req_row_base,
    output logic                             requant_read_slot,
    output logic                             requant_read_active,
    output logic                             sm_buf_first_tile_ready,
    output logic                             sm_buf_full,

    // ---- SA status (scheduling synchronisation) ----
    output logic                             sa_busy,
    output logic                             sa_res_valid,
    output logic                             sa_res_last,

    // ---- Non-Linear status (scheduling synchronisation) ----
    output logic                             nl_busy,
    output logic                             nl_out_valid,

    // Requant slot metadata
    input  logic [1:0]                       ctrl_requant_slot_valid,
    input  logic [3:0]                       ctrl_requant_slot0_phase,
    input  logic [3:0]                       ctrl_requant_slot1_phase,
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
    input  logic signed [7:0]                ctrl_ln1_z_x,
    input  logic signed [7:0]                ctrl_ln1_z_y,
    input  logic        [4:0]                ctrl_ln1_n_gamma,
    input  logic signed [7:0]                ctrl_ln2_z_x,
    input  logic signed [7:0]                ctrl_ln2_z_y,
    input  logic        [4:0]                ctrl_ln2_n_gamma,

    // AttnMask runtime config
    input  logic                             ctrl_am_start_mat,
    input  logic                             ctrl_am_use_shift_win,
    input  logic                             ctrl_am_is_last_row_win,
    input  logic                             ctrl_am_is_last_col_win,

    // Softmax LUT-domain runtime scale
    input  logic signed [31:0]               ctrl_softmax_input_scale_m,
    input  logic signed [7:0]                ctrl_softmax_input_scale_shift
);

    typedef enum logic [1:0] {
        NL_FEED_OB_A = 2'd0,
        NL_FEED_OB_B = 2'd1,
        NL_FEED_FMIB = 2'd2,
        NL_FEED_POST = 2'd3
    } nl_feed_src_t;

    typedef struct packed {
        logic                    valid;
        logic                    direct;
        logic [SM_ROW_LEN_W-1:0] row;
        logic [SM_ROW_LEN_W-1:0] col;
        nl_feed_src_t            src;
    } nl_issue_t;

    localparam logic MODE_ROW = 1'b0;
    localparam logic MODE_COL = 1'b1;
    localparam logic [3:0] P_IDLE      = 4'd0;
    localparam logic [3:0] P_S         = 4'd4;
    localparam logic [3:0] P_V         = 4'd6;
    localparam logic [3:0] P_PROJ      = 4'd7;
    localparam logic [3:0] P_MLP_GEMM1 = 4'd9;
    localparam logic [3:0] P_MLP_GEMM2 = 4'd11;
    localparam logic [SM_ROW_LEN_W-1:0] SM_LAST_COL =
        (SM_VECTOR_DIM > SA_DIM) ? SM_ROW_LEN_W'(SM_VECTOR_DIM - SA_DIM) : '0;
    localparam int WT_SLOT_DEPTH = WT_DEPTH / 2;
    localparam int WT_SLOT_ADDR_W = (WT_SLOT_DEPTH > 1) ? $clog2(WT_SLOT_DEPTH) : 1;
    localparam int SA_DIM_SHIFT = $clog2(SA_DIM);
    localparam int SA_DIM_MASK  = SA_DIM - 1;
    localparam int REQUANT_LATENCY    = 2;
    localparam int RESID_CENTER_W     = DATA_WIDTH + 1;
    localparam int RESID_PRODUCT_W    = RESID_CENTER_W + 32;
    localparam int RESID_RESULT_W     = RESID_PRODUCT_W + 1;
    localparam int RESID_SUM_W        = RESID_RESULT_W + 2;
    localparam int BIAS_SUM_W         = ((BIAS_WIDTH > DATA_WIDTH) ? BIAS_WIDTH : DATA_WIDTH) + 1;
    localparam int FINAL_SUM_W        = (RESID_SUM_W > BIAS_SUM_W) ? RESID_SUM_W : BIAS_SUM_W;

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
    logic signed [DATA_WIDTH-1:0]  wt_row_rd_data     [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  sa_a_mux_data      [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  sa_b_mux_data      [SA_DIM];
    logic        [DIM_WIDTH-1:0]   sa_a_row_addr;
    logic        [DIM_WIDTH-1:0]   sa_a_col_addr;
    logic        [DIM_WIDTH-1:0]   sa_b_row_addr;
    logic        [DIM_WIDTH-1:0]   sa_b_col_addr;
    logic        [DIM_WIDTH-1:0]   sa_b_req_col_addr;
    logic        [DIM_WIDTH-1:0]   sa_res_row_addr;
    logic        [DIM_WIDTH-1:0]   sa_res_col_addr;
    logic signed [ACC_WIDTH-1:0]   sa_res_data       [SA_DIM];
    logic                          sa_res_valid_raw;
    logic                          sa_res_last_raw;
    logic                          sa_pipe_valid_q;
    logic                          sa_pipe_last_q;
    logic        [3:0]             ctrl_phase_id_q;
    logic        [DIM_WIDTH-1:0]   sa_res_row_addr_q;
    logic        [DIM_WIDTH-1:0]   sa_res_col_addr_q;
    logic signed [ACC_WIDTH-1:0]   sa_res_data_q     [SA_DIM];
    logic [1:0]                    ctrl_twa_mode_q;
    logic        [OB_ADDR_W-1:0]   agu_wr_ob_base_q;
    logic                          requant_last_q;
    logic                          requant_last_qq;
    logic                          requant_last_qqq;
    logic        [3:0]             requant_phase_q;
    logic        [3:0]             requant_phase_qq;
    logic        [3:0]             requant_phase_qqq;
    logic        [OB_ADDR_W-1:0]   requant_ob_base_q;
    logic        [OB_ADDR_W-1:0]   requant_ob_base_qq;
    logic        [OB_ADDR_W-1:0]   requant_ob_base_qqq;
    logic        [OB_ADDR_W-1:0]   requant_ob_row_q;
    logic        [OB_ADDR_W-1:0]   requant_ob_row_qq;
    logic        [OB_ADDR_W-1:0]   requant_ob_row_qqq;
    logic        [OB_ADDR_W-1:0]   requant_ob_col_q;
    logic        [OB_ADDR_W-1:0]   requant_ob_col_qq;
    logic        [OB_ADDR_W-1:0]   requant_ob_col_qqq;
    logic signed [ACC_WIDTH-1:0]   twa_res_data      [SA_DIM];
    logic signed [ACC_WIDTH-1:0]   twa_result_q      [SA_DIM];
    logic                          twa_result_valid_q;
    logic                          twa_result_last_q;
    logic        [3:0]             twa_result_phase_q;
    logic        [OB_ADDR_W-1:0]   twa_result_ob_base_q;
    logic        [OB_ADDR_W-1:0]   twa_result_ob_row_q;
    logic        [OB_ADDR_W-1:0]   twa_result_ob_col_q;
    logic signed [31:0]            twa_result_requant_multiplier_q [SA_DIM];
    logic [7:0]                    twa_result_requant_shift_q [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  twa_result_requant_zero_point_q [SA_DIM];
    logic                          twa_result_requant_use_dyadic_q [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  ob_wr_data        [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  ob_rd_a_data      [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  ob_rd_b_data      [SA_DIM];
    logic signed [BIAS_WIDTH-1:0]  bias_rd_data      [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  ab_rd_a_data      [SA_DIM];  // Port A (SA input A)
    logic signed [DATA_WIDTH-1:0]  ab_rd_b_data      [SA_DIM];  // Port B (SA input B)
    logic        [FMIB_ADDR_W-1:0] fmib_rd_a_row_addr;
    logic        [FMIB_ADDR_W-1:0] fmib_rd_a_col_addr;
    logic        [FMIB_ADDR_W-1:0] fmib_rd_b_row_addr;
    logic        [FMIB_ADDR_W-1:0] fmib_rd_b_col_addr;
    logic        [AB_ADDR_W-1:0]   ab_rd_a_base_addr;
    logic        [AB_ADDR_W-1:0]   ab_rd_a_row_addr;
    logic        [AB_ADDR_W-1:0]   ab_rd_a_col_addr;
    logic        [AB_ADDR_W-1:0]   ab_rd_a_base_default;
    logic        [AB_ADDR_W-1:0]   ab_rd_a_col_default;
    logic        [AB_ADDR_W-1:0]   ab_rd_b_base_addr;
    logic        [AB_ADDR_W-1:0]   ab_rd_b_row_addr_int;
    logic        [AB_ADDR_W-1:0]   ab_rd_b_col_addr_int;
    logic        [AB_ADDR_W-1:0]   ab_rd_b_row_addr;
    logic        [AB_ADDR_W-1:0]   ab_rd_b_col_addr;
    logic                          ab_rd_b_mode_sel;
    logic                          wt_phase_active;
    logic                          wt_wr_slot_sel;
    logic                          wt_req_slot0_ready;
    logic                          wt_req_slot1_ready;
    logic                          wt_req_ready;
    logic                          wt_rd_slot0_hit;
    logic                          wt_rd_slot1_hit;
    logic                          wt_feed_valid;
    logic                          requant_phase_active;
    logic                          requant_req_slot0_ready_comb;
    logic                          requant_req_slot1_ready_comb;
    logic                          requant_req_ready_comb;
    logic                          requant_req_slot0_ready_q;
    logic                          requant_req_slot1_ready_q;
    logic                          requant_req_ready_q;
    logic                          requant_feed_valid;
    logic signed [DATA_WIDTH-1:0]  nl_out_data       [SA_DIM];
    logic                          nl_out_valid_raw;
    logic signed [DATA_WIDTH-1:0]  nl_src_data       [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  nl_post_src_data  [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  nl_base_src_data  [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  nl_live_src_data  [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  nl_post_data_q    [SA_DIM];
    nl_issue_t                     nl_issue_q;
    nl_feed_src_t                  nl_issue_src;
    nl_feed_src_t                  nl_feed_src;
    logic                          nl_issue_reads_ob_b;
    logic                          nl_use_post_src;
    logic                          nl_post_selected_q;
    logic                          nl_feed_valid;
    logic                          nl_feed_direct;
    logic        [SM_ROW_LEN_W-1:0] nl_feed_row;
    logic        [SM_ROW_LEN_W-1:0] nl_feed_col;
    logic [SM_ROW_LEN_W-1:0]       ps_completed_rows_q;
    logic [SM_ROW_LEN_W-1:0]       ps_replay_row_q;
    logic [SM_ROW_LEN_W-1:0]       ps_replay_col_q;
    logic [SM_ROW_LEN_W-1:0]       ps_replay_read_row_q;
    logic [SM_ROW_LEN_W-1:0]       ps_replay_read_col_q;
    logic [SM_ROW_LEN_W-1:0]       ps_replay_next_row;
    logic [SM_ROW_LEN_W-1:0]       ps_replay_next_col;
    logic [SM_ROW_LEN_W-1:0]       ps_replay_req_row;
    logic [SM_ROW_LEN_W-1:0]       ps_replay_req_col;
    logic                          ps_replay_read_pending_q;
    logic                          ps_replay_read_fire;
    logic                          ps_replay_feed_valid;
    logic                          ps_replay_feed_fire;
    logic                          nl_ln_issue_q;
    logic                          nl_ln_issue_qq;
    logic [LN_CHUNK_CNT_W-1:0]     ln_param_rd_addr;
    logic signed [DATA_WIDTH-1:0]  ln_param_gamma    [SA_DIM];
    logic signed [LN_BETA_W-1:0]   ln_param_beta     [SA_DIM];
    logic                          ctrl_ob_load_valid_q;
    logic        [OB_ADDR_W-1:0]   ob_prefill_base_q;
    logic        [OB_ADDR_W-1:0]   ob_prefill_row_addr_q;
    logic        [OB_ADDR_W-1:0]   ob_prefill_col_addr_q;
    logic signed [DATA_WIDTH-1:0]  ob_prefill_data_q [SA_DIM];
    logic                          ob_wr_en;
    logic                          ab_wr_en;
    logic        [OB_ADDR_W-1:0]   ob_wr_base_addr;
    logic        [OB_ADDR_W-1:0]   ob_wr_row_addr;
    logic        [OB_ADDR_W-1:0]   ob_wr_col_addr;
    logic        [OB_ADDR_W-1:0]   ob_result_base_q;
    logic        [OB_ADDR_W-1:0]   ob_result_row_q;
    logic        [OB_ADDR_W-1:0]   ob_result_col_q;
    logic        [AB_ADDR_W-1:0]   ab_wr_row_addr;
    logic        [AB_ADDR_W-1:0]   ab_wr_col_addr;
    logic                          softmax_score_active;
    logic                          softmax_score_out_valid;
    logic        [SM_ROW_LEN_W-1:0] softmax_score_out_row;
    logic        [SM_ROW_LEN_W-1:0] softmax_score_out_col;
    logic                          sa_feed_valid;
    logic        [OB_ADDR_W-1:0]   ob_rd_b_base_addr_sel;
    logic        [OB_ADDR_W-1:0]   ob_rd_b_row_addr_sel;
    logic        [OB_ADDR_W-1:0]   ob_rd_b_col_addr_sel;
    logic                          ob_rd_b_mode_sel;
    logic        [AB_ADDR_W-1:0]   ab_wr_base_addr;
    logic                          ab_wr_use_h_layout;
    logic                          ab_rd_a_use_h_layout;
    logic                          ab_rd_b_use_h_layout;
    logic                          phase_is_idle_q;
    logic                          phase_is_s_q;
    logic                          phase_is_v_q;
    logic                          phase_is_proj_q;
    logic                          phase_is_mlp_gemm1_q;
    logic                          phase_is_mlp_gemm2_q;
    logic                          nl_ln_mode;
    logic signed [DATA_WIDTH-1:0]  twa_requant_data  [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  post_requant_data [SA_DIM];
    logic                          twa_requant_valid;
    logic signed [31:0]            requant_multiplier_row [SA_DIM];
    logic [7:0]                    requant_shift_row [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  requant_zero_point_row [SA_DIM];
    logic                          requant_use_dyadic_row [SA_DIM];
    logic                          requant_rd_slot0_hit;
    logic                          requant_rd_slot1_hit;
    logic                          requant_rd_slot;
    logic [DIM_WIDTH-1:0]          requant_rd_row_idx;
    logic [REQUANT_ADDR_W-1:0]     requant_rd_addr;
    logic [3:0]                    requant_phase_id_q;
    logic signed [DATA_WIDTH-1:0]  residual_a_data_q [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  residual_a_data_qq [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  residual_a_data_qqq [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  residual_a_data_qqqq [SA_DIM];
    logic signed [BIAS_WIDTH-1:0]  post_bias_data_q [SA_DIM];
    logic signed [BIAS_WIDTH-1:0]  post_bias_data_qq [SA_DIM];
    logic signed [BIAS_WIDTH-1:0]  post_bias_data_qqq [SA_DIM];
    logic                          residual_post_enable;
    logic signed [31:0]            residual_a_multiplier_sel;
    logic [7:0]                    residual_a_shift_sel;
    logic signed [DATA_WIDTH-1:0]  residual_a_zero_point_sel;
    logic signed [31:0]            residual_b_multiplier_sel;
    logic [7:0]                    residual_b_shift_sel;
    logic signed [DATA_WIDTH-1:0]  residual_b_zero_point_sel;
    logic signed [DATA_WIDTH-1:0]  residual_out_zero_point_sel;
    logic                          post_pipe_valid_q;
    logic                          post_pipe_last_q;
    logic                          post_pipe_residual_enable_q;
    logic [3:0]                    post_pipe_phase_q;
    logic [3:0]                    post_result_phase_q;
    logic [7:0]                    post_pipe_residual_a_shift_q;
    logic [7:0]                    post_pipe_residual_b_shift_q;
    logic signed [DATA_WIDTH-1:0]  post_pipe_residual_out_zero_point_q;
    logic        [OB_ADDR_W-1:0]   post_pipe_ob_base_q;
    logic        [OB_ADDR_W-1:0]   post_pipe_ob_row_q;
    logic        [OB_ADDR_W-1:0]   post_pipe_ob_col_q;
    logic signed [DATA_WIDTH-1:0]  post_pipe_twa_data_q [SA_DIM];
    logic signed [BIAS_WIDTH-1:0]  post_pipe_bias_data_q [SA_DIM];
    logic signed [RESID_PRODUCT_W-1:0] post_pipe_residual_a_product_q [SA_DIM];
    logic signed [RESID_PRODUCT_W-1:0] post_pipe_residual_b_product_q [SA_DIM];
    logic                          post_shift_valid_q;
    logic                          post_shift_last_q;
    logic                          post_shift_residual_enable_q;
    logic [3:0]                    post_shift_phase_q;
    logic signed [DATA_WIDTH-1:0]  post_shift_residual_out_zero_point_q;
    logic        [OB_ADDR_W-1:0]   post_shift_ob_base_q;
    logic        [OB_ADDR_W-1:0]   post_shift_ob_row_q;
    logic        [OB_ADDR_W-1:0]   post_shift_ob_col_q;
    logic signed [DATA_WIDTH-1:0]  post_shift_twa_data_q [SA_DIM];
    logic signed [BIAS_WIDTH-1:0]  post_shift_bias_data_q [SA_DIM];
    logic signed [RESID_RESULT_W-1:0] post_shift_residual_a_value_q [SA_DIM];
    logic signed [RESID_RESULT_W-1:0] post_shift_residual_b_value_q [SA_DIM];

    logic [BIAS_ADDR_W-1:0]        bias_rd_row_addr_sel;
    logic [BIAS_ADDR_W-1:0]        bias_rd_col_addr_sel;
    logic signed [7:0]             ln_z_x_sel;
    logic signed [7:0]             ln_z_y_sel;
    logic        [4:0]             ln_n_gamma_sel;
    logic                          nl_busy_from_nlb;
    assign ab_out_data = ab_rd_b_data;
    assign requant_phase_id_q = requant_phase_qqq;

    logic p_s_direct_active;
    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            nl_issue_q.valid     <= 1'b0;
            nl_issue_q.direct    <= 1'b0;
            nl_issue_q.row       <= '0;
            nl_issue_q.col       <= '0;
            nl_issue_q.src       <= NL_FEED_OB_A;
            nl_post_selected_q   <= 1'b0;
            nl_ln_issue_q        <= 1'b0;
            nl_ln_issue_qq       <= 1'b0;
            ctrl_ob_load_valid_q <= 1'b0;
            for (int i = 0; i < SA_DIM; i++)
                nl_post_data_q[i] <= '0;
        end else begin
            nl_issue_q.valid      <= ctrl_nl_valid && (ctrl_phase_id != P_S);
            nl_issue_q.direct     <= ctrl_nl_valid && sa_res_valid && (ctrl_phase_id != P_S);
            nl_issue_q.row        <= SM_ROW_LEN_W'(ob_result_row_q);
            nl_issue_q.col        <= SM_ROW_LEN_W'(ob_result_col_q);
            nl_issue_q.src        <= nl_issue_src;
            nl_post_selected_q    <= (ctrl_phase_id != P_S) && ctrl_nl_valid && sa_res_valid
                                  && (!ctrl_sm_buf_read_a || ctrl_sm_buf_write || (ctrl_phase_id == P_V));
            nl_ln_issue_q         <= (ctrl_phase_id != P_S) && ctrl_nl_valid && (ctrl_nl_mode == 3'd1);
            nl_ln_issue_qq        <= nl_ln_issue_q;
            ctrl_ob_load_valid_q  <= ctrl_ob_load_valid;
            ob_prefill_base_q     <= agu_wr_ob_base;
            ob_prefill_row_addr_q <= agu_rd_ob_row_addr;
            ob_prefill_col_addr_q <= agu_rd_ob_col_addr;
            for (int i = 0; i < SA_DIM; i++)
                ob_prefill_data_q[i] <= fmib_resid_rd_data[i];

            for (int i = 0; i < SA_DIM; i++)
                nl_post_data_q[i] <= post_requant_data[i];
        end
    end

    assign nl_ln_mode = (ctrl_nl_mode == 3'd1);
    always_comb begin
        if (ctrl_nl_valid && sa_res_valid
         && (!ctrl_sm_buf_read_a || ctrl_sm_buf_write || (ctrl_phase_id == P_V))) begin
            nl_issue_src = NL_FEED_POST;
        end else if (ctrl_sm_buf_read_a && !ctrl_sm_buf_write && ctrl_nl_valid) begin
            nl_issue_src = NL_FEED_OB_B;
        end else if ((ctrl_nl_mode == 3'd1) && !ctrl_norm_stage_is_mlp) begin
            nl_issue_src = NL_FEED_FMIB;
        end else begin
            nl_issue_src = NL_FEED_OB_A;
        end
    end
    assign p_s_direct_active = 1'b0;
    assign nl_issue_reads_ob_b = ctrl_sm_buf_read_a && !ctrl_sm_buf_write && ctrl_nl_valid;
    always_comb begin
        if (ps_replay_col_q >= SM_LAST_COL) begin
            ps_replay_next_row = ps_replay_row_q + 1'b1;
            ps_replay_next_col = '0;
        end else begin
            ps_replay_next_row = ps_replay_row_q;
            ps_replay_next_col = ps_replay_col_q + SM_ROW_LEN_W'(SA_DIM);
        end

        ps_replay_req_row = ps_replay_feed_valid ? ps_replay_next_row : ps_replay_row_q;
        ps_replay_req_col = ps_replay_feed_valid ? ps_replay_next_col : ps_replay_col_q;
    end

    assign ps_replay_feed_valid = !soft_reset
                                && (ctrl_phase_id == P_S)
                                && ps_replay_read_pending_q
                                && !nl_busy_from_nlb;
    assign ps_replay_feed_fire = ps_replay_feed_valid;
    assign ps_replay_read_fire = !soft_reset
                               && (ctrl_phase_id == P_S)
                               && (!ps_replay_read_pending_q || ps_replay_feed_fire)
                               && (ps_replay_req_row < ps_completed_rows_q);
    assign nl_feed_valid = !soft_reset && ((ctrl_phase_id == P_S) ? ps_replay_feed_valid : nl_issue_q.valid);
    assign nl_feed_direct = (ctrl_phase_id == P_S) ? 1'b0 : nl_issue_q.direct;
    assign nl_feed_row = (ctrl_phase_id == P_S) ? ps_replay_read_row_q : nl_issue_q.row;
    assign nl_feed_col = (ctrl_phase_id == P_S) ? ps_replay_read_col_q : nl_issue_q.col;
    assign nl_busy = nl_busy_from_nlb || nl_ln_issue_q || nl_ln_issue_qq;

    assign fmib_rd_a_row_addr = (ctrl_ob_load_valid || nl_ln_mode)
                              ? FMIB_ADDR_W'(agu_rd_ob_row_addr)
                              : FMIB_ADDR_W'(sa_a_row_addr);
    assign fmib_rd_a_col_addr = (ctrl_ob_load_valid || nl_ln_mode)
                              ? FMIB_ADDR_W'(agu_rd_ob_col_addr)
                              : FMIB_ADDR_W'(sa_a_col_addr);
    assign fmib_rd_b_row_addr = ctrl_ob_load_valid ? FMIB_ADDR_W'(agu_rd_ob_row_addr)
                                                   : FMIB_ADDR_W'(sa_res_row_addr);
    assign fmib_rd_b_col_addr = ctrl_ob_load_valid ? FMIB_ADDR_W'(agu_rd_ob_col_addr)
                                                   : FMIB_ADDR_W'(sa_res_col_addr);

    assign ab_rd_a_row_addr      = AB_ADDR_W'(sa_a_row_addr);
    assign ab_rd_a_base_default  = agu_rd_ab_base_a;
    assign ab_rd_a_col_default   = AB_ADDR_W'(sa_a_col_addr) + agu_rd_ab_a_col_offset;

    always_comb begin
        if (agu_rd_ab_b_transpose) begin
            ab_rd_b_row_addr_int = AB_ADDR_W'(sa_b_col_addr);
            ab_rd_b_col_addr_int = AB_ADDR_W'(sa_b_row_addr) + agu_rd_ab_b_col_offset;
        end else begin
            ab_rd_b_row_addr_int = AB_ADDR_W'(sa_b_row_addr);
            ab_rd_b_col_addr_int = AB_ADDR_W'(sa_b_col_addr) + agu_rd_ab_b_col_offset;
        end
    end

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

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            phase_is_idle_q      <= 1'b1;
            phase_is_s_q         <= 1'b0;
            phase_is_v_q         <= 1'b0;
            phase_is_proj_q      <= 1'b0;
            phase_is_mlp_gemm1_q <= 1'b0;
            phase_is_mlp_gemm2_q <= 1'b0;
        end else begin
            phase_is_idle_q      <= (ctrl_phase_id == P_IDLE);
            phase_is_s_q         <= (ctrl_phase_id == P_S);
            phase_is_v_q         <= (ctrl_phase_id == P_V);
            phase_is_proj_q      <= (ctrl_phase_id == P_PROJ);
            phase_is_mlp_gemm1_q <= (ctrl_phase_id == P_MLP_GEMM1);
            phase_is_mlp_gemm2_q <= (ctrl_phase_id == P_MLP_GEMM2);
        end
    end

    assign ab_wr_use_h_layout   = phase_is_mlp_gemm1_q;
    assign ab_rd_a_use_h_layout = phase_is_mlp_gemm2_q;
    assign ab_rd_b_use_h_layout = phase_is_mlp_gemm2_q && (ctrl_si_mode == 2'b01);

    assign wt_phase_active    = (ctrl_si_mode == 2'b01) && !ctrl_sm_buf_read_a;
    assign wt_req_slot0_ready = ctrl_wt_slot_valid[0] && (ctrl_wt_slot0_col == sa_b_req_col_addr);
    assign wt_req_slot1_ready = ctrl_wt_slot_valid[1] && (ctrl_wt_slot1_col == sa_b_req_col_addr);
    assign wt_req_ready       = wt_req_slot0_ready || wt_req_slot1_ready;
    assign wt_rd_slot0_hit    = ctrl_wt_slot_valid[0] && (ctrl_wt_slot0_col == sa_b_col_addr);
    assign wt_rd_slot1_hit    = ctrl_wt_slot_valid[1] && (ctrl_wt_slot1_col == sa_b_col_addr);
    assign wt_feed_valid      = !wt_phase_active || wt_req_ready;
    assign wt_read_slot       = wt_rd_slot1_hit && !wt_rd_slot0_hit;
    assign wt_read_active     = sa_busy && wt_phase_active;
    assign requant_read_active = sa_busy;
    assign requant_phase_active = (ctrl_si_mode != 2'b00);
    assign requant_req_slot0_ready_comb = ctrl_requant_slot_valid[0]
                                  && (ctrl_requant_slot0_phase == ctrl_phase_id)
                                  && (ctrl_requant_slot0_row_base == requant_req_row_base);
    assign requant_req_slot1_ready_comb = ctrl_requant_slot_valid[1]
                                  && (ctrl_requant_slot1_phase == ctrl_phase_id)
                                  && (ctrl_requant_slot1_row_base == requant_req_row_base);
    assign requant_req_ready_comb       = requant_req_slot0_ready_comb || requant_req_slot1_ready_comb;
    assign requant_feed_valid           = !requant_phase_active || requant_req_ready_q;

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            requant_req_slot0_ready_q <= 1'b0;
            requant_req_slot1_ready_q <= 1'b0;
            requant_req_ready_q       <= 1'b0;
        end else begin
            requant_req_slot0_ready_q <= requant_req_slot0_ready_comb;
            requant_req_slot1_ready_q <= requant_req_slot1_ready_comb;
            requant_req_ready_q       <= requant_req_ready_comb;
        end
    end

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

    always_comb begin
        automatic logic [DIM_WIDTH-1:0] row_idx;
        automatic logic [DIM_WIDTH-1:0] req_row_idx;
        automatic logic [DIM_WIDTH-1:0] local_row_idx;

        row_idx = DIM_WIDTH'(sa_res_col_addr >> SA_DIM_SHIFT);
        req_row_idx = DIM_WIDTH'(sa_b_req_col_addr >> SA_DIM_SHIFT);

        requant_rd_row_idx = row_idx;
        requant_req_row_base = req_row_idx & ~DIM_WIDTH'(SA_DIM_MASK);

        requant_rd_slot0_hit = ctrl_requant_slot_valid[0]
                    && (ctrl_requant_slot0_phase == ctrl_phase_id)
                            && (requant_rd_row_idx >= ctrl_requant_slot0_row_base)
                            && (requant_rd_row_idx < (ctrl_requant_slot0_row_base + DIM_WIDTH'(REQUANT_SLOT_DEPTH)));
        requant_rd_slot1_hit = ctrl_requant_slot_valid[1]
                    && (ctrl_requant_slot1_phase == ctrl_phase_id)
                            && (requant_rd_row_idx >= ctrl_requant_slot1_row_base)
                            && (requant_rd_row_idx < (ctrl_requant_slot1_row_base + DIM_WIDTH'(REQUANT_SLOT_DEPTH)));
        requant_rd_slot = requant_rd_slot1_hit && !requant_rd_slot0_hit;
        requant_read_slot = requant_rd_slot;

        local_row_idx = (requant_rd_slot0_hit || requant_rd_slot1_hit)
                      ? (row_idx & DIM_WIDTH'(SA_DIM_MASK))
                      : '0;
        requant_rd_addr = REQUANT_ADDR_W'(local_row_idx);
    end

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

    assign proj_fmib_wr_en = sa_res_valid && (post_result_phase_q == P_PROJ);

    always_comb begin
        fmib_wr_en_mux        = fmib_wr_en || proj_fmib_wr_en;
        fmib_wr_mode_mux      = MODE_COL;
        fmib_wr_base_addr_mux = fmib_wr_base_addr;
        fmib_wr_row_addr_mux  = fmib_wr_row_addr;
        fmib_wr_col_addr_mux  = fmib_wr_col_addr;
        for (int i = 0; i < SA_DIM; i++)
            fmib_wr_data_mux[i] = fmib_wr_data[i];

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

    assign bias_rd_row_addr_sel = phase_is_s_q ? BIAS_ADDR_W'(sa_res_row_addr_q)
                                                         : agu_rd_bias_row_addr;
    assign bias_rd_col_addr_sel = phase_is_s_q ? BIAS_ADDR_W'(sa_res_col_addr)
                                                         : BIAS_ADDR_W'(sa_res_col_addr);

    assign wt_wr_slot_sel = (wt_wr_base_addr == WT_ADDR_W'(WT_SLOT_DEPTH));

    pipo_bram_sp #(
        .SLOT_DEPTH     (WT_SLOT_DEPTH),
        .WIDTH_ELEMENTS (SA_DIM),
        .DATA_WIDTH     (DATA_WIDTH),
        .ADDR_WIDTH     (WT_SLOT_ADDR_W)
    ) u_wt (
        .clk        (clk),
        .wr_en      (wt_wr_en),
        .wr_slot    (wt_wr_slot_sel),
        .wr_row_addr(WT_SLOT_ADDR_W'(wt_wr_row_addr)),
        .wr_data    (wt_wr_data),
        .rd_slot    (wt_read_slot),
        .rd_row_addr(WT_SLOT_ADDR_W'(sa_b_row_addr)),
        .rd_data    (wt_row_rd_data)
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
        .wr_mode      (MODE_ROW),
        .base_wr_addr (bias_wr_base_addr),
        .row_wr_addr  (bias_wr_row_addr),
        .col_wr_addr  (bias_wr_col_addr),
        .wr_data      (bias_wr_data),
        .rd_mode      (agu_rd_bias_mode),
        .base_rd_addr (agu_rd_bias_base),
        .row_rd_addr  (bias_rd_row_addr_sel),
        .col_rd_addr  (bias_rd_col_addr_sel),
        .rd_data      (bias_rd_data)
    );

    systolic_input_selector #(
        .SA_DIM(SA_DIM),
        .DATA_WIDTH(DATA_WIDTH)
    ) u_si_sel (
        .mode               (ctrl_si_mode),
        .fmib_input         (fmib_row_rd_data),
        .weights_input      (wt_row_rd_data),
        .activation_input_1 (ab_rd_a_data),
        .activation_input_2 (ab_rd_b_data),
        .a_out              (sa_a_mux_data),
        .b_out              (sa_b_mux_data)
    );

    systolic_array_driver #(
        .ROW(SA_DIM),
        .COL(SA_DIM),
        .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH(ACC_WIDTH),
        .DIM_WIDTH(DIM_WIDTH)
    ) u_sa_driver (
        .clk          (clk),
        .rst_n        (rst_n),
        .soft_reset   (soft_reset),
        .start_mul    (ctrl_sa_start && !soft_reset),
        .M_size       (ctrl_sa_m),
        .N_size       (ctrl_sa_n),
        .K_size       (ctrl_sa_k),
        .feed_valid   (sa_feed_valid),
        .n_major_order(wt_phase_active), // weight phases use B-stationary M-first tile traversal
        .a_unsigned   (ctrl_phase_id == P_V),
        .a_row_addr   (sa_a_row_addr),
        .a_col_addr   (sa_a_col_addr),
        .a_row_data   (sa_a_mux_data),
        .b_row_addr   (sa_b_row_addr),
        .b_col_addr   (sa_b_col_addr),
        .b_req_col_addr(sa_b_req_col_addr),
        .b_col_data   (sa_b_mux_data),
        .res_row_addr (sa_res_row_addr),
        .res_col_addr (sa_res_col_addr),
        .res_data     (sa_res_data),
        .res_valid    (sa_res_valid_raw),
        .res_last     (sa_res_last_raw),
        .busy         (sa_busy)
    );

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            sa_pipe_valid_q    <= 1'b0;
            sa_pipe_last_q     <= 1'b0;
            ctrl_phase_id_q    <= '0;
            sa_res_row_addr_q  <= '0;
            sa_res_col_addr_q  <= '0;
            ctrl_twa_mode_q    <= '0;
            agu_wr_ob_base_q   <= '0;
            requant_last_q     <= 1'b0;
            requant_last_qq    <= 1'b0;
            requant_last_qqq   <= 1'b0;
            requant_phase_q    <= '0;
            requant_phase_qq   <= '0;
            requant_phase_qqq  <= '0;
            requant_ob_base_q  <= '0;
            requant_ob_base_qq <= '0;
            requant_ob_base_qqq <= '0;
            requant_ob_row_q   <= '0;
            requant_ob_row_qq  <= '0;
            requant_ob_row_qqq <= '0;
            requant_ob_col_q   <= '0;
            requant_ob_col_qq  <= '0;
            requant_ob_col_qqq <= '0;
            twa_result_valid_q   <= 1'b0;
            twa_result_last_q    <= 1'b0;
            twa_result_phase_q   <= '0;
            twa_result_ob_base_q <= '0;
            twa_result_ob_row_q  <= '0;
            twa_result_ob_col_q  <= '0;
            for (int i = 0; i < SA_DIM; i++) begin
                sa_res_data_q[i] <= '0;
                twa_result_q[i] <= '0;
                twa_result_requant_multiplier_q[i] <= '0;
                twa_result_requant_shift_q[i] <= '0;
                twa_result_requant_zero_point_q[i] <= '0;
                twa_result_requant_use_dyadic_q[i] <= 1'b0;
                residual_a_data_q[i] <= '0;
                residual_a_data_qq[i] <= '0;
                residual_a_data_qqq[i] <= '0;
                residual_a_data_qqqq[i] <= '0;
                post_bias_data_q[i] <= '0;
                post_bias_data_qq[i] <= '0;
                post_bias_data_qqq[i] <= '0;
            end
        end else begin
            sa_pipe_valid_q    <= sa_res_valid_raw && !phase_is_idle_q;
            sa_pipe_last_q     <= sa_res_last_raw;
            ctrl_phase_id_q    <= ctrl_phase_id;
            sa_res_row_addr_q  <= sa_res_row_addr;
            sa_res_col_addr_q  <= sa_res_col_addr;
            ctrl_twa_mode_q    <= ctrl_twa_mode;
            agu_wr_ob_base_q   <= agu_wr_ob_base;
            twa_result_valid_q   <= sa_pipe_valid_q;
            twa_result_last_q    <= sa_pipe_last_q;
            twa_result_phase_q   <= ctrl_phase_id_q;
            twa_result_ob_base_q <= agu_wr_ob_base_q;
            twa_result_ob_row_q  <= OB_ADDR_W'(sa_res_row_addr_q);
            twa_result_ob_col_q  <= OB_ADDR_W'(sa_res_col_addr_q);
            requant_last_q     <= twa_result_last_q;
            requant_last_qq    <= requant_last_q;
            requant_last_qqq   <= requant_last_qq;
            requant_phase_q    <= twa_result_phase_q;
            requant_phase_qq   <= requant_phase_q;
            requant_phase_qqq  <= requant_phase_qq;
            requant_ob_base_q  <= twa_result_ob_base_q;
            requant_ob_base_qq <= requant_ob_base_q;
            requant_ob_base_qqq <= requant_ob_base_qq;
            requant_ob_row_q   <= twa_result_ob_row_q;
            requant_ob_row_qq  <= requant_ob_row_q;
            requant_ob_row_qqq <= requant_ob_row_qq;
            requant_ob_col_q   <= twa_result_ob_col_q;
            requant_ob_col_qq  <= requant_ob_col_q;
            requant_ob_col_qqq <= requant_ob_col_qq;
            for (int i = 0; i < SA_DIM; i++) begin
                sa_res_data_q[i] <= sa_res_data[i];
                twa_result_q[i] <= twa_res_data[i];
                twa_result_requant_multiplier_q[i] <= requant_multiplier_row[i];
                twa_result_requant_shift_q[i] <= requant_shift_row[i];
                twa_result_requant_zero_point_q[i] <= requant_zero_point_row[i];
                twa_result_requant_use_dyadic_q[i] <= requant_use_dyadic_row[i];
                residual_a_data_q[i] <= (phase_is_proj_q || phase_is_mlp_gemm2_q)
                                      ? fmib_resid_rd_data[i] : ob_rd_b_data[i];
                residual_a_data_qq[i] <= residual_a_data_q[i];
                residual_a_data_qqq[i] <= residual_a_data_qq[i];
                residual_a_data_qqqq[i] <= residual_a_data_qqq[i];
                post_bias_data_q[i] <= bias_rd_data[i];
                post_bias_data_qq[i] <= post_bias_data_q[i];
                post_bias_data_qqq[i] <= post_bias_data_qq[i];
            end
        end
    end

    two_way_adder #(
        .SA_DIM      (SA_DIM),
        .ACC_WIDTH   (ACC_WIDTH),
        .BIAS_WIDTH  (BIAS_WIDTH),
        .RES_WIDTH   (DATA_WIDTH),
        .RES_2_WIDTH (DATA_WIDTH)
    ) u_two_way_adder (
        .mode       (ctrl_twa_mode_q),
        .sa_output  (sa_res_data_q),
        .bias       (bias_rd_data),
        .residual_1 (fmib_resid_rd_data),
        .residual_2 (ob_rd_b_data),
        .result     (twa_res_data)
    );

    requantizer_vector #(
        .NUM_ELEMENTS (SA_DIM),
        .IN_WIDTH     (ACC_WIDTH),
        .MULT_WIDTH   (32),
        .OUT_WIDTH    (DATA_WIDTH)
    ) u_twa_requant (
        .clk         (clk),
        .rst_n       (rst_n),
        .right_shift (twa_result_requant_shift_q),
        .multiplier  (twa_result_requant_multiplier_q),
        .zero_point  (twa_result_requant_zero_point_q),
        .use_dyadic  (twa_result_requant_use_dyadic_q),
        .data_in     (twa_result_q),
        .valid_in    (twa_result_valid_q),
        .data_out    (twa_requant_data),
        .valid_out   (twa_requant_valid)
    );

    always_comb begin
        residual_post_enable       = 1'b0;
        residual_a_multiplier_sel  = '0;
        residual_a_shift_sel       = '0;
        residual_a_zero_point_sel  = '0;
        residual_b_multiplier_sel  = '0;
        residual_b_shift_sel       = '0;
        residual_b_zero_point_sel  = '0;
        residual_out_zero_point_sel = '0;

        if ((requant_phase_qqq == P_PROJ) && ctrl_residual_enable[0]) begin
            residual_post_enable        = 1'b1;
            residual_a_multiplier_sel   = ctrl_residual_a_multiplier[0];
            residual_a_shift_sel        = ctrl_residual_a_shift[0];
            residual_a_zero_point_sel   = ctrl_residual_a_zero_point[0];
            residual_b_multiplier_sel   = ctrl_residual_b_multiplier[0];
            residual_b_shift_sel        = ctrl_residual_b_shift[0];
            residual_b_zero_point_sel   = ctrl_residual_b_zero_point[0];
            residual_out_zero_point_sel = ctrl_residual_out_zero_point[0];
        end else if ((requant_phase_qqq == P_MLP_GEMM2) && ctrl_residual_enable[1]) begin
            residual_post_enable        = 1'b1;
            residual_a_multiplier_sel   = ctrl_residual_a_multiplier[1];
            residual_a_shift_sel        = ctrl_residual_a_shift[1];
            residual_a_zero_point_sel   = ctrl_residual_a_zero_point[1];
            residual_b_multiplier_sel   = ctrl_residual_b_multiplier[1];
            residual_b_shift_sel        = ctrl_residual_b_shift[1];
            residual_b_zero_point_sel   = ctrl_residual_b_zero_point[1];
            residual_out_zero_point_sel = ctrl_residual_out_zero_point[1];
        end
    end

    function automatic logic signed [DATA_WIDTH-1:0] clamp_to_data_width(
        input logic signed [FINAL_SUM_W-1:0] value
    );
        logic signed [FINAL_SUM_W-1:0] sat_pos;
        logic signed [FINAL_SUM_W-1:0] sat_neg;
        begin
            sat_pos = {{(FINAL_SUM_W-DATA_WIDTH){1'b0}}, 1'b0, {(DATA_WIDTH-1){1'b1}}};
            sat_neg = {{(FINAL_SUM_W-DATA_WIDTH){1'b1}}, 1'b1, {(DATA_WIDTH-1){1'b0}}};
            if (value > sat_pos)
                clamp_to_data_width = {1'b0, {(DATA_WIDTH-1){1'b1}}};
            else if (value < sat_neg)
                clamp_to_data_width = {1'b1, {(DATA_WIDTH-1){1'b0}}};
            else
                clamp_to_data_width = value[DATA_WIDTH-1:0];
        end
    endfunction

    function automatic logic signed [RESID_RESULT_W-1:0] residual_round_shift(
        input logic signed [RESID_PRODUCT_W-1:0] product,
        input logic [7:0] shift,
        input logic signed [DATA_WIDTH-1:0] output_zero_point
    );
        logic signed [RESID_RESULT_W-1:0] product_ext;
        logic signed [RESID_RESULT_W-1:0] shifted;
        logic signed [RESID_RESULT_W-1:0] round_inc;
        logic signed [RESID_RESULT_W-1:0] output_zero_point_ext;
        int shift_amt;
        begin
            product_ext           = {{(RESID_RESULT_W-RESID_PRODUCT_W){product[RESID_PRODUCT_W-1]}}, product};
            output_zero_point_ext = {{(RESID_RESULT_W-DATA_WIDTH){output_zero_point[DATA_WIDTH-1]}}, output_zero_point};
            shift_amt             = int'(shift);
            if (shift_amt >= RESID_RESULT_W)
                shift_amt = RESID_RESULT_W - 1;

            shifted   = product_ext >>> shift_amt;
            round_inc = '0;
            if (shift_amt > 0)
                round_inc = {{(RESID_RESULT_W-1){1'b0}}, product_ext[shift_amt - 1]};

            residual_round_shift = shifted + round_inc + output_zero_point_ext;
        end
    endfunction

    // Post-SA arithmetic pipeline:
    //   1) capture residual products and aligned sideband after main requant
    //   2) round/shift residuals, combine, clamp, and commit OB/NL-visible data
    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            post_pipe_valid_q                 <= 1'b0;
            post_pipe_last_q                  <= 1'b0;
            post_pipe_residual_enable_q       <= 1'b0;
            post_pipe_phase_q                 <= '0;
            post_pipe_residual_a_shift_q      <= '0;
            post_pipe_residual_b_shift_q      <= '0;
            post_pipe_residual_out_zero_point_q <= '0;
            post_pipe_ob_base_q               <= '0;
            post_pipe_ob_row_q                <= '0;
            post_pipe_ob_col_q                <= '0;
            for (int i = 0; i < SA_DIM; i++) begin
                post_pipe_twa_data_q[i]           <= '0;
                post_pipe_bias_data_q[i]          <= '0;
                post_pipe_residual_a_product_q[i] <= '0;
                post_pipe_residual_b_product_q[i] <= '0;
            end
        end else begin
            post_pipe_valid_q                 <= twa_requant_valid && (requant_phase_qqq != P_IDLE);
            post_pipe_last_q                  <= requant_last_qqq;
            post_pipe_residual_enable_q       <= residual_post_enable;
            post_pipe_phase_q                 <= requant_phase_qqq;
            post_pipe_residual_a_shift_q      <= residual_a_shift_sel;
            post_pipe_residual_b_shift_q      <= residual_b_shift_sel;
            post_pipe_residual_out_zero_point_q <= residual_out_zero_point_sel;
            post_pipe_ob_base_q               <= requant_ob_base_qqq;
            post_pipe_ob_row_q                <= requant_ob_row_qqq;
            post_pipe_ob_col_q                <= requant_ob_col_qqq;
            for (int i = 0; i < SA_DIM; i++) begin
                automatic logic signed [RESID_CENTER_W-1:0] residual_a_centered;
                automatic logic signed [RESID_CENTER_W-1:0] residual_b_centered;
                automatic logic signed [DATA_WIDTH-1:0] residual_a_sample;

                post_pipe_twa_data_q[i]  <= twa_requant_data[i];
                post_pipe_bias_data_q[i] <= post_bias_data_qqq[i];

                if (residual_post_enable) begin
                    residual_a_sample = residual_a_data_qqqq[i];
                    residual_a_centered = $signed({residual_a_sample[DATA_WIDTH-1], residual_a_sample})
                                        - $signed({residual_a_zero_point_sel[DATA_WIDTH-1], residual_a_zero_point_sel});
                    residual_b_centered = $signed({twa_requant_data[i][DATA_WIDTH-1], twa_requant_data[i]})
                                        - $signed({residual_b_zero_point_sel[DATA_WIDTH-1], residual_b_zero_point_sel});
                    post_pipe_residual_a_product_q[i] <= residual_a_centered * residual_a_multiplier_sel;
                    post_pipe_residual_b_product_q[i] <= residual_b_centered * residual_b_multiplier_sel;
                end else begin
                    post_pipe_residual_a_product_q[i] <= '0;
                    post_pipe_residual_b_product_q[i] <= '0;
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            post_shift_valid_q                   <= 1'b0;
            post_shift_last_q                    <= 1'b0;
            post_shift_residual_enable_q         <= 1'b0;
            post_shift_phase_q                   <= '0;
            post_shift_residual_out_zero_point_q <= '0;
            post_shift_ob_base_q                 <= '0;
            post_shift_ob_row_q                  <= '0;
            post_shift_ob_col_q                  <= '0;
            for (int i = 0; i < SA_DIM; i++) begin
                post_shift_twa_data_q[i]           <= '0;
                post_shift_bias_data_q[i]          <= '0;
                post_shift_residual_a_value_q[i]   <= '0;
                post_shift_residual_b_value_q[i]   <= '0;
            end
        end else begin
            post_shift_valid_q                   <= post_pipe_valid_q;
            post_shift_last_q                    <= post_pipe_last_q;
            post_shift_residual_enable_q         <= post_pipe_residual_enable_q;
            post_shift_phase_q                   <= post_pipe_phase_q;
            post_shift_residual_out_zero_point_q <= post_pipe_residual_out_zero_point_q;
            post_shift_ob_base_q                 <= post_pipe_ob_base_q;
            post_shift_ob_row_q                  <= post_pipe_ob_row_q;
            post_shift_ob_col_q                  <= post_pipe_ob_col_q;
            for (int i = 0; i < SA_DIM; i++) begin
                post_shift_twa_data_q[i] <= post_pipe_twa_data_q[i];
                post_shift_bias_data_q[i] <= post_pipe_bias_data_q[i];
                if (post_pipe_residual_enable_q) begin
                    post_shift_residual_a_value_q[i] <= residual_round_shift(
                        post_pipe_residual_a_product_q[i],
                        post_pipe_residual_a_shift_q,
                        post_pipe_residual_out_zero_point_q
                    );
                    post_shift_residual_b_value_q[i] <= residual_round_shift(
                        post_pipe_residual_b_product_q[i],
                        post_pipe_residual_b_shift_q,
                        post_pipe_residual_out_zero_point_q
                    );
                end else begin
                    post_shift_residual_a_value_q[i] <= '0;
                    post_shift_residual_b_value_q[i] <= '0;
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            sa_res_valid     <= 1'b0;
            sa_res_last      <= 1'b0;
            post_result_phase_q <= '0;
            ob_result_base_q <= '0;
            ob_result_row_q  <= '0;
            ob_result_col_q  <= '0;
            for (int i = 0; i < SA_DIM; i++)
                post_requant_data[i] <= '0;
        end else begin
            sa_res_valid     <= post_shift_valid_q;
            sa_res_last      <= post_shift_last_q;
            post_result_phase_q <= post_shift_phase_q;
            ob_result_base_q <= post_shift_ob_base_q;
            ob_result_row_q  <= post_shift_ob_row_q;
            ob_result_col_q  <= post_shift_ob_col_q;
            for (int i = 0; i < SA_DIM; i++) begin
                automatic logic signed [FINAL_SUM_W-1:0] final_value;

                final_value = {{(FINAL_SUM_W-DATA_WIDTH){post_shift_twa_data_q[i][DATA_WIDTH-1]}}, post_shift_twa_data_q[i]};
                if (post_shift_phase_q == P_S) begin
                    final_value = {{(FINAL_SUM_W-DATA_WIDTH){post_shift_twa_data_q[i][DATA_WIDTH-1]}}, post_shift_twa_data_q[i]}
                                + {{(FINAL_SUM_W-BIAS_WIDTH){post_shift_bias_data_q[i][BIAS_WIDTH-1]}}, post_shift_bias_data_q[i]};
                end else if (post_shift_residual_enable_q) begin
                    final_value = {{(FINAL_SUM_W-RESID_RESULT_W){post_shift_residual_a_value_q[i][RESID_RESULT_W-1]}}, post_shift_residual_a_value_q[i]}
                                + {{(FINAL_SUM_W-RESID_RESULT_W){post_shift_residual_b_value_q[i][RESID_RESULT_W-1]}}, post_shift_residual_b_value_q[i]}
                                - {{(FINAL_SUM_W-DATA_WIDTH){post_shift_residual_out_zero_point_q[DATA_WIDTH-1]}}, post_shift_residual_out_zero_point_q};
                end

                post_requant_data[i] <= clamp_to_data_width(final_value);
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset || ctrl_am_start_mat) begin
            ps_completed_rows_q      <= '0;
            ps_replay_row_q          <= '0;
            ps_replay_col_q          <= '0;
            ps_replay_read_row_q     <= '0;
            ps_replay_read_col_q     <= '0;
            ps_replay_read_pending_q <= 1'b0;
        end else begin
            if (sa_res_valid && (post_result_phase_q == P_S) && (ob_result_col_q >= OB_ADDR_W'(SM_LAST_COL)))
                ps_completed_rows_q <= ps_completed_rows_q + 1'b1;

            if (ps_replay_feed_fire) begin
                ps_replay_read_pending_q <= 1'b0;
                ps_replay_row_q          <= ps_replay_next_row;
                ps_replay_col_q          <= ps_replay_next_col;
            end

            if (ps_replay_read_fire) begin
                ps_replay_read_pending_q <= 1'b1;
                ps_replay_read_row_q     <= ps_replay_req_row;
                ps_replay_read_col_q     <= ps_replay_req_col;
            end
        end
    end

    always_comb begin
        if (ctrl_ob_load_valid_q) begin
            for (int i = 0; i < SA_DIM; i++)
                ob_wr_data[i] = ob_prefill_data_q[i];
        end else begin
            for (int i = 0; i < SA_DIM; i++)
                ob_wr_data[i] = post_requant_data[i];
        end
    end

    always_comb begin
        ob_wr_en        = (sa_res_valid && (post_result_phase_q != P_PROJ) && (post_result_phase_q != P_MLP_GEMM1))
                   || ctrl_ob_load_valid_q;
        ob_wr_base_addr = ctrl_ob_load_valid_q ? ob_prefill_base_q : ob_result_base_q;
        ob_wr_row_addr  = ctrl_ob_load_valid_q ? ob_prefill_row_addr_q : ob_result_row_q;
        ob_wr_col_addr  = ctrl_ob_load_valid_q ? ob_prefill_col_addr_q : ob_result_col_q;
    end

    always_comb begin
        if (ps_replay_read_fire) begin
            ob_rd_b_base_addr_sel = agu_wr_ob_base;
            ob_rd_b_row_addr_sel  = OB_ADDR_W'(ps_replay_req_row);
            ob_rd_b_col_addr_sel  = OB_ADDR_W'(ps_replay_req_col);
        end else if ((ctrl_phase_id == P_S) && ps_replay_read_pending_q) begin
            ob_rd_b_base_addr_sel = agu_wr_ob_base;
            ob_rd_b_row_addr_sel  = OB_ADDR_W'(ps_replay_read_row_q);
            ob_rd_b_col_addr_sel  = OB_ADDR_W'(ps_replay_read_col_q);
        end else if (nl_issue_reads_ob_b) begin
            ob_rd_b_base_addr_sel = agu_rd_ob_base_addr;
            ob_rd_b_row_addr_sel  = agu_rd_ob_row_addr;
            ob_rd_b_col_addr_sel  = agu_rd_ob_col_addr;
        end else begin
            ob_rd_b_base_addr_sel = agu_rd_ob_base_addr_b;
            ob_rd_b_row_addr_sel  = OB_ADDR_W'(sa_res_row_addr);
            ob_rd_b_col_addr_sel  = OB_ADDR_W'(sa_res_col_addr);
        end
    end
    assign nl_use_post_src = p_s_direct_active || (!nl_issue_reads_ob_b && nl_post_selected_q);
    always_comb begin
        for (int i = 0; i < SA_DIM; i++) begin
            nl_post_src_data[i] = p_s_direct_active ? post_requant_data[i] : nl_post_data_q[i];
            nl_base_src_data[i] = nl_ln_mode ? fmib_row_rd_data[i] : ob_rd_a_data[i];
            nl_live_src_data[i] = nl_issue_reads_ob_b ? ob_rd_b_data[i] : nl_base_src_data[i];
            nl_src_data[i]      = ps_replay_feed_valid ? ob_rd_b_data[i]
                                : (nl_use_post_src ? nl_post_src_data[i] : nl_live_src_data[i]);
        end
    end

    linearized_bram_dp #(
        .DEPTH          (OB_DEPTH),
        .WIDTH_ELEMENTS (SA_DIM),
        .DATA_WIDTH     (DATA_WIDTH),
        .ADDR_WIDTH     (OB_ADDR_W),
        .ROW_STRIDE     (OB_ROW_STRIDE)
    ) u_sa_ob (
        .clk             (clk),
        .wr_en           (ob_wr_en),
        .base_wr_addr    (ob_wr_base_addr),
        .row_wr_addr     (ob_wr_row_addr),
        .col_wr_addr     (ob_wr_col_addr),
        .wr_data         (ob_wr_data),
        .base_rd_a_addr  (agu_rd_ob_base_addr),
        .row_rd_a_addr   (agu_rd_ob_row_addr),
        .col_rd_a_addr   (agu_rd_ob_col_addr),
        .rd_a_data       (ob_rd_a_data),
        .base_rd_b_addr  (ob_rd_b_base_addr_sel),
        .row_rd_b_addr   (ob_rd_b_row_addr_sel),
        .col_rd_b_addr   (ob_rd_b_col_addr_sel),
        .rd_b_data       (ob_rd_b_data)
    );

    always_comb begin
        if (ctrl_norm_stage_is_mlp) begin
            ln_z_x_sel     = ctrl_ln2_z_x;
            ln_z_y_sel     = ctrl_ln2_z_y;
            ln_n_gamma_sel = ctrl_ln2_n_gamma;
        end else begin
            ln_z_x_sel     = ctrl_ln1_z_x;
            ln_z_y_sel     = ctrl_ln1_z_y;
            ln_n_gamma_sel = ctrl_ln1_n_gamma;
        end
    end

    non_linear_block #(
        .DATA_WIDTH     (DATA_WIDTH),
        .SA_DIM         (SA_DIM),
        .GELU_LUT_LOAD_W(GELU_LUT_LOAD_W),
        .LN_MAX_CHUNKS  (LN_MAX_CHUNKS),
        .LN_CHUNK_CNT_W (LN_CHUNK_CNT_W),
        .SM_VECTOR_DIM  (SM_VECTOR_DIM),
        .SM_ROW_LEN_W   (SM_ROW_LEN_W)
    ) u_nl_block (
        .clk                     (clk),
        .rst_n                   (rst_n),
        .soft_reset              (soft_reset),
        .nl_src_data             (nl_src_data),
        .ctrl_nl_mode            (ctrl_nl_mode),
        .ctrl_nl_valid           (nl_feed_valid),
        .ctrl_nl_direct          (nl_feed_direct),
        .ctrl_nl_row             (nl_feed_row),
        .ctrl_nl_col             (nl_feed_col),
        .ctrl_ln_num_chunks      (ctrl_ln_num_chunks),
        .ctrl_ln_z_x             (ln_z_x_sel),
        .ctrl_ln_z_y             (ln_z_y_sel),
        .ctrl_ln_n_gamma         (ln_n_gamma_sel),
        .ln_param_rd_addr        (ln_param_rd_addr),
        .ln_param_gamma          (ln_param_gamma),
        .ln_param_beta           (ln_param_beta),
        .gelu_lut_wr_en          (gelu_lut_wr_en),
        .gelu_lut_wr_beat_idx    (gelu_lut_wr_beat_idx),
        .gelu_lut_wr_data        (gelu_lut_wr_data),
        .ctrl_am_start_mat       (ctrl_am_start_mat),
        .ctrl_am_use_shift_win   (ctrl_am_use_shift_win),
        .ctrl_am_is_last_row_win (ctrl_am_is_last_row_win),
        .ctrl_am_is_last_col_win (ctrl_am_is_last_col_win),
        .ctrl_softmax_input_scale_m(ctrl_softmax_input_scale_m),
        .ctrl_softmax_input_scale_shift(ctrl_softmax_input_scale_shift),
        .nl_busy                 (nl_busy_from_nlb),
        .nl_out_valid            (nl_out_valid_raw),
        .nl_out_data             (nl_out_data),
        .softmax_stream_active_o (softmax_score_active),
        .softmax_out_valid_o     (softmax_score_out_valid),
        .softmax_out_row_o       (softmax_score_out_row),
        .softmax_out_col_o       (softmax_score_out_col)
    );

    softmax_score_buffer_contract #(
        .DATA_WIDTH    (DATA_WIDTH),
        .SA_DIM        (SA_DIM),
        .AB_ADDR_W     (AB_ADDR_W),
        .AB_ROW_STRIDE (AB_ROW_STRIDE),
        .SM_VECTOR_DIM (SM_VECTOR_DIM),
        .SM_ROW_LEN_W  (SM_ROW_LEN_W)
    ) u_softmax_score_contract (
        .clk                    (clk),
        .rst_n                  (rst_n),
        .soft_reset             (soft_reset),
        .start_mat_i            (ctrl_am_start_mat),
        .phase_id_i             (ctrl_phase_id),
        .base_feed_valid_i      (wt_feed_valid && requant_feed_valid),
        .ctrl_sm_buf_read_a_i   (ctrl_sm_buf_read_a),
        .score_rd_base_default_i(ab_rd_a_base_default),
        .score_rd_col_default_i (ab_rd_a_col_default),
        .sa_a_col_addr_i        (AB_ADDR_W'(sa_a_col_addr)),
        .normal_wr_base_i       (agu_wr_ab_base),
        .normal_wr_row_i        (agu_wr_ab_row),
        .normal_wr_col_i        (agu_wr_ab_col),
        .nl_out_valid_i         (nl_out_valid_raw),
        .score_active_i         (softmax_score_active),
        .score_out_valid_i      (softmax_score_out_valid),
        .score_out_row_i        (softmax_score_out_row),
        .score_out_col_i        (softmax_score_out_col),
        .sa_feed_valid_o        (sa_feed_valid),
        .nl_out_valid_o         (nl_out_valid),
        .ab_wr_en_o             (ab_wr_en),
        .ab_wr_base_o           (ab_wr_base_addr),
        .ab_wr_row_o            (ab_wr_row_addr),
        .ab_wr_col_o            (ab_wr_col_addr),
        .ab_rd_a_base_o         (ab_rd_a_base_addr),
        .ab_rd_a_col_o          (ab_rd_a_col_addr),
        .sm_buf_first_tile_ready_o(sm_buf_first_tile_ready),
        .sm_buf_full_o          (sm_buf_full)
    );

    activation_buffer_compact #(
        .DEPTH          (AB_DEPTH),
        .WIDTH_ELEMENTS (SA_DIM),
        .DATA_WIDTH     (DATA_WIDTH),
        .ADDR_WIDTH     (AB_ADDR_W),
        .C_ROW_STRIDE   (AB_ROW_STRIDE),
        .H_ROW_STRIDE   (AB_H_ROW_STRIDE)
    ) u_act_buf (
        .clk             (clk),
        // Write port: NL block output → AB.
        .wr_en           (ab_wr_en),
        .wr_mode         (MODE_ROW),
        .wr_use_h_layout (ab_wr_use_h_layout),
        .base_wr_addr    (ab_wr_base_addr),
        .row_wr_addr     (ab_wr_row_addr),
        .col_wr_addr     (ab_wr_col_addr),
        .wr_data         (nl_out_data),
        // Read Port A: SA input A.
        .rd_a_mode       (agu_rd_ab_mode_a),
        .rd_a_use_h_layout(ab_rd_a_use_h_layout),
        .base_rd_a_addr  (ab_rd_a_base_addr),
        .row_rd_a_addr   (ab_rd_a_row_addr),
        .col_rd_a_addr   (ab_rd_a_col_addr),
        .rd_a_data       (ab_rd_a_data),
        // Read Port B: SA input B when needed, otherwise host readback.
        .rd_b_mode       (ab_rd_b_mode_sel),
        .rd_b_use_h_layout(ab_rd_b_use_h_layout),
        .base_rd_b_addr  (ab_rd_b_base_addr),
        .row_rd_b_addr   (ab_rd_b_row_addr),
        .col_rd_b_addr   (ab_rd_b_col_addr),
        .rd_b_data       (ab_rd_b_data)
    );

endmodule
