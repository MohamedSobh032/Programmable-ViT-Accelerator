// =============================================================================
// system_top
// -----------------------------------------------------------------------------
// Top-level integration of the ViA² accelerator subsystem on a Zynq-style SoC.
//
//   PS  ── AXI-Lite ──►  axilite_regs ──►  control_register_file
//                              │                    │
//                              ▼                    ▼
//                        start / soft_rst        cfg_*   ── via_top  ──► AGU/PE
//                              │                                          ▲
//                              │  STEP_SEL write snoop                    │
//                              ▼                                          │
//                         DMA dispatcher ──► mem_controller ──► AXI4 HP   │
//                                                  │                      │
//                                                  ▼                      │
//                                          buffer_subsystem ──────────────┘
//
// PS programming sequence (typical):
//   1) Program M/C/head dims, requant, GELU q-scale, LN params.
//   2) Program cfg_dram_addr_* (per-phase DRAM bases).
//   3) Write CTRL[0]=START to launch the compute pipeline.
//      The controller handles all DMA orchestration autonomously
//      (FMIB preload, WT+BIAS loads, LN params, final writeback).
//   4) Poll STATUS.busy or wait for IRQ.
//
// AB read-back base: driven by agu_rd_ab_out_base inside via_top.
// The MWU writeback always reads from that fixed slot.
// =============================================================================

module system_top #(
    // ── Datapath ────────────────────────────────────────────────────────────
    parameter int DATA_WIDTH      = 8,
    parameter int ACC_WIDTH       = 32,
    parameter int DIM_WIDTH       = 16,
    parameter int BIAS_WIDTH      = 32,
    parameter int SA_DIM          = 16,

    // ── Maximum runtime shape envelope (bench formulas mirrored here) ─────
    parameter int M_MAX           = 49,
    parameter int C_MAX           = 768,
    parameter int C_MLP_MAX       = 3072,
    parameter int SM_VECTOR_DIM   = M_MAX,

    parameter int C_CHUNKS_MAX    = (C_MAX + SA_DIM - 1) / SA_DIM,
    parameter int C_MLP_CHUNKS_MAX = (C_MLP_MAX + SA_DIM - 1) / SA_DIM,
    parameter int M_TILES_MAX     = (M_MAX + SA_DIM - 1) / SA_DIM,
    parameter int RPB_ROW_STRIDE  = ((SM_VECTOR_DIM + SA_DIM - 1) / SA_DIM) * SA_DIM,
    parameter int RPB_ROW_WORDS   = RPB_ROW_STRIDE / SA_DIM,
    parameter int RPB_HEAD_WORDS  = SM_VECTOR_DIM * RPB_ROW_WORDS,
    parameter int REQUANT_CHANNELS = C_MLP_MAX,

    // ── via_top BRAM depths (must match processing_core) ────────────────────
    parameter int FMIB_DEPTH      = M_TILES_MAX * SA_DIM * C_CHUNKS_MAX,
    parameter int WT_DEPTH        = 2 * C_MLP_MAX,
    parameter int BIAS_DEPTH      = (C_MLP_CHUNKS_MAX > RPB_HEAD_WORDS) ? C_MLP_CHUNKS_MAX : RPB_HEAD_WORDS,
    parameter int OB_DEPTH        = M_MAX * C_CHUNKS_MAX,
    parameter int AB_C_SLOT_WORDS = M_MAX * C_CHUNKS_MAX,
    parameter int AB_H_SLOT_WORDS = M_MAX * C_MLP_CHUNKS_MAX,
    parameter int AB_DEPTH        = AB_H_SLOT_WORDS + AB_C_SLOT_WORDS,

    // ── Memory map (forwarded to via_top) ────────────────────────────────
    // (declared here so address-width formulas below can use ROW_STRIDE)
    parameter int FMIB_ROW_STRIDE = C_MAX,
    parameter int WT_ROW_STRIDE   = SA_DIM,
    parameter int BIAS_ROW_STRIDE = RPB_ROW_STRIDE,
    parameter int OB_ROW_STRIDE   = C_MAX,
    parameter int AB_ROW_STRIDE   = C_MAX,
    parameter int AB_H_ROW_STRIDE = C_MLP_MAX,

    // Bias ports carry element-space coordinates; the active cache converts
    // them to a smaller physical word address internally.
    parameter int BIAS_COORD_W    = (C_MLP_MAX > BIAS_ROW_STRIDE)
                                  ? ((C_MLP_MAX > 1) ? $clog2(C_MLP_MAX) : 1)
                                  : ((BIAS_ROW_STRIDE > 1) ? $clog2(BIAS_ROW_STRIDE) : 1),
    parameter int FMIB_ADDR_W     = $clog2(FMIB_DEPTH),
    parameter int WT_ADDR_W       = $clog2(WT_DEPTH),
    parameter int BIAS_ADDR_W     = BIAS_COORD_W,
    parameter int OB_ADDR_W       = $clog2(OB_DEPTH),
    parameter int AB_ADDR_W       = $clog2(AB_DEPTH),

    // ── LN / SoftMax shape ──────────────────────────────────────────────────
    parameter int LN_MAX_CHUNKS   = C_MAX / SA_DIM,
    parameter int LN_PARAM_DEPTH  = 1024,
    parameter int LN_CHUNK_CNT_W  = $clog2(LN_MAX_CHUNKS + 1),
    parameter int LN_PARAM_ADDR_W = (LN_MAX_CHUNKS > 1) ? $clog2(LN_MAX_CHUNKS) : 1,
    parameter int LN_PARAM_ROW_W  = SA_DIM * (DATA_WIDTH + 16),
    parameter int SM_ROW_LEN_W    = $clog2(SM_VECTOR_DIM + 1),

    // ── AXI ─────────────────────────────────────────────────────────────────
    parameter int AXI_LITE_ADDR_W = 8,        // 256 B  / 64 regs
    parameter int AXI_LITE_DATA_W = 32,
    parameter int AXI_DATA_W      = 64,
    parameter int AXI_ADDR_W      = 32,
    parameter int BUF_ADDR_W      = 12,
    // Max DMA burst length (ARLEN/AWLEN). Default 255 (AXI4 256-beat).
    // Override to 15 when the downstream slave is AXI3 (e.g. Z-7000 PS7 HP).
    parameter int MAX_BURST_LEN   = 255,

    parameter int CFG_ADDR_W      = AXI_LITE_ADDR_W,
    parameter int CFG_DATA_W      = AXI_LITE_DATA_W,

    // ── Memory map (forwarded to via_top) ────────────────────────────────
    parameter int FMIB_X_BASE     = 0,
    parameter int BIAS_Q_BASE     = 0,
    parameter int BIAS_K_BASE     = C_CHUNKS_MAX,
    parameter int BIAS_V_BASE     = 2 * C_CHUNKS_MAX,
    parameter int BIAS_PROJ_BASE  = 3 * C_CHUNKS_MAX,
    parameter int BIAS_M1_BASE    = 4 * C_CHUNKS_MAX,
    parameter int BIAS_M2_BASE    = 4 * C_CHUNKS_MAX + C_MLP_CHUNKS_MAX,
    parameter int BIAS_RPB_BASE   = 1 << $clog2(4 * C_CHUNKS_MAX + C_MLP_CHUNKS_MAX),
    parameter int OB_ATTN_BASE    = 0,
    parameter int OB_BASE         = 0,
    parameter int AB_Q_BASE       = 0,
    parameter int AB_K_BASE       = AB_C_SLOT_WORDS,
    parameter int AB_V_BASE       = 2 * AB_C_SLOT_WORDS,
    parameter int AB_S_BASE       = 3 * AB_C_SLOT_WORDS,
    parameter int AB_Z_BASE       = AB_H_SLOT_WORDS,
    parameter int AB_N1_BASE      = AB_H_SLOT_WORDS,
    parameter int AB_H_BASE       = AB_Q_BASE,
    parameter int AB_OUT_BASE     = AB_H_SLOT_WORDS
) (
    input  logic                          clk,
    input  logic                          rst_n,

    // ── AXI4-Lite slave (control plane) ────────────────────────────────────
    input  logic [AXI_LITE_ADDR_W-1:0]    s_axi_awaddr,
    input  logic                          s_axi_awvalid,
    output logic                          s_axi_awready,
    input  logic [AXI_LITE_DATA_W-1:0]    s_axi_wdata,
    input  logic [3:0]                    s_axi_wstrb,
    input  logic                          s_axi_wvalid,
    output logic                          s_axi_wready,
    output logic [1:0]                    s_axi_bresp,
    output logic                          s_axi_bvalid,
    input  logic                          s_axi_bready,
    input  logic [AXI_LITE_ADDR_W-1:0]    s_axi_araddr,
    input  logic                          s_axi_arvalid,
    output logic                          s_axi_arready,
    output logic [AXI_LITE_DATA_W-1:0]    s_axi_rdata,
    output logic [1:0]                    s_axi_rresp,
    output logic                          s_axi_rvalid,
    input  logic                          s_axi_rready,

    // ── AXI4 master (MRU read) ─────────────────────────────────────────────
    output logic [AXI_ADDR_W-1:0]         m_axi_mru_araddr,
    output logic [7:0]                    m_axi_mru_arlen,
    output logic [2:0]                    m_axi_mru_arsize,
    output logic [1:0]                    m_axi_mru_arburst,
    output logic                          m_axi_mru_arvalid,
    input  logic                          m_axi_mru_arready,
    input  logic [AXI_DATA_W-1:0]         m_axi_mru_rdata,
    input  logic [1:0]                    m_axi_mru_rresp,
    input  logic                          m_axi_mru_rvalid,
    input  logic                          m_axi_mru_rlast,
    output logic                          m_axi_mru_rready,

    // ── AXI4 master (MWU write) ────────────────────────────────────────────
    output logic [AXI_ADDR_W-1:0]         m_axi_mwu_awaddr,
    output logic [7:0]                    m_axi_mwu_awlen,
    output logic [2:0]                    m_axi_mwu_awsize,
    output logic [1:0]                    m_axi_mwu_awburst,
    output logic                          m_axi_mwu_awvalid,
    input  logic                          m_axi_mwu_awready,
    output logic [AXI_DATA_W-1:0]         m_axi_mwu_wdata,
    output logic [AXI_DATA_W/8-1:0]       m_axi_mwu_wstrb,
    output logic                          m_axi_mwu_wvalid,
    output logic                          m_axi_mwu_wlast,
    input  logic                          m_axi_mwu_wready,
    input  logic [1:0]                    m_axi_mwu_bresp,
    input  logic                          m_axi_mwu_bvalid,
    output logic                          m_axi_mwu_bready,

    // ── Level-sensitive interrupt to PS ────────────────────────────────────
    output logic                          irq
);



    // =========================================================================
    // ── Internal nets ───────────────────────────────────────────────────────
    // =========================================================================

    // axilite_regs ↔ control_register_file
    logic                       cfg_wr_en;
    logic [CFG_ADDR_W-1:0]      cfg_wr_addr;
    logic [CFG_DATA_W-1:0]      cfg_wr_data;
    logic [CFG_ADDR_W-1:0]      cfg_rd_addr;
    logic [CFG_DATA_W-1:0]      cfg_rd_data;

    // axilite_regs ↔ via_top / mem_controller
    logic                       start_pulse;
    logic                       soft_reset;
    logic                       acc_busy;
    logic                       acc_done;
    logic [3:0]                 dma_err;
    logic                       rst_n_cfg;
    logic                       rst_n_mem;
    logic                       rst_n_buf;
    logic                       rst_n_accel;
    logic                       soft_reset_cfg;
    logic                       soft_reset_mem;
    logic                       soft_reset_buf;
    logic                       soft_reset_accel;

    // CRF outputs
    logic [DIM_WIDTH-1:0]       cfg_m_dim;
    logic [DIM_WIDTH-1:0]       cfg_c_dim;
    logic [DIM_WIDTH-1:0]       cfg_c_mlp_dim;
    logic [DIM_WIDTH-1:0]       cfg_num_heads;
    logic [DIM_WIDTH-1:0]       cfg_head_dim;
    logic                       cfg_use_relu;
    logic                       cfg_residual_enable [0:1];
    logic signed [31:0]         cfg_residual_a_multiplier [0:1];
    logic [7:0]                 cfg_residual_a_shift [0:1];
    logic signed [DATA_WIDTH-1:0] cfg_residual_a_zero_point [0:1];
    logic signed [31:0]         cfg_residual_b_multiplier [0:1];
    logic [7:0]                 cfg_residual_b_shift [0:1];
    logic signed [DATA_WIDTH-1:0] cfg_residual_b_zero_point [0:1];
    logic signed [DATA_WIDTH-1:0] cfg_residual_out_zero_point [0:1];
    logic [31:0]                cfg_dram_addr_act;
    logic [31:0]                cfg_dram_addr_weight;
    logic [31:0]                cfg_dram_addr_bias;
    logic [31:0]                cfg_dram_addr_out;
    logic [31:0]                cfg_dram_requant;
    logic [6:0]                 cfg_ln_num_chunks_raw;
    logic [LN_CHUNK_CNT_W-1:0]  cfg_ln_num_chunks;
    logic signed [7:0]          cfg_ln1_z_x;
    logic signed [7:0]          cfg_ln1_z_y;
    logic        [4:0]          cfg_ln1_n_gamma;
    logic signed [7:0]          cfg_ln2_z_x;
    logic signed [7:0]          cfg_ln2_z_y;
    logic        [4:0]          cfg_ln2_n_gamma;
    logic                       cfg_am_use_shift_win;
    logic                       cfg_am_is_last_row_win;
    logic                       cfg_am_is_last_col_win;
    logic signed [31:0]         cfg_softmax_input_scale_m;
    logic signed [7:0]          cfg_softmax_input_scale_shift;
    logic                       cfg_new_block;

    // Per-phase DRAM bases (CRF words 25..37)
    logic [31:0]                cfg_dram_wt_q;
    logic [31:0]                cfg_dram_wt_k;
    logic [31:0]                cfg_dram_wt_v;
    logic [31:0]                cfg_dram_wt_proj;
    logic [31:0]                cfg_dram_wt_m1;
    logic [31:0]                cfg_dram_wt_m2;
    logic [31:0]                cfg_dram_bias_q;
    logic [31:0]                cfg_dram_bias_k;
    logic [31:0]                cfg_dram_bias_v;
    logic [31:0]                cfg_dram_bias_proj;
    logic [31:0]                cfg_dram_bias_m1;
    localparam int REQUANT_SLOT_DEPTH = SA_DIM;
    localparam int REQUANT_PARAM_ADDR_W = (REQUANT_SLOT_DEPTH > 1) ? $clog2(REQUANT_SLOT_DEPTH) : 1;
    localparam int REQUANT_ROW_W = SA_DIM * (32 + 8 + DATA_WIDTH + 1);
    logic [31:0]                cfg_dram_bias_m2;
    logic [31:0]                cfg_dram_bias_rpb;
    logic [31:0]                cfg_dram_ln_norm1;
    logic [31:0]                cfg_dram_ln_norm2;
    logic [31:0]                cfg_dram_gelu_lut;

    // mem_controller ↔ buffer_subsystem
    logic                       buf_act_a_wr_en;
    logic [AXI_DATA_W-1:0]      buf_act_a_wr_data;
    logic                       buf_wt_a_wr_en;
    logic [AXI_DATA_W-1:0]      buf_wt_a_wr_data;
    logic                       buf_bias_a_wr_en;
    logic [AXI_DATA_W-1:0]      buf_bias_a_wr_data;
    logic [BUF_ADDR_W-1:0]      mwu_beat_idx;
    logic                       mwu_rd_advance;
    logic                       mwu_rd_rewind;
    logic [AXI_DATA_W-1:0]      buf_out_b_rd_data;

    // buffer_subsystem ↔ via_top (preload ports)
    logic                                 fmib_wr_en;
    logic [FMIB_ADDR_W-1:0]               fmib_wr_row_addr;
    logic [FMIB_ADDR_W-1:0]               fmib_wr_col_addr;
    logic signed [DATA_WIDTH-1:0]         fmib_wr_data [SA_DIM];

    logic                                 wt_wr_en;
    logic [WT_ADDR_W-1:0]                 wt_wr_row_addr;
    logic [WT_ADDR_W-1:0]                 wt_wr_col_addr;
    logic signed [DATA_WIDTH-1:0]         wt_wr_data [SA_DIM];

    logic                                 bias_wr_en;
    logic [BIAS_ADDR_W-1:0]               bias_wr_row_addr;
    logic [BIAS_ADDR_W-1:0]               bias_wr_col_addr;
    logic signed [BIAS_WIDTH-1:0]         bias_wr_data [SA_DIM];

    logic                                 ln_param_wr_en;
    logic [LN_PARAM_ADDR_W-1:0]           ln_param_wr_addr;
    logic [LN_PARAM_ROW_W-1:0]            ln_param_wr_data;
    logic                                 requant_param_wr_en;
    logic                                 requant_param_wr_slot;
    logic [REQUANT_PARAM_ADDR_W-1:0]      requant_param_wr_addr;
    logic [REQUANT_ROW_W-1:0]             requant_param_wr_data;
    logic                                 gelu_lut_wr_en;
    logic [DATA_WIDTH-1:0]                gelu_lut_wr_beat_idx;
    logic [AXI_DATA_W-1:0]                gelu_lut_wr_data;

    // AB read-back: buffer_subsystem drives row/col, via_top returns data
    logic [AB_ADDR_W-1:0]                 ab_rd_row;
    logic [AB_ADDR_W-1:0]                 ab_rd_col;
    logic signed [DATA_WIDTH-1:0]         ab_rd_data [SA_DIM];

    // mem_controller strap
    logic                       unpack_start;
    logic                       pack_start;
    logic [2:0]                 unpack_type;
    logic                       xfer_start;
    logic [2:0]                 xfer_type;
    logic [AXI_ADDR_W-1:0]      xfer_addr;
    logic [BUF_ADDR_W-1:0]      xfer_len;
    logic                       xfer_done;
    logic                       xfer_busy;

    // controller-driven DMA strap (forwarded from via_top during a run)
    logic                       via_xfer_start;
    logic [2:0]                 via_xfer_type;
    logic [AXI_ADDR_W-1:0]      via_xfer_addr;
    logic [BUF_ADDR_W-1:0]      via_xfer_len;
    logic [3:0]                 via_xfer_mem_phase;
    logic [DIM_WIDTH-1:0]       via_xfer_wt_tile_col;
    logic [DIM_WIDTH-1:0]       via_xfer_requant_row_base;
    logic                       via_xfer_requant_wr_slot;
    logic [DIM_WIDTH-1:0]       via_active_head_id;

    // =========================================================================
    // ── Reset structure ─────────────────────────────────────────────────────
    // =========================================================================
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rst_n_cfg        <= 1'b0;
            rst_n_mem        <= 1'b0;
            rst_n_buf        <= 1'b0;
            rst_n_accel      <= 1'b0;
            soft_reset_cfg   <= 1'b0;
            soft_reset_mem   <= 1'b0;
            soft_reset_buf   <= 1'b0;
            soft_reset_accel <= 1'b0;
        end else begin
            rst_n_cfg        <= 1'b1;
            rst_n_mem        <= 1'b1;
            rst_n_buf        <= 1'b1;
            rst_n_accel      <= 1'b1;
            soft_reset_cfg   <= soft_reset;
            soft_reset_mem   <= soft_reset;
            soft_reset_buf   <= soft_reset;
            soft_reset_accel <= soft_reset;
        end
    end

    // CRF stores num_chunks as 7-bit; via_top expects LN_CHUNK_CNT_W bits.
    assign cfg_ln_num_chunks = LN_CHUNK_CNT_W'(cfg_ln_num_chunks_raw);

    // =========================================================================
    // ── DMA strap — controller-driven only ──────────────────────────────────
    // -------------------------------------------------------------------------
    // All DMA orchestration is handled autonomously by controller_core's
    // Memory FSM (inside via_top).  The dram_address_handler computes
    // xfer_addr and xfer_len from the current phase and per-phase CRF bases.
    // =========================================================================
    assign xfer_start = via_xfer_start;
    assign xfer_type  = via_xfer_type;
    assign xfer_len   = via_xfer_len;
    assign xfer_addr  = via_xfer_addr;

    // =========================================================================
    // ── Aggregate "busy" / "done" reported to PS via STATUS register ────────
    // -------------------------------------------------------------------------
    // BUSY = compute pipeline busy OR DMA in flight.
    // DONE = compute pipeline done pulse (DMA completion is observable via
    //        BUSY going low; one-shot DONE for IRQ purposes follows acc_done).
    // =========================================================================
    logic agg_busy;
    assign agg_busy = acc_busy | xfer_busy;

    // =========================================================================
    // ── axilite_regs ────────────────────────────────────────────────────────
    // =========================================================================
    axilite_regs #(
        .ADDR_WIDTH (AXI_LITE_ADDR_W),
        .DATA_WIDTH (AXI_LITE_DATA_W)
    ) u_axilite_regs (
        .s_axi_aclk     (clk),
        .s_axi_aresetn  (rst_n),
        .s_axi_awaddr   (s_axi_awaddr),
        .s_axi_awvalid  (s_axi_awvalid),
        .s_axi_awready  (s_axi_awready),
        .s_axi_wdata    (s_axi_wdata),
        .s_axi_wstrb    (s_axi_wstrb),
        .s_axi_wvalid   (s_axi_wvalid),
        .s_axi_wready   (s_axi_wready),
        .s_axi_bresp    (s_axi_bresp),
        .s_axi_bvalid   (s_axi_bvalid),
        .s_axi_bready   (s_axi_bready),
        .s_axi_araddr   (s_axi_araddr),
        .s_axi_arvalid  (s_axi_arvalid),
        .s_axi_arready  (s_axi_arready),
        .s_axi_rdata    (s_axi_rdata),
        .s_axi_rresp    (s_axi_rresp),
        .s_axi_rvalid   (s_axi_rvalid),
        .s_axi_rready   (s_axi_rready),

        .cfg_wr_en      (cfg_wr_en),
        .cfg_wr_addr    (cfg_wr_addr),
        .cfg_wr_data    (cfg_wr_data),
        .cfg_rd_addr    (cfg_rd_addr),
        .cfg_rd_data    (cfg_rd_data),

        .start_pulse    (start_pulse),
        .soft_reset     (soft_reset),
        .busy           (agg_busy),
        .done           (acc_done),
        .err_in         (dma_err),
        .irq            (irq)
    );

    // =========================================================================
    // ── control_register_file ───────────────────────────────────────────────
    // =========================================================================
    control_register_file #(
        .DIM_WIDTH        (DIM_WIDTH),
        .REQUANT_CHANNELS (REQUANT_CHANNELS),
        .CFG_ADDR_W       (CFG_ADDR_W),
        .CFG_DATA_W       (CFG_DATA_W)
    ) u_crf (
        .clk                    (clk),
        .rst_n                  (rst_n_cfg),
        .soft_reset             (soft_reset_cfg),

        .cfg_wr_en              (cfg_wr_en),
        .cfg_wr_addr            (cfg_wr_addr),
        .cfg_wr_data            (cfg_wr_data),
        .cfg_rd_addr            (cfg_rd_addr),
        .cfg_rd_data            (cfg_rd_data),

        .cfg_m_dim              (cfg_m_dim),
        .cfg_c_dim              (cfg_c_dim),
        .cfg_c_mlp_dim          (cfg_c_mlp_dim),
        .cfg_num_heads          (cfg_num_heads),
        .cfg_head_dim           (cfg_head_dim),
        .cfg_use_relu           (cfg_use_relu),
        .cfg_residual_enable    (cfg_residual_enable),
        .cfg_residual_a_multiplier(cfg_residual_a_multiplier),
        .cfg_residual_a_shift   (cfg_residual_a_shift),
        .cfg_residual_a_zero_point(cfg_residual_a_zero_point),
        .cfg_residual_b_multiplier(cfg_residual_b_multiplier),
        .cfg_residual_b_shift   (cfg_residual_b_shift),
        .cfg_residual_b_zero_point(cfg_residual_b_zero_point),
        .cfg_residual_out_zero_point(cfg_residual_out_zero_point),
        .cfg_dram_addr_act      (cfg_dram_addr_act),
        .cfg_dram_addr_weight   (cfg_dram_addr_weight),
        .cfg_dram_addr_bias     (cfg_dram_addr_bias),
        .cfg_dram_addr_out      (cfg_dram_addr_out),
        .cfg_dram_requant       (cfg_dram_requant),
        .cfg_ln_num_chunks      (cfg_ln_num_chunks_raw),
        .cfg_ln1_z_x            (cfg_ln1_z_x),
        .cfg_ln1_z_y            (cfg_ln1_z_y),
        .cfg_ln1_n_gamma        (cfg_ln1_n_gamma),
        .cfg_ln2_z_x            (cfg_ln2_z_x),
        .cfg_ln2_z_y            (cfg_ln2_z_y),
        .cfg_ln2_n_gamma        (cfg_ln2_n_gamma),
        .cfg_am_use_shift_win   (cfg_am_use_shift_win),
        .cfg_am_is_last_row_win (cfg_am_is_last_row_win),
        .cfg_am_is_last_col_win (cfg_am_is_last_col_win),
        .cfg_softmax_input_scale_m(cfg_softmax_input_scale_m),
        .cfg_softmax_input_scale_shift(cfg_softmax_input_scale_shift),
        .cfg_new_block          (cfg_new_block),
        .cfg_dram_wt_q          (cfg_dram_wt_q),
        .cfg_dram_wt_k          (cfg_dram_wt_k),
        .cfg_dram_wt_v          (cfg_dram_wt_v),
        .cfg_dram_wt_proj       (cfg_dram_wt_proj),
        .cfg_dram_wt_m1         (cfg_dram_wt_m1),
        .cfg_dram_wt_m2         (cfg_dram_wt_m2),
        .cfg_dram_bias_q        (cfg_dram_bias_q),
        .cfg_dram_bias_k        (cfg_dram_bias_k),
        .cfg_dram_bias_v        (cfg_dram_bias_v),
        .cfg_dram_bias_proj     (cfg_dram_bias_proj),
        .cfg_dram_bias_m1       (cfg_dram_bias_m1),
        .cfg_dram_bias_m2       (cfg_dram_bias_m2),
        .cfg_dram_bias_rpb      (cfg_dram_bias_rpb),
        .cfg_dram_ln_norm1      (cfg_dram_ln_norm1),
        .cfg_dram_ln_norm2      (cfg_dram_ln_norm2),
        .cfg_dram_gelu_lut      (cfg_dram_gelu_lut)
    );

    // =========================================================================
    // ── mem_controller ──────────────────────────────────────────────────────
    // =========================================================================
    mem_controller #(
        .AXI_DATA_W (AXI_DATA_W),
        .AXI_ADDR_W (AXI_ADDR_W),
        .BUF_ADDR_W (BUF_ADDR_W),
        .MAX_BURST_LEN (MAX_BURST_LEN)
    ) u_mem_controller (
        .clk    (clk),
        .rst_n  (rst_n_mem),
        .soft_reset(soft_reset_mem),

        .xfer_start (xfer_start),
        .xfer_type  (xfer_type),
        .xfer_addr  (xfer_addr),
        .xfer_len   (xfer_len),
        .xfer_done  (xfer_done),
        .xfer_busy  (xfer_busy),
        .xfer_err   (dma_err),

        // MRU AXI4
        .mru_m_axi_araddr   (m_axi_mru_araddr),
        .mru_m_axi_arlen    (m_axi_mru_arlen),
        .mru_m_axi_arsize   (m_axi_mru_arsize),
        .mru_m_axi_arburst  (m_axi_mru_arburst),
        .mru_m_axi_arvalid  (m_axi_mru_arvalid),
        .mru_m_axi_arready  (m_axi_mru_arready),
        .mru_m_axi_rdata    (m_axi_mru_rdata),
        .mru_m_axi_rresp    (m_axi_mru_rresp),
        .mru_m_axi_rvalid   (m_axi_mru_rvalid),
        .mru_m_axi_rlast    (m_axi_mru_rlast),
        .mru_m_axi_rready   (m_axi_mru_rready),

        // MWU AXI4
        .mwu_m_axi_awaddr   (m_axi_mwu_awaddr),
        .mwu_m_axi_awlen    (m_axi_mwu_awlen),
        .mwu_m_axi_awsize   (m_axi_mwu_awsize),
        .mwu_m_axi_awburst  (m_axi_mwu_awburst),
        .mwu_m_axi_awvalid  (m_axi_mwu_awvalid),
        .mwu_m_axi_awready  (m_axi_mwu_awready),
        .mwu_m_axi_wdata    (m_axi_mwu_wdata),
        .mwu_m_axi_wstrb    (m_axi_mwu_wstrb),
        .mwu_m_axi_wvalid   (m_axi_mwu_wvalid),
        .mwu_m_axi_wlast    (m_axi_mwu_wlast),
        .mwu_m_axi_wready   (m_axi_mwu_wready),
        .mwu_m_axi_bresp    (m_axi_mwu_bresp),
        .mwu_m_axi_bvalid   (m_axi_mwu_bvalid),
        .mwu_m_axi_bready   (m_axi_mwu_bready),

        // → buffer_subsystem (DMA write fanout)
        .buf_act_a_wr_en   (buf_act_a_wr_en),
        .buf_act_a_wr_data (buf_act_a_wr_data),
        .buf_wt_a_wr_en    (buf_wt_a_wr_en),
        .buf_wt_a_wr_data  (buf_wt_a_wr_data),
        .buf_bias_a_wr_en  (buf_bias_a_wr_en),
        .buf_bias_a_wr_data(buf_bias_a_wr_data),

        // ← buffer_subsystem (MWU read-back path)
        .mwu_beat_idx      (mwu_beat_idx),
        .mwu_rd_advance    (mwu_rd_advance),
        .mwu_rd_rewind     (mwu_rd_rewind),
        .buf_out_b_rd_data (buf_out_b_rd_data),

        // straps
        .unpack_start (unpack_start),
        .pack_start   (pack_start),
        .unpack_type  (unpack_type)
    );

    // =========================================================================
    // ── buffer_subsystem ────────────────────────────────────────────────────
    // =========================================================================
    buffer_subsystem #(
        .SA_DIM          (SA_DIM),
        .DATA_WIDTH      (DATA_WIDTH),
        .BIAS_WIDTH      (BIAS_WIDTH),
        .AXI_DATA_W      (AXI_DATA_W),
        .BUF_ADDR_W      (BUF_ADDR_W),
        .FMIB_DEPTH      (FMIB_DEPTH),
        .WT_DEPTH        (WT_DEPTH),
        .BIAS_DEPTH      (BIAS_DEPTH),
        .AB_DEPTH        (AB_DEPTH),
        .FMIB_ADDR_W     (FMIB_ADDR_W),
        .WT_ADDR_W       (WT_ADDR_W),
        .BIAS_ADDR_W     (BIAS_ADDR_W),
        .AB_ADDR_W       (AB_ADDR_W),
        .LN_MAX_CHUNKS   (LN_MAX_CHUNKS),
        .REQUANT_CHANNELS(REQUANT_CHANNELS),
        .DIM_W           (DIM_WIDTH),
        .SM_VECTOR_DIM   (SM_VECTOR_DIM)
    ) u_buffer_subsystem (
        .clk        (clk),
        .rst_n      (rst_n_buf),
        .soft_reset (soft_reset_buf),

        .cfg_m_dim  (cfg_m_dim),
        .cfg_c_dim  (cfg_c_dim),
        .cfg_c_mlp_dim (cfg_c_mlp_dim),

        .unpack_start (unpack_start),
        .pack_start   (pack_start),
        .unpack_type  (unpack_type),
        .unpack_target_phase (via_xfer_mem_phase),
        .unpack_wt_tile_col (via_xfer_wt_tile_col),
        .unpack_requant_slot (via_xfer_requant_wr_slot),

        // From mem_controller (DMA write fanout)
        .buf_act_a_wr_en   (buf_act_a_wr_en),
        .buf_act_a_wr_data (buf_act_a_wr_data),
        .buf_wt_a_wr_en    (buf_wt_a_wr_en),
        .buf_wt_a_wr_data  (buf_wt_a_wr_data),
        .buf_bias_a_wr_en  (buf_bias_a_wr_en),
        .buf_bias_a_wr_data(buf_bias_a_wr_data),

        // To mem_controller (MWU read-back)
        .mwu_beat_idx      (mwu_beat_idx),
        .mwu_rd_advance    (mwu_rd_advance),
        .mwu_rd_rewind     (mwu_rd_rewind),
        .buf_out_b_rd_data (buf_out_b_rd_data),

        // To via_top (preload write ports)
        .fmib_wr_en        (fmib_wr_en),
        .fmib_wr_row_addr  (fmib_wr_row_addr),
        .fmib_wr_col_addr  (fmib_wr_col_addr),
        .fmib_wr_data      (fmib_wr_data),

        .wt_wr_en          (wt_wr_en),
        .wt_wr_row_addr    (wt_wr_row_addr),
        .wt_wr_col_addr    (wt_wr_col_addr),
        .wt_wr_data        (wt_wr_data),

        .bias_wr_en        (bias_wr_en),
        .bias_wr_row_addr  (bias_wr_row_addr),
        .bias_wr_col_addr  (bias_wr_col_addr),
        .bias_wr_data      (bias_wr_data),

        // AB read-back addressing (data comes back via via_top)
        .ab_rd_row_c       (ab_rd_row),
        .ab_rd_col_c       (ab_rd_col),
        .ab_out_data       (ab_rd_data),

        // LN parameter assembly
        .ln_param_wr_en    (ln_param_wr_en),
        .ln_param_wr_addr  (ln_param_wr_addr),
        .ln_param_wr_data  (ln_param_wr_data),

        .requant_param_wr_en   (requant_param_wr_en),
        .requant_param_wr_slot (requant_param_wr_slot),
        .requant_param_wr_addr (requant_param_wr_addr),
        .requant_param_wr_data (requant_param_wr_data),
        .gelu_lut_wr_en        (gelu_lut_wr_en),
        .gelu_lut_wr_beat_idx  (gelu_lut_wr_beat_idx),
        .gelu_lut_wr_data      (gelu_lut_wr_data),

        .unpack_busy       (),
        .pack_busy         ()
    );

    // =========================================================================
    // ── via_top (accelerator) ───────────────────────────────────────────────
    // -------------------------------------------------------------------------
    // Configuration is supplied directly from the system_top CRF as unpacked
    // cfg_* signals. via_top no longer instantiates its own CRF.
    // =========================================================================
    via_top #(
        .DATA_WIDTH      (DATA_WIDTH),
        .ACC_WIDTH       (ACC_WIDTH),
        .DIM_WIDTH       (DIM_WIDTH),
        .BIAS_WIDTH      (BIAS_WIDTH),
        .REQUANT_CHANNELS(REQUANT_CHANNELS),
        .SA_DIM          (SA_DIM),
        .LN_MAX_CHUNKS   (LN_MAX_CHUNKS),
        .LN_PARAM_DEPTH  (LN_PARAM_DEPTH),
        .LN_CHUNK_CNT_W  (LN_CHUNK_CNT_W),
        .SM_VECTOR_DIM   (SM_VECTOR_DIM),
        .SM_ROW_LEN_W    (SM_ROW_LEN_W),
        .FMIB_DEPTH      (FMIB_DEPTH),
        .WT_DEPTH        (WT_DEPTH),
        .BIAS_DEPTH      (BIAS_DEPTH),
        .OB_DEPTH        (OB_DEPTH),
        .AB_DEPTH        (AB_DEPTH),
        .FMIB_ADDR_W     (FMIB_ADDR_W),
        .WT_ADDR_W       (WT_ADDR_W),
        .BIAS_ADDR_W     (BIAS_ADDR_W),
        .OB_ADDR_W       (OB_ADDR_W),
        .AB_ADDR_W       (AB_ADDR_W),
        .AB_C_SLOT_WORDS (AB_C_SLOT_WORDS),
        .AB_H_SLOT_WORDS (AB_H_SLOT_WORDS),
        .FMIB_ROW_STRIDE (FMIB_ROW_STRIDE),
        .WT_ROW_STRIDE   (WT_ROW_STRIDE),
        .BIAS_ROW_STRIDE (BIAS_ROW_STRIDE),
        .OB_ROW_STRIDE   (OB_ROW_STRIDE),
        .AB_ROW_STRIDE   (AB_ROW_STRIDE),
        .AB_H_ROW_STRIDE (AB_H_ROW_STRIDE),
        .FMIB_X_BASE     (FMIB_X_BASE),
        .BIAS_Q_BASE     (BIAS_Q_BASE),
        .BIAS_K_BASE     (BIAS_K_BASE),
        .BIAS_V_BASE     (BIAS_V_BASE),
        .BIAS_PROJ_BASE  (BIAS_PROJ_BASE),
        .BIAS_M1_BASE    (BIAS_M1_BASE),
        .BIAS_M2_BASE    (BIAS_M2_BASE),
        .BIAS_RPB_BASE   (BIAS_RPB_BASE),
        .OB_BASE         (OB_BASE),
        .OB_ATTN_BASE    (OB_ATTN_BASE),
        .AB_Q_BASE       (AB_Q_BASE),
        .AB_K_BASE       (AB_K_BASE),
        .AB_V_BASE       (AB_V_BASE),
        .AB_S_BASE       (AB_S_BASE),
        .AB_Z_BASE       (AB_Z_BASE),
        .AB_N1_BASE      (AB_N1_BASE),
        .AB_H_BASE       (AB_H_BASE),
        .AB_OUT_BASE     (AB_OUT_BASE),
        .LN_PARAM_ADDR_W (LN_PARAM_ADDR_W),
        .LN_PARAM_ROW_W  (LN_PARAM_ROW_W),
        .REQUANT_SLOT_DEPTH(REQUANT_SLOT_DEPTH),
        .REQUANT_ADDR_W  (REQUANT_PARAM_ADDR_W),
        .REQUANT_ROW_W   (REQUANT_ROW_W),
        .GELU_LUT_LOAD_W (AXI_DATA_W),
        .AXI_ADDR_W      (AXI_ADDR_W),
        .BUF_ADDR_W      (BUF_ADDR_W)
    ) u_via_top (
        .clk    (clk),
        .rst_n  (rst_n_accel),
        .soft_reset(soft_reset_accel),

        .start  (start_pulse),
        .busy   (acc_busy),
        .done   (acc_done),

        // Runtime configuration (from system_top CRF)
        .cfg_M                  (cfg_m_dim),
        .cfg_C                  (cfg_c_dim),
        .cfg_C_mlp              (cfg_c_mlp_dim),
        .cfg_num_heads          (cfg_num_heads),
        .cfg_head_dim           (cfg_head_dim),
        .cfg_use_relu           (cfg_use_relu),
        .cfg_new_block          (cfg_new_block),
        .cfg_residual_enable    (cfg_residual_enable),
        .cfg_residual_a_multiplier(cfg_residual_a_multiplier),
        .cfg_residual_a_shift   (cfg_residual_a_shift),
        .cfg_residual_a_zero_point(cfg_residual_a_zero_point),
        .cfg_residual_b_multiplier(cfg_residual_b_multiplier),
        .cfg_residual_b_shift   (cfg_residual_b_shift),
        .cfg_residual_b_zero_point(cfg_residual_b_zero_point),
        .cfg_residual_out_zero_point(cfg_residual_out_zero_point),
        .cfg_ln_num_chunks      (cfg_ln_num_chunks),
        .cfg_ln1_z_x            (cfg_ln1_z_x),
        .cfg_ln1_z_y            (cfg_ln1_z_y),
        .cfg_ln1_n_gamma        (cfg_ln1_n_gamma),
        .cfg_ln2_z_x            (cfg_ln2_z_x),
        .cfg_ln2_z_y            (cfg_ln2_z_y),
        .cfg_ln2_n_gamma        (cfg_ln2_n_gamma),
        .cfg_am_use_shift_win   (cfg_am_use_shift_win),
        .cfg_am_is_last_row_win (cfg_am_is_last_row_win),
        .cfg_am_is_last_col_win (cfg_am_is_last_col_win),
        .cfg_softmax_input_scale_m(cfg_softmax_input_scale_m),
        .cfg_softmax_input_scale_shift(cfg_softmax_input_scale_shift),

        // FMIB preload (from buffer_subsystem)
        .fmib_wr_en        (fmib_wr_en),
        .fmib_wr_row_addr  (fmib_wr_row_addr),
        .fmib_wr_col_addr  (fmib_wr_col_addr),
        .fmib_wr_data      (fmib_wr_data),

        // WT preload
        .wt_wr_en        (wt_wr_en),
        .wt_wr_row_addr  (wt_wr_row_addr),
        .wt_wr_col_addr  (wt_wr_col_addr),
        .wt_wr_data      (wt_wr_data),

        // BIAS preload
        .bias_wr_en        (bias_wr_en),
        .bias_wr_row_addr  (bias_wr_row_addr),
        .bias_wr_col_addr  (bias_wr_col_addr),
        .bias_wr_data      (bias_wr_data),

        // LN parameter preload
        .ln_param_wr_en   (ln_param_wr_en),
        .ln_param_wr_addr (ln_param_wr_addr),
        .ln_param_wr_data (ln_param_wr_data),

        .requant_param_wr_en   (requant_param_wr_en),
        .requant_param_wr_slot (requant_param_wr_slot),
        .requant_param_wr_addr (requant_param_wr_addr),
        .requant_param_wr_data (requant_param_wr_data),
        .gelu_lut_wr_en        (gelu_lut_wr_en),
        .gelu_lut_wr_beat_idx  (gelu_lut_wr_beat_idx),
        .gelu_lut_wr_data      (gelu_lut_wr_data),

        // AB read-back path — base driven by AGU inside via_top (AB_OUT_BASE)
        .ab_rd_row  (ab_rd_row),
        .ab_rd_col  (ab_rd_col),
        .ab_rd_data (ab_rd_data),

        // Memory controller interface (controller-driven DMA during run)
        .xfer_start             (via_xfer_start),
        .xfer_type              (via_xfer_type),
        .xfer_done              (xfer_done),
        .xfer_busy              (xfer_busy),
        .ctrl_mem_target_phase  (via_xfer_mem_phase),
        .ctrl_mem_wt_tile_col   (via_xfer_wt_tile_col),
        .ctrl_mem_requant_row_base(via_xfer_requant_row_base),
        .ctrl_mem_requant_wr_slot(via_xfer_requant_wr_slot),
        .ctrl_active_head_id    (via_active_head_id)
    );

    // =========================================================================
    // ── dram_address_handler ─────────────────────────────────────────────────
    // =========================================================================
    dram_address_handler #(
        .AXI_ADDR_W      (AXI_ADDR_W),
        .BUF_ADDR_W      (BUF_ADDR_W),
        .DIM_WIDTH       (DIM_WIDTH),
        .LN_CHUNK_CNT_W  (LN_CHUNK_CNT_W),
        .SA_DIM          (SA_DIM),
        .DATA_WIDTH      (DATA_WIDTH),
        .BIAS_WIDTH      (BIAS_WIDTH),
        .SM_VECTOR_DIM   (SM_VECTOR_DIM),
        .AXI_DATA_W      (AXI_DATA_W),
        .REQUANT_CHANNELS(REQUANT_CHANNELS)
    ) u_dram_address_handler (
        .xfer_type         (via_xfer_type),
        .xfer_addr         (via_xfer_addr),
        .xfer_len          (via_xfer_len),

        .cfg_M             (cfg_m_dim),
        .cfg_C             (cfg_c_dim),
        .cfg_C_mlp         (cfg_c_mlp_dim),
        .cfg_head_dim      (cfg_head_dim),
        .cfg_ln_num_chunks (cfg_ln_num_chunks),
        .cfg_dram_act      (cfg_dram_addr_act),
        .cfg_dram_out      (cfg_dram_addr_out),
        .cfg_dram_requant  (cfg_dram_requant),
        .cfg_dram_gelu_lut (cfg_dram_gelu_lut),

        .cfg_dram_wt_q     (cfg_dram_wt_q),
        .cfg_dram_wt_k     (cfg_dram_wt_k),
        .cfg_dram_wt_v     (cfg_dram_wt_v),
        .cfg_dram_wt_proj  (cfg_dram_wt_proj),
        .cfg_dram_wt_m1    (cfg_dram_wt_m1),
        .cfg_dram_wt_m2    (cfg_dram_wt_m2),
        .cfg_dram_bias_q   (cfg_dram_bias_q),
        .cfg_dram_bias_k   (cfg_dram_bias_k),
        .cfg_dram_bias_v   (cfg_dram_bias_v),
        .cfg_dram_bias_proj(cfg_dram_bias_proj),
        .cfg_dram_bias_m1  (cfg_dram_bias_m1),
        .cfg_dram_bias_m2  (cfg_dram_bias_m2),
        .cfg_dram_bias_rpb (cfg_dram_bias_rpb),
        .cfg_dram_ln_norm1 (cfg_dram_ln_norm1),
        .cfg_dram_ln_norm2 (cfg_dram_ln_norm2),

        .mem_target_phase  (via_xfer_mem_phase),
        .mem_wt_tile_col   (via_xfer_wt_tile_col),
        .mem_requant_row_base(via_xfer_requant_row_base),
        .active_head_id    (via_active_head_id)
    );
endmodule
