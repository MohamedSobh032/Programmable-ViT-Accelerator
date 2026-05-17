// =============================================================================
// tb_full_swin_transformer
// -----------------------------------------------------------------------------
// Full-system scheduler bench for the 4-stage quantized Swin-Tiny pipeline.
// Each stage uses a stage-specific system_top instance so the bench preserves
// the same compile-time buffer layout that the known-good one-window flow uses.
// =============================================================================
`timescale 1ns / 1ps

module system_top_stage_node #(
    parameter int DATA_WIDTH       = 8,
    parameter int ACC_WIDTH        = 32,
    parameter int DIM_WIDTH        = 16,
    parameter int BIAS_WIDTH       = 32,
    parameter int SA_DIM           = 16,
    parameter int REQUANT_CHANNELS = 384,

    parameter int FMIB_DEPTH       = 384,
    parameter int WT_DEPTH         = 768,
    parameter int BIAS_DEPTH       = 1024,
    parameter int OB_DEPTH         = 2352,
    parameter int AB_DEPTH         = 4704,

    parameter int FMIB_ROW_STRIDE  = 96,
    parameter int WT_ROW_STRIDE    = SA_DIM,
    parameter int BIAS_ROW_STRIDE  = 64,
    parameter int OB_ROW_STRIDE    = 384,
    parameter int AB_ROW_STRIDE    = 384,

    parameter int LN_MAX_CHUNKS    = 96,
    parameter int LN_PARAM_DEPTH   = 1024,
    parameter int LN_CHUNK_CNT_W   = $clog2(LN_MAX_CHUNKS + 1),
    parameter int LN_PARAM_ADDR_W  = $clog2(LN_MAX_CHUNKS),
    parameter int LN_PARAM_ROW_W   = SA_DIM * (DATA_WIDTH + 16),

    parameter int SM_VECTOR_DIM    = 49,
    parameter int SM_ROW_LEN_W     = $clog2(SM_VECTOR_DIM + 1),

    parameter int AXI_LITE_ADDR_W  = 8,
    parameter int AXI_LITE_DATA_W  = 32,
    parameter int AXI_DATA_W       = 64,
    parameter int AXI_ADDR_W       = 32,
    parameter int BUF_ADDR_W       = 12,
    parameter int MAX_BURST_LEN    = 15,

    parameter int BIAS_Q_BASE      = 0,
    parameter int BIAS_K_BASE      = 6,
    parameter int BIAS_V_BASE      = 12,
    parameter int BIAS_PROJ_BASE   = 18,
    parameter int BIAS_M1_BASE     = 24,
    parameter int BIAS_M2_BASE     = 48,
    parameter int BIAS_RPB_BASE    = 64,
    parameter int OB_ATTN_BASE     = 1176,
    parameter int AB_Q_BASE        = 0,
    parameter int AB_K_BASE        = 1176,
    parameter int AB_V_BASE        = 2352,
    parameter int AB_S_BASE        = 3528,
    parameter int AB_Z_BASE        = 3528,
    parameter int AB_N1_BASE       = 3528,
    parameter int AB_H_BASE        = 0,
    parameter int AB_OUT_BASE      = 3528
) (
    input  logic                           clk,
    input  logic                           rst_n,

    input  logic [AXI_LITE_ADDR_W-1:0]     s_axi_awaddr,
    input  logic                           s_axi_awvalid,
    output logic                           s_axi_awready,
    input  logic [AXI_LITE_DATA_W-1:0]     s_axi_wdata,
    input  logic [3:0]                     s_axi_wstrb,
    input  logic                           s_axi_wvalid,
    output logic                           s_axi_wready,
    output logic [1:0]                     s_axi_bresp,
    output logic                           s_axi_bvalid,
    input  logic                           s_axi_bready,
    input  logic [AXI_LITE_ADDR_W-1:0]     s_axi_araddr,
    input  logic                           s_axi_arvalid,
    output logic                           s_axi_arready,
    output logic [AXI_LITE_DATA_W-1:0]     s_axi_rdata,
    output logic [1:0]                     s_axi_rresp,
    output logic                           s_axi_rvalid,
    input  logic                           s_axi_rready,

    output logic                           irq,
    output logic                           acc_busy_mon,
    output logic [31:0]                    wb_beat_cnt_o
);

    localparam int BYTES_PER_BEAT  = AXI_DATA_W / 8;
    localparam int DRAM_BYTES      = 4 * 1024 * 1024;
    localparam int DRAM_WORDS      = DRAM_BYTES / BYTES_PER_BEAT;
    localparam int DRAM_ADDR_SHIFT = $clog2(BYTES_PER_BEAT);

    logic [AXI_ADDR_W-1:0]   m_axi_mru_araddr;
    logic [7:0]              m_axi_mru_arlen;
    logic [2:0]              m_axi_mru_arsize;
    logic [1:0]              m_axi_mru_arburst;
    logic                    m_axi_mru_arvalid;
    logic                    m_axi_mru_arready = 1'b1;
    logic [AXI_DATA_W-1:0]   m_axi_mru_rdata;
    logic [1:0]              m_axi_mru_rresp = 2'b00;
    logic                    m_axi_mru_rvalid = 1'b0;
    logic                    m_axi_mru_rlast = 1'b0;
    logic                    m_axi_mru_rready;

    logic [AXI_ADDR_W-1:0]   m_axi_mwu_awaddr;
    logic [7:0]              m_axi_mwu_awlen;
    logic [2:0]              m_axi_mwu_awsize;
    logic [1:0]              m_axi_mwu_awburst;
    logic                    m_axi_mwu_awvalid;
    logic                    m_axi_mwu_awready = 1'b1;
    logic [AXI_DATA_W-1:0]   m_axi_mwu_wdata;
    logic [AXI_DATA_W/8-1:0] m_axi_mwu_wstrb;
    logic                    m_axi_mwu_wvalid;
    logic                    m_axi_mwu_wlast;
    logic                    m_axi_mwu_wready = 1'b1;
    logic [1:0]              m_axi_mwu_bresp = 2'b00;
    logic                    m_axi_mwu_bvalid = 1'b0;
    logic                    m_axi_mwu_bready;

    logic [AXI_DATA_W-1:0] sim_dram [0:DRAM_WORDS-1];
    int wb_beat_cnt;

    logic        mru_burst_active = 1'b0;
    logic [31:0] mru_addr = '0;
    logic [7:0]  mru_beats_left = '0;

    logic        mwu_burst_active_w = 1'b0;
    logic [31:0] mwu_wr_addr = '0;

    task automatic clear_all_dram();
        for (int i = 0; i < DRAM_WORDS; i++)
            sim_dram[i] = '0;
        wb_beat_cnt = 0;
    endtask

    task automatic set_dram_word(
        input int word_idx,
        input logic [AXI_DATA_W-1:0] word
    );
        sim_dram[word_idx & (DRAM_WORDS-1)] = word;
    endtask

    task automatic get_dram_word(
        input int word_idx,
        output logic [AXI_DATA_W-1:0] word
    );
        word = sim_dram[word_idx & (DRAM_WORDS-1)];
    endtask

    task automatic clear_output_capture(
        input int out_base_word_idx,
        input int max_output_beats
    );
        wb_beat_cnt = 0;
        for (int beat = 0; beat < max_output_beats; beat++)
            sim_dram[(out_base_word_idx + beat) & (DRAM_WORDS-1)] = '0;
    endtask

    always_comb begin
        wb_beat_cnt_o = wb_beat_cnt;
        acc_busy_mon = dut.acc_busy;
    end

    always_ff @(posedge clk) begin
        m_axi_mru_rvalid <= 1'b0;
        m_axi_mru_rlast  <= 1'b0;
        if (!mru_burst_active) begin
            if (m_axi_mru_arvalid && m_axi_mru_arready) begin
                mru_burst_active <= 1'b1;
                mru_addr         <= m_axi_mru_araddr;
                mru_beats_left   <= m_axi_mru_arlen;
            end
        end else begin
            if (m_axi_mru_rready || !m_axi_mru_rvalid) begin
                m_axi_mru_rdata  <= sim_dram[(mru_addr >> DRAM_ADDR_SHIFT) & (DRAM_WORDS-1)];
                m_axi_mru_rvalid <= 1'b1;
                m_axi_mru_rresp  <= 2'b00;
                if (mru_beats_left == 0) begin
                    m_axi_mru_rlast  <= 1'b1;
                    mru_burst_active <= 1'b0;
                end else begin
                    mru_beats_left <= mru_beats_left - 1'b1;
                    mru_addr       <= mru_addr + BYTES_PER_BEAT;
                end
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            m_axi_mwu_bvalid   <= 1'b0;
            mwu_burst_active_w <= 1'b0;
            mwu_wr_addr        <= '0;
            wb_beat_cnt        <= 0;
        end else begin
            if (m_axi_mwu_bvalid && m_axi_mwu_bready)
                m_axi_mwu_bvalid <= 1'b0;

            if (m_axi_mwu_awvalid && m_axi_mwu_awready && !mwu_burst_active_w) begin
                mwu_burst_active_w <= 1'b1;
                mwu_wr_addr        <= m_axi_mwu_awaddr;
            end

            if (m_axi_mwu_wvalid && m_axi_mwu_wready) begin
                sim_dram[(mwu_wr_addr >> DRAM_ADDR_SHIFT) & (DRAM_WORDS-1)] <= m_axi_mwu_wdata;
                mwu_wr_addr <= mwu_wr_addr + BYTES_PER_BEAT;
                wb_beat_cnt <= wb_beat_cnt + 1;
                if (m_axi_mwu_wlast) begin
                    mwu_burst_active_w <= 1'b0;
                    m_axi_mwu_bvalid   <= 1'b1;
                end
            end
        end
    end

    system_top #(
        .DATA_WIDTH      (DATA_WIDTH),
        .ACC_WIDTH       (ACC_WIDTH),
        .DIM_WIDTH       (DIM_WIDTH),
        .BIAS_WIDTH      (BIAS_WIDTH),
        .REQUANT_CHANNELS(REQUANT_CHANNELS),
        .SA_DIM          (SA_DIM),
        .FMIB_DEPTH      (FMIB_DEPTH),
        .WT_DEPTH        (WT_DEPTH),
        .BIAS_DEPTH      (BIAS_DEPTH),
        .OB_DEPTH        (OB_DEPTH),
        .AB_DEPTH        (AB_DEPTH),
        .FMIB_ROW_STRIDE (FMIB_ROW_STRIDE),
        .WT_ROW_STRIDE   (WT_ROW_STRIDE),
        .BIAS_ROW_STRIDE (BIAS_ROW_STRIDE),
        .OB_ROW_STRIDE   (OB_ROW_STRIDE),
        .AB_ROW_STRIDE   (AB_ROW_STRIDE),
        .LN_MAX_CHUNKS   (LN_MAX_CHUNKS),
        .LN_PARAM_DEPTH  (LN_PARAM_DEPTH),
        .LN_CHUNK_CNT_W  (LN_CHUNK_CNT_W),
        .LN_PARAM_ADDR_W (LN_PARAM_ADDR_W),
        .LN_PARAM_ROW_W  (LN_PARAM_ROW_W),
        .SM_VECTOR_DIM   (SM_VECTOR_DIM),
        .SM_ROW_LEN_W    (SM_ROW_LEN_W),
        .AXI_LITE_ADDR_W (AXI_LITE_ADDR_W),
        .AXI_LITE_DATA_W (AXI_LITE_DATA_W),
        .AXI_DATA_W      (AXI_DATA_W),
        .AXI_ADDR_W      (AXI_ADDR_W),
        .BUF_ADDR_W      (BUF_ADDR_W),
        .MAX_BURST_LEN   (MAX_BURST_LEN),
        .BIAS_Q_BASE     (BIAS_Q_BASE),
        .BIAS_K_BASE     (BIAS_K_BASE),
        .BIAS_V_BASE     (BIAS_V_BASE),
        .BIAS_PROJ_BASE  (BIAS_PROJ_BASE),
        .BIAS_M1_BASE    (BIAS_M1_BASE),
        .BIAS_M2_BASE    (BIAS_M2_BASE),
        .BIAS_RPB_BASE   (BIAS_RPB_BASE),
        .OB_ATTN_BASE    (OB_ATTN_BASE),
        .AB_Q_BASE       (AB_Q_BASE),
        .AB_K_BASE       (AB_K_BASE),
        .AB_V_BASE       (AB_V_BASE),
        .AB_S_BASE       (AB_S_BASE),
        .AB_Z_BASE       (AB_Z_BASE),
        .AB_N1_BASE      (AB_N1_BASE),
        .AB_H_BASE       (AB_H_BASE),
        .AB_OUT_BASE     (AB_OUT_BASE)
    ) dut (
        .clk              (clk),
        .rst_n            (rst_n),
        .s_axi_awaddr     (s_axi_awaddr),
        .s_axi_awvalid    (s_axi_awvalid),
        .s_axi_awready    (s_axi_awready),
        .s_axi_wdata      (s_axi_wdata),
        .s_axi_wstrb      (s_axi_wstrb),
        .s_axi_wvalid     (s_axi_wvalid),
        .s_axi_wready     (s_axi_wready),
        .s_axi_bresp      (s_axi_bresp),
        .s_axi_bvalid     (s_axi_bvalid),
        .s_axi_bready     (s_axi_bready),
        .s_axi_araddr     (s_axi_araddr),
        .s_axi_arvalid    (s_axi_arvalid),
        .s_axi_arready    (s_axi_arready),
        .s_axi_rdata      (s_axi_rdata),
        .s_axi_rresp      (s_axi_rresp),
        .s_axi_rvalid     (s_axi_rvalid),
        .s_axi_rready     (s_axi_rready),
        .m_axi_mru_araddr (m_axi_mru_araddr),
        .m_axi_mru_arlen  (m_axi_mru_arlen),
        .m_axi_mru_arsize (m_axi_mru_arsize),
        .m_axi_mru_arburst(m_axi_mru_arburst),
        .m_axi_mru_arvalid(m_axi_mru_arvalid),
        .m_axi_mru_arready(m_axi_mru_arready),
        .m_axi_mru_rdata  (m_axi_mru_rdata),
        .m_axi_mru_rresp  (m_axi_mru_rresp),
        .m_axi_mru_rvalid (m_axi_mru_rvalid),
        .m_axi_mru_rlast  (m_axi_mru_rlast),
        .m_axi_mru_rready (m_axi_mru_rready),
        .m_axi_mwu_awaddr (m_axi_mwu_awaddr),
        .m_axi_mwu_awlen  (m_axi_mwu_awlen),
        .m_axi_mwu_awsize (m_axi_mwu_awsize),
        .m_axi_mwu_awburst(m_axi_mwu_awburst),
        .m_axi_mwu_awvalid(m_axi_mwu_awvalid),
        .m_axi_mwu_awready(m_axi_mwu_awready),
        .m_axi_mwu_wdata  (m_axi_mwu_wdata),
        .m_axi_mwu_wstrb  (m_axi_mwu_wstrb),
        .m_axi_mwu_wvalid (m_axi_mwu_wvalid),
        .m_axi_mwu_wlast  (m_axi_mwu_wlast),
        .m_axi_mwu_wready (m_axi_mwu_wready),
        .m_axi_mwu_bresp  (m_axi_mwu_bresp),
        .m_axi_mwu_bvalid (m_axi_mwu_bvalid),
        .m_axi_mwu_bready (m_axi_mwu_bready),
        .irq              (irq)
    );

endmodule

module tb_full_swin_transformer;

    localparam int DATA_WIDTH      = 8;
    localparam int ACC_WIDTH       = 32;
    localparam int DIM_WIDTH       = 16;
    localparam int SA_DIM          = 16;
    localparam int BIAS_WIDTH      = 32;

    localparam int WINDOW_SIZE     = 7;
    localparam int WINDOW_TOKENS   = WINDOW_SIZE * WINDOW_SIZE;
    localparam int HEAD_DIM        = 32;
    localparam int PHASE_COUNT     = 16;
    localparam int MAX_REQUANT_CHANNELS = 3072;

    localparam int MAX_H_DIM       = 56;
    localparam int MAX_TOKENS      = MAX_H_DIM * MAX_H_DIM;
    localparam int MAX_M_DIM       = WINDOW_TOKENS;
    localparam int MAX_C_DIM       = 768;
    localparam int MAX_C_MLP_DIM   = 3072;
    localparam int MAX_NUM_HEADS   = 24;
    localparam int MAX_M_TILES     = (MAX_M_DIM + SA_DIM - 1) / SA_DIM;

    localparam int SM_VECTOR_DIM   = WINDOW_TOKENS;
    localparam int RPB_ROW_STRIDE  = ((SM_VECTOR_DIM + SA_DIM - 1) / SA_DIM) * SA_DIM;
    localparam int RPB_ROW_WORDS   = RPB_ROW_STRIDE / SA_DIM;
    localparam int RPB_HEAD_WORDS  = SM_VECTOR_DIM * RPB_ROW_WORDS;
    localparam int MAX_RPB_ELEMS   = MAX_NUM_HEADS * SM_VECTOR_DIM * RPB_ROW_STRIDE;

    localparam int LN_MAX_CHUNKS   = 96;
    localparam int LN_PARAM_DEPTH  = 1024;
    localparam int LN_CHUNK_CNT_W  = $clog2(LN_MAX_CHUNKS + 1);
    localparam int LN_PARAM_ADDR_W = $clog2(LN_MAX_CHUNKS);
    localparam int LN_PARAM_ROW_W  = SA_DIM * (DATA_WIDTH + 16);
    localparam int SM_ROW_LEN_W    = $clog2(SM_VECTOR_DIM + 1);

    localparam int AXI_LITE_ADDR_W = 8;
    localparam int AXI_LITE_DATA_W = 32;
    localparam int AXI_DATA_W      = 64;
    localparam int AXI_ADDR_W      = 32;
    localparam int BUF_ADDR_W      = 12;
    localparam int MAX_BURST_LEN   = 15;

    localparam int BYTES_PER_BEAT  = AXI_DATA_W / 8;
    localparam int ELEMS_PER_BEAT  = AXI_DATA_W / DATA_WIDTH;
    localparam int BEATS_PER_ROW   = (SA_DIM * DATA_WIDTH + AXI_DATA_W - 1) / AXI_DATA_W;
    localparam int ELEMS_PER_BIAS_BEAT = AXI_DATA_W / BIAS_WIDTH;
    localparam int BIAS_BEATS_PER_ROW = (SA_DIM * BIAS_WIDTH + AXI_DATA_W - 1) / AXI_DATA_W;
    localparam int DRAM_ADDR_SHIFT = $clog2(BYTES_PER_BEAT);

    localparam int MAX_OUTPUT_BEATS = (MAX_M_DIM * MAX_C_DIM + ELEMS_PER_BEAT - 1) / ELEMS_PER_BEAT;
    localparam int MAX_WEIGHT_ELEMS = MAX_C_DIM * MAX_C_MLP_DIM;
    localparam int MAX_GLOBAL_ELEMS = MAX_TOKENS * MAX_C_DIM;

    localparam int CLK_PERIOD       = 10;
    localparam int TIMEOUT_CYCLES   = 2_000_000;
    localparam int AXI_TIMEOUT_CYCLES = 200_000;
    localparam int WINDOW_WATCHDOG_CYCLES = 5_000_000;
    localparam int BLOCK_WATCHDOG_CYCLES  = 50_000_000;
    localparam int WATCHDOG_CYCLES  = 200_000_000;

    localparam int NUM_STAGES       = 4;

    localparam int P_QKV_Q          = 1;
    localparam int P_QKV_K          = 2;
    localparam int P_QKV_V          = 3;
    localparam int P_S              = 4;
    localparam int P_V              = 6;
    localparam int P_PROJ           = 7;
    localparam int P_NORM1          = 8;
    localparam int P_MLP_GEMM1      = 9;
    localparam int P_MLP_GEMM2      = 11;

    localparam int W_CTRL                = 'h00;
    localparam int W_M_DIM               = 'h08;
    localparam int W_C_DIM               = 'h0C;
    localparam int W_C_MLP_DIM           = 'h10;
    localparam int W_NUM_HEADS           = 'h14;
    localparam int W_HEAD_DIM            = 'h18;
    localparam int W_USE_RELU            = 'h1C;
    localparam int W_REQUANT_SHIFT       = 'h20;
    localparam int W_GELU_Q_SCALE        = 'h24;
    localparam int W_REQUANT_PHASE_SEL   = 'h28;
    localparam int W_REQUANT_MULT        = 'h2C;
    localparam int W_REQUANT_CFG         = 'h30;
    localparam int W_DRAM_ACT            = 'h34;
    localparam int W_DRAM_OUT            = 'h40;
    localparam int W_LN_NUM_CHUNKS       = 'h44;
    localparam int W_LN_CFG              = 'h48;
    localparam int W_AM_IS_LAST_ROW_WIN  = 'h5C;
    localparam int W_AM_IS_LAST_COL_WIN  = 'h60;
    localparam int W_DRAM_WT_Q           = 'h64;
    localparam int W_DRAM_WT_K           = 'h68;
    localparam int W_DRAM_WT_V           = 'h6C;
    localparam int W_DRAM_WT_PROJ        = 'h70;
    localparam int W_DRAM_WT_M1          = 'h74;
    localparam int W_DRAM_WT_M2          = 'h78;
    localparam int W_DRAM_BIAS_Q         = 'h7C;
    localparam int W_DRAM_BIAS_K         = 'h80;
    localparam int W_DRAM_BIAS_V         = 'h84;
    localparam int W_DRAM_BIAS_M1        = 'h88;
    localparam int W_DRAM_BIAS_M2        = 'h8C;
    localparam int W_DRAM_LN_NORM1       = 'h90;
    localparam int W_DRAM_LN_NORM2       = 'h94;
    localparam int W_USE_SHIFT_WIN       = 'h98;
    localparam int W_SOFTMAX_SCALE_M     = 'h9C;
    localparam int W_SOFTMAX_SCALE_SHIFT = 'hA0;
    localparam int W_REQUANT_CHANNEL_SEL = 'hA4;
    localparam int W_RESIDUAL_SEL        = 'hA8;
    localparam int W_RESIDUAL_A_MULT     = 'hAC;
    localparam int W_RESIDUAL_A_CFG      = 'hB0;
    localparam int W_RESIDUAL_B_MULT     = 'hB4;
    localparam int W_RESIDUAL_B_CFG      = 'hB8;
    localparam int W_RESIDUAL_OUT_CFG    = 'hBC;
    localparam int W_LN2_CFG             = 'hC0;
    localparam int W_DRAM_BIAS_PROJ      = 'hC4;
    localparam int W_DRAM_BIAS_RPB       = 'hC8;

    localparam logic [31:0] DRAM_ACT       = 32'h0010_0000;
    localparam logic [31:0] DRAM_OUT       = 32'h0020_0000;
    localparam logic [31:0] DRAM_WT_Q      = 32'h0001_0000;
    localparam logic [31:0] DRAM_WT_K      = 32'h0002_0000;
    localparam logic [31:0] DRAM_WT_V      = 32'h0003_0000;
    localparam logic [31:0] DRAM_WT_PROJ   = 32'h0004_0000;
    localparam logic [31:0] DRAM_WT_M1     = 32'h0005_0000;
    localparam logic [31:0] DRAM_WT_M2     = 32'h0006_0000;
    localparam logic [31:0] DRAM_BIAS_Q    = 32'h0007_0000;
    localparam logic [31:0] DRAM_BIAS_K    = 32'h0008_0000;
    localparam logic [31:0] DRAM_BIAS_V    = 32'h0009_0000;
    localparam logic [31:0] DRAM_BIAS_PROJ = 32'h000A_0000;
    localparam logic [31:0] DRAM_BIAS_M1   = 32'h000B_0000;
    localparam logic [31:0] DRAM_BIAS_M2   = 32'h000C_0000;
    localparam logic [31:0] DRAM_BIAS_RPB  = 32'h000D_0000;
    localparam logic [31:0] DRAM_LN_NORM1  = 32'h000E_0000;
    localparam logic [31:0] DRAM_LN_NORM2  = 32'h000F_0000;

    localparam int S0_C_DIM       = 96;
    localparam int S0_C_MLP_DIM   = 384;
    localparam int S0_NUM_HEADS   = 3;
    localparam int S1_C_DIM       = 192;
    localparam int S1_C_MLP_DIM   = 768;
    localparam int S1_NUM_HEADS   = 6;
    localparam int S2_C_DIM       = 384;
    localparam int S2_C_MLP_DIM   = 1536;
    localparam int S2_NUM_HEADS   = 12;
    localparam int S3_C_DIM       = 768;
    localparam int S3_C_MLP_DIM   = 3072;
    localparam int S3_NUM_HEADS   = 24;

    localparam int S0_C_CHUNKS     = S0_C_DIM / SA_DIM;
    localparam int S1_C_CHUNKS     = S1_C_DIM / SA_DIM;
    localparam int S2_C_CHUNKS     = S2_C_DIM / SA_DIM;
    localparam int S3_C_CHUNKS     = S3_C_DIM / SA_DIM;
    localparam int S0_C_MLP_CHUNKS = S0_C_MLP_DIM / SA_DIM;
    localparam int S1_C_MLP_CHUNKS = S1_C_MLP_DIM / SA_DIM;
    localparam int S2_C_MLP_CHUNKS = S2_C_MLP_DIM / SA_DIM;
    localparam int S3_C_MLP_CHUNKS = S3_C_MLP_DIM / SA_DIM;

    localparam int S0_FMIB_DEPTH   = MAX_M_TILES * SA_DIM * S0_C_CHUNKS;
    localparam int S1_FMIB_DEPTH   = MAX_M_TILES * SA_DIM * S1_C_CHUNKS;
    localparam int S2_FMIB_DEPTH   = MAX_M_TILES * SA_DIM * S2_C_CHUNKS;
    localparam int S3_FMIB_DEPTH   = MAX_M_TILES * SA_DIM * S3_C_CHUNKS;

    localparam int S0_WT_DEPTH     = 2 * S0_C_MLP_DIM;
    localparam int S1_WT_DEPTH     = 2 * S1_C_MLP_DIM;
    localparam int S2_WT_DEPTH     = 2 * S2_C_MLP_DIM;
    localparam int S3_WT_DEPTH     = 2 * S3_C_MLP_DIM;

    localparam int S0_BIAS_RPB_BASE = 1 << $clog2(4 * S0_C_CHUNKS + S0_C_MLP_CHUNKS);
    localparam int S1_BIAS_RPB_BASE = 1 << $clog2(4 * S1_C_CHUNKS + S1_C_MLP_CHUNKS);
    localparam int S2_BIAS_RPB_BASE = 1 << $clog2(4 * S2_C_CHUNKS + S2_C_MLP_CHUNKS);
    localparam int S3_BIAS_RPB_BASE = 1 << $clog2(4 * S3_C_CHUNKS + S3_C_MLP_CHUNKS);

    localparam int S0_BIAS_DEPTH = 1 << $clog2(S0_BIAS_RPB_BASE + S0_NUM_HEADS * RPB_HEAD_WORDS);
    localparam int S1_BIAS_DEPTH = 1 << $clog2(S1_BIAS_RPB_BASE + S1_NUM_HEADS * RPB_HEAD_WORDS);
    localparam int S2_BIAS_DEPTH = 1 << $clog2(S2_BIAS_RPB_BASE + S2_NUM_HEADS * RPB_HEAD_WORDS);
    localparam int S3_BIAS_DEPTH = 1 << $clog2(S3_BIAS_RPB_BASE + S3_NUM_HEADS * RPB_HEAD_WORDS);

    localparam int S0_OB_DEPTH    = 2 * MAX_M_DIM * S0_C_MLP_CHUNKS;
    localparam int S1_OB_DEPTH    = 2 * MAX_M_DIM * S1_C_MLP_CHUNKS;
    localparam int S2_OB_DEPTH    = 2 * MAX_M_DIM * S2_C_MLP_CHUNKS;
    localparam int S3_OB_DEPTH    = 2 * MAX_M_DIM * S3_C_MLP_CHUNKS;

    localparam int S0_AB_SLOT_WORDS = MAX_M_DIM * S0_C_MLP_CHUNKS;
    localparam int S1_AB_SLOT_WORDS = MAX_M_DIM * S1_C_MLP_CHUNKS;
    localparam int S2_AB_SLOT_WORDS = MAX_M_DIM * S2_C_MLP_CHUNKS;
    localparam int S3_AB_SLOT_WORDS = MAX_M_DIM * S3_C_MLP_CHUNKS;

    localparam int S0_AB_DEPTH    = 4 * S0_AB_SLOT_WORDS;
    localparam int S1_AB_DEPTH    = 4 * S1_AB_SLOT_WORDS;
    localparam int S2_AB_DEPTH    = 4 * S2_AB_SLOT_WORDS;
    localparam int S3_AB_DEPTH    = 4 * S3_AB_SLOT_WORDS;

    localparam string VEC_DIR_DEFAULT = "software_verifications/top/full_swin_vectors";

    string vec_dir;
    int start_stage = 0;
    int start_block = 0;
    int start_window = 0;

    logic clk   = 1'b0;
    logic rst_n = 1'b0;
    always #(CLK_PERIOD/2) clk = ~clk;

    logic [NUM_STAGES-1:0][AXI_LITE_ADDR_W-1:0] s_axi_awaddr = '0;
    logic [NUM_STAGES-1:0]                      s_axi_awvalid = '0;
    logic [NUM_STAGES-1:0]                      s_axi_awready;
    logic [NUM_STAGES-1:0][AXI_LITE_DATA_W-1:0] s_axi_wdata = '0;
    logic [NUM_STAGES-1:0][3:0]                s_axi_wstrb = '0;
    logic [NUM_STAGES-1:0]                     s_axi_wvalid = '0;
    logic [NUM_STAGES-1:0]                     s_axi_wready;
    logic [NUM_STAGES-1:0][1:0]                s_axi_bresp;
    logic [NUM_STAGES-1:0]                     s_axi_bvalid;
    logic [NUM_STAGES-1:0]                     s_axi_bready = '1;
    logic [NUM_STAGES-1:0][AXI_LITE_ADDR_W-1:0] s_axi_araddr = '0;
    logic [NUM_STAGES-1:0]                     s_axi_arvalid = '0;
    logic [NUM_STAGES-1:0]                     s_axi_arready;
    logic [NUM_STAGES-1:0][AXI_LITE_DATA_W-1:0] s_axi_rdata;
    logic [NUM_STAGES-1:0][1:0]                s_axi_rresp;
    logic [NUM_STAGES-1:0]                     s_axi_rvalid;
    logic [NUM_STAGES-1:0]                     s_axi_rready = '1;

    logic [NUM_STAGES-1:0]                     irq;
    logic [NUM_STAGES-1:0]                     acc_busy_mon;
    logic [NUM_STAGES-1:0][31:0]               wb_beat_cnt_stage;

    logic [31:0] cfg_words [0:63];
    logic [7:0]  mem_fmib_x [0:MAX_M_TILES*MAX_C_DIM*SA_DIM-1];
    logic [7:0]  mem_expect_window [0:MAX_M_DIM*MAX_C_DIM-1];
    logic [15:0] mem_scatter_indices [0:WINDOW_TOKENS-1];
    logic [31:0] mem_b_rpb [0:MAX_RPB_ELEMS-1];

    logic [31:0] mem_requant_multiplier [0:PHASE_COUNT*MAX_REQUANT_CHANNELS-1];
    logic [7:0]  mem_requant_shift [0:PHASE_COUNT*MAX_REQUANT_CHANNELS-1];
    logic [7:0]  mem_requant_zero_point [0:PHASE_COUNT*MAX_REQUANT_CHANNELS-1];
    logic [0:0]  mem_requant_use_dyadic [0:PHASE_COUNT*MAX_REQUANT_CHANNELS-1];

    logic [0:0]  mem_residual_enable [0:1];
    logic [31:0] mem_residual_a_multiplier [0:1];
    logic [7:0]  mem_residual_a_shift [0:1];
    logic [7:0]  mem_residual_a_zero_point [0:1];
    logic [31:0] mem_residual_b_multiplier [0:1];
    logic [7:0]  mem_residual_b_shift [0:1];
    logic [7:0]  mem_residual_b_zero_point [0:1];
    logic [7:0]  mem_residual_out_zero_point [0:1];

    logic [LN_PARAM_ROW_W-1:0] mem_ln1 [0:LN_MAX_CHUNKS-1];
    logic [LN_PARAM_ROW_W-1:0] mem_ln2 [0:LN_MAX_CHUNKS-1];

    logic [7:0]  mem_i8_buf [0:MAX_WEIGHT_ELEMS-1];
    logic [31:0] mem_i32_buf [0:MAX_C_MLP_DIM-1];

    logic [7:0] mem_global_ref [0:MAX_GLOBAL_ELEMS-1];
    logic [7:0] mem_actual_input_global [0:MAX_GLOBAL_ELEMS-1];
    logic [7:0] mem_actual_output_global [0:MAX_GLOBAL_ELEMS-1];
    int input_visit_count [0:MAX_TOKENS-1];
    int output_visit_count [0:MAX_TOKENS-1];

    int errors = 0;

    longint unsigned sim_cycle = 0;
    longint unsigned acc_cycle_total = 0;
    longint unsigned overall_start_cycle = 0;
    longint unsigned overall_end_cycle = 0;
    bit overall_started = 1'b0;
    bit stage_started_once [0:NUM_STAGES-1];

    bit block_watchdog_active = 1'b0;
    bit window_watchdog_active = 1'b0;
    bit dbg_stage1_probe_active = 1'b0;
    int watchdog_stage = -1;
    int watchdog_block = -1;
    int watchdog_window = -1;
    longint unsigned block_deadline_cycle = 0;
    longint unsigned window_deadline_cycle = 0;
    int dbg_stage1_nl_seen_pre_norm1 = 0;
    int dbg_stage1_nl_seen_q = 0;
    int dbg_stage1_nl_seen_norm2 = 0;
    int dbg_stage1_nl_seen_mlp1 = 0;
    int dbg_stage1_nl_seen_mlp2 = 0;

    always_ff @(posedge clk) begin
        int active_busy_count;
        active_busy_count = 0;
        if (rst_n) begin
            for (int stage_idx = 0; stage_idx < NUM_STAGES; stage_idx++) begin
                if (acc_busy_mon[stage_idx])
                    active_busy_count++;
            end
            sim_cycle <= sim_cycle + 1;
            acc_cycle_total <= acc_cycle_total + active_busy_count;
        end
    end

    function automatic int stage_depth(input int stage);
        case (stage)
            0: return 2;
            1: return 2;
            2: return 6;
            default: return 2;
        endcase
    endfunction

    function automatic int stage_hw(input int stage);
        case (stage)
            0: return 56;
            1: return 28;
            2: return 14;
            default: return 7;
        endcase
    endfunction

    function automatic int stage_c_dim(input int stage);
        case (stage)
            0: return S0_C_DIM;
            1: return S1_C_DIM;
            2: return S2_C_DIM;
            default: return S3_C_DIM;
        endcase
    endfunction

    function automatic int stage_c_mlp_dim(input int stage);
        case (stage)
            0: return S0_C_MLP_DIM;
            1: return S1_C_MLP_DIM;
            2: return S2_C_MLP_DIM;
            default: return S3_C_MLP_DIM;
        endcase
    endfunction

    function automatic int stage_num_heads(input int stage);
        case (stage)
            0: return S0_NUM_HEADS;
            1: return S1_NUM_HEADS;
            2: return S2_NUM_HEADS;
            default: return S3_NUM_HEADS;
        endcase
    endfunction

    function automatic int stage_num_windows(input int stage);
        int side;
        side = stage_hw(stage) / WINDOW_SIZE;
        return side * side;
    endfunction

    function automatic int block_shift_size(input int stage, input int block);
        if ((block[0] == 1'b1) && (stage_hw(stage) > WINDOW_SIZE))
            return 3;
        return 0;
    endfunction

    function automatic int phase_channel_count(
        input int phase,
        input int c_dim,
        input int c_mlp_dim,
        input int head_dim
    );
        case (phase)
            P_QKV_Q,
            P_QKV_K,
            P_QKV_V,
            P_PROJ,
            P_MLP_GEMM2: return c_dim;
            P_S:         return WINDOW_TOKENS;
            P_V:         return head_dim;
            P_MLP_GEMM1: return c_mlp_dim;
            default:     return 0;
        endcase
    endfunction

    function automatic int expected_beats(input int m_dim, input int c_dim);
        return (m_dim * c_dim + ELEMS_PER_BEAT - 1) / ELEMS_PER_BEAT;
    endfunction

    function automatic string window_subdir(input int window_index);
        if (window_index < 10)
            return $sformatf("w00%0d", window_index);
        if (window_index < 100)
            return $sformatf("w0%0d", window_index);
        return $sformatf("w%0d", window_index);
    endfunction

    task automatic fail_watchdog(input string reason, input string ctx);
        $display(
            "[TB] WATCHDOG %s: context=%s stage=%0d block=%0d window=%0d sim_cycle=%0d block_deadline=%0d window_deadline=%0d",
            reason,
            ctx,
            watchdog_stage,
            watchdog_block,
            watchdog_window,
            sim_cycle,
            block_deadline_cycle,
            window_deadline_cycle
        );
        errors++;
        $fatal(1, "tb_full_swin_transformer: scoped watchdog timeout");
    endtask

    task automatic check_scope_watchdogs(input string ctx);
        if (window_watchdog_active && (sim_cycle >= window_deadline_cycle))
            fail_watchdog("window", ctx);
        if (block_watchdog_active && (sim_cycle >= block_deadline_cycle))
            fail_watchdog("block", ctx);
    endtask

    task automatic start_block_watchdog(input int stage, input int block);
        block_watchdog_active = 1'b1;
        watchdog_stage = stage;
        watchdog_block = block;
        watchdog_window = -1;
        block_deadline_cycle = sim_cycle + BLOCK_WATCHDOG_CYCLES;
    endtask

    task automatic stop_block_watchdog();
        block_watchdog_active = 1'b0;
        block_deadline_cycle = 0;
    endtask

    task automatic start_window_watchdog(
        input int stage,
        input int block,
        input int window_index
    );
        window_watchdog_active = 1'b1;
        watchdog_stage = stage;
        watchdog_block = block;
        watchdog_window = window_index;
        window_deadline_cycle = sim_cycle + WINDOW_WATCHDOG_CYCLES;
    endtask

    task automatic stop_window_watchdog();
        window_watchdog_active = 1'b0;
        watchdog_window = -1;
        window_deadline_cycle = 0;
    endtask

    task automatic arm_stage1_probe();
        dbg_stage1_probe_active = 1'b1;
        dbg_stage1_nl_seen_pre_norm1 = 0;
        dbg_stage1_nl_seen_q = 0;
        dbg_stage1_nl_seen_norm2 = 0;
        dbg_stage1_nl_seen_mlp1 = 0;
        dbg_stage1_nl_seen_mlp2 = 0;
    endtask

    task automatic disarm_stage1_probe();
        dbg_stage1_probe_active = 1'b0;
    endtask

    task automatic wait_cycles_with_watchdog(input int cycles, input string ctx);
        for (int i = 0; i < cycles; i++) begin
            @(posedge clk);
            check_scope_watchdogs(ctx);
        end
    endtask

    task automatic node_clear_all_dram(input int stage_slot);
        case (stage_slot)
            0: u_stage0.clear_all_dram();
            1: u_stage1.clear_all_dram();
            2: u_stage2.clear_all_dram();
            default: u_stage3.clear_all_dram();
        endcase
    endtask

    task automatic node_set_dram_word(
        input int stage_slot,
        input int word_idx,
        input logic [AXI_DATA_W-1:0] word
    );
        case (stage_slot)
            0: u_stage0.set_dram_word(word_idx, word);
            1: u_stage1.set_dram_word(word_idx, word);
            2: u_stage2.set_dram_word(word_idx, word);
            default: u_stage3.set_dram_word(word_idx, word);
        endcase
    endtask

    task automatic node_get_dram_word(
        input int stage_slot,
        input int word_idx,
        output logic [AXI_DATA_W-1:0] word
    );
        case (stage_slot)
            0: u_stage0.get_dram_word(word_idx, word);
            1: u_stage1.get_dram_word(word_idx, word);
            2: u_stage2.get_dram_word(word_idx, word);
            default: u_stage3.get_dram_word(word_idx, word);
        endcase
    endtask

    task automatic node_clear_output_capture(input int stage_slot);
        case (stage_slot)
            0: u_stage0.clear_output_capture(DRAM_OUT >> DRAM_ADDR_SHIFT, MAX_OUTPUT_BEATS);
            1: u_stage1.clear_output_capture(DRAM_OUT >> DRAM_ADDR_SHIFT, MAX_OUTPUT_BEATS);
            2: u_stage2.clear_output_capture(DRAM_OUT >> DRAM_ADDR_SHIFT, MAX_OUTPUT_BEATS);
            default: u_stage3.clear_output_capture(DRAM_OUT >> DRAM_ADDR_SHIFT, MAX_OUTPUT_BEATS);
        endcase
    endtask

    task automatic node_maybe_load_gelu_lut(
        input int stage_slot,
        input string lut_path
    );
        int fd;
        fd = $fopen(lut_path, "r");
        if (fd == 0) begin
            $display("[TB] GELU LUT not found at %s; keeping current ROM", lut_path);
            return;
        end
        $fclose(fd);
        case (stage_slot)
            0: $readmemh(lut_path, u_stage0.dut.u_via_top.u_processing_core.u_nl_block.u_gelu.u_gelu_lut_based.rom_data);
            1: $readmemh(lut_path, u_stage1.dut.u_via_top.u_processing_core.u_nl_block.u_gelu.u_gelu_lut_based.rom_data);
            2: $readmemh(lut_path, u_stage2.dut.u_via_top.u_processing_core.u_nl_block.u_gelu.u_gelu_lut_based.rom_data);
            default: $readmemh(lut_path, u_stage3.dut.u_via_top.u_processing_core.u_nl_block.u_gelu.u_gelu_lut_based.rom_data);
        endcase
        $display("[TB] Loaded GELU LUT from %s", lut_path);
    endtask

    always_ff @(posedge clk) begin
        automatic logic [3:0] cs;

        if (rst_n && dbg_stage1_probe_active) begin
            cs = u_stage1.dut.u_via_top.phase_id;
            if (u_stage1.dut.u_via_top.u_processing_core.nl_out_valid) begin
                if ((cs == P_NORM1) && !u_stage1.dut.u_via_top.ctrl_norm_stage_is_mlp
                        && (dbg_stage1_nl_seen_pre_norm1 == 0)) begin
                    $display(
                        "[TB][DBG] s1 pre_norm1 first NL: row=%0d col=%0d data[0]=%0d data[1]=%0d data[15]=%0d src[0]=%0d src[1]=%0d src[15]=%0d",
                        u_stage1.dut.u_via_top.agu_wr_ab_row,
                        u_stage1.dut.u_via_top.agu_wr_ab_col,
                        u_stage1.dut.u_via_top.u_processing_core.nl_out_data[0],
                        u_stage1.dut.u_via_top.u_processing_core.nl_out_data[1],
                        u_stage1.dut.u_via_top.u_processing_core.nl_out_data[15],
                        u_stage1.dut.u_via_top.u_processing_core.nl_src_data[0],
                        u_stage1.dut.u_via_top.u_processing_core.nl_src_data[1],
                        u_stage1.dut.u_via_top.u_processing_core.nl_src_data[15]
                    );
                    $display(
                        "[TB][DBG] s1 pre_norm1 LN cfg: chunks=%0d z_x=%0d z_y=%0d n_gamma=%0d rd_addr=%0d gamma[0]=%0d gamma[1]=%0d gamma[15]=%0d beta[0]=%0d beta[1]=%0d beta[15]=%0d",
                        u_stage1.dut.cfg_ln_num_chunks,
                        $signed(u_stage1.dut.cfg_ln1_z_x),
                        $signed(u_stage1.dut.cfg_ln1_z_y),
                        u_stage1.dut.cfg_ln1_n_gamma,
                        u_stage1.dut.u_via_top.u_processing_core.ln_param_rd_addr,
                        u_stage1.dut.u_via_top.u_processing_core.ln_param_gamma[0],
                        u_stage1.dut.u_via_top.u_processing_core.ln_param_gamma[1],
                        u_stage1.dut.u_via_top.u_processing_core.ln_param_gamma[15],
                        u_stage1.dut.u_via_top.u_processing_core.ln_param_beta[0],
                        u_stage1.dut.u_via_top.u_processing_core.ln_param_beta[1],
                        u_stage1.dut.u_via_top.u_processing_core.ln_param_beta[15]
                    );
                    dbg_stage1_nl_seen_pre_norm1 <= 1;
                end

                if ((cs == P_QKV_Q) && (dbg_stage1_nl_seen_q == 0)) begin
                    $display(
                        "[TB][DBG] s1 q first NL: row=%0d col=%0d data[0]=%0d data[1]=%0d data[15]=%0d src[0]=%0d src[1]=%0d src[15]=%0d",
                        u_stage1.dut.u_via_top.agu_wr_ab_row,
                        u_stage1.dut.u_via_top.agu_wr_ab_col,
                        u_stage1.dut.u_via_top.u_processing_core.nl_out_data[0],
                        u_stage1.dut.u_via_top.u_processing_core.nl_out_data[1],
                        u_stage1.dut.u_via_top.u_processing_core.nl_out_data[15],
                        u_stage1.dut.u_via_top.u_processing_core.nl_src_data[0],
                        u_stage1.dut.u_via_top.u_processing_core.nl_src_data[1],
                        u_stage1.dut.u_via_top.u_processing_core.nl_src_data[15]
                    );
                    dbg_stage1_nl_seen_q <= 1;
                end

                if ((cs == P_NORM1) && u_stage1.dut.u_via_top.ctrl_norm_stage_is_mlp
                        && (dbg_stage1_nl_seen_norm2 == 0)) begin
                    $display(
                        "[TB][DBG] s1 norm2 first NL: row=%0d col=%0d data[0]=%0d data[1]=%0d data[15]=%0d src[0]=%0d src[1]=%0d src[15]=%0d",
                        u_stage1.dut.u_via_top.agu_wr_ab_row,
                        u_stage1.dut.u_via_top.agu_wr_ab_col,
                        u_stage1.dut.u_via_top.u_processing_core.nl_out_data[0],
                        u_stage1.dut.u_via_top.u_processing_core.nl_out_data[1],
                        u_stage1.dut.u_via_top.u_processing_core.nl_out_data[15],
                        u_stage1.dut.u_via_top.u_processing_core.nl_src_data[0],
                        u_stage1.dut.u_via_top.u_processing_core.nl_src_data[1],
                        u_stage1.dut.u_via_top.u_processing_core.nl_src_data[15]
                    );
                    dbg_stage1_nl_seen_norm2 <= 1;
                end

                if ((cs == P_MLP_GEMM1) && (dbg_stage1_nl_seen_mlp1 == 0)) begin
                    $display(
                        "[TB][DBG] s1 mlp1 first NL: row=%0d col=%0d data[0]=%0d data[1]=%0d data[15]=%0d src[0]=%0d src[1]=%0d src[15]=%0d",
                        u_stage1.dut.u_via_top.agu_wr_ab_row,
                        u_stage1.dut.u_via_top.agu_wr_ab_col,
                        u_stage1.dut.u_via_top.u_processing_core.nl_out_data[0],
                        u_stage1.dut.u_via_top.u_processing_core.nl_out_data[1],
                        u_stage1.dut.u_via_top.u_processing_core.nl_out_data[15],
                        u_stage1.dut.u_via_top.u_processing_core.nl_src_data[0],
                        u_stage1.dut.u_via_top.u_processing_core.nl_src_data[1],
                        u_stage1.dut.u_via_top.u_processing_core.nl_src_data[15]
                    );
                    dbg_stage1_nl_seen_mlp1 <= 1;
                end

                if ((cs == P_MLP_GEMM2) && (dbg_stage1_nl_seen_mlp2 == 0)) begin
                    $display(
                        "[TB][DBG] s1 mlp2 first NL: row=%0d col=%0d data[0]=%0d data[1]=%0d data[15]=%0d src[0]=%0d src[1]=%0d src[15]=%0d",
                        u_stage1.dut.u_via_top.agu_wr_ab_row,
                        u_stage1.dut.u_via_top.agu_wr_ab_col,
                        u_stage1.dut.u_via_top.u_processing_core.nl_out_data[0],
                        u_stage1.dut.u_via_top.u_processing_core.nl_out_data[1],
                        u_stage1.dut.u_via_top.u_processing_core.nl_out_data[15],
                        u_stage1.dut.u_via_top.u_processing_core.nl_src_data[0],
                        u_stage1.dut.u_via_top.u_processing_core.nl_src_data[1],
                        u_stage1.dut.u_via_top.u_processing_core.nl_src_data[15]
                    );
                    dbg_stage1_nl_seen_mlp2 <= 1;
                end
            end
        end
    end

    task automatic axi_write(
        input int stage_slot,
        input logic [AXI_LITE_ADDR_W-1:0] addr,
        input logic [AXI_LITE_DATA_W-1:0] data
    );
        @(posedge clk);
        check_scope_watchdogs("axi_write_issue");
        s_axi_awaddr[stage_slot]  <= addr;
        s_axi_awvalid[stage_slot] <= 1'b1;
        s_axi_wdata[stage_slot]   <= data;
        s_axi_wstrb[stage_slot]   <= 4'hF;
        s_axi_wvalid[stage_slot]  <= 1'b1;
        fork
            begin
                @(posedge clk iff s_axi_awready[stage_slot]);
                s_axi_awvalid[stage_slot] <= 1'b0;
            end
            begin
                @(posedge clk iff s_axi_wready[stage_slot]);
                s_axi_wvalid[stage_slot] <= 1'b0;
            end
        join
        @(posedge clk iff s_axi_bvalid[stage_slot]);
        check_scope_watchdogs("axi_bvalid");
    endtask

    task automatic program_static_dram_bases(input int stage_slot);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_DRAM_ACT),       DRAM_ACT);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_DRAM_OUT),       DRAM_OUT);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_DRAM_WT_Q),      DRAM_WT_Q);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_DRAM_WT_K),      DRAM_WT_K);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_DRAM_WT_V),      DRAM_WT_V);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_DRAM_WT_PROJ),   DRAM_WT_PROJ);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_DRAM_WT_M1),     DRAM_WT_M1);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_DRAM_WT_M2),     DRAM_WT_M2);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_DRAM_BIAS_Q),    DRAM_BIAS_Q);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_DRAM_BIAS_K),    DRAM_BIAS_K);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_DRAM_BIAS_V),    DRAM_BIAS_V);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_DRAM_BIAS_PROJ), DRAM_BIAS_PROJ);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_DRAM_BIAS_M1),   DRAM_BIAS_M1);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_DRAM_BIAS_M2),   DRAM_BIAS_M2);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_DRAM_BIAS_RPB),  DRAM_BIAS_RPB);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_DRAM_LN_NORM1),  DRAM_LN_NORM1);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_DRAM_LN_NORM2),  DRAM_LN_NORM2);
    endtask

    task automatic hard_reset_dut();
        s_axi_awvalid = '0;
        s_axi_wvalid  = '0;
        s_axi_arvalid = '0;
        rst_n = 1'b0;
        repeat (8) @(posedge clk);
        rst_n = 1'b1;
        repeat (4) @(posedge clk);
        for (int stage_idx = 0; stage_idx < NUM_STAGES; stage_idx++)
            stage_started_once[stage_idx] = 1'b0;
    endtask

    task automatic reset_stage_node_for_block(input int stage_slot);
        node_clear_all_dram(stage_slot);
    endtask

    task automatic program_window_cfg(input int stage_slot);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_M_DIM),               cfg_words[2]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_C_DIM),               cfg_words[3]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_C_MLP_DIM),           cfg_words[4]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_NUM_HEADS),           cfg_words[5]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_HEAD_DIM),            cfg_words[6]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_USE_RELU),            cfg_words[7]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_REQUANT_SHIFT),       cfg_words[8]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_GELU_Q_SCALE),        cfg_words[9]);
    endtask

    task automatic program_window_tail_cfg(input int stage_slot);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_LN_NUM_CHUNKS),       cfg_words[17]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_LN_CFG),              cfg_words[18]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_LN2_CFG),             cfg_words[48]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_AM_IS_LAST_ROW_WIN),  cfg_words[23]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_AM_IS_LAST_COL_WIN),  cfg_words[24]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_USE_SHIFT_WIN),       cfg_words[38]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_SOFTMAX_SCALE_M),     cfg_words[39]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_SOFTMAX_SCALE_SHIFT), cfg_words[40]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_CTRL), 32'h0000_0008);
    endtask

    task automatic program_window_edge_cfg(input int stage_slot);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_AM_IS_LAST_ROW_WIN), cfg_words[23]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_AM_IS_LAST_COL_WIN), cfg_words[24]);
    endtask

    task automatic program_phase_requant_cfg(
        input int stage_slot,
        input int c_dim,
        input int c_mlp_dim,
        input int head_dim
    );
        int idx;
        for (int phase = 0; phase < PHASE_COUNT; phase++) begin
            axi_write(stage_slot, AXI_LITE_ADDR_W'(W_REQUANT_PHASE_SEL), 32'(phase));
            for (int ch = 0; ch < c_mlp_dim; ch++) begin
                idx = phase * MAX_REQUANT_CHANNELS + ch;
                axi_write(stage_slot, AXI_LITE_ADDR_W'(W_REQUANT_CHANNEL_SEL), 32'(ch));
                axi_write(stage_slot, AXI_LITE_ADDR_W'(W_REQUANT_MULT), mem_requant_multiplier[idx]);
                axi_write(
                    stage_slot,
                    AXI_LITE_ADDR_W'(W_REQUANT_CFG),
                    {mem_requant_use_dyadic[idx][0], 15'd0, mem_requant_zero_point[idx], mem_requant_shift[idx]}
                );
            end
        end
    endtask

    task automatic program_residual_cfg(input int stage_slot);
        for (int slot = 0; slot < 2; slot++) begin
            axi_write(stage_slot, AXI_LITE_ADDR_W'(W_RESIDUAL_SEL), 32'(slot));
            axi_write(stage_slot, AXI_LITE_ADDR_W'(W_RESIDUAL_A_MULT), mem_residual_a_multiplier[slot]);
            axi_write(
                stage_slot,
                AXI_LITE_ADDR_W'(W_RESIDUAL_A_CFG),
                {16'd0, mem_residual_a_zero_point[slot], mem_residual_a_shift[slot]}
            );
            axi_write(stage_slot, AXI_LITE_ADDR_W'(W_RESIDUAL_B_MULT), mem_residual_b_multiplier[slot]);
            axi_write(
                stage_slot,
                AXI_LITE_ADDR_W'(W_RESIDUAL_B_CFG),
                {16'd0, mem_residual_b_zero_point[slot], mem_residual_b_shift[slot]}
            );
            axi_write(
                stage_slot,
                AXI_LITE_ADDR_W'(W_RESIDUAL_OUT_CFG),
                {mem_residual_enable[slot][0], 23'd0, mem_residual_out_zero_point[slot]}
            );
        end
    endtask

    task automatic clear_global_buffers(input int token_count, input int c_dim);
        int total_elems;
        total_elems = token_count * c_dim;
        for (int i = 0; i < total_elems; i++) begin
            mem_actual_input_global[i]  = '0;
            mem_actual_output_global[i] = '0;
        end
        for (int token = 0; token < token_count; token++) begin
            input_visit_count[token]  = 0;
            output_visit_count[token] = 0;
        end
    endtask

    task automatic load_and_pack_weight(
        input int stage_slot,
        input string path,
        input logic [31:0] base_addr,
        input int rows,
        input int cols,
        input string name
    );
        int beat_idx;
        int chunks;
        $readmemh(path, mem_i8_buf);
        chunks = (cols + SA_DIM - 1) / SA_DIM;
        beat_idx = 0;
        for (int ch = 0; ch < chunks; ch++) begin
            for (int row = 0; row < rows; row++) begin
                for (int s = 0; s < BEATS_PER_ROW; s++) begin
                    logic [AXI_DATA_W-1:0] word;
                    word = '0;
                    for (int e = 0; e < ELEMS_PER_BEAT; e++) begin
                        int lane;
                        int col;
                        lane = s * ELEMS_PER_BEAT + e;
                        if (lane < SA_DIM) begin
                            col = ch * SA_DIM + lane;
                            if (col < cols)
                                word[e*8 +: 8] = mem_i8_buf[row * cols + col];
                        end
                    end
                    node_set_dram_word(stage_slot, (base_addr >> DRAM_ADDR_SHIFT) + beat_idx, word);
                    beat_idx++;
                end
            end
        end
        $display("[TB] Packed WT %-5s: %0d beats at 0x%08h", name, beat_idx, base_addr);
    endtask

    task automatic load_and_pack_bias(
        input int stage_slot,
        input string path,
        input logic [31:0] base_addr,
        input int length,
        input string name
    );
        int num_rows;
        int beat_idx;
        $readmemh(path, mem_i32_buf);
        num_rows = (length + SA_DIM - 1) / SA_DIM;
        beat_idx = 0;
        for (int row = 0; row < num_rows; row++) begin
            for (int s = 0; s < BIAS_BEATS_PER_ROW; s++) begin
                logic [AXI_DATA_W-1:0] word;
                word = '0;
                for (int e = 0; e < ELEMS_PER_BIAS_BEAT; e++) begin
                    int lane;
                    int idx;
                    lane = s * ELEMS_PER_BIAS_BEAT + e;
                    if (lane < SA_DIM) begin
                        idx = row * SA_DIM + lane;
                        if (idx < length)
                            word[e*BIAS_WIDTH +: BIAS_WIDTH] = mem_i32_buf[idx];
                    end
                end
                node_set_dram_word(stage_slot, (base_addr >> DRAM_ADDR_SHIFT) + beat_idx, word);
                beat_idx++;
            end
        end
        $display("[TB] Packed BIAS %-5s: %0d beats at 0x%08h", name, beat_idx, base_addr);
    endtask

    task automatic pack_rpb_to_dram(
        input int stage_slot,
        input int num_heads,
        input logic [31:0] src [],
        input string name
    );
        int beat_idx;
        beat_idx = 0;
        for (int head = 0; head < num_heads; head++) begin
            for (int row = 0; row < SM_VECTOR_DIM; row++) begin
                for (int chunk = 0; chunk < RPB_ROW_WORDS; chunk++) begin
                    for (int s = 0; s < BIAS_BEATS_PER_ROW; s++) begin
                        logic [AXI_DATA_W-1:0] word;
                        word = '0;
                        for (int e = 0; e < ELEMS_PER_BIAS_BEAT; e++) begin
                            int lane;
                            int col;
                            int idx;
                            lane = s * ELEMS_PER_BIAS_BEAT + e;
                            col = chunk * SA_DIM + lane;
                            idx = head * SM_VECTOR_DIM * RPB_ROW_STRIDE + row * RPB_ROW_STRIDE + col;
                            if (col < SM_VECTOR_DIM)
                                word[e*BIAS_WIDTH +: BIAS_WIDTH] = src[idx];
                        end
                        node_set_dram_word(stage_slot, (DRAM_BIAS_RPB >> DRAM_ADDR_SHIFT) + beat_idx, word);
                        beat_idx++;
                    end
                end
            end
        end
        $display("[TB] Packed BIAS %-5s: %0d beats at 0x%08h", name, beat_idx, DRAM_BIAS_RPB);
    endtask

    task automatic pack_ln_to_dram(
        input int stage_slot,
        input logic [31:0] base_addr,
        input int num_chunks,
        input logic [LN_PARAM_ROW_W-1:0] src [],
        input string name
    );
        localparam int GAMMA_BITS  = SA_DIM * DATA_WIDTH;
        localparam int BETA_BITS   = SA_DIM * 16;
        localparam int BEATS_GAMMA = (GAMMA_BITS + AXI_DATA_W - 1) / AXI_DATA_W;
        localparam int BEATS_BETA  = (BETA_BITS  + AXI_DATA_W - 1) / AXI_DATA_W;
        int beat_idx;
        logic [AXI_DATA_W-1:0] word;
        beat_idx = 0;
        for (int ch = 0; ch < num_chunks; ch++) begin
            for (int s = 0; s < BEATS_GAMMA; s++) begin
                word = '0;
                for (int b = 0; b < AXI_DATA_W; b++) begin
                    int bit_in_gamma;
                    bit_in_gamma = s * AXI_DATA_W + b;
                    if (bit_in_gamma < GAMMA_BITS)
                        word[b] = src[ch][bit_in_gamma];
                end
                node_set_dram_word(stage_slot, (base_addr >> DRAM_ADDR_SHIFT) + beat_idx, word);
                beat_idx++;
            end
            for (int s = 0; s < BEATS_BETA; s++) begin
                word = '0;
                for (int b = 0; b < AXI_DATA_W; b++) begin
                    int bit_in_beta;
                    bit_in_beta = s * AXI_DATA_W + b;
                    if (bit_in_beta < BETA_BITS)
                        word[b] = src[ch][GAMMA_BITS + bit_in_beta];
                end
                node_set_dram_word(stage_slot, (base_addr >> DRAM_ADDR_SHIFT) + beat_idx, word);
                beat_idx++;
            end
        end
        $display("[TB] Packed LN %-5s: %0d beats at 0x%08h", name, beat_idx, base_addr);
    endtask

    task automatic pack_fmib_to_dram(input int stage_slot, input int c_dim);
        int beat_idx;
        beat_idx = 0;
        for (int col = 0; col < c_dim; col++) begin
            for (int m_tile = 0; m_tile < MAX_M_TILES; m_tile++) begin
                for (int s = 0; s < BEATS_PER_ROW; s++) begin
                    logic [AXI_DATA_W-1:0] word;
                    word = '0;
                    for (int e = 0; e < ELEMS_PER_BEAT; e++) begin
                        int lane;
                        int src_idx;
                        lane = s * ELEMS_PER_BEAT + e;
                        if (lane < SA_DIM) begin
                            src_idx = (m_tile * c_dim + col) * SA_DIM + lane;
                            word[e*8 +: 8] = mem_fmib_x[src_idx];
                        end
                    end
                    node_set_dram_word(stage_slot, (DRAM_ACT >> DRAM_ADDR_SHIFT) + beat_idx, word);
                    beat_idx++;
                end
            end
        end
        $display("[TB] Packed FMIB: %0d beats at 0x%08h", beat_idx, DRAM_ACT);
    endtask

    task automatic load_block_shared(
        input int stage_slot,
        input string block_dir,
        input int c_dim,
        input int c_mlp_dim,
        input int num_heads
    );
        int c_chunks;
        c_chunks = c_dim / SA_DIM;

        $display("[TB] Loading shared block vectors from %s", block_dir);

        load_and_pack_weight(stage_slot, {block_dir, "/w_q.mem"},  DRAM_WT_Q,    c_dim,     c_dim,     "Q");
        load_and_pack_weight(stage_slot, {block_dir, "/w_k.mem"},  DRAM_WT_K,    c_dim,     c_dim,     "K");
        load_and_pack_weight(stage_slot, {block_dir, "/w_v.mem"},  DRAM_WT_V,    c_dim,     c_dim,     "V");
        load_and_pack_weight(stage_slot, {block_dir, "/w_o.mem"},  DRAM_WT_PROJ, c_dim,     c_dim,     "PROJ");
        load_and_pack_weight(stage_slot, {block_dir, "/w_m1.mem"}, DRAM_WT_M1,   c_dim,     c_mlp_dim, "MLP1");
        load_and_pack_weight(stage_slot, {block_dir, "/w_m2.mem"}, DRAM_WT_M2,   c_mlp_dim, c_dim,     "MLP2");

        load_and_pack_bias(stage_slot, {block_dir, "/b_q.mem"},  DRAM_BIAS_Q,    c_dim,     "Q");
        load_and_pack_bias(stage_slot, {block_dir, "/b_k.mem"},  DRAM_BIAS_K,    c_dim,     "K");
        load_and_pack_bias(stage_slot, {block_dir, "/b_v.mem"},  DRAM_BIAS_V,    c_dim,     "V");
        load_and_pack_bias(stage_slot, {block_dir, "/b_o.mem"},  DRAM_BIAS_PROJ, c_dim,     "PROJ");
        load_and_pack_bias(stage_slot, {block_dir, "/b_m1.mem"}, DRAM_BIAS_M1,   c_mlp_dim, "MLP1");
        load_and_pack_bias(stage_slot, {block_dir, "/b_m2.mem"}, DRAM_BIAS_M2,   c_dim,     "MLP2");

        $readmemh({block_dir, "/ln1_params.mem"}, mem_ln1);
        $readmemh({block_dir, "/ln2_params.mem"}, mem_ln2);
        pack_ln_to_dram(stage_slot, DRAM_LN_NORM1, c_chunks, mem_ln1, "NORM1");
        pack_ln_to_dram(stage_slot, DRAM_LN_NORM2, c_chunks, mem_ln2, "NORM2");

        $readmemh({block_dir, "/requant_multiplier.mem"}, mem_requant_multiplier);
        $readmemh({block_dir, "/requant_shift.mem"},      mem_requant_shift);
        $readmemh({block_dir, "/requant_zero_point.mem"}, mem_requant_zero_point);
        $readmemh({block_dir, "/requant_use_dyadic.mem"}, mem_requant_use_dyadic);

        $readmemh({block_dir, "/residual_enable.mem"},         mem_residual_enable);
        $readmemh({block_dir, "/residual_a_multiplier.mem"},   mem_residual_a_multiplier);
        $readmemh({block_dir, "/residual_a_shift.mem"},        mem_residual_a_shift);
        $readmemh({block_dir, "/residual_a_zero_point.mem"},   mem_residual_a_zero_point);
        $readmemh({block_dir, "/residual_b_multiplier.mem"},   mem_residual_b_multiplier);
        $readmemh({block_dir, "/residual_b_shift.mem"},        mem_residual_b_shift);
        $readmemh({block_dir, "/residual_b_zero_point.mem"},   mem_residual_b_zero_point);
        $readmemh({block_dir, "/residual_out_zero_point.mem"}, mem_residual_out_zero_point);
        node_maybe_load_gelu_lut(stage_slot, {block_dir, "/gelu_lut.mem"});
    endtask

    task automatic load_window_vectors(
        input int stage_slot,
        input string window_dir,
        input int num_heads
    );
        $display("[TB] Loading window vectors from %s", window_dir);
        $readmemh({window_dir, "/config_words.mem"}, cfg_words);
        $readmemh({window_dir, "/fmib_x_col.mem"}, mem_fmib_x);
        $readmemh({window_dir, "/expected_final.mem"}, mem_expect_window);
        $readmemh({window_dir, "/scatter_indices.mem"}, mem_scatter_indices);
        $readmemh({window_dir, "/b_rpb.mem"}, mem_b_rpb);
        pack_rpb_to_dram(stage_slot, num_heads, mem_b_rpb, "RPB");
    endtask

    task automatic reconstruct_input_window(input int c_dim);
        for (int local_token = 0; local_token < WINDOW_TOKENS; local_token++) begin
            int global_token;
            int tile;
            int lane;
            global_token = mem_scatter_indices[local_token];
            input_visit_count[global_token] = input_visit_count[global_token] + 1;
            tile = local_token / SA_DIM;
            lane = local_token % SA_DIM;
            for (int col = 0; col < c_dim; col++) begin
                int src_idx;
                src_idx = (tile * c_dim + col) * SA_DIM + lane;
                mem_actual_input_global[global_token * c_dim + col] = mem_fmib_x[src_idx];
            end
        end
    endtask

    task automatic compare_global_tensor(
        input string path,
        input string tag,
        input int stage,
        input int block,
        input int token_count,
        input int c_dim,
        input logic [7:0] actual [],
        input int visits []
    );
        int elem_count;
        int mismatch_count;
        int visit_errors;

        elem_count = token_count * c_dim;
        mismatch_count = 0;
        visit_errors = 0;
        $readmemh(path, mem_global_ref);

        for (int token = 0; token < token_count; token++) begin
            if (visits[token] != 1) begin
                if (visit_errors < 16)
                    $display("[TB] %s VISIT ERR s%0d b%0d token=%0d visits=%0d", tag, stage, block, token, visits[token]);
                visit_errors++;
            end
        end

        for (int idx = 0; idx < elem_count; idx++) begin
            logic signed [7:0] got;
            logic signed [7:0] exp;
            got = $signed(actual[idx]);
            exp = $signed(mem_global_ref[idx]);
            if (got !== exp) begin
                if (mismatch_count < 32)
                    $display("[TB] %s MISMATCH s%0d b%0d idx=%0d got=%0d exp=%0d", tag, stage, block, idx, $signed(got), $signed(exp));
                mismatch_count++;
            end
        end

        $display("[TB] %s compare s%0d b%0d: mismatches=%0d visit_errors=%0d", tag, stage, block, mismatch_count, visit_errors);
        errors += mismatch_count + visit_errors;
    endtask

    task automatic verify_window_output(
        input int stage_slot,
        input int stage,
        input int block,
        input int window_index,
        input int c_dim
    );
        int beats_expected;
        beats_expected = expected_beats(WINDOW_TOKENS, c_dim);

        wait_cycles_with_watchdog(4, "window_writeback_settle");

        if (int'(wb_beat_cnt_stage[stage_slot]) != beats_expected) begin
            $display(
                "[TB] WINDOW BEAT ERR s%0d b%0d w%0d got=%0d exp=%0d",
                stage,
                block,
                window_index,
                int'(wb_beat_cnt_stage[stage_slot]),
                beats_expected
            );
            errors++;
            $fatal(1, "tb_full_swin_transformer: window beat-count mismatch");
        end

        for (int beat = 0; beat < beats_expected; beat++) begin
            logic [AXI_DATA_W-1:0] word;
            node_get_dram_word(stage_slot, (DRAM_OUT >> DRAM_ADDR_SHIFT) + beat, word);
            for (int b = 0; b < ELEMS_PER_BEAT; b++) begin
                int flat_idx;
                flat_idx = beat * ELEMS_PER_BEAT + b;
                if (flat_idx < WINDOW_TOKENS * c_dim) begin
                    logic signed [7:0] got;
                    logic signed [7:0] exp;
                    int local_token;
                    int col;
                    int global_token;
                    got = $signed(word[b*8 +: 8]);
                    exp = $signed(mem_expect_window[flat_idx]);
                    if (got !== exp) begin
                        $display(
                            "[TB] WINDOW MISMATCH s%0d b%0d w%0d idx=%0d got=%0d exp=%0d",
                            stage,
                            block,
                            window_index,
                            flat_idx,
                            $signed(got),
                            $signed(exp)
                        );
                        errors++;
                        $fatal(1, "tb_full_swin_transformer: first window mismatch");
                    end

                    local_token = flat_idx / c_dim;
                    col = flat_idx % c_dim;
                    global_token = mem_scatter_indices[local_token];
                    mem_actual_output_global[global_token * c_dim + col] = word[b*8 +: 8];
                    if (col == 0)
                        output_visit_count[global_token] = output_visit_count[global_token] + 1;
                end
            end
        end

        $display("[TB] Window compare s%0d b%0d w%0d: PASS", stage, block, window_index);
    endtask

    task automatic wait_for_irq_rise(
        input int stage_slot,
        input int stage,
        input int block,
        input int window_index
    );
        logic [31:0] start_cmd;
        bit prev_irq;
        bit saw_rise;
        int timeout_cnt;

        saw_rise = 1'b0;
        timeout_cnt = 0;
        prev_irq = irq[stage_slot];

        if (!overall_started) begin
            overall_started = 1'b1;
            overall_start_cycle = sim_cycle;
        end

        if (stage_started_once[stage_slot])
            start_cmd = 32'h0000_000D;
        else
            start_cmd = 32'h0000_0009;
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_CTRL), start_cmd);
        stage_started_once[stage_slot] = 1'b1;

        while (!saw_rise && timeout_cnt < TIMEOUT_CYCLES) begin
            @(posedge clk);
            check_scope_watchdogs("wait_for_irq_rise");
            saw_rise = irq[stage_slot] && !prev_irq;
            prev_irq = irq[stage_slot];
            timeout_cnt++;
        end

        if (!saw_rise) begin
            $display(
                "[TB] IRQ TIMEOUT s%0d b%0d w%0d sim_cycle=%0d block_deadline=%0d window_deadline=%0d",
                stage,
                block,
                window_index,
                sim_cycle,
                block_deadline_cycle,
                window_deadline_cycle
            );
            errors++;
            $fatal(1, "tb_full_swin_transformer: timeout");
        end
    endtask

    task automatic debug_check_stage0_cfg();
        int idx;

        if (u_stage0.dut.cfg_m_dim !== cfg_words[2])
            $display("[TB][DBG] cfg_m_dim mismatch got=%0d exp=%0d", u_stage0.dut.cfg_m_dim, cfg_words[2]);
        if (u_stage0.dut.cfg_c_dim !== cfg_words[3])
            $display("[TB][DBG] cfg_c_dim mismatch got=%0d exp=%0d", u_stage0.dut.cfg_c_dim, cfg_words[3]);
        if (u_stage0.dut.cfg_c_mlp_dim !== cfg_words[4])
            $display("[TB][DBG] cfg_c_mlp_dim mismatch got=%0d exp=%0d", u_stage0.dut.cfg_c_mlp_dim, cfg_words[4]);
        if (u_stage0.dut.cfg_num_heads !== cfg_words[5])
            $display("[TB][DBG] cfg_num_heads mismatch got=%0d exp=%0d", u_stage0.dut.cfg_num_heads, cfg_words[5]);
        if (u_stage0.dut.cfg_head_dim !== cfg_words[6])
            $display("[TB][DBG] cfg_head_dim mismatch got=%0d exp=%0d", u_stage0.dut.cfg_head_dim, cfg_words[6]);
        if (u_stage0.dut.cfg_dram_wt_q !== DRAM_WT_Q)
            $display("[TB][DBG] cfg_dram_wt_q mismatch got=0x%08h exp=0x%08h", u_stage0.dut.cfg_dram_wt_q, DRAM_WT_Q);
        if (u_stage0.dut.cfg_dram_bias_rpb !== DRAM_BIAS_RPB)
            $display("[TB][DBG] cfg_dram_bias_rpb mismatch got=0x%08h exp=0x%08h", u_stage0.dut.cfg_dram_bias_rpb, DRAM_BIAS_RPB);

        idx = P_QKV_Q * MAX_REQUANT_CHANNELS;
        if (u_stage0.dut.cfg_requant_multiplier[P_QKV_Q][0] !== mem_requant_multiplier[idx])
            $display("[TB][DBG] Q requant mult mismatch got=%0d exp=%0d", u_stage0.dut.cfg_requant_multiplier[P_QKV_Q][0], mem_requant_multiplier[idx]);
        if (u_stage0.dut.cfg_requant_shift_by_phase[P_QKV_Q][0] !== mem_requant_shift[idx])
            $display("[TB][DBG] Q requant shift mismatch got=%0d exp=%0d", u_stage0.dut.cfg_requant_shift_by_phase[P_QKV_Q][0], mem_requant_shift[idx]);
        if (u_stage0.dut.cfg_requant_zero_point[P_QKV_Q][0] !== mem_requant_zero_point[idx])
            $display("[TB][DBG] Q requant zp mismatch got=%0d exp=%0d", u_stage0.dut.cfg_requant_zero_point[P_QKV_Q][0], mem_requant_zero_point[idx]);

        idx = P_MLP_GEMM1 * MAX_REQUANT_CHANNELS;
        if (u_stage0.dut.cfg_requant_multiplier[P_MLP_GEMM1][0] !== mem_requant_multiplier[idx])
            $display("[TB][DBG] MLP1 requant mult mismatch got=%0d exp=%0d", u_stage0.dut.cfg_requant_multiplier[P_MLP_GEMM1][0], mem_requant_multiplier[idx]);
    endtask

    task automatic debug_check_stage0_block1_cfg();
        int idx;

        if (u_stage0.dut.cfg_am_use_shift_win !== cfg_words[38][0])
            $display("[TB][DBG] block1 cfg_am_use_shift_win mismatch got=%0d exp=%0d", u_stage0.dut.cfg_am_use_shift_win, cfg_words[38][0]);
        if (u_stage0.dut.cfg_softmax_input_scale_m !== $signed(cfg_words[39]))
            $display("[TB][DBG] block1 cfg_softmax_input_scale_m mismatch got=%0d exp=%0d", u_stage0.dut.cfg_softmax_input_scale_m, $signed(cfg_words[39]));
        if (u_stage0.dut.cfg_softmax_input_scale_shift !== $signed(cfg_words[40][7:0]))
            $display("[TB][DBG] block1 cfg_softmax_input_scale_shift mismatch got=%0d exp=%0d", $signed(u_stage0.dut.cfg_softmax_input_scale_shift), $signed(cfg_words[40][7:0]));

        for (int slot = 0; slot < 2; slot++) begin
            if (u_stage0.dut.cfg_residual_enable[slot] !== mem_residual_enable[slot][0])
                $display("[TB][DBG] block1 residual_enable[%0d] mismatch got=%0d exp=%0d", slot, u_stage0.dut.cfg_residual_enable[slot], mem_residual_enable[slot][0]);
            if (u_stage0.dut.cfg_residual_a_multiplier[slot] !== $signed(mem_residual_a_multiplier[slot]))
                $display("[TB][DBG] block1 residual_a_multiplier[%0d] mismatch got=%0d exp=%0d", slot, u_stage0.dut.cfg_residual_a_multiplier[slot], $signed(mem_residual_a_multiplier[slot]));
            if (u_stage0.dut.cfg_residual_a_shift[slot] !== mem_residual_a_shift[slot])
                $display("[TB][DBG] block1 residual_a_shift[%0d] mismatch got=%0d exp=%0d", slot, u_stage0.dut.cfg_residual_a_shift[slot], mem_residual_a_shift[slot]);
            if (u_stage0.dut.cfg_residual_a_zero_point[slot] !== $signed(mem_residual_a_zero_point[slot]))
                $display("[TB][DBG] block1 residual_a_zero_point[%0d] mismatch got=%0d exp=%0d", slot, $signed(u_stage0.dut.cfg_residual_a_zero_point[slot]), $signed(mem_residual_a_zero_point[slot]));
            if (u_stage0.dut.cfg_residual_b_multiplier[slot] !== $signed(mem_residual_b_multiplier[slot]))
                $display("[TB][DBG] block1 residual_b_multiplier[%0d] mismatch got=%0d exp=%0d", slot, u_stage0.dut.cfg_residual_b_multiplier[slot], $signed(mem_residual_b_multiplier[slot]));
            if (u_stage0.dut.cfg_residual_b_shift[slot] !== mem_residual_b_shift[slot])
                $display("[TB][DBG] block1 residual_b_shift[%0d] mismatch got=%0d exp=%0d", slot, u_stage0.dut.cfg_residual_b_shift[slot], mem_residual_b_shift[slot]);
            if (u_stage0.dut.cfg_residual_b_zero_point[slot] !== $signed(mem_residual_b_zero_point[slot]))
                $display("[TB][DBG] block1 residual_b_zero_point[%0d] mismatch got=%0d exp=%0d", slot, $signed(u_stage0.dut.cfg_residual_b_zero_point[slot]), $signed(mem_residual_b_zero_point[slot]));
            if (u_stage0.dut.cfg_residual_out_zero_point[slot] !== $signed(mem_residual_out_zero_point[slot]))
                $display("[TB][DBG] block1 residual_out_zero_point[%0d] mismatch got=%0d exp=%0d", slot, $signed(u_stage0.dut.cfg_residual_out_zero_point[slot]), $signed(mem_residual_out_zero_point[slot]));
        end

        idx = P_PROJ * MAX_REQUANT_CHANNELS;
        if (u_stage0.dut.cfg_requant_multiplier[P_PROJ][0] !== mem_requant_multiplier[idx])
            $display("[TB][DBG] block1 proj requant_mult[0] mismatch got=%0d exp=%0d", u_stage0.dut.cfg_requant_multiplier[P_PROJ][0], mem_requant_multiplier[idx]);
        if (u_stage0.dut.cfg_requant_shift_by_phase[P_PROJ][0] !== mem_requant_shift[idx])
            $display("[TB][DBG] block1 proj requant_shift[0] mismatch got=%0d exp=%0d", u_stage0.dut.cfg_requant_shift_by_phase[P_PROJ][0], mem_requant_shift[idx]);
        if (u_stage0.dut.cfg_requant_zero_point[P_PROJ][0] !== mem_requant_zero_point[idx])
            $display("[TB][DBG] block1 proj requant_zp[0] mismatch got=%0d exp=%0d", u_stage0.dut.cfg_requant_zero_point[P_PROJ][0], mem_requant_zero_point[idx]);

        idx = P_MLP_GEMM2 * MAX_REQUANT_CHANNELS;
        if (u_stage0.dut.cfg_requant_multiplier[P_MLP_GEMM2][0] !== mem_requant_multiplier[idx])
            $display("[TB][DBG] block1 mlp2 requant_mult[0] mismatch got=%0d exp=%0d", u_stage0.dut.cfg_requant_multiplier[P_MLP_GEMM2][0], mem_requant_multiplier[idx]);
        if (u_stage0.dut.cfg_requant_shift_by_phase[P_MLP_GEMM2][0] !== mem_requant_shift[idx])
            $display("[TB][DBG] block1 mlp2 requant_shift[0] mismatch got=%0d exp=%0d", u_stage0.dut.cfg_requant_shift_by_phase[P_MLP_GEMM2][0], mem_requant_shift[idx]);
        if (u_stage0.dut.cfg_requant_zero_point[P_MLP_GEMM2][0] !== mem_requant_zero_point[idx])
            $display("[TB][DBG] block1 mlp2 requant_zp[0] mismatch got=%0d exp=%0d", u_stage0.dut.cfg_requant_zero_point[P_MLP_GEMM2][0], mem_requant_zero_point[idx]);
    endtask

    task automatic debug_check_stage0_block1_fmib();
        int mismatch_count;

        mismatch_count = 0;
        for (int beat = 0; beat < S0_C_DIM * MAX_M_TILES * BEATS_PER_ROW; beat++) begin
            logic [AXI_DATA_W-1:0] got_word;
            logic [AXI_DATA_W-1:0] exp_word;
            int col;
            int m_tile;
            int s;

            exp_word = '0;
            col = beat / (MAX_M_TILES * BEATS_PER_ROW);
            m_tile = (beat / BEATS_PER_ROW) % MAX_M_TILES;
            s = beat % BEATS_PER_ROW;
            for (int e = 0; e < ELEMS_PER_BEAT; e++) begin
                int lane;
                int src_idx;
                lane = s * ELEMS_PER_BEAT + e;
                if (lane < SA_DIM) begin
                    src_idx = (m_tile * S0_C_DIM + col) * SA_DIM + lane;
                    exp_word[e*8 +: 8] = mem_fmib_x[src_idx];
                end
            end

            node_get_dram_word(0, (DRAM_ACT >> DRAM_ADDR_SHIFT) + beat, got_word);
            if (got_word !== exp_word) begin
                if (mismatch_count < 8) begin
                    $display(
                        "[TB][DBG] block1 fmib beat %0d mismatch got=%h exp=%h col=%0d tile=%0d s=%0d",
                        beat,
                        got_word,
                        exp_word,
                        col,
                        m_tile,
                        s
                    );
                end
                mismatch_count++;
            end
        end
        if (mismatch_count != 0)
            $display("[TB][DBG] block1 fmib total mismatches=%0d", mismatch_count);
    endtask

    task automatic debug_check_stage0_block1_rpb();
        for (int beat = 0; beat < 4; beat++) begin
            logic [AXI_DATA_W-1:0] got_word;
            logic [AXI_DATA_W-1:0] exp_word;
            int head;
            int row;
            int chunk;
            int s;

            exp_word = '0;
            head = 0;
            row = (beat / (RPB_ROW_WORDS * BIAS_BEATS_PER_ROW)) % SM_VECTOR_DIM;
            chunk = (beat / BIAS_BEATS_PER_ROW) % RPB_ROW_WORDS;
            s = beat % BIAS_BEATS_PER_ROW;
            for (int e = 0; e < ELEMS_PER_BIAS_BEAT; e++) begin
                int lane;
                int col;
                int idx;
                lane = s * ELEMS_PER_BIAS_BEAT + e;
                col = chunk * SA_DIM + lane;
                idx = head * SM_VECTOR_DIM * RPB_ROW_STRIDE + row * RPB_ROW_STRIDE + col;
                if (col < SM_VECTOR_DIM)
                    exp_word[e*BIAS_WIDTH +: BIAS_WIDTH] = mem_b_rpb[idx];
            end

            node_get_dram_word(0, (DRAM_BIAS_RPB >> DRAM_ADDR_SHIFT) + beat, got_word);
            if (got_word !== exp_word) begin
                $display(
                    "[TB][DBG] block1 rpb beat %0d mismatch got=%h exp=%h row=%0d chunk=%0d s=%0d",
                    beat,
                    got_word,
                    exp_word,
                    row,
                    chunk,
                    s
                );
            end
        end
    endtask

    task automatic debug_check_stage1_cfg();
        int idx;

        if (u_stage1.dut.cfg_m_dim !== cfg_words[2])
            $display("[TB][DBG] s1 cfg_m_dim mismatch got=%0d exp=%0d", u_stage1.dut.cfg_m_dim, cfg_words[2]);
        if (u_stage1.dut.cfg_c_dim !== cfg_words[3])
            $display("[TB][DBG] s1 cfg_c_dim mismatch got=%0d exp=%0d", u_stage1.dut.cfg_c_dim, cfg_words[3]);
        if (u_stage1.dut.cfg_c_mlp_dim !== cfg_words[4])
            $display("[TB][DBG] s1 cfg_c_mlp_dim mismatch got=%0d exp=%0d", u_stage1.dut.cfg_c_mlp_dim, cfg_words[4]);
        if (u_stage1.dut.cfg_num_heads !== cfg_words[5])
            $display("[TB][DBG] s1 cfg_num_heads mismatch got=%0d exp=%0d", u_stage1.dut.cfg_num_heads, cfg_words[5]);
        if (u_stage1.dut.cfg_head_dim !== cfg_words[6])
            $display("[TB][DBG] s1 cfg_head_dim mismatch got=%0d exp=%0d", u_stage1.dut.cfg_head_dim, cfg_words[6]);
        if (u_stage1.dut.cfg_dram_wt_q !== DRAM_WT_Q)
            $display("[TB][DBG] s1 cfg_dram_wt_q mismatch got=0x%08h exp=0x%08h", u_stage1.dut.cfg_dram_wt_q, DRAM_WT_Q);
        if (u_stage1.dut.cfg_dram_bias_rpb !== DRAM_BIAS_RPB)
            $display("[TB][DBG] s1 cfg_dram_bias_rpb mismatch got=0x%08h exp=0x%08h", u_stage1.dut.cfg_dram_bias_rpb, DRAM_BIAS_RPB);

        idx = P_QKV_Q * MAX_REQUANT_CHANNELS;
        if (u_stage1.dut.cfg_requant_multiplier[P_QKV_Q][0] !== mem_requant_multiplier[idx])
            $display("[TB][DBG] s1 Q requant mult mismatch got=%0d exp=%0d", u_stage1.dut.cfg_requant_multiplier[P_QKV_Q][0], mem_requant_multiplier[idx]);
        if (u_stage1.dut.cfg_requant_shift_by_phase[P_QKV_Q][0] !== mem_requant_shift[idx])
            $display("[TB][DBG] s1 Q requant shift mismatch got=%0d exp=%0d", u_stage1.dut.cfg_requant_shift_by_phase[P_QKV_Q][0], mem_requant_shift[idx]);
        if (u_stage1.dut.cfg_requant_zero_point[P_QKV_Q][0] !== mem_requant_zero_point[idx])
            $display("[TB][DBG] s1 Q requant zp mismatch got=%0d exp=%0d", u_stage1.dut.cfg_requant_zero_point[P_QKV_Q][0], mem_requant_zero_point[idx]);

        idx = P_MLP_GEMM1 * MAX_REQUANT_CHANNELS;
        if (u_stage1.dut.cfg_requant_multiplier[P_MLP_GEMM1][0] !== mem_requant_multiplier[idx])
            $display("[TB][DBG] s1 MLP1 requant mult mismatch got=%0d exp=%0d", u_stage1.dut.cfg_requant_multiplier[P_MLP_GEMM1][0], mem_requant_multiplier[idx]);
    endtask

    task automatic debug_check_stage1_block0_fmib();
        int mismatch_count;

        mismatch_count = 0;
        for (int beat = 0; beat < S1_C_DIM * MAX_M_TILES * BEATS_PER_ROW; beat++) begin
            logic [AXI_DATA_W-1:0] got_word;
            logic [AXI_DATA_W-1:0] exp_word;
            int col;
            int m_tile;
            int s;

            exp_word = '0;
            col = beat / (MAX_M_TILES * BEATS_PER_ROW);
            m_tile = (beat / BEATS_PER_ROW) % MAX_M_TILES;
            s = beat % BEATS_PER_ROW;
            for (int e = 0; e < ELEMS_PER_BEAT; e++) begin
                int lane;
                int src_idx;
                lane = s * ELEMS_PER_BEAT + e;
                if (lane < SA_DIM) begin
                    src_idx = (m_tile * S1_C_DIM + col) * SA_DIM + lane;
                    exp_word[e*8 +: 8] = mem_fmib_x[src_idx];
                end
            end

            node_get_dram_word(1, (DRAM_ACT >> DRAM_ADDR_SHIFT) + beat, got_word);
            if (got_word !== exp_word) begin
                if (mismatch_count < 8) begin
                    $display(
                        "[TB][DBG] s1 fmib beat %0d mismatch got=%h exp=%h col=%0d tile=%0d s=%0d",
                        beat,
                        got_word,
                        exp_word,
                        col,
                        m_tile,
                        s
                    );
                end
                mismatch_count++;
            end
        end
        if (mismatch_count != 0)
            $display("[TB][DBG] s1 fmib total mismatches=%0d", mismatch_count);
    endtask

    task automatic debug_check_stage1_block0_rpb();
        for (int beat = 0; beat < 4; beat++) begin
            logic [AXI_DATA_W-1:0] got_word;
            logic [AXI_DATA_W-1:0] exp_word;
            int head;
            int row;
            int chunk;
            int s;

            exp_word = '0;
            head = 0;
            row = (beat / (RPB_ROW_WORDS * BIAS_BEATS_PER_ROW)) % SM_VECTOR_DIM;
            chunk = (beat / BIAS_BEATS_PER_ROW) % RPB_ROW_WORDS;
            s = beat % BIAS_BEATS_PER_ROW;
            for (int e = 0; e < ELEMS_PER_BIAS_BEAT; e++) begin
                int lane;
                int col;
                int idx;
                lane = s * ELEMS_PER_BIAS_BEAT + e;
                col = chunk * SA_DIM + lane;
                idx = head * SM_VECTOR_DIM * RPB_ROW_STRIDE + row * RPB_ROW_STRIDE + col;
                if (col < SM_VECTOR_DIM)
                    exp_word[e*BIAS_WIDTH +: BIAS_WIDTH] = mem_b_rpb[idx];
            end

            node_get_dram_word(1, (DRAM_BIAS_RPB >> DRAM_ADDR_SHIFT) + beat, got_word);
            if (got_word !== exp_word) begin
                $display(
                    "[TB][DBG] s1 rpb beat %0d mismatch got=%h exp=%h row=%0d chunk=%0d s=%0d",
                    beat,
                    got_word,
                    exp_word,
                    row,
                    chunk,
                    s
                );
            end
        end
    endtask

    system_top_stage_node #(
        .DATA_WIDTH(DATA_WIDTH), .ACC_WIDTH(ACC_WIDTH), .DIM_WIDTH(DIM_WIDTH), .BIAS_WIDTH(BIAS_WIDTH), .SA_DIM(SA_DIM),
        .REQUANT_CHANNELS(S0_C_MLP_DIM), .FMIB_DEPTH(S0_FMIB_DEPTH), .WT_DEPTH(S0_WT_DEPTH), .BIAS_DEPTH(S0_BIAS_DEPTH),
        .OB_DEPTH(S0_OB_DEPTH), .AB_DEPTH(S0_AB_DEPTH), .FMIB_ROW_STRIDE(S0_C_DIM), .WT_ROW_STRIDE(SA_DIM),
        .BIAS_ROW_STRIDE(RPB_ROW_STRIDE), .OB_ROW_STRIDE(S0_C_MLP_DIM), .AB_ROW_STRIDE(S0_C_MLP_DIM),
        .LN_MAX_CHUNKS(LN_MAX_CHUNKS), .LN_PARAM_DEPTH(LN_PARAM_DEPTH), .LN_CHUNK_CNT_W(LN_CHUNK_CNT_W),
        .LN_PARAM_ADDR_W(LN_PARAM_ADDR_W), .LN_PARAM_ROW_W(LN_PARAM_ROW_W), .SM_VECTOR_DIM(SM_VECTOR_DIM),
        .SM_ROW_LEN_W(SM_ROW_LEN_W), .AXI_LITE_ADDR_W(AXI_LITE_ADDR_W), .AXI_LITE_DATA_W(AXI_LITE_DATA_W),
        .AXI_DATA_W(AXI_DATA_W), .AXI_ADDR_W(AXI_ADDR_W), .BUF_ADDR_W(BUF_ADDR_W), .MAX_BURST_LEN(MAX_BURST_LEN),
        .BIAS_Q_BASE(0), .BIAS_K_BASE(S0_C_CHUNKS), .BIAS_V_BASE(2 * S0_C_CHUNKS), .BIAS_PROJ_BASE(3 * S0_C_CHUNKS),
        .BIAS_M1_BASE(4 * S0_C_CHUNKS), .BIAS_M2_BASE(4 * S0_C_CHUNKS + S0_C_MLP_CHUNKS), .BIAS_RPB_BASE(S0_BIAS_RPB_BASE),
        .OB_ATTN_BASE(MAX_M_DIM * S0_C_MLP_CHUNKS), .AB_Q_BASE(0), .AB_K_BASE(S0_AB_SLOT_WORDS), .AB_V_BASE(2 * S0_AB_SLOT_WORDS),
        .AB_S_BASE(3 * S0_AB_SLOT_WORDS), .AB_Z_BASE(3 * S0_AB_SLOT_WORDS), .AB_N1_BASE(3 * S0_AB_SLOT_WORDS),
        .AB_H_BASE(0), .AB_OUT_BASE(3 * S0_AB_SLOT_WORDS)
    ) u_stage0 (
        .clk(clk), .rst_n(rst_n), .s_axi_awaddr(s_axi_awaddr[0]), .s_axi_awvalid(s_axi_awvalid[0]), .s_axi_awready(s_axi_awready[0]),
        .s_axi_wdata(s_axi_wdata[0]), .s_axi_wstrb(s_axi_wstrb[0]), .s_axi_wvalid(s_axi_wvalid[0]), .s_axi_wready(s_axi_wready[0]),
        .s_axi_bresp(s_axi_bresp[0]), .s_axi_bvalid(s_axi_bvalid[0]), .s_axi_bready(s_axi_bready[0]),
        .s_axi_araddr(s_axi_araddr[0]), .s_axi_arvalid(s_axi_arvalid[0]), .s_axi_arready(s_axi_arready[0]),
        .s_axi_rdata(s_axi_rdata[0]), .s_axi_rresp(s_axi_rresp[0]), .s_axi_rvalid(s_axi_rvalid[0]), .s_axi_rready(s_axi_rready[0]),
        .irq(irq[0]), .acc_busy_mon(acc_busy_mon[0]), .wb_beat_cnt_o(wb_beat_cnt_stage[0])
    );

    system_top_stage_node #(
        .DATA_WIDTH(DATA_WIDTH), .ACC_WIDTH(ACC_WIDTH), .DIM_WIDTH(DIM_WIDTH), .BIAS_WIDTH(BIAS_WIDTH), .SA_DIM(SA_DIM),
        .REQUANT_CHANNELS(S1_C_MLP_DIM), .FMIB_DEPTH(S1_FMIB_DEPTH), .WT_DEPTH(S1_WT_DEPTH), .BIAS_DEPTH(S1_BIAS_DEPTH),
        .OB_DEPTH(S1_OB_DEPTH), .AB_DEPTH(S1_AB_DEPTH), .FMIB_ROW_STRIDE(S1_C_DIM), .WT_ROW_STRIDE(SA_DIM),
        .BIAS_ROW_STRIDE(RPB_ROW_STRIDE), .OB_ROW_STRIDE(S1_C_MLP_DIM), .AB_ROW_STRIDE(S1_C_MLP_DIM),
        .LN_MAX_CHUNKS(LN_MAX_CHUNKS), .LN_PARAM_DEPTH(LN_PARAM_DEPTH), .LN_CHUNK_CNT_W(LN_CHUNK_CNT_W),
        .LN_PARAM_ADDR_W(LN_PARAM_ADDR_W), .LN_PARAM_ROW_W(LN_PARAM_ROW_W), .SM_VECTOR_DIM(SM_VECTOR_DIM),
        .SM_ROW_LEN_W(SM_ROW_LEN_W), .AXI_LITE_ADDR_W(AXI_LITE_ADDR_W), .AXI_LITE_DATA_W(AXI_LITE_DATA_W),
        .AXI_DATA_W(AXI_DATA_W), .AXI_ADDR_W(AXI_ADDR_W), .BUF_ADDR_W(BUF_ADDR_W), .MAX_BURST_LEN(MAX_BURST_LEN),
        .BIAS_Q_BASE(0), .BIAS_K_BASE(S1_C_CHUNKS), .BIAS_V_BASE(2 * S1_C_CHUNKS), .BIAS_PROJ_BASE(3 * S1_C_CHUNKS),
        .BIAS_M1_BASE(4 * S1_C_CHUNKS), .BIAS_M2_BASE(4 * S1_C_CHUNKS + S1_C_MLP_CHUNKS), .BIAS_RPB_BASE(S1_BIAS_RPB_BASE),
        .OB_ATTN_BASE(MAX_M_DIM * S1_C_MLP_CHUNKS), .AB_Q_BASE(0), .AB_K_BASE(S1_AB_SLOT_WORDS), .AB_V_BASE(2 * S1_AB_SLOT_WORDS),
        .AB_S_BASE(3 * S1_AB_SLOT_WORDS), .AB_Z_BASE(3 * S1_AB_SLOT_WORDS), .AB_N1_BASE(3 * S1_AB_SLOT_WORDS),
        .AB_H_BASE(0), .AB_OUT_BASE(3 * S1_AB_SLOT_WORDS)
    ) u_stage1 (
        .clk(clk), .rst_n(rst_n), .s_axi_awaddr(s_axi_awaddr[1]), .s_axi_awvalid(s_axi_awvalid[1]), .s_axi_awready(s_axi_awready[1]),
        .s_axi_wdata(s_axi_wdata[1]), .s_axi_wstrb(s_axi_wstrb[1]), .s_axi_wvalid(s_axi_wvalid[1]), .s_axi_wready(s_axi_wready[1]),
        .s_axi_bresp(s_axi_bresp[1]), .s_axi_bvalid(s_axi_bvalid[1]), .s_axi_bready(s_axi_bready[1]),
        .s_axi_araddr(s_axi_araddr[1]), .s_axi_arvalid(s_axi_arvalid[1]), .s_axi_arready(s_axi_arready[1]),
        .s_axi_rdata(s_axi_rdata[1]), .s_axi_rresp(s_axi_rresp[1]), .s_axi_rvalid(s_axi_rvalid[1]), .s_axi_rready(s_axi_rready[1]),
        .irq(irq[1]), .acc_busy_mon(acc_busy_mon[1]), .wb_beat_cnt_o(wb_beat_cnt_stage[1])
    );

    system_top_stage_node #(
        .DATA_WIDTH(DATA_WIDTH), .ACC_WIDTH(ACC_WIDTH), .DIM_WIDTH(DIM_WIDTH), .BIAS_WIDTH(BIAS_WIDTH), .SA_DIM(SA_DIM),
        .REQUANT_CHANNELS(S2_C_MLP_DIM), .FMIB_DEPTH(S2_FMIB_DEPTH), .WT_DEPTH(S2_WT_DEPTH), .BIAS_DEPTH(S2_BIAS_DEPTH),
        .OB_DEPTH(S2_OB_DEPTH), .AB_DEPTH(S2_AB_DEPTH), .FMIB_ROW_STRIDE(S2_C_DIM), .WT_ROW_STRIDE(SA_DIM),
        .BIAS_ROW_STRIDE(RPB_ROW_STRIDE), .OB_ROW_STRIDE(S2_C_MLP_DIM), .AB_ROW_STRIDE(S2_C_MLP_DIM),
        .LN_MAX_CHUNKS(LN_MAX_CHUNKS), .LN_PARAM_DEPTH(LN_PARAM_DEPTH), .LN_CHUNK_CNT_W(LN_CHUNK_CNT_W),
        .LN_PARAM_ADDR_W(LN_PARAM_ADDR_W), .LN_PARAM_ROW_W(LN_PARAM_ROW_W), .SM_VECTOR_DIM(SM_VECTOR_DIM),
        .SM_ROW_LEN_W(SM_ROW_LEN_W), .AXI_LITE_ADDR_W(AXI_LITE_ADDR_W), .AXI_LITE_DATA_W(AXI_LITE_DATA_W),
        .AXI_DATA_W(AXI_DATA_W), .AXI_ADDR_W(AXI_ADDR_W), .BUF_ADDR_W(BUF_ADDR_W), .MAX_BURST_LEN(MAX_BURST_LEN),
        .BIAS_Q_BASE(0), .BIAS_K_BASE(S2_C_CHUNKS), .BIAS_V_BASE(2 * S2_C_CHUNKS), .BIAS_PROJ_BASE(3 * S2_C_CHUNKS),
        .BIAS_M1_BASE(4 * S2_C_CHUNKS), .BIAS_M2_BASE(4 * S2_C_CHUNKS + S2_C_MLP_CHUNKS), .BIAS_RPB_BASE(S2_BIAS_RPB_BASE),
        .OB_ATTN_BASE(MAX_M_DIM * S2_C_MLP_CHUNKS), .AB_Q_BASE(0), .AB_K_BASE(S2_AB_SLOT_WORDS), .AB_V_BASE(2 * S2_AB_SLOT_WORDS),
        .AB_S_BASE(3 * S2_AB_SLOT_WORDS), .AB_Z_BASE(3 * S2_AB_SLOT_WORDS), .AB_N1_BASE(3 * S2_AB_SLOT_WORDS),
        .AB_H_BASE(0), .AB_OUT_BASE(3 * S2_AB_SLOT_WORDS)
    ) u_stage2 (
        .clk(clk), .rst_n(rst_n), .s_axi_awaddr(s_axi_awaddr[2]), .s_axi_awvalid(s_axi_awvalid[2]), .s_axi_awready(s_axi_awready[2]),
        .s_axi_wdata(s_axi_wdata[2]), .s_axi_wstrb(s_axi_wstrb[2]), .s_axi_wvalid(s_axi_wvalid[2]), .s_axi_wready(s_axi_wready[2]),
        .s_axi_bresp(s_axi_bresp[2]), .s_axi_bvalid(s_axi_bvalid[2]), .s_axi_bready(s_axi_bready[2]),
        .s_axi_araddr(s_axi_araddr[2]), .s_axi_arvalid(s_axi_arvalid[2]), .s_axi_arready(s_axi_arready[2]),
        .s_axi_rdata(s_axi_rdata[2]), .s_axi_rresp(s_axi_rresp[2]), .s_axi_rvalid(s_axi_rvalid[2]), .s_axi_rready(s_axi_rready[2]),
        .irq(irq[2]), .acc_busy_mon(acc_busy_mon[2]), .wb_beat_cnt_o(wb_beat_cnt_stage[2])
    );

    system_top_stage_node #(
        .DATA_WIDTH(DATA_WIDTH), .ACC_WIDTH(ACC_WIDTH), .DIM_WIDTH(DIM_WIDTH), .BIAS_WIDTH(BIAS_WIDTH), .SA_DIM(SA_DIM),
        .REQUANT_CHANNELS(S3_C_MLP_DIM), .FMIB_DEPTH(S3_FMIB_DEPTH), .WT_DEPTH(S3_WT_DEPTH), .BIAS_DEPTH(S3_BIAS_DEPTH),
        .OB_DEPTH(S3_OB_DEPTH), .AB_DEPTH(S3_AB_DEPTH), .FMIB_ROW_STRIDE(S3_C_DIM), .WT_ROW_STRIDE(SA_DIM),
        .BIAS_ROW_STRIDE(RPB_ROW_STRIDE), .OB_ROW_STRIDE(S3_C_MLP_DIM), .AB_ROW_STRIDE(S3_C_MLP_DIM),
        .LN_MAX_CHUNKS(LN_MAX_CHUNKS), .LN_PARAM_DEPTH(LN_PARAM_DEPTH), .LN_CHUNK_CNT_W(LN_CHUNK_CNT_W),
        .LN_PARAM_ADDR_W(LN_PARAM_ADDR_W), .LN_PARAM_ROW_W(LN_PARAM_ROW_W), .SM_VECTOR_DIM(SM_VECTOR_DIM),
        .SM_ROW_LEN_W(SM_ROW_LEN_W), .AXI_LITE_ADDR_W(AXI_LITE_ADDR_W), .AXI_LITE_DATA_W(AXI_LITE_DATA_W),
        .AXI_DATA_W(AXI_DATA_W), .AXI_ADDR_W(AXI_ADDR_W), .BUF_ADDR_W(BUF_ADDR_W), .MAX_BURST_LEN(MAX_BURST_LEN),
        .BIAS_Q_BASE(0), .BIAS_K_BASE(S3_C_CHUNKS), .BIAS_V_BASE(2 * S3_C_CHUNKS), .BIAS_PROJ_BASE(3 * S3_C_CHUNKS),
        .BIAS_M1_BASE(4 * S3_C_CHUNKS), .BIAS_M2_BASE(4 * S3_C_CHUNKS + S3_C_MLP_CHUNKS), .BIAS_RPB_BASE(S3_BIAS_RPB_BASE),
        .OB_ATTN_BASE(MAX_M_DIM * S3_C_MLP_CHUNKS), .AB_Q_BASE(0), .AB_K_BASE(S3_AB_SLOT_WORDS), .AB_V_BASE(2 * S3_AB_SLOT_WORDS),
        .AB_S_BASE(3 * S3_AB_SLOT_WORDS), .AB_Z_BASE(3 * S3_AB_SLOT_WORDS), .AB_N1_BASE(3 * S3_AB_SLOT_WORDS),
        .AB_H_BASE(0), .AB_OUT_BASE(3 * S3_AB_SLOT_WORDS)
    ) u_stage3 (
        .clk(clk), .rst_n(rst_n), .s_axi_awaddr(s_axi_awaddr[3]), .s_axi_awvalid(s_axi_awvalid[3]), .s_axi_awready(s_axi_awready[3]),
        .s_axi_wdata(s_axi_wdata[3]), .s_axi_wstrb(s_axi_wstrb[3]), .s_axi_wvalid(s_axi_wvalid[3]), .s_axi_wready(s_axi_wready[3]),
        .s_axi_bresp(s_axi_bresp[3]), .s_axi_bvalid(s_axi_bvalid[3]), .s_axi_bready(s_axi_bready[3]),
        .s_axi_araddr(s_axi_araddr[3]), .s_axi_arvalid(s_axi_arvalid[3]), .s_axi_arready(s_axi_arready[3]),
        .s_axi_rdata(s_axi_rdata[3]), .s_axi_rresp(s_axi_rresp[3]), .s_axi_rvalid(s_axi_rvalid[3]), .s_axi_rready(s_axi_rready[3]),
        .irq(irq[3]), .acc_busy_mon(acc_busy_mon[3]), .wb_beat_cnt_o(wb_beat_cnt_stage[3])
    );

    initial begin
        string block_dir;
        string window_dir;
        int stage;
        int block;
        int window_index;
        int block_start_idx;
        int window_start_idx;
        int h_dim;
        int token_count;
        int c_dim;
        int c_mlp_dim;
        int num_heads;

        $display("[TB] tb_full_swin_transformer: full-system test start");

        for (int stage_slot = 0; stage_slot < NUM_STAGES; stage_slot++)
            stage_started_once[stage_slot] = 1'b0;
        for (int stage_slot = 0; stage_slot < NUM_STAGES; stage_slot++)
            node_clear_all_dram(stage_slot);

        if (!$value$plusargs("VEC_DIR=%s", vec_dir))
            vec_dir = VEC_DIR_DEFAULT;
        void'($value$plusargs("START_STAGE=%d", start_stage));
        void'($value$plusargs("START_BLOCK=%d", start_block));
        void'($value$plusargs("START_WINDOW=%d", start_window));
        $display("[TB] Loading full-system vectors from %s", vec_dir);
        $display("[TB] Start point: stage=%0d block=%0d window=%0d", start_stage, start_block, start_window);

        for (stage = start_stage; stage < NUM_STAGES; stage++) begin
            h_dim       = stage_hw(stage);
            token_count = h_dim * h_dim;
            c_dim       = stage_c_dim(stage);
            c_mlp_dim   = stage_c_mlp_dim(stage);
            num_heads   = stage_num_heads(stage);
            block_start_idx = (stage == start_stage) ? start_block : 0;

            for (block = block_start_idx; block < stage_depth(stage); block++) begin
                block_dir = $sformatf("%s/s%0d_b%0d", vec_dir, stage, block);
                window_start_idx = ((stage == start_stage) && (block == block_start_idx)) ? start_window : 0;
                start_block_watchdog(stage, block);
                $display(
                    "[TB] >>> Stage %0d Block %0d: H=%0d C=%0d Cmlp=%0d heads=%0d shift=%0d",
                    stage,
                    block,
                    h_dim,
                    c_dim,
                    c_mlp_dim,
                    num_heads,
                    block_shift_size(stage, block)
                );

                reset_stage_node_for_block(stage);
                clear_global_buffers(token_count, c_dim);
                load_block_shared(stage, block_dir, c_dim, c_mlp_dim, num_heads);

                for (window_index = window_start_idx; window_index < stage_num_windows(stage); window_index++) begin
                    window_dir = $sformatf("%s/%s", block_dir, window_subdir(window_index));
                    start_window_watchdog(stage, block, window_index);
                    load_window_vectors(stage, window_dir, num_heads);
                    reconstruct_input_window(c_dim);
                    pack_fmib_to_dram(stage, c_dim);
                    if (window_index == window_start_idx) begin
                        hard_reset_dut();
                        program_window_cfg(stage);
                        program_phase_requant_cfg(stage, c_dim, c_mlp_dim, HEAD_DIM);
                        program_residual_cfg(stage);
                        program_window_tail_cfg(stage);
                        program_static_dram_bases(stage);
                        if ((stage == 0) && (block == 0) && (window_start_idx == 0))
                            debug_check_stage0_cfg();
                        if ((stage == 0) && (block == 1) && (window_start_idx == 0)) begin
                            debug_check_stage0_block1_cfg();
                            debug_check_stage0_block1_fmib();
                            debug_check_stage0_block1_rpb();
                        end
                        if ((stage == 1) && (block == 0) && (window_start_idx == 0)) begin
                            debug_check_stage1_cfg();
                            debug_check_stage1_block0_fmib();
                            debug_check_stage1_block0_rpb();
                        end
                    end else begin
                        program_window_edge_cfg(stage);
                    end
                    node_clear_output_capture(stage);
                    if ((stage == 1) && (block == 0) && (window_index == 0))
                        arm_stage1_probe();
                    wait_for_irq_rise(stage, stage, block, window_index);
                    verify_window_output(stage, stage, block, window_index, c_dim);
                    if ((stage == 1) && (block == 0) && (window_index == 0))
                        disarm_stage1_probe();
                    stop_window_watchdog();
                end

                if (window_start_idx == 0) begin
                    compare_global_tensor(
                        {block_dir, "/global_input.mem"},
                        "INPUT_GLOBAL",
                        stage,
                        block,
                        token_count,
                        c_dim,
                        mem_actual_input_global,
                        input_visit_count
                    );

                    compare_global_tensor(
                        {block_dir, "/expected_global.mem"},
                        "OUTPUT_GLOBAL",
                        stage,
                        block,
                        token_count,
                        c_dim,
                        mem_actual_output_global,
                        output_visit_count
                    );
                end else begin
                    $display("[TB] Skipping block-global compares for s%0d b%0d because START_WINDOW=%0d", stage, block, window_start_idx);
                end

                if ((block == stage_depth(stage) - 1) && (stage < NUM_STAGES - 1)) begin
                    $display(
                        "[TB] Stage %0d complete. Host transition to stage %0d uses the exported patch-merge tensor for s%0d_b0/global_input.mem.",
                        stage,
                        stage + 1,
                        stage + 1
                    );
                end
                stop_block_watchdog();
            end
        end

        overall_end_cycle = sim_cycle;
        $display("");
        $display("[TB] == Cycle Summary ==");
        $display("[TB] Accelerator busy cycles : %0d", acc_cycle_total);
        $display("[TB] Total overall cycles    : %0d", overall_end_cycle - overall_start_cycle);

        if (errors == 0) begin
            $display("\n*** FULL_SWIN_TRANSFORMER TEST PASSED ***\n");
        end else begin
            $display("\n*** FULL_SWIN_TRANSFORMER TEST FAILED *** (%0d errors)\n", errors);
            $fatal(1, "tb_full_swin_transformer: FAIL");
        end

        $finish;
    end

    initial begin
        #(WATCHDOG_CYCLES * CLK_PERIOD);
        $display("[TB] WATCHDOG TIMEOUT");
        $fatal(1, "tb_full_swin_transformer: watchdog timeout");
    end

endmodule
