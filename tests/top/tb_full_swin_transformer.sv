// =============================================================================
// tb_full_swin_transformer
// -----------------------------------------------------------------------------
// End-to-end scheduler bench for the quantized Swin-Tiny flow.
//
// The real model is a sequence of stages, blocks, and windows. In hardware we
// only instantiate one max-sized system_top here, then reprogram it the way a
// host driver would. That makes this bench slower than a unit test, but it is
// very good at catching the boring-but-expensive bugs: wrong window order,
// stale CRF state between windows, mismatched DRAM packing, and bad scatter back
// into the stage tensor.
// =============================================================================
`timescale 1ns / 1ps

module system_top_stage_node #(
    parameter int DATA_WIDTH       = 8,
    parameter int ACC_WIDTH        = 32,
    parameter int DIM_WIDTH        = 16,
    parameter int BIAS_WIDTH       = 32,
    parameter int SA_DIM           = 8,

    parameter int M_MAX            = 49,
    parameter int C_MAX            = 768,
    parameter int C_MLP_MAX        = 3072,
    parameter int HEAD_DIM_MAX     = 32,

    parameter int AXI_LITE_ADDR_W  = 8,
    parameter int AXI_LITE_DATA_W  = 32,
    parameter int AXI_DATA_W       = 64,
    parameter int AXI_ADDR_W       = 32,
    parameter int BUF_ADDR_W       = 16,
    parameter int MAX_BURST_LEN    = 15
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

    // Small wrapper around system_top that gives the outer scheduler a private
    // DRAM image and a few helper tasks. The old multi-node version of this
    // bench used stage_slot to pick an instance; the argument is kept in the
    // caller tasks so the outer flow still reads like a stage scheduler.

    localparam int BYTES_PER_BEAT  = AXI_DATA_W / 8;
    localparam int DRAM_BYTES      = 16 * 1024 * 1024;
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

    // Beat-addressed DRAM. The DUT still drives byte addresses on AXI; the
    // memory model converts with DRAM_ADDR_SHIFT at the bus boundary.
    logic [AXI_DATA_W-1:0] sim_dram [0:DRAM_WORDS-1];
    int wb_beat_cnt;

    logic        mru_burst_active = 1'b0;
    logic [31:0] mru_addr = '0;
    logic [7:0]  mru_beats_left = '0;

    logic        mwu_burst_active_w = 1'b0;
    logic [31:0] mwu_wr_addr = '0;

    task automatic clear_all_dram();
        // Clear between blocks so leftover payloads cannot mask a missing preload.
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
        // Only clear the output window before each run. Shared weights and block
        // constants stay resident so each window does not pay a full reload cost.
        wb_beat_cnt = 0;
        for (int beat = 0; beat < max_output_beats; beat++)
            sim_dram[(out_base_word_idx + beat) & (DRAM_WORDS-1)] = '0;
    endtask

    always_comb begin
        // Expose counters through normal signals; the outer module avoids
        // reaching deep into this wrapper except through the helper tasks.
        wb_beat_cnt_o = wb_beat_cnt;
        acc_busy_mon = dut.acc_busy;
    end

    always_ff @(posedge clk) begin
        // MRU read channel: one simple INCR burst at a time. This keeps the model
        // deterministic and makes the address in the waveform easy to follow.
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
            // MWU write channel: store every accepted beat back into the same
            // DRAM image and issue a response at the end of the burst.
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
        .SA_DIM          (SA_DIM),
        .M_MAX           (M_MAX),
        .C_MAX           (C_MAX),
        .C_MLP_MAX       (C_MLP_MAX),
        .AXI_LITE_ADDR_W (AXI_LITE_ADDR_W),
        .AXI_LITE_DATA_W (AXI_LITE_DATA_W),
        .AXI_DATA_W      (AXI_DATA_W),
        .AXI_ADDR_W      (AXI_ADDR_W),
        .BUF_ADDR_W      (BUF_ADDR_W),
        .MAX_BURST_LEN   (MAX_BURST_LEN)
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

    // The constants below describe both the largest compile-time footprint and
    // the run-time Swin-Tiny stage schedule. The DUT is compiled for stage 3
    // dimensions, then the CRF narrows it for the smaller stages.

    localparam int DATA_WIDTH      = 8;
    localparam int ACC_WIDTH       = 32;
    localparam int DIM_WIDTH       = 16;
    localparam int SA_DIM          = 8;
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
    localparam int LN_PARAM_ROW_W  = SA_DIM * (DATA_WIDTH + 16);

    localparam int AXI_LITE_ADDR_W = 8;
    localparam int AXI_LITE_DATA_W = 32;
    localparam int AXI_DATA_W      = 64;
    localparam int AXI_ADDR_W      = 32;
    localparam int BUF_ADDR_W      = 16;
    localparam int MAX_BURST_LEN   = 15;

    localparam int BYTES_PER_BEAT  = AXI_DATA_W / 8;
    localparam int ELEMS_PER_BEAT  = AXI_DATA_W / DATA_WIDTH;
    localparam int BEATS_PER_ROW   = (SA_DIM * DATA_WIDTH + AXI_DATA_W - 1) / AXI_DATA_W;
    localparam int ELEMS_PER_BIAS_BEAT = AXI_DATA_W / BIAS_WIDTH;
    localparam int BIAS_BEATS_PER_ROW = (SA_DIM * BIAS_WIDTH + AXI_DATA_W - 1) / AXI_DATA_W;
    localparam int REQUANT_ROW_W   = SA_DIM * (32 + 8 + DATA_WIDTH + 1);
    localparam int REQUANT_PAD_W   = ((REQUANT_ROW_W + AXI_DATA_W - 1) / AXI_DATA_W) * AXI_DATA_W;
    localparam int REQUANT_BEATS_PER_ROW = (REQUANT_ROW_W + AXI_DATA_W - 1) / AXI_DATA_W;
    localparam int REQUANT_PHASE_STRIDE_BEATS = ((MAX_REQUANT_CHANNELS + SA_DIM - 1) / SA_DIM) * REQUANT_BEATS_PER_ROW;
    localparam int DRAM_ADDR_SHIFT = $clog2(BYTES_PER_BEAT);

    localparam int MAX_OUTPUT_BEATS = (MAX_M_DIM * MAX_C_DIM + ELEMS_PER_BEAT - 1) / ELEMS_PER_BEAT;
    localparam int MAX_WEIGHT_ELEMS = MAX_C_DIM * MAX_C_MLP_DIM;
    localparam int MAX_GLOBAL_ELEMS = MAX_TOKENS * MAX_C_DIM;

    localparam int CLK_PERIOD       = 10;
    localparam int TIMEOUT_CYCLES   = 10_000_000;
    localparam int AXI_TIMEOUT_CYCLES = 200_000;
    localparam int WINDOW_WATCHDOG_CYCLES = 10_000_000;
    localparam int BLOCK_WATCHDOG_CYCLES  = 50_000_000;
    localparam int WATCHDOG_CYCLES  = 200_000_000;

    localparam int NUM_STAGES       = 4;

    localparam int P_QKV_Q          = 1;
    localparam int P_QKV_K          = 2;
    localparam int P_QKV_V          = 3;
    localparam int P_S              = 4;
    localparam int P_V              = 6;
    localparam int P_PROJ           = 7;
    localparam int P_MLP_GEMM1      = 9;
    localparam int P_MLP_GEMM2      = 11;

    localparam int W_CTRL                = 'h00;
    localparam int W_M_DIM               = 'h08;
    localparam int W_C_DIM               = 'h0C;
    localparam int W_C_MLP_DIM           = 'h10;
    localparam int W_NUM_HEADS           = 'h14;
    localparam int W_HEAD_DIM            = 'h18;
    localparam int W_USE_RELU            = 'h1C;
    localparam int W_DRAM_REQUANT        = 'h20;
    localparam int W_GELU_Q_SCALE        = 'h24;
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
    localparam int W_NEW_BLOCK           = 'hA4;
    localparam int W_RESIDUAL_SEL        = 'hA8;
    localparam int W_RESIDUAL_A_MULT     = 'hAC;
    localparam int W_RESIDUAL_A_CFG      = 'hB0;
    localparam int W_RESIDUAL_B_MULT     = 'hB4;
    localparam int W_RESIDUAL_B_CFG      = 'hB8;
    localparam int W_RESIDUAL_OUT_CFG    = 'hBC;
    localparam int W_LN2_CFG             = 'hC0;
    localparam int W_DRAM_BIAS_PROJ      = 'hC4;
    localparam int W_DRAM_BIAS_RPB       = 'hC8;
    localparam int W_DRAM_GELU_LUT       = 'hCC;

    // Stage-local DRAM map sized for the largest stage3 payloads.
    //
    // Keep the regions far apart. A bad burst should show up as a wrong compare,
    // not as a silent overwrite of the next payload.
    localparam logic [31:0] DRAM_WT_Q      = 32'h0010_0000;
    localparam logic [31:0] DRAM_WT_K      = 32'h0020_0000;
    localparam logic [31:0] DRAM_WT_V      = 32'h0030_0000;
    localparam logic [31:0] DRAM_WT_PROJ   = 32'h0040_0000;
    localparam logic [31:0] DRAM_WT_M1     = 32'h0050_0000;
    localparam logic [31:0] DRAM_WT_M2     = 32'h0080_0000;
    localparam logic [31:0] DRAM_BIAS_Q    = 32'h00B0_0000;
    localparam logic [31:0] DRAM_BIAS_K    = 32'h00B1_0000;
    localparam logic [31:0] DRAM_BIAS_V    = 32'h00B2_0000;
    localparam logic [31:0] DRAM_BIAS_PROJ = 32'h00B3_0000;
    localparam logic [31:0] DRAM_BIAS_M1   = 32'h00B4_0000;
    localparam logic [31:0] DRAM_BIAS_M2   = 32'h00B5_0000;
    localparam logic [31:0] DRAM_BIAS_RPB  = 32'h00B6_0000;
    localparam logic [31:0] DRAM_LN_NORM1  = 32'h00BC_0000;
    localparam logic [31:0] DRAM_LN_NORM2  = 32'h00BD_0000;
    localparam logic [31:0] DRAM_REQUANT   = 32'h00BE_0000;
    localparam logic [31:0] DRAM_GELU_LUT  = 32'h00C3_0000;
    localparam logic [31:0] DRAM_ACT       = 32'h00C4_0000;
    localparam logic [31:0] DRAM_OUT       = 32'h00C8_0000;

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

    localparam string VEC_DIR_DEFAULT = "software_verifications/top/full_swin_vectors";

    string vec_dir;
    // Plusargs let a long regression restart in the middle of the model:
    //   +START_STAGE=2 +START_BLOCK=3 +START_WINDOW=5
    // and optionally stop after a known window with STOP_*.
    int start_stage = 0;
    int start_block = 0;
    int start_window = 0;
    int stop_stage = -1;
    int stop_block = -1;
    int stop_window = -1;

    logic clk   = 1'b0;
    logic rst_n = 1'b0;
    always #(CLK_PERIOD/2) clk = ~clk;

    logic [AXI_LITE_ADDR_W-1:0]                s_axi_awaddr = '0;
    logic                                      s_axi_awvalid = 1'b0;
    logic                                      s_axi_awready;
    logic [AXI_LITE_DATA_W-1:0]                s_axi_wdata = '0;
    logic [3:0]                                s_axi_wstrb = '0;
    logic                                      s_axi_wvalid = 1'b0;
    logic                                      s_axi_wready;
    logic [1:0]                                s_axi_bresp;
    logic                                      s_axi_bvalid;
    logic                                      s_axi_bready = 1'b1;
    logic [AXI_LITE_ADDR_W-1:0]                s_axi_araddr = '0;
    logic                                      s_axi_arvalid = 1'b0;
    logic                                      s_axi_arready;
    logic [AXI_LITE_DATA_W-1:0]                s_axi_rdata;
    logic [1:0]                                s_axi_rresp;
    logic                                      s_axi_rvalid;
    logic                                      s_axi_rready = 1'b1;

    logic                                      irq;
    logic                                      acc_busy_mon;
    logic [31:0]                               wb_beat_cnt_stage;

    // Window-local payloads. cfg_words and expected_final are reloaded for every
    // window; weights, LN, requant, and residual data are block-shared.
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
    localparam int GELU_LUT_INDEX_SHIFT = 2;
    localparam int GELU_LUT_DEPTH = 1 << (DATA_WIDTH - GELU_LUT_INDEX_SHIFT);
    logic [7:0]  mem_gelu_lut [0:GELU_LUT_DEPTH-1];
    logic [31:0] mem_i32_buf [0:MAX_C_MLP_DIM-1];

    // Host-side tensor mirrors.
    //
    // mem_host_global is the activation tensor that software would feed into the
    // next window. The two actual_* buffers reconstruct what the RTL consumed and
    // produced so we can compare the whole block, not just each isolated window.
    logic [7:0] mem_global_ref [0:MAX_GLOBAL_ELEMS-1];
    logic [7:0] mem_host_global [0:MAX_GLOBAL_ELEMS-1];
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
    bit dut_started_once = 1'b0;

    bit block_watchdog_active = 1'b0;
    bit window_watchdog_active = 1'b0;
    int watchdog_stage = -1;
    int watchdog_block = -1;
    int watchdog_window = -1;
    longint unsigned block_deadline_cycle = 0;
    longint unsigned window_deadline_cycle = 0;

    always_ff @(posedge clk) begin
        // A lightweight cycle counter is enough for watchdogs and a final busy
        // summary; no need to depend on simulator-specific profiling hooks.
        if (rst_n) begin
            sim_cycle <= sim_cycle + 1;
            acc_cycle_total <= acc_cycle_total + (acc_busy_mon ? 1 : 0);
        end
    end

    function automatic int stage_depth(input int stage);
        // Swin-Tiny block counts: [2, 2, 6, 2].
        case (stage)
            0: return 2;
            1: return 2;
            2: return 6;
            default: return 2;
        endcase
    endfunction

    function automatic int stage_hw(input int stage);
        // Spatial size at the input of each stage, after patch merging.
        case (stage)
            0: return 56;
            1: return 28;
            2: return 14;
            default: return 7;
        endcase
    endfunction

    function automatic int stage_c_dim(input int stage);
        // Channel width per stage.
        case (stage)
            0: return S0_C_DIM;
            1: return S1_C_DIM;
            2: return S2_C_DIM;
            default: return S3_C_DIM;
        endcase
    endfunction

    function automatic int stage_c_mlp_dim(input int stage);
        // MLP hidden dimension per stage.
        case (stage)
            0: return S0_C_MLP_DIM;
            1: return S1_C_MLP_DIM;
            2: return S2_C_MLP_DIM;
            default: return S3_C_MLP_DIM;
        endcase
    endfunction

    function automatic int stage_num_heads(input int stage);
        // Attention head count per stage.
        case (stage)
            0: return S0_NUM_HEADS;
            1: return S1_NUM_HEADS;
            2: return S2_NUM_HEADS;
            default: return S3_NUM_HEADS;
        endcase
    endfunction

    function automatic int stage_num_windows(input int stage);
        // Windows are non-overlapping 7x7 chunks in this local-backend flow.
        int side;
        side = stage_hw(stage) / WINDOW_SIZE;
        return side * side;
    endfunction

    function automatic int block_shift_size(input int stage, input int block);
        // Odd-numbered blocks use shifted windows except in the 7x7 final stage,
        // where a shift would be a no-op.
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
        // Requant payloads are indexed by controller phase. Only compute phases
        // have per-channel parameters; inactive phases get zero rows.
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

    function automatic bit is_stop_window(input int stage, input int block, input int window_index);
        return (stop_stage == stage) && (stop_block == block) && (stop_window == window_index);
    endfunction

    task automatic fail_watchdog(input string reason, input string ctx);
        // Print both scoped deadlines. When a run starts in the middle of the
        // model, the window timeout is usually the useful one, but block context
        // tells us whether the outer scheduler also got stuck.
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

    task automatic wait_cycles_with_watchdog(input int cycles, input string ctx);
        // Use this instead of bare repeat statements in code that can run while
        // a scoped watchdog is armed.
        for (int i = 0; i < cycles; i++) begin
            @(posedge clk);
            check_scope_watchdogs(ctx);
        end
    endtask

    task automatic node_clear_all_dram(input int stage_slot);
        // stage_slot is retained for readability at the call site. There is only
        // one physical wrapper instance in this version of the bench.
        u_dut.clear_all_dram();
    endtask

    task automatic node_set_dram_word(
        input int stage_slot,
        input int word_idx,
        input logic [AXI_DATA_W-1:0] word
    );
        u_dut.set_dram_word(word_idx, word);
    endtask

    task automatic node_get_dram_word(
        input int stage_slot,
        input int word_idx,
        output logic [AXI_DATA_W-1:0] word
    );
        u_dut.get_dram_word(word_idx, word);
    endtask

    task automatic node_clear_output_capture(input int stage_slot);
        u_dut.clear_output_capture(DRAM_OUT >> DRAM_ADDR_SHIFT, MAX_OUTPUT_BEATS);
    endtask

    task automatic load_gelu_lut_to_dram(
        input int stage_slot,
        input string lut_path
    );
        // Some vector sets predate the GELU LUT dump. Missing LUT is reported but
        // not fatal so older bring-up vectors can still exercise non-GELU paths.
        int fd;
        int beat_idx;
        fd = $fopen(lut_path, "r");
        if (fd == 0) begin
            $display("[TB] GELU LUT not found at %s", lut_path);
            return;
        end
        $fclose(fd);
        $readmemh(lut_path, mem_gelu_lut);

        beat_idx = 0;
        for (int idx = 0; idx < GELU_LUT_DEPTH; idx += ELEMS_PER_BEAT) begin
            logic [AXI_DATA_W-1:0] word;

            word = '0;
            for (int e = 0; e < ELEMS_PER_BEAT; e++) begin
            if ((idx + e) < GELU_LUT_DEPTH)
                    word[e*DATA_WIDTH +: DATA_WIDTH] = mem_gelu_lut[idx + e];
            end
            node_set_dram_word(stage_slot, (DRAM_GELU_LUT >> DRAM_ADDR_SHIFT) + beat_idx, word);
            beat_idx++;
        end

        $display("[TB] Packed GELU LUT: stage=%0d beats=%0d addr=0x%08h from %s",
            stage_slot, beat_idx, DRAM_GELU_LUT, lut_path);
    endtask

    task automatic axi_write(
        input int stage_slot,
        input logic [AXI_LITE_ADDR_W-1:0] addr,
        input logic [AXI_LITE_DATA_W-1:0] data
    );
        // Minimal AXI-Lite master write. Address and data are driven together,
        // then the fork waits for both ready handshakes before waiting on BVALID.
        @(posedge clk);
        check_scope_watchdogs("axi_write_issue");
        s_axi_awaddr  <= addr;
        s_axi_awvalid <= 1'b1;
        s_axi_wdata   <= data;
        s_axi_wstrb   <= 4'hF;
        s_axi_wvalid  <= 1'b1;
        fork
            begin
                @(posedge clk iff s_axi_awready);
                s_axi_awvalid <= 1'b0;
            end
            begin
                @(posedge clk iff s_axi_wready);
                s_axi_wvalid <= 1'b0;
            end
        join
        @(posedge clk iff s_axi_bvalid);
        check_scope_watchdogs("axi_bvalid");
    endtask

    task automatic program_static_dram_bases(input int stage_slot);
        // These addresses do not change from window to window. Program them once
        // after a hard reset, then only update edge flags for later windows.
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_DRAM_REQUANT),  DRAM_REQUANT);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_DRAM_GELU_LUT), DRAM_GELU_LUT);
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
        // Clear any half-completed AXI-Lite transaction before dropping reset.
        // The block payload in wrapper DRAM is intentionally left alone.
        s_axi_awvalid = 1'b0;
        s_axi_wvalid  = 1'b0;
        s_axi_arvalid = 1'b0;
        rst_n = 1'b0;
        repeat (8) @(posedge clk);
        rst_n = 1'b1;
        repeat (4) @(posedge clk);
        dut_started_once = 1'b0;
    endtask

    task automatic reset_stage_node_for_block(input int stage_slot);
        // A new block gets a clean DRAM image because weights, RPB, and LN params
        // all change. Within a block, windows reuse the shared payloads.
        node_clear_all_dram(stage_slot);
    endtask

    task automatic program_window_cfg(input int stage_slot);
        // Shape and arithmetic mode registers. These come straight from the
        // window config file so the bench follows the Python exporter.
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_M_DIM),               cfg_words[2]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_C_DIM),               cfg_words[3]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_C_MLP_DIM),           cfg_words[4]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_NUM_HEADS),           cfg_words[5]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_HEAD_DIM),            cfg_words[6]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_USE_RELU),            cfg_words[7]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_GELU_Q_SCALE),        cfg_words[9]);
    endtask

    task automatic program_window_tail_cfg(input int stage_slot, input bit force_new_block);
        // Tail registers are mostly per-window, but W_NEW_BLOCK needs a little
        // care when resuming from the middle: the first resumed window must force
        // the controller into a fresh block context.
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_LN_NUM_CHUNKS),       cfg_words[17]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_LN_CFG),              cfg_words[18]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_LN2_CFG),             cfg_words[48]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_AM_IS_LAST_ROW_WIN),  cfg_words[23]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_AM_IS_LAST_COL_WIN),  cfg_words[24]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_USE_SHIFT_WIN),       cfg_words[38]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_SOFTMAX_SCALE_M),     cfg_words[39]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_SOFTMAX_SCALE_SHIFT), cfg_words[40]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_NEW_BLOCK),           force_new_block ? 32'd1 : cfg_words[41]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_CTRL), 32'h0000_0008);
    endtask

    // Per-window edge flags.
    //
    // Later windows should not rewrite the whole CRF. Updating just the edge flags
    // matches via2_local_backend.run_window and catches stale last-row/last-col
    // handling without paying the full configuration cost each time.
    task automatic program_window_edge_cfg(input int stage_slot);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_AM_IS_LAST_ROW_WIN), cfg_words[23]);
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_AM_IS_LAST_COL_WIN), cfg_words[24]);
        // Leave W_NEW_BLOCK alone after the first window. Rewriting it here would
        // make the bench less like the host path and can hide state-retention bugs.
        //axi_write(stage_slot, AXI_LITE_ADDR_W'(W_NEW_BLOCK),          cfg_words[41]);
    endtask

    task automatic pack_requant_to_dram(
        input int stage_slot,
        input int c_dim,
        input int c_mlp_dim,
        input int head_dim
    );
        // Requant data is phase-major in DRAM. Each phase is padded to the maximum
        // channel count so the hardware can form an address from phase + row
        // without knowing the stage's actual C dimension.
        for (int phase = 0; phase < PHASE_COUNT; phase++) begin
            int channels;
            int rows;
            int beat_idx;

            channels = phase_channel_count(phase, c_dim, c_mlp_dim, head_dim);
            rows = (channels + SA_DIM - 1) / SA_DIM;
            beat_idx = phase * REQUANT_PHASE_STRIDE_BEATS;

            for (int row = 0; row < rows; row++) begin
                logic [REQUANT_PAD_W-1:0] packed_row;

                packed_row = '0;
                for (int lane = 0; lane < SA_DIM; lane++) begin
                    int channel;
                    int idx;

                    channel = row * SA_DIM + lane;
                    // Padding lanes reuse the last real channel. That mirrors the
                    // exporter and avoids random Xs in lanes the compute core will
                    // mask away later.
                    idx = phase * MAX_REQUANT_CHANNELS
                        + ((channel < channels) ? channel : ((channels > 0) ? (channels - 1) : 0));

                    packed_row[lane*32 +: 32] = mem_requant_multiplier[idx];
                    packed_row[SA_DIM*32 + lane*8 +: 8] = mem_requant_shift[idx];
                    packed_row[SA_DIM*(32 + 8) + lane*DATA_WIDTH +: DATA_WIDTH] = mem_requant_zero_point[idx];
                    packed_row[SA_DIM*(32 + 8 + DATA_WIDTH) + lane] = mem_requant_use_dyadic[idx][0];
                end

                for (int beat = 0; beat < REQUANT_BEATS_PER_ROW; beat++) begin
                    node_set_dram_word(
                        stage_slot,
                        (DRAM_REQUANT >> DRAM_ADDR_SHIFT) + beat_idx,
                        packed_row[beat*AXI_DATA_W +: AXI_DATA_W]
                    );
                    beat_idx++;
                end
            end

            $display(
                "[TB] Packed REQUANT stage=%0d phase=%0d: %0d beats at 0x%08h",
                stage_slot,
                phase,
                rows * REQUANT_BEATS_PER_ROW,
                DRAM_REQUANT + (phase * REQUANT_PHASE_STRIDE_BEATS * BYTES_PER_BEAT)
            );
        end
    endtask

    task automatic program_residual_cfg(input int stage_slot);
        // Two residual slots are programmed per block. The controller selects the
        // slot it needs per phase, so both must be valid before START.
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
        // Clear only the active tensor area. The arrays are maximum-sized, but
        // compares below only visit token_count*C elements for the current stage.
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

    task automatic load_host_global_input(
        input string block_dir,
        input int token_count,
        input int c_dim
    );
        // Host-feed mode starts each block from the Python-exported global input
        // tensor, then subsequent blocks consume the RTL output committed below.
        int total_elems;
        total_elems = token_count * c_dim;
        $readmemh({block_dir, "/global_input.mem"}, mem_host_global);
        $display("[TB] Host loaded activation seed from %s/global_input.mem (%0d elems)", block_dir, total_elems);
    endtask

    task automatic commit_output_to_host(input int token_count, input int c_dim);
        // Hand the reconstructed RTL block output to the next block in the same
        // stage. Stage transitions are still seeded from exported patch-merge
        // tensors because patch merge is outside this accelerator bench.
        int total_elems;
        total_elems = token_count * c_dim;
        for (int i = 0; i < total_elems; i++)
            mem_host_global[i] = mem_actual_output_global[i];
        $display("[TB] Host committed RTL block output as next activation tensor (%0d elems)", total_elems);
    endtask

    task automatic load_and_pack_weight(
        input int stage_slot,
        input string path,
        input logic [31:0] base_addr,
        input int rows,
        input int cols,
        input string name
    );
        // Weight files are row-major matrices, but the preloader wants output
        // channel chunks first. Pack as:
        //   for output chunk, for input row, for beat lane.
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
        // Bias files are flat int32 vectors. Pack SA_DIM bias lanes into one
        // logical row, split over as many AXI beats as the current bus width needs.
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
        // Relative-position bias is per head and per attention row. The row is
        // padded to RPB_ROW_STRIDE so the hardware can read SA_DIM lanes at a time
        // even though the true window vector length is 49.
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
        // LayerNorm records are already packed by the exporter. Copy gamma bits
        // first and beta bits second, preserving the exact hardware-facing order.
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
        // FMIB is packed column-major to match MODE_COL in the buffer subsystem:
        // channel first, then 7x7 tokens grouped into SA_DIM lanes.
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

    task automatic build_fmib_from_host_window(input int c_dim);
        // Gather one local 7x7 window from the current host tensor. scatter_indices
        // maps local token number to the flattened stage token index, including
        // shifted-window ordering when the block asks for it.
        for (int idx = 0; idx < MAX_M_TILES*MAX_C_DIM*SA_DIM; idx++)
            mem_fmib_x[idx] = '0;

        for (int col = 0; col < c_dim; col++) begin
            for (int m_tile = 0; m_tile < MAX_M_TILES; m_tile++) begin
                for (int lane = 0; lane < SA_DIM; lane++) begin
                    int local_token;
                    int global_token;
                    int dst_idx;

                    local_token = m_tile * SA_DIM + lane;
                    dst_idx = (m_tile * c_dim + col) * SA_DIM + lane;
                    if (local_token < WINDOW_TOKENS) begin
                        global_token = mem_scatter_indices[local_token];
                        mem_fmib_x[dst_idx] = mem_host_global[global_token * c_dim + col];
                    end
                end
            end
        end
    endtask

    task automatic load_block_shared(
        input int stage_slot,
        input string block_dir,
        input int c_dim,
        input int c_mlp_dim,
        input int num_heads
    );
        // Block-shared payloads are loaded once before iterating windows. This is
        // the main reason the bench can run the full model without reloading
        // weights for every single window.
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
        load_gelu_lut_to_dram(stage_slot, {block_dir, "/gelu_lut.mem"});
    endtask

    task automatic load_block_rpb(
        input int stage_slot,
        input string block_dir,
        input int num_heads
    );
        // RPB depends on block/stage/head count, not on the specific window.
        $readmemh({block_dir, "/b_rpb.mem"}, mem_b_rpb);
        pack_rpb_to_dram(stage_slot, num_heads, mem_b_rpb, "RPB");
    endtask

    task automatic load_window_vectors(input string window_dir);
        // Window-local config gives edge flags and expected_final for this exact
        // 7x7 window.
        $display("[TB] Loading window vectors from %s", window_dir);
        $readmemh({window_dir, "/config_words.mem"}, cfg_words);
        $readmemh({window_dir, "/expected_final.mem"}, mem_expect_window);
        $readmemh({window_dir, "/scatter_indices.mem"}, mem_scatter_indices);
    endtask

    task automatic reconstruct_input_window(input int c_dim);
        // Rebuild the full-stage input tensor from the exact FMIB data given to
        // the DUT. The visit counters catch duplicate or missing scatter indices.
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
        // Block-level compare: after all windows have run, every global token
        // should have been visited exactly once and every channel should match the
        // exporter reference.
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
        // First check the writeback length, then compare the payload byte by byte.
        // While checking, scatter the local window output back into the global
        // output tensor so the block-level compare has a complete view.
        int beats_expected;
        beats_expected = expected_beats(WINDOW_TOKENS, c_dim);

        wait_cycles_with_watchdog(4, "window_writeback_settle");

        // A wrong beat count is usually an address-generator or C-dimension bug,
        // so stop immediately before dumping thousands of misleading byte errors.
        if (int'(wb_beat_cnt_stage) != beats_expected) begin
            $display(
                "[TB] WINDOW BEAT ERR s%0d b%0d w%0d got=%0d exp=%0d",
                stage,
                block,
                window_index,
                int'(wb_beat_cnt_stage),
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
        // The controller leaves irq high after completion, so wait for a fresh
        // rising edge rather than just irq==1. Subsequent STARTs use the
        // write-one-to-clear/done-preserve command value expected by the CRF.
        logic [31:0] start_cmd;
        bit prev_irq;
        bit saw_rise;
        int timeout_cnt;

        saw_rise = 1'b0;
        timeout_cnt = 0;
        prev_irq = irq;

        if (!overall_started) begin
            overall_started = 1'b1;
            overall_start_cycle = sim_cycle;
        end

        if (dut_started_once)
            start_cmd = 32'h0000_000D;
        else
            start_cmd = 32'h0000_0009;
        axi_write(stage_slot, AXI_LITE_ADDR_W'(W_CTRL), start_cmd);
        dut_started_once = 1'b1;

        while (!saw_rise && timeout_cnt < TIMEOUT_CYCLES) begin
            @(posedge clk);
            check_scope_watchdogs("wait_for_irq_rise");
            saw_rise = irq && !prev_irq;
            prev_irq = irq;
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

    // Reuse one physical DUT compiled for the maximum stage footprint.
    //
    // The scheduler below pretends this is a stage node, but there is only one
    // instance. That keeps compile time reasonable while still exercising the
    // same CRF reprogramming flow the deployment driver uses.
    system_top_stage_node #(
        .DATA_WIDTH       (DATA_WIDTH),
        .ACC_WIDTH        (ACC_WIDTH),
        .DIM_WIDTH        (DIM_WIDTH),
        .BIAS_WIDTH       (BIAS_WIDTH),
        .SA_DIM           (SA_DIM),
        .M_MAX            (MAX_M_DIM),
        .C_MAX            (S3_C_DIM),
        .C_MLP_MAX        (S3_C_MLP_DIM),
        .HEAD_DIM_MAX     (HEAD_DIM),
        .AXI_LITE_ADDR_W  (AXI_LITE_ADDR_W),
        .AXI_LITE_DATA_W  (AXI_LITE_DATA_W),
        .AXI_DATA_W       (AXI_DATA_W),
        .AXI_ADDR_W       (AXI_ADDR_W),
        .BUF_ADDR_W       (BUF_ADDR_W),
        .MAX_BURST_LEN    (MAX_BURST_LEN)
    ) u_dut (
        .clk           (clk),
        .rst_n         (rst_n),
        .s_axi_awaddr  (s_axi_awaddr),
        .s_axi_awvalid (s_axi_awvalid),
        .s_axi_awready (s_axi_awready),
        .s_axi_wdata   (s_axi_wdata),
        .s_axi_wstrb   (s_axi_wstrb),
        .s_axi_wvalid  (s_axi_wvalid),
        .s_axi_wready  (s_axi_wready),
        .s_axi_bresp   (s_axi_bresp),
        .s_axi_bvalid  (s_axi_bvalid),
        .s_axi_bready  (s_axi_bready),
        .s_axi_araddr  (s_axi_araddr),
        .s_axi_arvalid (s_axi_arvalid),
        .s_axi_arready (s_axi_arready),
        .s_axi_rdata   (s_axi_rdata),
        .s_axi_rresp   (s_axi_rresp),
        .s_axi_rvalid  (s_axi_rvalid),
        .s_axi_rready  (s_axi_rready),
        .irq           (irq),
        .acc_busy_mon  (acc_busy_mon),
        .wb_beat_cnt_o (wb_beat_cnt_stage)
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

        // Start with a clean wrapper DRAM and no sticky done/irq state.
        dut_started_once = 1'b0;
        node_clear_all_dram(0);

        // VEC_DIR points at the root that contains s<stage>_b<block> folders.
        // START_* and STOP_* are intentionally independent so regressions can
        // bisect a single bad window without editing this file.
        if (!$value$plusargs("VEC_DIR=%s", vec_dir))
            vec_dir = VEC_DIR_DEFAULT;
        void'($value$plusargs("START_STAGE=%d", start_stage));
        void'($value$plusargs("START_BLOCK=%d", start_block));
        void'($value$plusargs("START_WINDOW=%d", start_window));
        void'($value$plusargs("STOP_STAGE=%d", stop_stage));
        void'($value$plusargs("STOP_BLOCK=%d", stop_block));
        void'($value$plusargs("STOP_WINDOW=%d", stop_window));
        $display("[TB] Loading full-system vectors from %s", vec_dir);
        $display("[TB] Start point: stage=%0d block=%0d window=%0d", start_stage, start_block, start_window);
        if (stop_stage >= 0)
            $display("[TB] Stop point: stage=%0d block=%0d window=%0d", stop_stage, stop_block, stop_window);
        $display("[TB] Deployable host-feed mode: enabled");

        for (stage = start_stage; stage < NUM_STAGES; stage++) begin
            // Stage geometry is fixed by Swin-Tiny. The per-window config files
            // should agree with these values; mismatches usually fail during
            // packing or beat-count checks.
            h_dim       = stage_hw(stage);
            token_count = h_dim * h_dim;
            c_dim       = stage_c_dim(stage);
            c_mlp_dim   = stage_c_mlp_dim(stage);
            num_heads   = stage_num_heads(stage);
            block_start_idx = (stage == start_stage) ? start_block : 0;

            for (block = block_start_idx; block < stage_depth(stage); block++) begin
                // One block owns a set of shared parameters and many window-local
                // activations. The block watchdog covers the full window loop.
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
                pack_requant_to_dram(stage, c_dim, c_mlp_dim, HEAD_DIM);
                if ((block == block_start_idx) || (block == 0))
                    load_host_global_input(block_dir, token_count, c_dim);
                load_block_rpb(stage, block_dir, num_heads);

                for (window_index = window_start_idx; window_index < stage_num_windows(stage); window_index++) begin
                    // Each window is the same accelerator program with different
                    // scatter indices, edge flags, and expected output.
                    window_dir = $sformatf("%s/%s", block_dir, window_subdir(window_index));
                    start_window_watchdog(stage, block, window_index);
                    load_window_vectors(window_dir);
                    build_fmib_from_host_window(c_dim);
                    reconstruct_input_window(c_dim);
                    pack_fmib_to_dram(stage, c_dim);
                    if (window_index == window_start_idx) begin
                        // First window after a block start or resume gets the full
                        // reset/config sequence. Later windows only need edge flags.
                        hard_reset_dut();
                        program_window_cfg(stage);
                        program_residual_cfg(stage);
                        program_window_tail_cfg(stage, window_start_idx != 0);
                        program_static_dram_bases(stage);
                    end else begin
                        program_window_edge_cfg(stage);
                    end
                    node_clear_output_capture(stage);
                    wait_for_irq_rise(stage, stage, block, window_index);
                    verify_window_output(stage, stage, block, window_index, c_dim);
                    stop_window_watchdog();
                    if (is_stop_window(stage, block, window_index)) begin
                        // Partial pass is useful for nightly sharding and manual
                        // debug runs; reaching the requested stop window is success.
                        $display("\n*** FULL_SWIN_TRANSFORMER PARTIAL TEST PASSED through s%0d b%0d w%0d ***\n", stage, block, window_index);
                        $finish;
                    end
                end

                if (window_start_idx == 0) begin
                    // Only do block-global checks when the block started from
                    // window zero. A resumed block has intentionally incomplete
                    // visit counts for earlier windows.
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

                if (window_start_idx == 0)
                    commit_output_to_host(token_count, c_dim);

                if ((block == stage_depth(stage) - 1) && (stage < NUM_STAGES - 1)) begin
                    // Patch merging is not modeled here. The next stage starts from
                    // the exported global_input.mem for that stage instead.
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
        // Cycle numbers are not pass/fail criteria, but they are handy when a
        // scheduling change unexpectedly makes the full model much slower.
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
        // Last-resort watchdog. Scoped block/window watchdogs should usually fire
        // first with better context.
        #(WATCHDOG_CYCLES * CLK_PERIOD);
        $display("[TB] WATCHDOG TIMEOUT");
        $fatal(1, "tb_full_swin_transformer: watchdog timeout");
    end

endmodule
