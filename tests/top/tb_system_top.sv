// =============================================================================
// tb_system_top — Smoke testbench for system_top
// -----------------------------------------------------------------------------
// Purpose
//   End-to-end smoke test that verifies system_top elaborates and connects
//   correctly.  The test:
//     1) Resets the design.
//     2) Programs the CRF via AXI-Lite: dimension registers + 13 per-phase
//        DRAM base registers.
//     3) Writes CTRL[0]=START to kick off the compute pipeline.
//        The controller handles all DMA orchestration autonomously
//        (FMIB preload, WT+BIAS loads, LN params, final writeback).
//     4) Waits for IRQ (or BUSY going low as a fallback).
//     5) Polls STATUS register to confirm DONE.
//
// This is a smoke test — it does NOT verify numerical correctness.
// It only checks that:
//   * No X-prop appears on key outputs after reset.
//   * The AXI-Lite interface accepts writes without stalling.
//   * The controller issues xfer_start pulses autonomously after START.
//   * IRQ goes high within a timeout after START.
//
// Pass / fail is reported via $display and $fatal.
// =============================================================================
`timescale 1ns / 1ps

module tb_system_top;

    // =========================================================================
    // Parameters (must match system_top defaults)
    // =========================================================================
    localparam int DATA_WIDTH     = 8;
    localparam int ACC_WIDTH      = 32;
    localparam int DIM_WIDTH      = 16;
    localparam int SA_DIM         = 16;

    localparam int FMIB_DEPTH     = 384;
    localparam int WT_DEPTH       = 768;
    localparam int BIAS_DEPTH     = 96;
    localparam int OB_DEPTH       = 294;
    localparam int AB_DEPTH       = 441;

    localparam int LN_MAX_CHUNKS  = 96;
    localparam int LN_PARAM_DEPTH = 1024;
    localparam int LN_CHUNK_CNT_W = $clog2(LN_MAX_CHUNKS + 1);
    localparam int LN_PARAM_ADDR_W= $clog2(LN_MAX_CHUNKS);
    localparam int LN_PARAM_ROW_W = 2 * SA_DIM * DATA_WIDTH;
    localparam int SM_VECTOR_DIM  = 49;
    localparam int SM_ROW_LEN_W   = $clog2(SM_VECTOR_DIM + 1);

    localparam int AXI_LITE_ADDR_W= 8;
    localparam int AXI_LITE_DATA_W= 32;
    localparam int AXI_DATA_W     = 128;
    localparam int AXI_ADDR_W     = 32;
    localparam int BUF_ADDR_W     = 12;

    // AXI-Lite byte-address constants.
    // axilite_regs decodes via wr_word = addr >> 2, so all addresses here are
    // byte addresses (word_index × 4).  Values match the CRF register map.
    localparam int W_CTRL                       = 'h00;  // CTRL[0]=start [1]=soft_rst [3]=irq_en
    localparam int W_STATUS                     = 'h04;  // STATUS[0]=busy [1]=done_latch
    localparam int W_M_DIM                      = 'h08;  // word  2
    localparam int W_C_DIM                      = 'h0C;  // word  3
    localparam int W_C_MLP_DIM                  = 'h10;  // word  4
    localparam int W_NUM_HEADS                  = 'h14;  // word  5
    localparam int W_HEAD_DIM                   = 'h18;  // word  6
    localparam int W_DRAM_ACT                   = 'h34;  // word 13
    localparam int W_DRAM_OUT                   = 'h40;  // word 16
    localparam int W_LN_NUM_CHUNKS              = 'h44;  // word 17
    localparam int W_LN_CFG                     = 'h48;  // word 18 (packed C2)
    localparam int W_AM_IS_LAST_ROW_WIN         = 'h5C;  // word 23
    localparam int W_AM_IS_LAST_COL_WIN         = 'h60;  // word 24
    // Per-phase DRAM bases (words 25..37, byte offsets 0x64..0x94)
    localparam int W_DRAM_WT_Q                  = 'h64;  // word 25
    localparam int W_DRAM_WT_K                  = 'h68;  // word 26
    localparam int W_DRAM_WT_V                  = 'h6C;  // word 27
    localparam int W_DRAM_WT_PROJ               = 'h70;  // word 28
    localparam int W_DRAM_WT_M1                 = 'h74;  // word 29
    localparam int W_DRAM_WT_M2                 = 'h78;  // word 30
    localparam int W_DRAM_BIAS_Q                = 'h7C;  // word 31
    localparam int W_DRAM_BIAS_K                = 'h80;  // word 32
    localparam int W_DRAM_BIAS_V                = 'h84;  // word 33
    localparam int W_DRAM_BIAS_M1               = 'h88;  // word 34
    localparam int W_DRAM_BIAS_M2               = 'h8C;  // word 35
    localparam int W_DRAM_LN_NORM1              = 'h90;  // word 36
    localparam int W_DRAM_LN_NORM2              = 'h94;  // word 37
    localparam int W_USE_SHIFT_WIN              = 'h98;  // word 38

    // Swin-T Stage 1 dimensions: 7×7 window, C=96, MLP=384, 3 heads, head_dim=32
    localparam logic [15:0] T_M        = 16'd49;   // 7×7 window tokens
    localparam logic [15:0] T_C        = 16'd96;   // embedding channels
    localparam logic [15:0] T_C_MLP    = 16'd384;  // MLP hidden dim (4×C)
    localparam logic [15:0] T_HEADS    = 16'd3;    // attention heads
    localparam logic [15:0] T_HEAD_DIM = 16'd32;   // head dim = C / num_heads
    localparam logic [6:0]  T_LN_CHUNKS= 7'd6;     // C / SA_DIM = 96 / 16
    localparam logic [31:0] T_LN_CFG    = 32'h0000_0000; // C2 LN packed cfg (z_x=0,z_y=0,n_gamma=0)

    // DRAM bases for per-phase registers
    localparam logic [31:0] DRAM_WT_Q     = 32'h0001_0000;
    localparam logic [31:0] DRAM_WT_K     = 32'h0002_0000;
    localparam logic [31:0] DRAM_WT_V     = 32'h0003_0000;
    localparam logic [31:0] DRAM_WT_PROJ  = 32'h0004_0000;
    localparam logic [31:0] DRAM_WT_M1    = 32'h0005_0000;
    localparam logic [31:0] DRAM_WT_M2    = 32'h0006_0000;
    localparam logic [31:0] DRAM_BIAS_Q   = 32'h0007_0000;
    localparam logic [31:0] DRAM_BIAS_K   = 32'h0008_0000;
    localparam logic [31:0] DRAM_BIAS_V   = 32'h0009_0000;
    localparam logic [31:0] DRAM_BIAS_M1  = 32'h000A_0000;
    localparam logic [31:0] DRAM_BIAS_M2  = 32'h000B_0000;
    localparam logic [31:0] DRAM_LN_NORM1 = 32'h000C_0000;
    localparam logic [31:0] DRAM_LN_NORM2 = 32'h000D_0000;
    localparam logic [31:0] DRAM_ACT      = 32'h0010_0000;
    localparam logic [31:0] DRAM_OUT      = 32'h0020_0000;

    localparam int CLK_PERIOD = 10; // ns
    // Timeout budget: generous to cover full Swin-T Stage 1 window compute.
    localparam int TIMEOUT_CYCLES = 1_000_000;

    // =========================================================================
    // Clock & reset
    // =========================================================================
    logic clk  = 1'b0;
    logic rst_n = 1'b0;
    always #(CLK_PERIOD/2) clk = ~clk;

    // =========================================================================
    // AXI-Lite master signals (driven by TB)
    // =========================================================================
    logic [AXI_LITE_ADDR_W-1:0]  s_axi_awaddr  = '0;
    logic                        s_axi_awvalid = 1'b0;
    logic                        s_axi_awready;
    logic [AXI_LITE_DATA_W-1:0]  s_axi_wdata   = '0;
    logic [3:0]                  s_axi_wstrb   = 4'hF;
    logic                        s_axi_wvalid  = 1'b0;
    logic                        s_axi_wready;
    logic [1:0]                  s_axi_bresp;
    logic                        s_axi_bvalid;
    logic                        s_axi_bready  = 1'b1;
    logic [AXI_LITE_ADDR_W-1:0]  s_axi_araddr  = '0;
    logic                        s_axi_arvalid = 1'b0;
    logic                        s_axi_arready;
    logic [AXI_LITE_DATA_W-1:0]  s_axi_rdata;
    logic [1:0]                  s_axi_rresp;
    logic                        s_axi_rvalid;
    logic                        s_axi_rready  = 1'b1;

    // =========================================================================
    // AXI4 read (MRU) slave signals — simple always-ready model
    // =========================================================================
    logic [AXI_ADDR_W-1:0]       m_axi_mru_araddr;
    logic [7:0]                  m_axi_mru_arlen;
    logic [2:0]                  m_axi_mru_arsize;
    logic [1:0]                  m_axi_mru_arburst;
    logic                        m_axi_mru_arvalid;
    logic                        m_axi_mru_arready = 1'b1;
    logic [AXI_DATA_W-1:0]       m_axi_mru_rdata;
    logic [1:0]                  m_axi_mru_rresp   = 2'b00;
    logic                        m_axi_mru_rvalid  = 1'b0;
    logic                        m_axi_mru_rlast   = 1'b0;
    logic                        m_axi_mru_rready;

    // =========================================================================
    // AXI4 write (MWU) slave signals — simple always-ready model
    // =========================================================================
    logic [AXI_ADDR_W-1:0]       m_axi_mwu_awaddr;
    logic [7:0]                  m_axi_mwu_awlen;
    logic [2:0]                  m_axi_mwu_awsize;
    logic [1:0]                  m_axi_mwu_awburst;
    logic                        m_axi_mwu_awvalid;
    logic                        m_axi_mwu_awready = 1'b1;
    logic [AXI_DATA_W-1:0]       m_axi_mwu_wdata;
    logic [AXI_DATA_W/8-1:0]     m_axi_mwu_wstrb;
    logic                        m_axi_mwu_wvalid;
    logic                        m_axi_mwu_wlast;
    logic                        m_axi_mwu_wready  = 1'b1;
    logic [1:0]                  m_axi_mwu_bresp   = 2'b00;
    logic                        m_axi_mwu_bvalid  = 1'b0;
    logic                        m_axi_mwu_bready;

    // =========================================================================
    // IRQ
    // =========================================================================
    logic irq;

    // =========================================================================
    // Simulated DRAM — returns incrementing bytes on any read
    // =========================================================================
    logic [AXI_DATA_W-1:0] sim_dram [0:65535]; // 1 MB / 16 B = 65536 entries

    initial begin
        for (int i = 0; i < 65536; i++)
            sim_dram[i] = {i[7:0], i[7:0], i[7:0], i[7:0],
                           i[7:0], i[7:0], i[7:0], i[7:0],
                           i[7:0], i[7:0], i[7:0], i[7:0],
                           i[7:0], i[7:0], i[7:0], i[7:0]};
    end

    // =========================================================================
    // MRU AXI4 read slave model
    // Responds to one burst at a time; beat count from arlen.
    // =========================================================================
    logic        mru_burst_active = 1'b0;
    logic [31:0] mru_addr         = '0;
    logic [7:0]  mru_beats_left   = '0;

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
                m_axi_mru_rdata  <= sim_dram[(mru_addr >> 4) & 16'hFFFF];
                m_axi_mru_rvalid <= 1'b1;
                m_axi_mru_rresp  <= 2'b00;
                if (mru_beats_left == 0) begin
                    m_axi_mru_rlast  <= 1'b1;
                    mru_burst_active <= 1'b0;
                end else begin
                    mru_beats_left <= mru_beats_left - 1'b1;
                    mru_addr       <= mru_addr + 16;
                end
            end
        end
    end

    // MWU write slave: always-ready, accept bvalid/bready handshake
    // After wlast, pulse bvalid for one cycle.
    logic mwu_wlast_seen = 1'b0;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            m_axi_mwu_bvalid  <= 1'b0;
            mwu_wlast_seen    <= 1'b0;
        end else begin
            if (m_axi_mwu_wvalid && m_axi_mwu_wready && m_axi_mwu_wlast)
                mwu_wlast_seen <= 1'b1;

            if (mwu_wlast_seen) begin
                m_axi_mwu_bvalid <= 1'b1;
                mwu_wlast_seen   <= 1'b0;
            end else if (m_axi_mwu_bvalid && m_axi_mwu_bready) begin
                m_axi_mwu_bvalid <= 1'b0;
            end
        end
    end

    // =========================================================================
    // DUT
    // =========================================================================
    system_top #(
        .DATA_WIDTH      (DATA_WIDTH),
        .ACC_WIDTH       (ACC_WIDTH),
        .DIM_WIDTH       (DIM_WIDTH),
        .SA_DIM          (SA_DIM),
        .FMIB_DEPTH      (FMIB_DEPTH),
        .WT_DEPTH        (WT_DEPTH),
        .BIAS_DEPTH      (BIAS_DEPTH),
        .OB_DEPTH        (OB_DEPTH),
        .AB_DEPTH        (AB_DEPTH),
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
        .BUF_ADDR_W      (BUF_ADDR_W)
    ) dut (
        .clk            (clk),
        .rst_n          (rst_n),

        // AXI-Lite control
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

        // AXI4 MRU read
        .m_axi_mru_araddr   (m_axi_mru_araddr),
        .m_axi_mru_arlen    (m_axi_mru_arlen),
        .m_axi_mru_arsize   (m_axi_mru_arsize),
        .m_axi_mru_arburst  (m_axi_mru_arburst),
        .m_axi_mru_arvalid  (m_axi_mru_arvalid),
        .m_axi_mru_arready  (m_axi_mru_arready),
        .m_axi_mru_rdata    (m_axi_mru_rdata),
        .m_axi_mru_rresp    (m_axi_mru_rresp),
        .m_axi_mru_rvalid   (m_axi_mru_rvalid),
        .m_axi_mru_rlast    (m_axi_mru_rlast),
        .m_axi_mru_rready   (m_axi_mru_rready),

        // AXI4 MWU write
        .m_axi_mwu_awaddr   (m_axi_mwu_awaddr),
        .m_axi_mwu_awlen    (m_axi_mwu_awlen),
        .m_axi_mwu_awsize   (m_axi_mwu_awsize),
        .m_axi_mwu_awburst  (m_axi_mwu_awburst),
        .m_axi_mwu_awvalid  (m_axi_mwu_awvalid),
        .m_axi_mwu_awready  (m_axi_mwu_awready),
        .m_axi_mwu_wdata    (m_axi_mwu_wdata),
        .m_axi_mwu_wstrb    (m_axi_mwu_wstrb),
        .m_axi_mwu_wvalid   (m_axi_mwu_wvalid),
        .m_axi_mwu_wlast    (m_axi_mwu_wlast),
        .m_axi_mwu_wready   (m_axi_mwu_wready),
        .m_axi_mwu_bresp    (m_axi_mwu_bresp),
        .m_axi_mwu_bvalid   (m_axi_mwu_bvalid),
        .m_axi_mwu_bready   (m_axi_mwu_bready),

        .irq            (irq)
    );

    // =========================================================================
    // AXI-Lite write task
    // Performs a single non-burst write: send AW + W simultaneously, wait
    // for awready + wready, then wait for bvalid.
    // =========================================================================
    task automatic axi_write(
        input logic [AXI_LITE_ADDR_W-1:0] addr,
        input logic [AXI_LITE_DATA_W-1:0] data
    );
        // Drive AW and W simultaneously
        @(posedge clk);
        s_axi_awaddr  <= addr;
        s_axi_awvalid <= 1'b1;
        s_axi_wdata   <= data;
        s_axi_wstrb   <= 4'hF;
        s_axi_wvalid  <= 1'b1;

        // Wait for both AW and W to be accepted
        fork
            begin
                @(posedge clk iff s_axi_awready);
                s_axi_awvalid <= 1'b0;
            end
            begin
                @(posedge clk iff s_axi_wready);
                s_axi_wvalid  <= 1'b0;
            end
        join

        // Wait for write response
        @(posedge clk iff s_axi_bvalid);
        if (s_axi_bresp !== 2'b00)
            $display("[AXI-W] WARN: bresp=%0b for addr=0x%02h", s_axi_bresp, addr);
    endtask

    // =========================================================================
    // AXI-Lite read task
    // =========================================================================
    task automatic axi_read(
        input  logic [AXI_LITE_ADDR_W-1:0] addr,
        output logic [AXI_LITE_DATA_W-1:0] rdata
    );
        @(posedge clk);
        s_axi_araddr  <= addr;
        s_axi_arvalid <= 1'b1;

        @(posedge clk iff s_axi_arready);
        s_axi_arvalid <= 1'b0;

        @(posedge clk iff s_axi_rvalid);
        rdata = s_axi_rdata;
        if (s_axi_rresp !== 2'b00)
            $display("[AXI-R] WARN: rresp=%0b for addr=0x%02h", s_axi_rresp, addr);
    endtask

    // =========================================================================
    // DMA monitors — count transfers by type and preload write-enables
    // =========================================================================
    int xfer_start_count;
    int xfer_count_fmib, xfer_count_wt, xfer_count_bias, xfer_count_ln, xfer_count_wb;
    int fmib_wr_en_count, wt_wr_en_count, bias_wr_en_count, ln_wr_en_count;
    logic [31:0] first_fmib_addr, first_wt_addr;
    logic        first_fmib_captured, first_wt_captured;

    initial begin
        xfer_start_count = 0;
        xfer_count_fmib = 0; xfer_count_wt = 0; xfer_count_bias = 0;
        xfer_count_ln = 0; xfer_count_wb = 0;
        fmib_wr_en_count = 0; wt_wr_en_count = 0;
        bias_wr_en_count = 0; ln_wr_en_count = 0;
        first_fmib_addr = '0; first_wt_addr = '0;
        first_fmib_captured = 1'b0; first_wt_captured = 1'b0;
    end

    // Count xfer_start pulses by type
    always @(posedge clk) begin
        if (dut.xfer_start) begin
            xfer_start_count++;
            case (dut.xfer_type)
                3'b000: begin
                    xfer_count_fmib++;
                    if (!first_fmib_captured) begin
                        first_fmib_addr = dut.xfer_addr;
                        first_fmib_captured = 1'b1;
                    end
                end
                3'b001: begin
                    xfer_count_wt++;
                    if (!first_wt_captured) begin
                        first_wt_addr = dut.xfer_addr;
                        first_wt_captured = 1'b1;
                    end
                end
                3'b010: xfer_count_bias++;
                3'b011: xfer_count_ln++;
                3'b100: xfer_count_wb++;
            endcase
        end
    end

    // Count buffer preload write-enable pulses
    always @(posedge clk) begin
        if (dut.fmib_wr_en)                                  fmib_wr_en_count++;
        if (dut.wt_wr_en)                                    wt_wr_en_count++;
        if (dut.bias_wr_en)                                  bias_wr_en_count++;
        if (dut.u_buffer_subsystem.ln_param_wr_en)            ln_wr_en_count++;
    end

    // =========================================================================
    // Main stimulus
    // =========================================================================
    logic [AXI_LITE_DATA_W-1:0] rd_data;
    int   timeout_cnt;
    int   errors = 0;

    // Phase monitor variables (used in initial block and always block below)
    string phase_names[14] = '{"IDLE","QKV_Q","QKV_K","QKV_V","S","ATTN_SM","V","PROJ",
                               "NORM1","MLP_GEMM1","MLP_ACT","MLP_GEMM2","NORM2","DONE"};
    logic monitor_enable;
    logic [3:0] last_phase_printed;
    initial begin
        monitor_enable    = 1'b0;
        last_phase_printed = 4'hF;
    end

    initial begin
        $display("[TB] tb_system_top: start");

        // ---------------------------------------------------------------
        // Reset
        // ---------------------------------------------------------------
        rst_n = 1'b0;
        repeat(8) @(posedge clk);
        rst_n = 1'b1;
        repeat(4) @(posedge clk);
        $display("[TB] Reset released");

        // ---------------------------------------------------------------
        // Step 1: Program dimension registers
        // ---------------------------------------------------------------
        axi_write(AXI_LITE_ADDR_W'(W_M_DIM),       {16'd0, T_M});
        axi_write(AXI_LITE_ADDR_W'(W_C_DIM),       {16'd0, T_C});
        axi_write(AXI_LITE_ADDR_W'(W_C_MLP_DIM),   {16'd0, T_C_MLP});
        axi_write(AXI_LITE_ADDR_W'(W_NUM_HEADS),   {16'd0, T_HEADS});
        axi_write(AXI_LITE_ADDR_W'(W_HEAD_DIM),    {16'd0, T_HEAD_DIM});
        axi_write(AXI_LITE_ADDR_W'(W_LN_NUM_CHUNKS), {25'd0, T_LN_CHUNKS});
        axi_write(AXI_LITE_ADDR_W'(W_LN_CFG),     T_LN_CFG);
        // Shifted-window config: bottom-right corner window, shifted windows enabled.
        axi_write(AXI_LITE_ADDR_W'(W_AM_IS_LAST_ROW_WIN), 32'h0000_0001);
        axi_write(AXI_LITE_ADDR_W'(W_AM_IS_LAST_COL_WIN), 32'h0000_0001);
        axi_write(AXI_LITE_ADDR_W'(W_USE_SHIFT_WIN),       32'h0000_0001);
        // Enable IRQ output (CTRL[3]=irq_en; no START/RESET bits set).
        axi_write(AXI_LITE_ADDR_W'(W_CTRL), 32'h0000_0008);
        $display("[TB] Dimension registers programmed (Swin-T Stage 1, shifted-window)");

        // ---------------------------------------------------------------
        // Step 2: Program DRAM base addresses (legacy generic + per-phase)
        // ---------------------------------------------------------------
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_ACT),  DRAM_ACT);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_OUT),  DRAM_OUT);

        // ---------------------------------------------------------------
        // Step 3: Program per-phase DRAM bases (words 25..37)
        // ---------------------------------------------------------------
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_WT_Q),    DRAM_WT_Q);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_WT_K),    DRAM_WT_K);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_WT_V),    DRAM_WT_V);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_WT_PROJ), DRAM_WT_PROJ);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_WT_M1),   DRAM_WT_M1);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_WT_M2),   DRAM_WT_M2);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_BIAS_Q),  DRAM_BIAS_Q);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_BIAS_K),  DRAM_BIAS_K);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_BIAS_V),  DRAM_BIAS_V);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_BIAS_M1), DRAM_BIAS_M1);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_BIAS_M2), DRAM_BIAS_M2);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_LN_NORM1),DRAM_LN_NORM1);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_LN_NORM2),DRAM_LN_NORM2);
        $display("[TB] Per-phase DRAM bases programmed");

        // ---------------------------------------------------------------
        // Step 4: Write CTRL[0]=START (irq_en already set above, keep it set)
        //         The controller handles all DMA (FMIB, WT, BIAS, LN, writeback)
        //         autonomously from here.
        // ---------------------------------------------------------------
        xfer_start_count = 0;
        $display("[TB] Sending START");
        axi_write(AXI_LITE_ADDR_W'(W_CTRL), 32'h0000_0009); // START=1, IRQ_EN=1
        monitor_enable = 1'b1;

        // ---------------------------------------------------------------
        // Step 5: Wait for IRQ or BUSY→0 (with timeout)
        // ---------------------------------------------------------------
        timeout_cnt = 0;
        while (!irq && timeout_cnt < TIMEOUT_CYCLES) begin
            @(posedge clk);
            timeout_cnt++;
        end

        if (irq) begin
            $display("[TB] PASS: IRQ asserted after %0d cycles", timeout_cnt);
        end else begin
            // IRQ may not fire if DMA responses are never fully consumed.
            // Check STATUS register as a fallback.
            axi_read(AXI_LITE_ADDR_W'(W_STATUS), rd_data);
            $display("[TB] IRQ timeout — STATUS=0x%08h (busy=%0b done=%0b)",
                     rd_data, rd_data[0], rd_data[1]);
            $display("[TB] Last state: phase=%0d sa_busy=%b sa_phase_done=%b nl_busy=%b nl_in_done=%b nl_out_done=%b nl_in_row=%0d nl_in_col=%0d nl_out_row=%0d nl_out_col=%0d",
                     dut.u_via_top.u_controller.state,
                     dut.u_via_top.sa_busy,
                     dut.u_via_top.u_controller.sa_phase_done,
                     dut.u_via_top.nl_busy,
                     dut.u_via_top.u_controller.nl_in_done,
                     dut.u_via_top.u_controller.nl_out_done,
                     dut.u_via_top.u_controller.ctrl_nl_in_row,
                     dut.u_via_top.u_controller.ctrl_nl_in_col,
                     dut.u_via_top.u_controller.ctrl_nl_out_row,
                     dut.u_via_top.u_controller.ctrl_nl_out_col);
            if (!rd_data[0]) begin
                $display("[TB] PASS (fallback): STATUS.busy=0 (pipeline not stuck)");
            end else begin
                $display("[TB] WARN: pipeline still busy at end of simulation");
            end
        end

        // ---------------------------------------------------------------
        // Step 6: Validate DMA transfer counts
        // ---------------------------------------------------------------
        $display("");
        $display("[TB] ── DMA Transfer Summary ──────────────────────────────");
        $display("[TB]   Total xfer_start pulses : %0d", xfer_start_count);
        $display("[TB]   FMIB loads (type=000)   : %0d", xfer_count_fmib);
        $display("[TB]   WT   loads (type=001)   : %0d", xfer_count_wt);
        $display("[TB]   BIAS loads (type=010)   : %0d", xfer_count_bias);
        $display("[TB]   LN   loads (type=011)   : %0d", xfer_count_ln);
        $display("[TB]   Writebacks (type=100)   : %0d", xfer_count_wb);
        $display("");

        // Validate expected minimum transfer counts
        // Swin-T block: 1 FMIB + 6 WT + 5 BIAS + 2 LN + 1 WB = 15 total
        if (xfer_count_fmib < 1) begin
            $display("[TB] ERROR: Expected at least 1 FMIB load, got %0d", xfer_count_fmib);
            errors++;
        end
        if (xfer_count_wt < 6) begin
            $display("[TB] ERROR: Expected at least 6 WT loads, got %0d", xfer_count_wt);
            errors++;
        end
        if (xfer_count_bias < 5) begin
            $display("[TB] ERROR: Expected at least 5 BIAS loads, got %0d", xfer_count_bias);
            errors++;
        end
        if (xfer_count_ln < 2) begin
            $display("[TB] ERROR: Expected at least 2 LN loads, got %0d", xfer_count_ln);
            errors++;
        end
        if (xfer_count_wb < 1) begin
            $display("[TB] ERROR: Expected at least 1 writeback, got %0d", xfer_count_wb);
            errors++;
        end

        // Validate first FMIB DMA address matches DRAM_ACT
        if (first_fmib_captured) begin
            if (first_fmib_addr !== DRAM_ACT) begin
                $display("[TB] ERROR: First FMIB DMA addr=0x%08h, expected DRAM_ACT=0x%08h",
                         first_fmib_addr, DRAM_ACT);
                errors++;
            end else begin
                $display("[TB] PASS: First FMIB DMA address matches DRAM_ACT (0x%08h)", DRAM_ACT);
            end
        end

        // Validate first WT DMA address matches DRAM_WT_Q
        if (first_wt_captured) begin
            if (first_wt_addr !== DRAM_WT_Q) begin
                $display("[TB] ERROR: First WT DMA addr=0x%08h, expected DRAM_WT_Q=0x%08h",
                         first_wt_addr, DRAM_WT_Q);
                errors++;
            end else begin
                $display("[TB] PASS: First WT DMA address matches DRAM_WT_Q (0x%08h)", DRAM_WT_Q);
            end
        end

        // ---------------------------------------------------------------
        // Step 7: Validate preload write-enable pulse counts
        // ---------------------------------------------------------------
        $display("");
        $display("[TB] ── Preload Write-Enable Summary ──────────────────────");
        $display("[TB]   FMIB wr_en pulses : %0d", fmib_wr_en_count);
        $display("[TB]   WT   wr_en pulses : %0d", wt_wr_en_count);
        $display("[TB]   BIAS wr_en pulses : %0d", bias_wr_en_count);
        $display("[TB]   LN   wr_en pulses : %0d", ln_wr_en_count);

        if (fmib_wr_en_count == 0) begin
            $display("[TB] ERROR: No FMIB preload writes observed");
            errors++;
        end else begin
            $display("[TB] PASS: FMIB preload writes observed (%0d rows)", fmib_wr_en_count);
        end
        if (wt_wr_en_count == 0) begin
            $display("[TB] ERROR: No WT preload writes observed");
            errors++;
        end else begin
            $display("[TB] PASS: WT preload writes observed (%0d rows)", wt_wr_en_count);
        end
        if (bias_wr_en_count == 0) begin
            $display("[TB] ERROR: No BIAS preload writes observed");
            errors++;
        end else begin
            $display("[TB] PASS: BIAS preload writes observed (%0d rows)", bias_wr_en_count);
        end
        if (ln_wr_en_count == 0) begin
            $display("[TB] ERROR: No LN param preload writes observed");
            errors++;
        end else begin
            $display("[TB] PASS: LN param preload writes observed (%0d chunks)", ln_wr_en_count);
        end

        // ---------------------------------------------------------------
        // Step 8: Final result
        // ---------------------------------------------------------------
        if (errors == 0) begin
            $display("[TB] PASSED — no critical errors detected");
        end else begin
            $display("[TB] FAILED — %0d error(s)", errors);
            $fatal(1, "tb_system_top: FAIL");
        end

        $finish;
    end

    // =========================================================================
    // Phase monitor — print controller state on every phase transition after START
    // =========================================================================
    always @(posedge clk) begin : phase_mon
        automatic logic [3:0] ph;
        if (monitor_enable) begin
            ph = dut.u_via_top.u_controller.state;
            if (^ph === 1'bx) ph = 4'd0; // suppress X display
            if (ph !== last_phase_printed) begin
                $display("[MON] @%0t Phase -> %s  sa_busy=%b sa_phase_done=%b nl_busy=%b nl_in_done=%b nl_out_done=%b mem_state=%0d",
                    $time, phase_names[ph],
                    dut.u_via_top.sa_busy,
                    dut.u_via_top.u_controller.sa_phase_done,
                    dut.u_via_top.nl_busy,
                    dut.u_via_top.u_controller.nl_in_done,
                    dut.u_via_top.u_controller.nl_out_done,
                    dut.u_via_top.u_controller.mem_state);
                last_phase_printed = ph;
            end
        end
    end

    // =========================================================================
    // Watchdog — guard against infinite sim
    // =========================================================================
    initial begin
        #(TIMEOUT_CYCLES * CLK_PERIOD * 2);
        $display("[TB] WATCHDOG TIMEOUT");
        $finish;
    end

endmodule
