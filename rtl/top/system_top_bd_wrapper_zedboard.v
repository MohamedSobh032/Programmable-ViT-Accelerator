`timescale 1ns/1ps

// =============================================================================
// system_top_bd_wrapper_zedboard.v
// -----------------------------------------------------------------------------
// Zedboard (Zynq-7000 XC7Z020) variant of system_top_bd_wrapper.
//
// Differences vs the ZCU104 wrapper:
//   * AXI HP data buses are 64 bits wide (Zynq-7000 S_AXI_HP* maxes at 64 b),
//     so MRU rdata, MWU wdata, and wstrb are halved.
//   * AXI_DATA_W parameter to system_top is 64 → buffer_subsystem and
//     dram_address_handler use BEATS_PER_ROW = 2 / ELEMS_PER_BEAT = 8.
//   * AXI-Lite control plane stays 32 bits (PS-PL GP0).
// =============================================================================

module system_top_bd_wrapper_zedboard (
    input  wire        clk,
    input  wire        rst_n,

    // ── AXI4-Lite slave (control plane) ────────────────────────────────────
    input  wire [7:0]  s_axi_awaddr,
    input  wire        s_axi_awvalid,
    output wire        s_axi_awready,
    input  wire [31:0] s_axi_wdata,
    input  wire [3:0]  s_axi_wstrb,
    input  wire        s_axi_wvalid,
    output wire        s_axi_wready,
    output wire [1:0]  s_axi_bresp,
    output wire        s_axi_bvalid,
    input  wire        s_axi_bready,
    input  wire [7:0]  s_axi_araddr,
    input  wire        s_axi_arvalid,
    output wire        s_axi_arready,
    output wire [31:0] s_axi_rdata,
    output wire [1:0]  s_axi_rresp,
    output wire        s_axi_rvalid,
    input  wire        s_axi_rready,

    // ── AXI4 master (MRU read) — 64-bit data ────────────────────────────────
    output wire [31:0] m_axi_mru_araddr,
    output wire [7:0]  m_axi_mru_arlen,
    output wire [2:0]  m_axi_mru_arsize,
    output wire [1:0]  m_axi_mru_arburst,
    output wire        m_axi_mru_arlock,
    output wire [3:0]  m_axi_mru_arcache,
    output wire [2:0]  m_axi_mru_arprot,
    output wire [3:0]  m_axi_mru_arqos,
    output wire        m_axi_mru_arvalid,
    input  wire        m_axi_mru_arready,
    input  wire [63:0] m_axi_mru_rdata,
    input  wire [1:0]  m_axi_mru_rresp,
    input  wire        m_axi_mru_rvalid,
    input  wire        m_axi_mru_rlast,
    output wire        m_axi_mru_rready,

    // ── AXI4 master (MWU write) — 64-bit data ───────────────────────────────
    output wire [31:0] m_axi_mwu_awaddr,
    output wire [7:0]  m_axi_mwu_awlen,
    output wire [2:0]  m_axi_mwu_awsize,
    output wire [1:0]  m_axi_mwu_awburst,
    output wire        m_axi_mwu_awlock,
    output wire [3:0]  m_axi_mwu_awcache,
    output wire [2:0]  m_axi_mwu_awprot,
    output wire [3:0]  m_axi_mwu_awqos,
    output wire        m_axi_mwu_awvalid,
    input  wire        m_axi_mwu_awready,
    output wire [63:0] m_axi_mwu_wdata,
    output wire [7:0]  m_axi_mwu_wstrb,
    output wire        m_axi_mwu_wvalid,
    output wire        m_axi_mwu_wlast,
    input  wire        m_axi_mwu_wready,
    input  wire [1:0]  m_axi_mwu_bresp,
    input  wire        m_axi_mwu_bvalid,
    output wire        m_axi_mwu_bready,

    // ── Level-sensitive interrupt to PS ────────────────────────────────────
    output wire        irq
);

    // ── AXI4 sideband defaults (not driven by system_top) ─────────────────
    // MRU (read channel)
    assign m_axi_mru_arlock  = 1'b0;          // Normal access
    assign m_axi_mru_arcache = 4'b0011;       // Normal Non-cacheable Bufferable
    assign m_axi_mru_arprot  = 3'b000;        // Unprivileged, secure, data
    assign m_axi_mru_arqos   = 4'b0000;       // No QoS

    // MWU (write channel)
    assign m_axi_mwu_awlock  = 1'b0;
    assign m_axi_mwu_awcache = 4'b0011;
    assign m_axi_mwu_awprot  = 3'b000;
    assign m_axi_mwu_awqos   = 4'b0000;

    // ── Parameter overrides (Swin config, identical to ZCU104 except AXI_DATA_W)
    // The depths, strides, and buffer base addresses are architectural and
    // independent of the AXI port width. Only AXI_DATA_W changes — that
    // propagates ELEMS_PER_BEAT and BEATS_PER_ROW through buffer_subsystem
    // and dram_address_handler.
    system_top #(
        .DATA_WIDTH      (8),
        .ACC_WIDTH       (32),
        .DIM_WIDTH       (16),
        .SA_DIM          (8),
        // BRAM depths
        .FMIB_DEPTH      (672),
        .WT_DEPTH        (768),
        .BIAS_DEPTH      (128),
        .OB_DEPTH        (4704),
        .OB_ATTN_BASE    (2352),     // M_DIM * C_MLP_CHUNKS = 49 * 48 (SA_DIM=8)
        .AB_DEPTH        (9408),
        // Row strides
        .FMIB_ROW_STRIDE (96),
        .WT_ROW_STRIDE   (8),
        .BIAS_ROW_STRIDE (384),
        .OB_ROW_STRIDE   (384),
        .AB_ROW_STRIDE   (384),
        // LN / SoftMax shape
        .LN_MAX_CHUNKS   (192),
        .LN_PARAM_DEPTH  (1024),
        .LN_CHUNK_CNT_W  (8),
        .LN_PARAM_ADDR_W (8),
        .LN_PARAM_ROW_W  (192),     // SA_DIM*(DATA_WIDTH+16) = 8*(8+16): 8 INT8 M_gamma + 8 INT16 b_int
        .SM_VECTOR_DIM   (49),
        .SM_ROW_LEN_W    (6),
        // AXI
        .AXI_LITE_ADDR_W (8),
        .AXI_LITE_DATA_W (32),
        .AXI_DATA_W      (64),      // ← Zedboard S_AXI_HP is 64-bit
        .AXI_ADDR_W      (32),
        .BUF_ADDR_W      (12),
        // Z-7000 PS7 HP slave is AXI3 (4-bit AWLEN/ARLEN, 16-beat max).
        // Cap DMA bursts at 16 beats so SmartConnect doesn't have to split.
        .MAX_BURST_LEN   (15),
        // Buffer base addresses
        .BIAS_Q_BASE     (0),
        .BIAS_K_BASE     (12),
        .BIAS_V_BASE     (24),
        .BIAS_M1_BASE    (36),
        .BIAS_M2_BASE    (84),
        .AB_Q_BASE       (0),
        .AB_K_BASE       (2352),
        .AB_V_BASE       (4704),
        .AB_S_BASE       (7056),
        .AB_Z_BASE       (7056),
        .AB_N1_BASE      (7056),
        .AB_H_BASE       (0),
        .AB_OUT_BASE     (7056)
    ) u_system_top (
        .clk               (clk),
        .rst_n             (rst_n),

        .s_axi_awaddr      (s_axi_awaddr),
        .s_axi_awvalid     (s_axi_awvalid),
        .s_axi_awready     (s_axi_awready),
        .s_axi_wdata       (s_axi_wdata),
        .s_axi_wstrb       (s_axi_wstrb),
        .s_axi_wvalid      (s_axi_wvalid),
        .s_axi_wready      (s_axi_wready),
        .s_axi_bresp       (s_axi_bresp),
        .s_axi_bvalid      (s_axi_bvalid),
        .s_axi_bready      (s_axi_bready),
        .s_axi_araddr      (s_axi_araddr),
        .s_axi_arvalid     (s_axi_arvalid),
        .s_axi_arready     (s_axi_arready),
        .s_axi_rdata       (s_axi_rdata),
        .s_axi_rresp       (s_axi_rresp),
        .s_axi_rvalid      (s_axi_rvalid),
        .s_axi_rready      (s_axi_rready),

        .m_axi_mru_araddr  (m_axi_mru_araddr),
        .m_axi_mru_arlen   (m_axi_mru_arlen),
        .m_axi_mru_arsize  (m_axi_mru_arsize),
        .m_axi_mru_arburst (m_axi_mru_arburst),
        .m_axi_mru_arvalid (m_axi_mru_arvalid),
        .m_axi_mru_arready (m_axi_mru_arready),
        .m_axi_mru_rdata   (m_axi_mru_rdata),
        .m_axi_mru_rresp   (m_axi_mru_rresp),
        .m_axi_mru_rvalid  (m_axi_mru_rvalid),
        .m_axi_mru_rlast   (m_axi_mru_rlast),
        .m_axi_mru_rready  (m_axi_mru_rready),

        .m_axi_mwu_awaddr  (m_axi_mwu_awaddr),
        .m_axi_mwu_awlen   (m_axi_mwu_awlen),
        .m_axi_mwu_awsize  (m_axi_mwu_awsize),
        .m_axi_mwu_awburst (m_axi_mwu_awburst),
        .m_axi_mwu_awvalid (m_axi_mwu_awvalid),
        .m_axi_mwu_awready (m_axi_mwu_awready),
        .m_axi_mwu_wdata   (m_axi_mwu_wdata),
        .m_axi_mwu_wstrb   (m_axi_mwu_wstrb),
        .m_axi_mwu_wvalid  (m_axi_mwu_wvalid),
        .m_axi_mwu_wlast   (m_axi_mwu_wlast),
        .m_axi_mwu_wready  (m_axi_mwu_wready),
        .m_axi_mwu_bresp   (m_axi_mwu_bresp),
        .m_axi_mwu_bvalid  (m_axi_mwu_bvalid),
        .m_axi_mwu_bready  (m_axi_mwu_bready),

        .irq               (irq)
    );

endmodule
