`timescale 1ns/1ps

// =============================================================================
// system_top_bd_wrapper.v
// -----------------------------------------------------------------------------
// This is a strict Verilog-2001 wrapper for the SystemVerilog system_top module.
// Vivado IP Integrator (create_bd_cell -type module) does not allow SystemVerilog
// files as the top-level module reference. This wrapper circumvents that issue.
//
// The AXI4 master interfaces include all standard sideband signals (cache, lock,
// prot, qos) with hardcoded defaults so that the ports can be connected directly
// to the Zynq PS HP slave ports WITHOUT an intermediate SmartConnect (whose
// TLM/SystemC simulation model does not function correctly in XSIM).
// =============================================================================

module system_top_bd_wrapper (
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

    // ── AXI4 master (MRU read) ─────────────────────────────────────────────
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
    input  wire [127:0] m_axi_mru_rdata,
    input  wire [1:0]  m_axi_mru_rresp,
    input  wire        m_axi_mru_rvalid,
    input  wire        m_axi_mru_rlast,
    output wire        m_axi_mru_rready,

    // ── AXI4 master (MWU write) ────────────────────────────────────────────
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
    output wire [127:0] m_axi_mwu_wdata,
    output wire [15:0] m_axi_mwu_wstrb,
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

    // ── Parameter overrides — MUST match tb_system_via_top exactly ─────────
    // The defaults in system_top.sv are tiny test-mode values. The BD instance
    // must override them with the real ViA-Squared/Swin configuration so that
    // the controller computes correct buffer base/stride addresses.
    system_top #(
        .DATA_WIDTH      (8),
        .ACC_WIDTH       (32),
        .DIM_WIDTH       (16),
        .SA_DIM          (16),
        // BRAM depths
        .FMIB_DEPTH      (384),     // M_TILES*SA_DIM*C_CHUNKS = 4*16*6
        .WT_DEPTH        (9216),    // C_MLP_DIM*C_MLP_CHUNKS  = 384*24
        .BIAS_DEPTH      (196),
        .OB_DEPTH        (1176),    // M_DIM*C_MLP_CHUNKS      = 49*24
        .AB_DEPTH        (9408),    // 8*AB_SLOT_WORDS         = 8*1176
        // Row strides
        .FMIB_ROW_STRIDE (96),      // C_DIM
        .WT_ROW_STRIDE   (384),     // C_MLP_DIM
        .BIAS_ROW_STRIDE (64),      // padded RPB row stride
        .OB_ROW_STRIDE   (384),     // C_MLP_DIM
        .AB_ROW_STRIDE   (384),     // C_MLP_DIM
        // LN / SoftMax shape
        .LN_MAX_CHUNKS   (96),
        .LN_PARAM_DEPTH  (1024),
        .LN_CHUNK_CNT_W  (7),       // $clog2(96+1)
        .LN_PARAM_ADDR_W (7),       // $clog2(96)
        .LN_PARAM_ROW_W  (256),     // 2*SA_DIM*DATA_WIDTH = 2*16*8
        .SM_VECTOR_DIM   (49),
        .SM_ROW_LEN_W    (6),       // $clog2(49+1)
        // AXI
        .AXI_LITE_ADDR_W (8),
        .AXI_LITE_DATA_W (32),
        .AXI_DATA_W      (128),
        .AXI_ADDR_W      (32),
        .BUF_ADDR_W      (12),
        // Buffer base addresses
        .BIAS_Q_BASE     (0),
        .BIAS_K_BASE     (6),       // C_CHUNKS
        .BIAS_V_BASE     (12),      // 2*C_CHUNKS
        .BIAS_M1_BASE    (18),      // 3*C_CHUNKS
        .BIAS_M2_BASE    (42),      // 3*C_CHUNKS + C_MLP_CHUNKS
        .AB_Q_BASE       (0),
        .AB_K_BASE       (1176),    // 1*AB_SLOT_WORDS = 1*M_DIM*C_MLP_CHUNKS
        .AB_V_BASE       (2352),    // 2*AB_SLOT_WORDS
        .AB_S_BASE       (3528),    // 3*AB_SLOT_WORDS
        .AB_Z_BASE       (4704),    // 4*AB_SLOT_WORDS
        .AB_N1_BASE      (5880),    // 5*AB_SLOT_WORDS
        .AB_H_BASE       (7056),    // 6*AB_SLOT_WORDS
        .AB_OUT_BASE     (8232)     // 7*AB_SLOT_WORDS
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
