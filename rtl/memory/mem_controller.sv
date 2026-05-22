// =============================================================================
// Module  : mem_controller
// =============================================================================
// Bridges the Control Unit to the Memory Read Unit (MRU) and Memory Write
// Unit (MWU). Handles:
//
//   1. DMA command dispatch: translates high-level "load activations" /
//      "load weights" / "load biases" / "load LN params" / "write results"
//      commands into MRU/MWU start pulses with proper DRAM addresses and
//      beat counts.
//
//   2. Buffer port routing: MUXes the MRU's buffer-write port and the MWU's
//      buffer-read port to the correct buffer in the buffer_subsystem,
//      based on the current transfer target.
//
// ── Interface to Control Unit ───────────────────────────────────────────────
//
//   The control unit issues simple commands:
//     xfer_start  = 1-cycle pulse
//     xfer_type   = 3-bit transfer type:
//                   000: MRU → FMIB     (Feature Map Input Buffer / activations)
//                   001: MRU → WT       (Weights buffer)
//                   010: MRU → BIAS     (Bias buffer)
//                   011: MRU → LN param (LayerNorm parameter buffer; assembled
//                                        by buffer_subsystem from 2-beat pairs)
//                   100: MWU ← AB       (Activation Buffer write-back to DRAM)
//                   101: MRU → requant  (packed requant rows via buffer_subsystem)
//                   110: MRU → GELU LUT (packed INT8 LUT beats via buffer_subsystem)
//     xfer_addr   = DRAM byte address
//     xfer_len    = number of 128-bit beats
//
//   The per-buffer base address is supplied externally by the AGU and is
//   wired straight into the buffer_subsystem / processing_core ports; this
//   block is base-address agnostic.
//
//   The mem_controller translates this into the specific MRU/MWU interface.
//
// ── Buffer Port Assignment ──────────────────────────────────────────────────
//
//   MRU always writes to Port A of the target buffer.
//   MWU always reads from Port B of buf_out (AB readback path).
//   This leaves Port B of FMIB / WT / BIAS free for compute reads.
//
// =============================================================================

module mem_controller #(
    parameter int AXI_DATA_W = 128,
    parameter int AXI_ADDR_W = 32,
    parameter int BUF_ADDR_W = 12,    // log2(4096)
    parameter int MAX_BURST_LEN = 255
) (
    input  logic                        clk,
    input  logic                        rst_n,
    input  logic                        soft_reset,

    // ── From Control Unit ───────────────────────────────────────────────────
    input  logic                        xfer_start,
    input  logic [2:0]                  xfer_type,      // 000=FMIB, 001=WT, 010=BIAS, 011=LN, 100=write, 101=requant, 110=GELU LUT
    input  logic [AXI_ADDR_W-1:0]       xfer_addr,      // DRAM address
    input  logic [BUF_ADDR_W-1:0]       xfer_len,       // num beats

    output logic                        xfer_done,
    output logic                        xfer_busy,

    // Sticky error status from the most recent MRU/MWU response.
    // Cleared on the next start of the corresponding unit.
    //   [1:0] = MRU RRESP latch
    //   [3:2] = MWU BRESP latch
    output logic [3:0]                  xfer_err,

    // ── MRU AXI4 Read Master (directly wired to AXI HP port) ────────────────
    output logic [AXI_ADDR_W-1:0]       mru_m_axi_araddr,
    output logic [7:0]                  mru_m_axi_arlen,
    output logic [2:0]                  mru_m_axi_arsize,
    output logic [1:0]                  mru_m_axi_arburst,
    output logic                        mru_m_axi_arvalid,
    input  logic                        mru_m_axi_arready,

    input  logic [AXI_DATA_W-1:0]       mru_m_axi_rdata,
    input  logic [1:0]                  mru_m_axi_rresp,
    input  logic                        mru_m_axi_rvalid,
    input  logic                        mru_m_axi_rlast,
    output logic                        mru_m_axi_rready,

    // ── MWU AXI4 Write Master (directly wired to AXI HP port) ───────────────
    output logic [AXI_ADDR_W-1:0]       mwu_m_axi_awaddr,
    output logic [7:0]                  mwu_m_axi_awlen,
    output logic [2:0]                  mwu_m_axi_awsize,
    output logic [1:0]                  mwu_m_axi_awburst,
    output logic                        mwu_m_axi_awvalid,
    input  logic                        mwu_m_axi_awready,

    output logic [AXI_DATA_W-1:0]       mwu_m_axi_wdata,
    output logic [AXI_DATA_W/8-1:0]     mwu_m_axi_wstrb,
    output logic                        mwu_m_axi_wvalid,
    output logic                        mwu_m_axi_wlast,
    input  logic                        mwu_m_axi_wready,

    input  logic [1:0]                  mwu_m_axi_bresp,
    input  logic                        mwu_m_axi_bvalid,
    output logic                        mwu_m_axi_bready,

    // ── Buffer Port A: MRU writes (MUXed to target buffer) ──────────────────
    output logic                        buf_act_a_wr_en,
    output logic [AXI_DATA_W-1:0]       buf_act_a_wr_data,

    output logic                        buf_wt_a_wr_en,
    output logic [AXI_DATA_W-1:0]       buf_wt_a_wr_data,

    output logic                        buf_bias_a_wr_en,
    output logic [AXI_DATA_W-1:0]       buf_bias_a_wr_data,

    // ── MWU ↔ buffer_subsystem streaming handshake ─────────────────────────
    // mwu_beat_idx is the MWU's beat counter (0,1,2,...) for the current
    // write transfer. Step strobes mirror the MWU rd_ptr updates so the
    // buffer_subsystem can keep its AB row/col state registered.
    output logic [BUF_ADDR_W-1:0]       mwu_beat_idx,
    output logic                        mwu_rd_advance,
    output logic                        mwu_rd_rewind,
    input  logic [AXI_DATA_W-1:0]       buf_out_b_rd_data,

    // ── Strap signals to buffer_subsystem ───────────────────────────────────
    output logic                        unpack_start,   // 1-cycle pulse: MRU xfer beginning
    output logic                        pack_start,     // 1-cycle pulse: MWU xfer beginning
    output logic [2:0]                  unpack_type     // current xfer_type (combinational)
);

    // =========================================================================
    // MRU internal signals
    // =========================================================================
    logic                       mru_start;
    logic [AXI_ADDR_W-1:0]     mru_src_addr;
    logic [BUF_ADDR_W-1:0]     mru_num_beats;
    logic                       mru_done;
    logic                       mru_busy;

    logic                       mru_buf_wr_en;
    logic [BUF_ADDR_W-1:0]     mru_buf_wr_addr;
    logic [AXI_DATA_W-1:0]     mru_buf_wr_data;
    logic                       mru_buf_wr_en_q;
    logic [AXI_DATA_W-1:0]     mru_buf_wr_data_q;
    logic [1:0]                mru_err_rresp;

    // =========================================================================
    // MWU internal signals
    // =========================================================================
    logic                       mwu_start;
    logic [AXI_ADDR_W-1:0]     mwu_dst_addr;
    logic [BUF_ADDR_W-1:0]     mwu_num_beats;
    logic                       mwu_done;
    logic                       mwu_busy;

    logic [BUF_ADDR_W-1:0]     mwu_buf_rd_addr;
    logic [1:0]                mwu_err_bresp;

    // =========================================================================
    // Transfer type register (latched on xfer_start)
    // =========================================================================
    logic [2:0] xfer_type_r;
    logic       is_write_xfer;

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            xfer_type_r <= '0;
        end else if (xfer_start) begin
            xfer_type_r <= xfer_type;
        end
    end

    assign is_write_xfer = (xfer_type_r == 3'b100);

    // =========================================================================
    // Command dispatch
    // =========================================================================
    always_comb begin
        mru_start    = 1'b0;
        mru_src_addr = xfer_addr;
        mru_num_beats= xfer_len;

        mwu_start    = 1'b0;
        mwu_dst_addr = xfer_addr;
        mwu_num_beats= xfer_len;

        if (xfer_start) begin
            if (xfer_type == 3'b100)
                mwu_start = 1'b1;  // Write: MWU ← AB
            else
                mru_start = 1'b1;  // Read: MRU → target buffer
        end
    end

    assign xfer_done = is_write_xfer ? mwu_done : mru_done;
    assign xfer_busy = mru_busy | mwu_busy;
    assign xfer_err  = {mwu_err_bresp, mru_err_rresp};

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            mru_buf_wr_en_q   <= 1'b0;
            mru_buf_wr_data_q <= '0;
        end else begin
            mru_buf_wr_en_q <= mru_buf_wr_en;
            if (mru_buf_wr_en)
                mru_buf_wr_data_q <= mru_buf_wr_data;
        end
    end

    // ── Strap pulses to buffer_subsystem ────────────────────────────────────
    // unpack_start fires when an MRU xfer launches (DMA→compute: unpack AXI
    // beats into SA_DIM-wide BRAM rows).
    // pack_start fires when an MWU xfer launches (compute→DMA: pack SA_DIM
    // rows into AXI beats).
    // unpack_type exposes the live transfer type so the buffer_subsystem
    // unpacker can route the assembled rows to the right processing_core BRAM.
    assign unpack_start = xfer_start & (xfer_type != 3'b100);
    assign pack_start   = xfer_start & (xfer_type == 3'b100);
    assign unpack_type  = xfer_type;

    // =========================================================================
    // MRU buffer write port routing
    // =========================================================================
    // Route MRU's write output to the correct buffer based on xfer_type_r.
    // For LN param transfers (011), requant transfers (101), and GELU LUT
    // transfers (110), beats are
    // routed through the WT channel so buffer_subsystem can assemble the
    // wider logical rows internally.
    always_comb begin
        // Default: all buffer writes disabled
        buf_act_a_wr_en   = 1'b0;
        buf_act_a_wr_data = mru_buf_wr_data_q;

        buf_wt_a_wr_en    = 1'b0;
        buf_wt_a_wr_data  = mru_buf_wr_data_q;

        buf_bias_a_wr_en  = 1'b0;
        buf_bias_a_wr_data= mru_buf_wr_data_q;

        case (xfer_type_r)
            3'b000:  buf_act_a_wr_en  = mru_buf_wr_en_q;  // MRU → FMIB
            3'b001:  buf_wt_a_wr_en   = mru_buf_wr_en_q;  // MRU → WT
            3'b010:  buf_bias_a_wr_en = mru_buf_wr_en_q;  // MRU → BIAS
            3'b011:  buf_wt_a_wr_en   = mru_buf_wr_en_q;  // MRU → LN params (via WT channel)
            3'b101:  buf_wt_a_wr_en   = mru_buf_wr_en_q;  // MRU → requant params (via WT channel)
            3'b110:  buf_wt_a_wr_en   = mru_buf_wr_en_q;  // MRU → GELU LUT (via WT channel)
            default: ;  // 3'b100 = MWU write transfer, MRU not used
        endcase
    end

    // =========================================================================
    // MWU buffer read port routing
    // =========================================================================
    // MWU always reads from the AB readback path through buffer_subsystem.
    assign mwu_beat_idx = mwu_buf_rd_addr;

    // =========================================================================
    // MRU instantiation
    // =========================================================================
    memory_read_unit #(
        .AXI_DATA_W (AXI_DATA_W),
        .AXI_ADDR_W (AXI_ADDR_W),
        .BUF_ADDR_W (BUF_ADDR_W),
        .MAX_BURST_LEN (MAX_BURST_LEN)
    ) u_mru (
        .clk            (clk),
        .rst_n          (rst_n),
        .soft_reset     (soft_reset),
        .start          (mru_start),
        .src_addr       (mru_src_addr),
        .num_beats      (mru_num_beats),
        .done           (mru_done),
        .busy           (mru_busy),

        .m_axi_araddr   (mru_m_axi_araddr),
        .m_axi_arlen    (mru_m_axi_arlen),
        .m_axi_arsize   (mru_m_axi_arsize),
        .m_axi_arburst  (mru_m_axi_arburst),
        .m_axi_arvalid  (mru_m_axi_arvalid),
        .m_axi_arready  (mru_m_axi_arready),

        .m_axi_rdata    (mru_m_axi_rdata),
        .m_axi_rresp    (mru_m_axi_rresp),
        .m_axi_rvalid   (mru_m_axi_rvalid),
        .m_axi_rlast    (mru_m_axi_rlast),
        .m_axi_rready   (mru_m_axi_rready),

        .buf_wr_en      (mru_buf_wr_en),
        .buf_wr_addr    (mru_buf_wr_addr),
        .buf_wr_data    (mru_buf_wr_data),

        .err_rresp      (mru_err_rresp)
    );

    // =========================================================================
    // MWU instantiation
    // =========================================================================
    memory_write_unit #(
        .AXI_DATA_W (AXI_DATA_W),
        .AXI_ADDR_W (AXI_ADDR_W),
        .BUF_ADDR_W (BUF_ADDR_W),
        .MAX_BURST_LEN (MAX_BURST_LEN)
    ) u_mwu (
        .clk            (clk),
        .rst_n          (rst_n),
        .soft_reset     (soft_reset),
        .start          (mwu_start),
        .dst_addr       (mwu_dst_addr),
        .num_beats      (mwu_num_beats),
        .done           (mwu_done),
        .busy           (mwu_busy),

        .m_axi_awaddr   (mwu_m_axi_awaddr),
        .m_axi_awlen    (mwu_m_axi_awlen),
        .m_axi_awsize   (mwu_m_axi_awsize),
        .m_axi_awburst  (mwu_m_axi_awburst),
        .m_axi_awvalid  (mwu_m_axi_awvalid),
        .m_axi_awready  (mwu_m_axi_awready),

        .m_axi_wdata    (mwu_m_axi_wdata),
        .m_axi_wstrb    (mwu_m_axi_wstrb),
        .m_axi_wvalid   (mwu_m_axi_wvalid),
        .m_axi_wlast    (mwu_m_axi_wlast),
        .m_axi_wready   (mwu_m_axi_wready),

        .m_axi_bresp    (mwu_m_axi_bresp),
        .m_axi_bvalid   (mwu_m_axi_bvalid),
        .m_axi_bready   (mwu_m_axi_bready),

        .buf_rd_addr    (mwu_buf_rd_addr),
        .buf_rd_advance (mwu_rd_advance),
        .buf_rd_rewind  (mwu_rd_rewind),
        .buf_rd_data    (buf_out_b_rd_data),

        .err_bresp      (mwu_err_bresp)
    );

endmodule
