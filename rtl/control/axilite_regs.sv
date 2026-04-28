// =============================================================================
// Module  : axilite_regs
// =============================================================================
// Thin AXI4-Lite protocol bridge for ViA² accelerator.
//
// Handles the AXI4-Lite slave handshake and forwards configuration writes to
// the control_register_file. Only CTRL (word 0) and STATUS (word 1) have
// special behaviour managed locally (start pulse, soft reset, sticky error
// bits, level-sensitive IRQ).
//
// All other writes are forwarded as:
//     cfg_wr_en = 1, cfg_wr_addr = word_index, cfg_wr_data = wdata
// The control_register_file stores the values and provides a combinational
// read port for PS readback.
//
// ── Register Map (32-bit, byte-addressed) ──────────────────────────────────
//
//   Word  Offset  Name        Handling
//   ----  ------  ----------  ------------------------------------------------
//     0   0x00    CTRL        Local — [0]=START (pulse, ignored when BUSY),
//                                     [1]=SOFT_RESET (pulse),
//                                     [2]=ERR_CLEAR  (pulse, W1C status bits),
//                                     [3]=IRQ_EN     (R/W, gates irq output)
//     1   0x04    STATUS      Local — [0]=BUSY, [1]=DONE_LATCH,
//                                     [17:16]=MRU RRESP, [19:18]=MWU BRESP
//   2-22  0x08+   Config      Forwarded → control_register_file
//
// ── AXI-Lite Protocol ─────────────────────────────────────────────────────
//
//   Standard Xilinx-compatible AXI4-Lite slave. Supports 32-bit R/W.
//   AWREADY / WREADY deassert after capture, reassert after B handshake.
//
// =============================================================================

module axilite_regs #(
    parameter int ADDR_WIDTH = 8,     // byte address width (256 B = 64 regs)
    parameter int DATA_WIDTH = 32     // always 32 for AXI-Lite
) (
    input  logic                        s_axi_aclk,
    input  logic                        s_axi_aresetn,

    // ── AXI-Lite Write Address Channel ──────────────────────────────────────
    input  logic [ADDR_WIDTH-1:0]       s_axi_awaddr,
    input  logic                        s_axi_awvalid,
    output logic                        s_axi_awready,

    // ── AXI-Lite Write Data Channel ─────────────────────────────────────────
    input  logic [DATA_WIDTH-1:0]       s_axi_wdata,
    input  logic [3:0]                  s_axi_wstrb,   // accepted but not used
    input  logic                        s_axi_wvalid,
    output logic                        s_axi_wready,

    // ── AXI-Lite Write Response Channel ─────────────────────────────────────
    output logic [1:0]                  s_axi_bresp,
    output logic                        s_axi_bvalid,
    input  logic                        s_axi_bready,

    // ── AXI-Lite Read Address Channel ───────────────────────────────────────
    input  logic [ADDR_WIDTH-1:0]       s_axi_araddr,
    input  logic                        s_axi_arvalid,
    output logic                        s_axi_arready,

    // ── AXI-Lite Read Data Channel ──────────────────────────────────────────
    output logic [DATA_WIDTH-1:0]       s_axi_rdata,
    output logic [1:0]                  s_axi_rresp,
    output logic                        s_axi_rvalid,
    input  logic                        s_axi_rready,

    // ── Interface to Control Register File ──────────────────────────────────
    output logic                        cfg_wr_en,
    output logic [ADDR_WIDTH-1:0]       cfg_wr_addr,    // word index
    output logic [DATA_WIDTH-1:0]       cfg_wr_data,
    output logic [ADDR_WIDTH-1:0]       cfg_rd_addr,    // word index
    input  logic [DATA_WIDTH-1:0]       cfg_rd_data,    // combinational read

    // ── Special Signals (CTRL / STATUS) ─────────────────────────────────────
    output logic                        start_pulse,    // one-cycle pulse
    output logic                        soft_reset,     // one-cycle pulse

    input  logic                        busy,           // from control unit
    input  logic                        done,           // one-cycle from ctrl

    // Sticky error inputs from MRU/MWU:
    //   [1:0] = MRU RRESP, [3:2] = MWU BRESP
    input  logic [3:0]                  err_in,

    // Level-sensitive interrupt (DONE_LATCH & IRQ_EN)
    output logic                        irq
);

    // =========================================================================
    // Write handshake — capture AW and W independently
    // =========================================================================
    logic                       aw_captured, w_captured;
    logic [ADDR_WIDTH-1:0]      aw_addr_r;
    logic [DATA_WIDTH-1:0]      w_data_r;
    logic                       b_pending;

    assign s_axi_awready = !aw_captured;
    assign s_axi_wready  = !w_captured;
    assign s_axi_bvalid  = b_pending;
    assign s_axi_bresp   = 2'b00;                       // always OKAY

    // One-cycle pulse: both channels captured, response not yet pending
    logic do_write;
    assign do_write = aw_captured && w_captured && !b_pending;

    always_ff @(posedge s_axi_aclk or negedge s_axi_aresetn) begin
        if (!s_axi_aresetn) begin
            aw_captured <= 1'b0;
            w_captured  <= 1'b0;
            aw_addr_r   <= '0;
            w_data_r    <= '0;
            b_pending   <= 1'b0;
        end else begin
            // Capture write address
            if (s_axi_awvalid && s_axi_awready) begin
                aw_captured <= 1'b1;
                aw_addr_r   <= s_axi_awaddr;
            end
            // Capture write data
            if (s_axi_wvalid && s_axi_wready) begin
                w_captured <= 1'b1;
                w_data_r   <= s_axi_wdata;
            end
            // Assert bvalid once write fires
            if (do_write)
                b_pending <= 1'b1;
            // Clear after B handshake completes
            if (s_axi_bvalid && s_axi_bready) begin
                aw_captured <= 1'b0;
                w_captured  <= 1'b0;
                b_pending   <= 1'b0;
            end
        end
    end

    // =========================================================================
    // Write dispatch
    // =========================================================================
    logic [ADDR_WIDTH-1:0] wr_word;
    assign wr_word = aw_addr_r >> 2;                      // word-aligned index

    // ---- CTRL register (word 0) — self-clearing pulses ----------------------
    logic start_raw;
    logic err_clear;
    logic irq_en;

    always_ff @(posedge s_axi_aclk or negedge s_axi_aresetn) begin
        if (!s_axi_aresetn) begin
            start_raw  <= 1'b0;
            soft_reset <= 1'b0;
            err_clear  <= 1'b0;
            irq_en     <= 1'b0;
        end else begin
            // Auto-clear pulses every cycle
            start_raw  <= 1'b0;
            soft_reset <= 1'b0;
            err_clear  <= 1'b0;

            if (do_write && wr_word == '0) begin
                start_raw  <= w_data_r[0] & ~busy;      // ignored while busy
                soft_reset <= w_data_r[1];
                err_clear  <= w_data_r[2];
                irq_en     <= w_data_r[3];
            end
        end
    end

    assign start_pulse = start_raw;

    // ---- Forward config writes to register file (words 2+) ------------------
    assign cfg_wr_en   = do_write && (wr_word != '0) && (wr_word != ADDR_WIDTH'(1));
    assign cfg_wr_addr = wr_word;
    assign cfg_wr_data = w_data_r;

    // =========================================================================
    // STATUS / error / IRQ
    // =========================================================================
    logic        done_latch;
    logic [3:0]  err_latch;      // {MWU BRESP[1:0], MRU RRESP[1:0]}

    always_ff @(posedge s_axi_aclk or negedge s_axi_aresetn) begin
        if (!s_axi_aresetn) begin
            done_latch <= 1'b0;
            err_latch  <= 4'b0;
        end else begin
            // DONE latch — set-dominant; cleared by ERR_CLEAR
            if (err_clear)     done_latch <= 1'b0;
            if (done)          done_latch <= 1'b1;

            // Sticky error capture per channel
            if (err_clear) begin
                err_latch <= 4'b0;
            end else begin
                if (err_in[1:0] != 2'b00 && err_latch[1:0] == 2'b00)
                    err_latch[1:0] <= err_in[1:0];
                if (err_in[3:2] != 2'b00 && err_latch[3:2] == 2'b00)
                    err_latch[3:2] <= err_in[3:2];
            end
        end
    end

    assign irq = irq_en & done_latch;

    // =========================================================================
    // Read handshake
    // =========================================================================
    logic                       ar_captured;
    logic [ADDR_WIDTH-1:0]      ar_addr_r;

    assign s_axi_arready = !ar_captured;
    assign s_axi_rresp   = 2'b00;

    // Drive register-file read address from captured AR address
    assign cfg_rd_addr = ar_addr_r[7:2];

    always_ff @(posedge s_axi_aclk or negedge s_axi_aresetn) begin
        if (!s_axi_aresetn) begin
            ar_captured  <= 1'b0;
            ar_addr_r    <= '0;
            s_axi_rvalid <= 1'b0;
            s_axi_rdata  <= '0;
        end else begin
            // Capture read address
            if (s_axi_arvalid && s_axi_arready) begin
                ar_captured <= 1'b1;
                ar_addr_r   <= s_axi_araddr;
            end

            // Produce read data one cycle after capture
            if (ar_captured && !s_axi_rvalid) begin
                s_axi_rvalid <= 1'b1;
                case (ar_addr_r[7:2])
                    6'd0:    s_axi_rdata <= {28'd0, irq_en, 1'b0, 1'b0, 1'b0};
                    6'd1:    s_axi_rdata <= {12'd0, err_latch, 14'd0,
                                             done_latch, busy};
                    default: s_axi_rdata <= cfg_rd_data;   // from register file
                endcase
            end

            // Clear after R handshake completes
            if (s_axi_rvalid && s_axi_rready) begin
                ar_captured  <= 1'b0;
                s_axi_rvalid <= 1'b0;
            end
        end
    end

endmodule
