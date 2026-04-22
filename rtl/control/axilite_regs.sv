// =============================================================================
// Module  : axilite_regs
// =============================================================================
// AXI4-Lite slave register file for ViA² accelerator configuration.
//
// The host CPU (Zynq PS) writes to this register file to configure each
// transformer block's parameters before asserting START.
//
// ── Register Map (32-bit registers, byte-addressed) ─────────────────────────
//
//   Offset  Name             Dir   Description
//   ------  ---------------  ----  -------------------------------------------
//   0x00    CTRL             R/W   [0]=START (write 1 to begin, auto-clears,
//                                       ignored while STATUS.BUSY=1)
//                                  [1]=SOFT_RESET (write 1 to pulse a 1-cycle
//                                       reset to the datapath; auto-clears)
//                                  [2]=ERR_CLEAR (write 1 to clear sticky
//                                       error bits in STATUS, auto-clears)
//                                  [3]=IRQ_EN  (R/W, level: enables irq pin)
//   0x04    STATUS           R     [0]=BUSY, [1]=DONE_LATCH (W1C via CTRL[2]),
//                                  [17:16]=MRU RRESP, [19:18]=MWU BRESP
//                                  (sticky; cleared by ERR_CLEAR or rst)
//   0x08    DIM_M            R/W   M dimension (rows of activation matrix)
//   0x0C    DIM_N            R/W   N dimension (output channels)
//   0x10    DIM_K            R/W   K dimension (input channels / reduction dim)
//   0x14    NUM_HEADS        R/W   Number of attention heads
//   0x18    HEAD_DIM         R/W   Dimension per head (DIM_K / NUM_HEADS)
//   0x1C    ACT_MODE         R/W   [1:0]=activation select (00=INT8, 01=INT16,
//                                        10=GELU, 11=ReLU)
//   0x20    REQUANT_SHIFT    R/W   [7:0]=right-shift for requantization
//   0x24    GELU_Q_SCALE     R/W   [15:0]=I-GELU q_scale constant
//   0x28    (reserved)
//   0x2C    (reserved)
//   0x30    (reserved)
//   0x34    DRAM_ADDR_ACT    R/W   DRAM base address for activations
//   0x38    DRAM_ADDR_WEIGHT R/W   DRAM base address for weights
//   0x3C    DRAM_ADDR_BIAS   R/W   DRAM base address for bias
//   0x40    DRAM_ADDR_OUT    R/W   DRAM base address for output
//   0x44    LN_NUM_CHUNKS    R/W   [6:0]=LayerNorm num_chunks (C/16)
//   0x48    LN_RECIP_C       R/W   [15:0]=LayerNorm reciprocal C
//   0x4C    LN_PARAM_BASE    R/W   [9:0]=LayerNorm parameter BRAM base addr
//   0x50    STEP_SEL         R/W   [3:0]=pipeline step selector (which matmul
//                                        in the transformer block to execute)
//   0x54    XFER_LEN         R/W   DMA transfer length (number of 128-bit beats)
//   0x58    DMA_LN_DEST      R/W   [0]=route weight-DMA (xfer_type=01) to LN
//                                        parameter buffer instead of WT buffer
//
// ── AXI-Lite Protocol ───────────────────────────────────────────────────────
//
//   Standard Xilinx-compatible AXI4-Lite slave with AWREADY/WREADY tied to
//   combinational handshake. Supports 32-bit reads and writes only.
//
// =============================================================================

module axilite_regs #(
    parameter int ADDR_WIDTH = 8,     // byte address width (256 bytes = 64 regs)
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
    input  logic [3:0]                  s_axi_wstrb,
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

    // ── Interface to Control Unit ───────────────────────────────────────────
    output logic                        start_pulse,      // one-cycle pulse
    output logic                        soft_reset,       // one-cycle pulse

    input  logic                        busy,             // from control unit
    input  logic                        done,             // from control unit

    // Sticky error inputs from MRU/MWU (via mem_controller.xfer_err).
    //   err_in[1:0] = MRU RRESP, err_in[3:2] = MWU BRESP.
    input  logic [3:0]                  err_in,

    // Level-sensitive interrupt (asserted while DONE_LATCH=1 and IRQ_EN=1).
    output logic                        irq,

    // Layer dimensions
    output logic [15:0]                 dim_m,
    output logic [15:0]                 dim_n,
    output logic [15:0]                 dim_k,
    output logic [7:0]                  num_heads,
    output logic [15:0]                 head_dim,

    // Activation config
    output logic [1:0]                  act_mode,
    output logic [7:0]                  requant_shift,

    // GELU config
    output logic signed [15:0]          gelu_q_scale,

    // DRAM addresses (32-bit byte addresses)
    output logic [31:0]                 dram_addr_act,
    output logic [31:0]                 dram_addr_weight,
    output logic [31:0]                 dram_addr_bias,
    output logic [31:0]                 dram_addr_out,

    // LayerNorm config
    output logic [6:0]                  ln_num_chunks,
    output logic [15:0]                 ln_recip_c,
    output logic [9:0]                  ln_param_base,

    // Pipeline step
    output logic [3:0]                  step_sel,
    output logic [15:0]                 xfer_len,

    // DMA destination qualifier for weight transfers (1 = LN param buffer)
    output logic                        dma_ln_dest
);

    // =========================================================================
    // Internal write logic
    // =========================================================================
    logic aw_done, w_done;
    logic [ADDR_WIDTH-1:0] aw_addr_r;

    // Write handshake
    assign s_axi_awready = !aw_done;
    assign s_axi_wready  = !w_done;
    assign s_axi_bresp   = 2'b00;  // OKAY

    always_ff @(posedge s_axi_aclk or negedge s_axi_aresetn) begin
        if (!s_axi_aresetn) begin
            aw_done  <= 1'b0;
            w_done   <= 1'b0;
            aw_addr_r <= '0;
        end else begin
            // Capture write address
            if (s_axi_awvalid && s_axi_awready) begin
                aw_done   <= 1'b1;
                aw_addr_r <= s_axi_awaddr;
            end
            if (s_axi_wvalid && s_axi_wready)
                w_done <= 1'b1;

            // Clear after response
            if (s_axi_bvalid && s_axi_bready) begin
                aw_done <= 1'b0;
                w_done  <= 1'b0;
            end
        end
    end

    assign s_axi_bvalid = aw_done && w_done;

    // =========================================================================
    // Register write
    // =========================================================================
    logic start_raw;
    logic err_clear;
    logic irq_en;
    logic done_latch;
    logic [3:0] err_latch;   // {bresp[1:0], rresp[1:0]}

    // Byte-strobed write helper: returns the new 32-bit value built from old
    // contents with bytes selectively replaced per s_axi_wstrb.
    function automatic logic [31:0] wstrb_merge(
        input logic [31:0] old_val,
        input logic [31:0] new_val,
        input logic [3:0]  strb
    );
        logic [31:0] r;
        for (int i = 0; i < 4; i++)
            r[i*8 +: 8] = strb[i] ? new_val[i*8 +: 8] : old_val[i*8 +: 8];
        return r;
    endfunction

    // Convenience wires for the current full register values used in merge.
    logic [31:0] dim_m_full, dim_n_full, dim_k_full, head_dim_full;
    logic [31:0] num_heads_full, act_mode_full, requant_shift_full;
    logic [31:0] gelu_q_scale_full;
    logic [31:0] ln_num_chunks_full, ln_recip_c_full, ln_param_base_full;
    logic [31:0] step_sel_full, xfer_len_full, dma_ln_dest_full;
    assign dim_m_full          = {16'd0, dim_m};
    assign dim_n_full          = {16'd0, dim_n};
    assign dim_k_full          = {16'd0, dim_k};
    assign num_heads_full      = {24'd0, num_heads};
    assign head_dim_full       = {16'd0, head_dim};
    assign act_mode_full       = {30'd0, act_mode};
    assign requant_shift_full  = {24'd0, requant_shift};
    assign gelu_q_scale_full   = {16'd0, gelu_q_scale};
    assign ln_num_chunks_full  = {25'd0, ln_num_chunks};
    assign ln_recip_c_full     = {16'd0, ln_recip_c};
    assign ln_param_base_full  = {22'd0, ln_param_base};
    assign step_sel_full       = {28'd0, step_sel};
    assign xfer_len_full       = {16'd0, xfer_len};
    assign dma_ln_dest_full    = {31'd0, dma_ln_dest};

    always_ff @(posedge s_axi_aclk or negedge s_axi_aresetn) begin
        if (!s_axi_aresetn) begin
            start_raw       <= 1'b0;
            soft_reset      <= 1'b0;
            err_clear       <= 1'b0;
            irq_en          <= 1'b0;
            dim_m           <= '0;
            dim_n           <= '0;
            dim_k           <= '0;
            num_heads       <= '0;
            head_dim        <= '0;
            act_mode        <= '0;
            requant_shift   <= '0;
            gelu_q_scale    <= '0;
            dram_addr_act   <= '0;
            dram_addr_weight<= '0;
            dram_addr_bias  <= '0;
            dram_addr_out   <= '0;
            ln_num_chunks   <= '0;
            ln_recip_c      <= '0;
            ln_param_base   <= '0;
            step_sel        <= '0;
            xfer_len        <= '0;
            dma_ln_dest     <= 1'b0;
        end else begin
            // Self-clearing pulses
            start_raw  <= 1'b0;
            soft_reset <= 1'b0;
            err_clear  <= 1'b0;

            if (aw_done && w_done && !s_axi_bvalid) begin
                case (aw_addr_r[7:2])  // word-aligned address
                    6'd0: begin
                        // CTRL is bit-addressable through wstrb[0]; only act
                        // when byte 0 is being written.
                        if (s_axi_wstrb[0]) begin
                            // START accepted only when not busy.
                            start_raw  <= s_axi_wdata[0] & ~busy;
                            soft_reset <= s_axi_wdata[1];
                            err_clear  <= s_axi_wdata[2];
                            irq_en     <= s_axi_wdata[3];
                        end
                    end
                    // 6'd1: STATUS — read only
                    6'd2:  dim_m         <= wstrb_merge(dim_m_full,         s_axi_wdata, s_axi_wstrb)[15:0];
                    6'd3:  dim_n         <= wstrb_merge(dim_n_full,         s_axi_wdata, s_axi_wstrb)[15:0];
                    6'd4:  dim_k         <= wstrb_merge(dim_k_full,         s_axi_wdata, s_axi_wstrb)[15:0];
                    6'd5:  num_heads     <= wstrb_merge(num_heads_full,     s_axi_wdata, s_axi_wstrb)[7:0];
                    6'd6:  head_dim      <= wstrb_merge(head_dim_full,      s_axi_wdata, s_axi_wstrb)[15:0];
                    6'd7:  act_mode      <= wstrb_merge(act_mode_full,      s_axi_wdata, s_axi_wstrb)[1:0];
                    6'd8:  requant_shift <= wstrb_merge(requant_shift_full, s_axi_wdata, s_axi_wstrb)[7:0];
                    6'd9:  gelu_q_scale  <= wstrb_merge(gelu_q_scale_full,  s_axi_wdata, s_axi_wstrb)[15:0];
                    // 6'd10..12: reserved
                    6'd13: dram_addr_act    <= wstrb_merge(dram_addr_act,    s_axi_wdata, s_axi_wstrb);
                    6'd14: dram_addr_weight <= wstrb_merge(dram_addr_weight, s_axi_wdata, s_axi_wstrb);
                    6'd15: dram_addr_bias   <= wstrb_merge(dram_addr_bias,   s_axi_wdata, s_axi_wstrb);
                    6'd16: dram_addr_out    <= wstrb_merge(dram_addr_out,    s_axi_wdata, s_axi_wstrb);
                    6'd17: ln_num_chunks <= wstrb_merge(ln_num_chunks_full, s_axi_wdata, s_axi_wstrb)[6:0];
                    6'd18: ln_recip_c    <= wstrb_merge(ln_recip_c_full,    s_axi_wdata, s_axi_wstrb)[15:0];
                    6'd19: ln_param_base <= wstrb_merge(ln_param_base_full, s_axi_wdata, s_axi_wstrb)[9:0];
                    6'd20: step_sel      <= wstrb_merge(step_sel_full,      s_axi_wdata, s_axi_wstrb)[3:0];
                    6'd21: xfer_len      <= wstrb_merge(xfer_len_full,      s_axi_wdata, s_axi_wstrb)[15:0];
                    6'd22: dma_ln_dest   <= wstrb_merge(dma_ln_dest_full,   s_axi_wdata, s_axi_wstrb)[0];
                    default: ;  // ignore writes to undefined registers
                endcase
            end
        end
    end

    assign start_pulse = start_raw;

    // =========================================================================
    // Status / error / IRQ
    //   - done_latch: set on `done`, cleared by ERR_CLEAR (W1C semantics).
    //   - err_latch:  sticky capture of err_in; cleared by ERR_CLEAR.
    //   - irq:        level-sensitive, gated by IRQ_EN.
    // =========================================================================
    always_ff @(posedge s_axi_aclk or negedge s_axi_aresetn) begin
        if (!s_axi_aresetn) begin
            done_latch <= 1'b0;
            err_latch  <= 4'b0;
        end else begin
            // Set-dominant on done; ERR_CLEAR clears it.
            if (err_clear)
                done_latch <= 1'b0;
            if (done)
                done_latch <= 1'b1;

            // Sticky error capture: latch first non-zero bits per channel.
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
    // Register read
    // =========================================================================
    logic ar_done;
    logic [ADDR_WIDTH-1:0] ar_addr_r;

    assign s_axi_arready = !ar_done;
    assign s_axi_rresp   = 2'b00;

    always_ff @(posedge s_axi_aclk or negedge s_axi_aresetn) begin
        if (!s_axi_aresetn) begin
            ar_done  <= 1'b0;
            ar_addr_r <= '0;
            s_axi_rvalid <= 1'b0;
            s_axi_rdata  <= '0;
        end else begin
            if (s_axi_arvalid && s_axi_arready) begin
                ar_done   <= 1'b1;
                ar_addr_r <= s_axi_araddr;
            end

            if (ar_done && !s_axi_rvalid) begin
                s_axi_rvalid <= 1'b1;
                case (ar_addr_r[7:2])
                    6'd0:  s_axi_rdata <= {28'd0, irq_en, 1'b0, 1'b0, 1'b0};
                    6'd1:  s_axi_rdata <= {12'd0, err_latch, 14'd0, done_latch, busy};
                    6'd2:  s_axi_rdata <= {16'd0, dim_m};
                    6'd3:  s_axi_rdata <= {16'd0, dim_n};
                    6'd4:  s_axi_rdata <= {16'd0, dim_k};
                    6'd5:  s_axi_rdata <= {24'd0, num_heads};
                    6'd6:  s_axi_rdata <= {16'd0, head_dim};
                    6'd7:  s_axi_rdata <= {30'd0, act_mode};
                    6'd8:  s_axi_rdata <= {24'd0, requant_shift};
                    6'd9:  s_axi_rdata <= {16'd0, gelu_q_scale};
                    6'd10: s_axi_rdata <= 32'd0;  // reserved
                    6'd11: s_axi_rdata <= 32'd0;  // reserved
                    6'd12: s_axi_rdata <= 32'd0;  // reserved
                    6'd13: s_axi_rdata <= dram_addr_act;
                    6'd14: s_axi_rdata <= dram_addr_weight;
                    6'd15: s_axi_rdata <= dram_addr_bias;
                    6'd16: s_axi_rdata <= dram_addr_out;
                    6'd17: s_axi_rdata <= {25'd0, ln_num_chunks};
                    6'd18: s_axi_rdata <= {16'd0, ln_recip_c};
                    6'd19: s_axi_rdata <= {22'd0, ln_param_base};
                    6'd20: s_axi_rdata <= {28'd0, step_sel};
                    6'd21: s_axi_rdata <= {16'd0, xfer_len};
                    6'd22: s_axi_rdata <= {31'd0, dma_ln_dest};
                    default: s_axi_rdata <= 32'hDEADBEEF;
                endcase
            end

            if (s_axi_rvalid && s_axi_rready) begin
                ar_done      <= 1'b0;
                s_axi_rvalid <= 1'b0;
            end
        end
    end

endmodule
