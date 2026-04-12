// =============================================================================
// Module  : buffer_subsystem
// =============================================================================
// Instantiates the 4 on-chip BRAM buffers and provides a MUXed port interface
// so that the Control Unit can route each buffer's read/write ports to
// different compute units at each pipeline step.
//
// ── Buffer Inventory ────────────────────────────────────────────────────────
//
//   Buffer          DEPTH  Usage
//   ──────────────  ─────  ──────────────────────────────────────────────────
//   buf_act         4096   Input activations + residual connection source
//   buf_out         4096   Output activations (SA output → DMA write-back)
//   buf_wt          4096   Weights (loaded from DRAM per matmul step)
//   buf_sa_out      4096   SA accumulator output → activation_mux → writeback
//
//   Width: 128 bits (16 × INT8 per entry) for all buffers.
//   Address: 12 bits (log2(4096)).
//
// ── Port Routing (controlled by the Control Unit `buf_sel` signals) ─────────
//
//   Each buffer has 2 ports (A and B from bram_dp). The Control Unit
//   selects which source drives each port via MUX control signals.
//   For example, during DMA load, MRU drives port A of buf_act;
//   during SA compute, the SA driver reads from port B of buf_act.
//
//   This module does NOT contain the MUX logic for the compute-side
//   connections. Instead, it simply exposes all A/B ports and lets
//   the top-level or control unit wire them.
//
// =============================================================================

module buffer_subsystem #(
    parameter int BUF_DEPTH  = 4096,
    parameter int BUF_WIDTH  = 128,
    parameter int ADDR_W     = $clog2(BUF_DEPTH)
) (
    input  logic clk,

    // ── Buffer: Activations (buf_act) ──────────────────────────────────────
    // Port A: MRU writes / MWU reads (DMA)
    input  logic              act_a_wr_en,
    input  logic [ADDR_W-1:0] act_a_addr,
    input  logic [BUF_WIDTH-1:0] act_a_wr_data,
    output logic [BUF_WIDTH-1:0] act_a_rd_data,

    // Port B: SA reads (via LN) / TWA reads residual
    input  logic              act_b_wr_en,
    input  logic [ADDR_W-1:0] act_b_addr,
    input  logic [BUF_WIDTH-1:0] act_b_wr_data,
    output logic [BUF_WIDTH-1:0] act_b_rd_data,

    // ── Buffer: Output (buf_out) ───────────────────────────────────────────
    // Port A: activation_mux writes computed results
    input  logic              out_a_wr_en,
    input  logic [ADDR_W-1:0] out_a_addr,
    input  logic [BUF_WIDTH-1:0] out_a_wr_data,
    output logic [BUF_WIDTH-1:0] out_a_rd_data,

    // Port B: MWU reads (DMA write-back) / SA reads (multi-step)
    input  logic              out_b_wr_en,
    input  logic [ADDR_W-1:0] out_b_addr,
    input  logic [BUF_WIDTH-1:0] out_b_wr_data,
    output logic [BUF_WIDTH-1:0] out_b_rd_data,

    // ── Buffer: Weights (buf_wt) ───────────────────────────────────────────
    // Port A: MRU writes (DMA load)
    input  logic              wt_a_wr_en,
    input  logic [ADDR_W-1:0] wt_a_addr,
    input  logic [BUF_WIDTH-1:0] wt_a_wr_data,
    output logic [BUF_WIDTH-1:0] wt_a_rd_data,

    // Port B: SA reads (weights for matmul)
    input  logic              wt_b_wr_en,
    input  logic [ADDR_W-1:0] wt_b_addr,
    input  logic [BUF_WIDTH-1:0] wt_b_wr_data,
    output logic [BUF_WIDTH-1:0] wt_b_rd_data,

    // ── Buffer: SA Output (buf_sa_out) ─────────────────────────────────────
    // Port A: TWA writes accumulator results
    input  logic              sa_a_wr_en,
    input  logic [ADDR_W-1:0] sa_a_addr,
    input  logic [BUF_WIDTH-1:0] sa_a_wr_data,
    output logic [BUF_WIDTH-1:0] sa_a_rd_data,

    // Port B: activation_mux reads / softmax reads
    input  logic              sa_b_wr_en,
    input  logic [ADDR_W-1:0] sa_b_addr,
    input  logic [BUF_WIDTH-1:0] sa_b_wr_data,
    output logic [BUF_WIDTH-1:0] sa_b_rd_data
);

    // =========================================================================
    // Activation Buffer
    // =========================================================================
    bram_dp #(
        .DEPTH (BUF_DEPTH),
        .WIDTH (BUF_WIDTH)
    ) u_buf_act (
        .clk       (clk),
        .a_wr_en   (act_a_wr_en),
        .a_addr    (act_a_addr),
        .a_wr_data (act_a_wr_data),
        .a_rd_data (act_a_rd_data),
        .b_wr_en   (act_b_wr_en),
        .b_addr    (act_b_addr),
        .b_wr_data (act_b_wr_data),
        .b_rd_data (act_b_rd_data)
    );

    // =========================================================================
    // Output Buffer
    // =========================================================================
    bram_dp #(
        .DEPTH (BUF_DEPTH),
        .WIDTH (BUF_WIDTH)
    ) u_buf_out (
        .clk       (clk),
        .a_wr_en   (out_a_wr_en),
        .a_addr    (out_a_addr),
        .a_wr_data (out_a_wr_data),
        .a_rd_data (out_a_rd_data),
        .b_wr_en   (out_b_wr_en),
        .b_addr    (out_b_addr),
        .b_wr_data (out_b_wr_data),
        .b_rd_data (out_b_rd_data)
    );

    // =========================================================================
    // Weights Buffer
    // =========================================================================
    bram_dp #(
        .DEPTH (BUF_DEPTH),
        .WIDTH (BUF_WIDTH)
    ) u_buf_wt (
        .clk       (clk),
        .a_wr_en   (wt_a_wr_en),
        .a_addr    (wt_a_addr),
        .a_wr_data (wt_a_wr_data),
        .a_rd_data (wt_a_rd_data),
        .b_wr_en   (wt_b_wr_en),
        .b_addr    (wt_b_addr),
        .b_wr_data (wt_b_wr_data),
        .b_rd_data (wt_b_rd_data)
    );

    // =========================================================================
    // SA Output Buffer
    // =========================================================================
    bram_dp #(
        .DEPTH (BUF_DEPTH),
        .WIDTH (BUF_WIDTH)
    ) u_buf_sa_out (
        .clk       (clk),
        .a_wr_en   (sa_a_wr_en),
        .a_addr    (sa_a_addr),
        .a_wr_data (sa_a_wr_data),
        .a_rd_data (sa_a_rd_data),
        .b_wr_en   (sa_b_wr_en),
        .b_addr    (sa_b_addr),
        .b_wr_data (sa_b_wr_data),
        .b_rd_data (sa_b_rd_data)
    );

endmodule
