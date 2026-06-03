// =============================================================================
// ln_param_buf
// =============================================================================
// BRAM store for LayerNorm affine parameters (γ and β).  Holds up to
// MAX_CHUNKS rows, each carrying CHUNK_SIZE×GAMMA_W γ bytes and
// CHUNK_SIZE×BETA_W β words packed into a single ROW_W-bit word.
//
// Row layout (one per output chunk c):
//   bits [c*GAMMA_W +: GAMMA_W]           --> γ_c  (INT8, per-channel scale)
//   bits [BETA_BASE + c*BETA_W +: BETA_W] --> β_c  (INT16, per-channel offset)
//   where BETA_BASE = CHUNK_SIZE * GAMMA_W = 128 (for CHUNK_SIZE=16, GAMMA_W=8)
//
// Write port (DMA):
//   One full row per write cycle; driven by buffer_subsystem during LN param
//   preloads.
//
// Read port (LN):
//   1-cycle synchronous latency.  layer_norm.sv accounts for this latency
//   when issuing read addresses so the correct parameters are available at the
//   start of the STREAM_OUT FSM phase.
//   Output is combinationally unpacked from the registered row word.
//
// Note: MAX_CHUNKS covers both NORM1 and NORM2 param sets.  agu_core selects
// the correct base address per-phase so both LN1 and LN2 can be preloaded and
// independently addressed without BRAM duplication.
//
// Upstream: buffer_subsystem (DMA load via wr_en/wr_addr/wr_data)
// Downstream: layer_norm.sv (gamma_out, beta_out per chunk address)
// =============================================================================

module ln_param_buf #(
    parameter int DATA_W     = 8,
    parameter int CHUNK_SIZE = 16,
    parameter int MAX_CHUNKS = 96,
    parameter int GAMMA_W    = 8,
    parameter int BETA_W     = 16,
    parameter int ADDR_W     = $clog2(MAX_CHUNKS),
    parameter int ROW_W      = CHUNK_SIZE * (GAMMA_W + BETA_W)   // 384
)(
    input  logic                            clk,

    // --- DMA write port ---
    input  logic                            wr_en,
    input  logic [ADDR_W-1:0]               wr_addr,
    input  logic [ROW_W-1:0]                wr_data,

    // --- LN read port (1-cycle latency) ---
    input  logic [ADDR_W-1:0]               rd_addr,
    output logic signed [GAMMA_W-1:0]       gamma_out [CHUNK_SIZE],
    output logic signed [BETA_W-1:0]        beta_out  [CHUNK_SIZE]
);

    (* ram_style = "block" *) logic [ROW_W-1:0] mem [MAX_CHUNKS];

    logic [ROW_W-1:0] rd_row_q;

    always_ff @(posedge clk) begin
        if (wr_en)
            mem[wr_addr] <= wr_data;
        rd_row_q <= mem[rd_addr];
    end

    localparam int BETA_BASE = CHUNK_SIZE * GAMMA_W;   // 128

    always_comb begin
        for (int i = 0; i < CHUNK_SIZE; i++) begin
            gamma_out[i] = rd_row_q[i*GAMMA_W +: GAMMA_W];
            beta_out[i]  = rd_row_q[BETA_BASE + i*BETA_W +: BETA_W];
        end
    end

endmodule
