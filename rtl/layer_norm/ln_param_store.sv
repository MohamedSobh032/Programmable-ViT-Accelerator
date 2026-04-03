// ============================================================================
// LayerNorm Gamma/Beta Parameter Store
// ============================================================================
// Dual-port BRAM storing gamma and beta for all LayerNorm layers.
// Each entry = 16 × INT8 (one chunk of gamma + one chunk of beta).
//
// Port A: config write (load params at startup)
// Port B: read during STREAM_OUT (1-cycle latency)
//
// Address = param_base_addr + chunk_index
// Total capacity: 1024 entries (768 used across 29 LN layers, 6–96 chunks each)
// ============================================================================

module ln_param_store #(
    parameter int DEPTH     = 1024,    // entries (each = 16 gamma + 16 beta)
    parameter int ADDR_W    = $clog2(DEPTH),
    parameter int DATA_W    = 8,
    parameter int CHUNK_SIZE = 16
)(
    input  logic                     clk,

    // --- Config write port (Port A) ---
    input  logic                     cfg_wen,
    input  logic [ADDR_W-1:0]        cfg_addr,
    input  logic signed [DATA_W-1:0] cfg_gamma [CHUNK_SIZE],
    input  logic signed [DATA_W-1:0] cfg_beta  [CHUNK_SIZE],

    // --- Read port (Port B) — 1-cycle latency ---
    input  logic [ADDR_W-1:0]        rd_addr,
    output logic signed [DATA_W-1:0] rd_gamma [CHUNK_SIZE],
    output logic signed [DATA_W-1:0] rd_beta  [CHUNK_SIZE]
);

    // Packed BRAM arrays (128 bits each = 16 × 8-bit)
    logic [CHUNK_SIZE*DATA_W-1:0] gamma_mem [DEPTH];
    logic [CHUNK_SIZE*DATA_W-1:0] beta_mem  [DEPTH];

    // Registered read output (for BRAM inference)
    logic [CHUNK_SIZE*DATA_W-1:0] gamma_rd_packed;
    logic [CHUNK_SIZE*DATA_W-1:0] beta_rd_packed;

    // --- Port A: write ---
    always_ff @(posedge clk) begin
        if (cfg_wen) begin
            for (int i = 0; i < CHUNK_SIZE; i++) begin
                gamma_mem[cfg_addr][i*DATA_W +: DATA_W] <= cfg_gamma[i];
                beta_mem[cfg_addr][i*DATA_W +: DATA_W]  <= cfg_beta[i];
            end
        end
    end

    // --- Port B: read (registered for BRAM inference) ---
    always_ff @(posedge clk) begin
        gamma_rd_packed <= gamma_mem[rd_addr];
        beta_rd_packed  <= beta_mem[rd_addr];
    end

    // Unpack to output arrays
    always_comb begin
        for (int i = 0; i < CHUNK_SIZE; i++) begin
            rd_gamma[i] = gamma_rd_packed[i*DATA_W +: DATA_W];
            rd_beta[i]  = beta_rd_packed[i*DATA_W +: DATA_W];
        end
    end

endmodule
