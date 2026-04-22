// ============================================================================
// LayerNorm Parameter Buffer (right-sized, DMA-loaded)
// ============================================================================
// 96-deep x 256-bit single BRAM. Each row holds {gamma_k, beta_k} for one
// chunk: bytes [0..15] = gamma[0..15], bytes [16..31] = beta[0..15].
//
// Port A: DMA write (one full row, 32 B, per cycle).
// Port B: LN read (1-cycle synchronous latency to match prefetch logic in
//         layer_norm.sv). Output unpacked combinationally into gamma/beta
//         element arrays.
// ============================================================================

module ln_param_buf #(
    parameter int DATA_W     = 8,
    parameter int CHUNK_SIZE = 16,
    parameter int MAX_CHUNKS = 96,
    parameter int ADDR_W     = $clog2(MAX_CHUNKS),
    parameter int ROW_W      = 2 * CHUNK_SIZE * DATA_W   // 256
)(
    input  logic                            clk,

    // --- DMA write port (one 32 B row per cycle) ---
    input  logic                            wr_en,
    input  logic [ADDR_W-1:0]               wr_addr,
    input  logic [ROW_W-1:0]                wr_data,

    // --- LN read port (1-cycle latency) ---
    input  logic [ADDR_W-1:0]               rd_addr,
    output logic signed [DATA_W-1:0]        gamma_out [CHUNK_SIZE],
    output logic signed [DATA_W-1:0]        beta_out  [CHUNK_SIZE]
);

    (* ram_style = "block" *) logic [ROW_W-1:0] mem [MAX_CHUNKS];

    logic [ROW_W-1:0] rd_row_q;

    always_ff @(posedge clk) begin
        if (wr_en)
            mem[wr_addr] <= wr_data;
        rd_row_q <= mem[rd_addr];
    end

    // Combinational unpack of registered row.
    always_comb begin
        for (int i = 0; i < CHUNK_SIZE; i++) begin
            gamma_out[i] = rd_row_q[i*DATA_W +: DATA_W];
            beta_out[i]  = rd_row_q[(CHUNK_SIZE + i)*DATA_W +: DATA_W];
        end
    end

endmodule
