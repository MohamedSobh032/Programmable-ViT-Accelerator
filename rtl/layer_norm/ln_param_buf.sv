// ============================================================================
// LayerNorm Parameter Buffer (right-sized, DMA-loaded) -- C2 layout
// ============================================================================
// 96-deep × 384-bit single BRAM. Each row holds 16× INT8 signed M_gamma
// (low 128b) + 16× INT16 signed b_int (high 256b) for one chunk.
//
//   Element i layout inside row:
//     gamma byte i     : row[i*8 +: 8]            (i = 0..15)
//     beta  word i     : row[128 + i*16 +: 16]    (i = 0..15)
//
// Port A: DMA write (one full row, 48 B, per cycle).
// Port B: LN read (1-cycle synchronous latency to match prefetch logic in
//         layer_norm.sv). Output unpacked combinationally into element arrays.
// ============================================================================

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
