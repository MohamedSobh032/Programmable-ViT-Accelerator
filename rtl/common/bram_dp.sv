// ============================================================================
// Dual-Port BRAM Wrapper
// ============================================================================
// Both ports support independent, simultaneous read and write.
//   Port A — synchronous read + write
//   Port B — synchronous read + write
//
// Read-during-write on the SAME port returns OLD data ("read-first").
// Simultaneous write to the same address from both ports is undefined
// and must be avoided by the control logic.
//
// Parameterized DEPTH and WIDTH. Infers true dual-port BRAM on
// Xilinx (RAMB36E2) and Intel (M20K) FPGAs.
//
// Usage examples:
//   Activation buffers:  DEPTH=4096, WIDTH=128  (16 × INT8 per entry)
//   Weights buffer:      DEPTH=1024, WIDTH=128
//   SA output buffer:    DEPTH=4096, WIDTH=128  (dual-read for Q×K^T)
// ============================================================================

module bram_dp #(
    parameter int DEPTH  = 4096,
    parameter int WIDTH  = 128,
    parameter int ADDR_W = $clog2(DEPTH)
) (
    input  logic              clk,

    // Port A — Read + Write
    input  logic              a_wr_en,
    input  logic [ADDR_W-1:0] a_addr,
    input  logic [WIDTH-1:0]  a_wr_data,
    output logic [WIDTH-1:0]  a_rd_data,

    // Port B — Read + Write
    input  logic              b_wr_en,
    input  logic [ADDR_W-1:0] b_addr,
    input  logic [WIDTH-1:0]  b_wr_data,
    output logic [WIDTH-1:0]  b_rd_data
);

    // Memory array — synthesis tools infer BRAM from this pattern
    (* ram_style = "block" *) logic [WIDTH-1:0] mem [DEPTH];

    // Port A: read-first behavior
    always_ff @(posedge clk) begin
        if (a_wr_en)
            mem[a_addr] <= a_wr_data;
        a_rd_data <= mem[a_addr];
    end

    // Port B: read-first behavior
    always_ff @(posedge clk) begin
        if (b_wr_en)
            mem[b_addr] <= b_wr_data;
        b_rd_data <= mem[b_addr];
    end

endmodule
