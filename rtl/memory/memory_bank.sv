// =============================================================================
// memory_bank.sv
// =============================================================================
// A passive, statically parameterized SRAM buffer. 
// Evaluates its physical line mapping by deferring to the linearizer unit.
// =============================================================================

module memory_bank #(
    parameter string ACCESS_PATTERN // "ROW", "COL", or "SCALAR"
    parameter int BLOCK_STRIDE,     // Dimension span (most cases = VECTOR_SIZE)
    parameter int DATA_WIDTH,
    parameter int VECTOR_SIZE,      // Structural elements per word line
                                    // For "SCALAR" access, VECTOR_SIZE should be set to 1
    parameter int DEPTH             // Number of lines (power of 2 for optimal synthesis)
) (
    input  logic                                 clk,
    input  logic                                 rst_n,
    
    // Core Control
    input  logic                                 we,

    // Logical Coordinate Inputs
    input  logic [$clog2(DEPTH)-1:0]             base_addr,
    input  logic [$clog2(DEPTH)-1:0]             row,
    input  logic [$clog2(DEPTH)-1:0]             col,
    
    // Vector Data Paths
    input  logic signed [DATA_WIDTH-1:0]         wdata [VECTOR_SIZE],
    output logic signed [DATA_WIDTH-1:0]         rdata [VECTOR_SIZE]
);

    // Linear Address Resolution
    localparam int ADDR_WIDTH = $clog2(DEPTH);
    logic [ADDR_WIDTH-1:0] physical_addr;
    linearizer #(
        .ACCESS_PATTERN (ACCESS_PATTERN),
        .BLOCK_STRIDE   (BLOCK_STRIDE),
        .ADDR_WIDTH     (ADDR_WIDTH)
    ) u_linearizer (
        .base_addr   (base_addr),
        .row         (row),
        .col         (col),
        .linear_addr (physical_addr)
    );

    // Pure Passive Memory State
    logic signed [DATA_WIDTH-1:0] mem [DEPTH][VECTOR_SIZE];
    
    // Memory Write Logic
    always_ff @(posedge clk) begin
        if (we) begin
            mem[physical_addr] <= wdata;
        end
    end

    // Memory Read Logic
    always comb begin
        rdata = mem[physical_addr];
    end

endmodule
