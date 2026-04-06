// =============================================================================
// linearizer.sv
// =============================================================================
// Translates a 2D access request into a flat 1D memory array address.
// Resolves logic linearly depending on what pattern is parameterized.
// =============================================================================

module linearizer #(
    parameter string ACCESS_PATTERN = "ROW", // "ROW", "COL", or "SCALAR"
    parameter int BLOCK_STRIDE = 16,         // Typical row or col dimension stride
    parameter int ADDR_WIDTH = 16
) (
    input  logic [ADDR_WIDTH-1:0] base_addr,
    input  logic [ADDR_WIDTH-1:0] row,
    input  logic [ADDR_WIDTH-1:0] col,
    output logic [ADDR_WIDTH-1:0] linear_addr
);

    always_comb begin
        // The block stride determines the tensor span.
        // It's implemented as a parameter, so if it's a power of 2, 
        // synthesis will automatically resolve this into a logic shift operation.
        
        if (ACCESS_PATTERN == "ROW") begin
            linear_addr = base_addr + (row * ADDR_WIDTH'(BLOCK_STRIDE)) + col;

        end else if (ACCESS_PATTERN == "COL") begin
            linear_addr = base_addr + (col * ADDR_WIDTH'(BLOCK_STRIDE)) + row;

        end else begin 
            // Default "SCALAR" fallback behavior (maps identically to a ROW flat span).
            linear_addr = base_addr + (row * ADDR_WIDTH'(BLOCK_STRIDE)) + col;
        end
    end

endmodule
