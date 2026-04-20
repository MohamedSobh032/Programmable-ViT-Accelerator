module linearizer #(
    parameter int WIDTH_ELEMENTS,
    parameter int ADDR_WIDTH,
    // Row stride in element units. Defaults to WIDTH_ELEMENTS so that the
    // 2-D address (row, col) addresses contiguous SA_DIM-wide blocks. Override
    // when the logical matrix row spans more than WIDTH_ELEMENTS elements
    // (e.g. row-major WT with N > SA_DIM).
    parameter int ROW_STRIDE = WIDTH_ELEMENTS
) (
    input  logic [ADDR_WIDTH-1:0] base_addr,
    input  logic [ADDR_WIDTH-1:0] row,
    input  logic [ADDR_WIDTH-1:0] col,
    output logic [ADDR_WIDTH-1:0] linear_addr
);

    assign linear_addr = base_addr + (row * ADDR_WIDTH'(ROW_STRIDE)) + col;

endmodule
