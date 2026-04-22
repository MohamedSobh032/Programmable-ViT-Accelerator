module linearizer #(
    parameter int WIDTH_ELEMENTS,
    parameter int ADDR_WIDTH,
    // Stride in element units of the major dimension:
    // - ROW_MAJOR    : elements per row
    // - COLUMN_MAJOR : elements per column
    parameter int ROW_STRIDE = WIDTH_ELEMENTS,
    // ACCESS_PATTERN = "ROW_MAJOR" or "COLUMN_MAJOR"
    parameter string ACCESS_PATTERN = "ROW_MAJOR"
) (
    input  logic [ADDR_WIDTH-1:0] base_addr,
    input  logic [ADDR_WIDTH-1:0] row,
    input  logic [ADDR_WIDTH-1:0] col,
    output logic [ADDR_WIDTH-1:0] linear_addr
);

    localparam int ELEM_ADDR_W = 2 * ADDR_WIDTH + 1;
    localparam int WORD_SHIFT = (WIDTH_ELEMENTS > 1) ? $clog2(WIDTH_ELEMENTS) : 0;
    logic [ELEM_ADDR_W-1:0] elem_linear_addr;
    logic [ELEM_ADDR_W-1:0] word_linear_addr;

    always_comb begin
        if (ACCESS_PATTERN == "COLUMN_MAJOR")
            elem_linear_addr = (col * ELEM_ADDR_W'(ROW_STRIDE)) + row;
        else
            elem_linear_addr = (row * ELEM_ADDR_W'(ROW_STRIDE)) + col;

        // BRAM stores WIDTH_ELEMENTS values per word, so convert from
        // element-space linear index to dense word-space index.
        word_linear_addr = elem_linear_addr >> WORD_SHIFT;

        linear_addr = base_addr + ADDR_WIDTH'(word_linear_addr);
    end

endmodule
