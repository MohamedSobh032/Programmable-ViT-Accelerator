// MODE = 0: ROW vector (cols staggered across lanes)
// MODE = 1: COL vector (rows staggered across lanes)
//
// For each logical element (i, j):
//   bank = (i + j + base_addr) & (P - 1)
//   addr = base_addr + i_word

module skewed_bank_agu #(
    parameter int WIDTH_ELEMENTS,
    parameter int ADDR_WIDTH,
    parameter int ROW_STRIDE = WIDTH_ELEMENTS,
    parameter int BANK_SEL_W = $clog2(WIDTH_ELEMENTS)
) (
    input  logic                     mode,       // 0: ROW vector, 1: COL vector
    input  logic [ADDR_WIDTH-1:0]    base_addr,
    input  logic [ADDR_WIDTH-1:0]    row,
    input  logic [ADDR_WIDTH-1:0]    col,
    output logic [BANK_SEL_W-1:0]    bank_sel  [WIDTH_ELEMENTS],
    output logic [ADDR_WIDTH-1:0]    bank_addr [WIDTH_ELEMENTS]
);

    localparam int ELEM_ADDR_W = 2 * ADDR_WIDTH + 1;
    localparam int WORD_SHIFT  = $clog2(WIDTH_ELEMENTS);
    localparam int ROW_WORDS   = (ROW_STRIDE + WIDTH_ELEMENTS - 1) >> WORD_SHIFT;
    localparam int BANK_MASK   = WIDTH_ELEMENTS - 1;  // power-of-2 mask

    // ROW_WORDS is a localparam constant --> synthesised as a shift-add tree, no DSP slice consumed.
    // col_tile = col >> WORD_SHIFT, also shared across all COL-mode lanes.
    logic [ELEM_ADDR_W-1:0] base_row_tile;
    logic [ELEM_ADDR_W-1:0] col_tile;
    logic [ELEM_ADDR_W-1:0] tile_addr [WIDTH_ELEMENTS];

    assign base_row_tile = ELEM_ADDR_W'(row) * ELEM_ADDR_W'(ROW_WORDS);
    assign col_tile      = ELEM_ADDR_W'(col) >> WORD_SHIFT;

    always_comb begin
        for (int lane = 0; lane < WIDTH_ELEMENTS; lane++) begin

            if (mode) begin
                // COL mode: rows stagger across lanes.
                // (row + lane) * ROW_WORDS + col_tile = base_row_tile + (lane * ROW_WORDS) + col_tile
                // (lane * ROW_WORDS) is a COMPILE-TIME CONSTANT after loop
                tile_addr[lane] = base_row_tile + ELEM_ADDR_W'(lane * ROW_WORDS) + col_tile;
            end else begin
                // ROW mode: cols stagger across lanes.
                // row * ROW_WORDS + ((col + lane) >> WORD_SHIFT)
                // lane is a COMPILE-TIME CONSTANT --> (col + lane) = col + K.
                tile_addr[lane] = base_row_tile + ((ELEM_ADDR_W'(col) + ELEM_ADDR_W'(lane)) >> WORD_SHIFT);
            end

            // bank = (row + col + lane + base_addr) & BANK_MASK
            // Identical for both modes (commutativity); only the lower
            // BANK_SEL_W bits matter → trim all operands before adding to
            // keep the adder as narrow as possible.
            bank_sel[lane] = BANK_SEL_W'(row) + BANK_SEL_W'(col) + BANK_SEL_W'(lane) + BANK_SEL_W'(base_addr);
            bank_addr[lane] = ADDR_WIDTH'(ELEM_ADDR_W'(base_addr) + tile_addr[lane]);
        end
    end

endmodule
