// =============================================================================
// linearized_bram_dp
// =============================================================================
// Dual-port BRAM that exposes a three-component (base, row, col) address space
// and linearises it to a flat word address:
//
//   word_addr = base + row × ROW_WORDS + (col / WIDTH_ELEMENTS)
//
// where ROW_WORDS = ceil(ROW_STRIDE / WIDTH_ELEMENTS).
//
// WIDTH_ELEMENTS elements are stored/read simultaneously (one bank per lane).
// col is assumed to already be aligned to a WIDTH_ELEMENTS boundary; the
// right-shift drops the within-word offset.
//
// The row × ROW_WORDS multiplication is implemented as a shift-add tree
// (mul_const_words) so it synthesises without requiring a hardware multiplier.
//
// Port-A (write) and Port-B (read) operate independently; no forwarding.
//
// Used for:
//   - OB (output buffer): stores INT8 SA epilogue outputs per row/tile
//   - Retained slots in the processing_core residual path
//
// Upstream: matmul_epilogue_pipeline (OB write)
// Downstream: non_linear_block (OB readback for passthrough/softmax path)
// =============================================================================
module linearized_bram_dp #(
    parameter int DEPTH,
    parameter int WIDTH_ELEMENTS,
    parameter int DATA_WIDTH,
    parameter int ADDR_WIDTH = $clog2(DEPTH),
    parameter int ROW_STRIDE = WIDTH_ELEMENTS
) (
    input  logic                            clk,

    input  logic                            wr_en,
    input  logic [ADDR_WIDTH-1:0]           base_wr_addr,
    input  logic [ADDR_WIDTH-1:0]           row_wr_addr,
    input  logic [ADDR_WIDTH-1:0]           col_wr_addr,
    input  logic signed [DATA_WIDTH-1:0]    wr_data [WIDTH_ELEMENTS],

    input  logic [ADDR_WIDTH-1:0]           base_rd_addr,
    input  logic [ADDR_WIDTH-1:0]           row_rd_addr,
    input  logic [ADDR_WIDTH-1:0]           col_rd_addr,
    output logic signed [DATA_WIDTH-1:0]    rd_data [WIDTH_ELEMENTS]
);

    localparam int WORD_SHIFT = (WIDTH_ELEMENTS > 1) ? $clog2(WIDTH_ELEMENTS) : 0;
    localparam int ROW_WORDS  = (ROW_STRIDE + WIDTH_ELEMENTS - 1) / WIDTH_ELEMENTS;
    localparam int ELEM_ADDR_W = 2 * ADDR_WIDTH + 1;

    logic [ADDR_WIDTH-1:0] wr_word_addr;
    logic [ADDR_WIDTH-1:0] rd_word_addr;

    function automatic logic [ELEM_ADDR_W-1:0] mul_const_words(
        input logic [ELEM_ADDR_W-1:0] value,
        input int                     words
    );
        automatic logic [ELEM_ADDR_W-1:0] acc;
        begin
            acc = '0;
            for (int bit_idx = 0; bit_idx < ELEM_ADDR_W; bit_idx++) begin
                if (((words >> bit_idx) & 1) != 0)
                    acc = acc + (value << bit_idx);
            end
            mul_const_words = acc;
        end
    endfunction

    function automatic logic [ADDR_WIDTH-1:0] row_word_addr(
        input logic [ADDR_WIDTH-1:0] base_addr,
        input logic [ELEM_ADDR_W-1:0] row_word_base,
        input logic [ELEM_ADDR_W-1:0] col_word_addr
    );
        automatic logic [ELEM_ADDR_W-1:0] word_offset;

        // OB only moves SA_DIM-aligned row vectors, so one packed word holds
        // one live access and the BRAM can stay completely bank-free.
        word_offset = row_word_base + col_word_addr;
        row_word_addr = ADDR_WIDTH'(ELEM_ADDR_W'(base_addr) + word_offset);
    endfunction

    logic [ELEM_ADDR_W-1:0] wr_row_word_base;
    logic [ELEM_ADDR_W-1:0] rd_row_word_base;
    logic [ELEM_ADDR_W-1:0] wr_col_word_addr;
    logic [ELEM_ADDR_W-1:0] rd_col_word_addr;

    always_comb begin
        wr_row_word_base = mul_const_words(ELEM_ADDR_W'(row_wr_addr), ROW_WORDS);
        rd_row_word_base = mul_const_words(ELEM_ADDR_W'(row_rd_addr), ROW_WORDS);

        wr_col_word_addr = ELEM_ADDR_W'(col_wr_addr) >> WORD_SHIFT;
        rd_col_word_addr = ELEM_ADDR_W'(col_rd_addr) >> WORD_SHIFT;

        wr_word_addr = row_word_addr(base_wr_addr, wr_row_word_base, wr_col_word_addr);
        rd_word_addr = row_word_addr(base_rd_addr, rd_row_word_base, rd_col_word_addr);
    end

    for (genvar bank = 0; bank < WIDTH_ELEMENTS; bank++) begin : g_bank
        (* ram_style = "block" *) logic signed [DATA_WIDTH-1:0] mem [DEPTH];
        logic signed [DATA_WIDTH-1:0] rd_q;

        always_ff @(posedge clk) begin
            if (wr_en)
                mem[wr_word_addr] <= wr_data[bank];
        end

        always_ff @(posedge clk) begin
            rd_q <= mem[rd_word_addr];
        end

        assign rd_data[bank] = rd_q;
    end

endmodule