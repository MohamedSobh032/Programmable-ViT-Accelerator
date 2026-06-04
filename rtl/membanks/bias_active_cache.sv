// =============================================================================
// bias_active_cache
// =============================================================================
// Synchronous single-port BRAM (inferred as block RAM) used as the bias
// parameter store for all SA output phases.  Each bias word is WIDTH_ELEMENTS
// INT-DATA_WIDTH signed values wide - one value per SA output column.
//
// Addressing:
//   Physical address = row × ROW_WORDS + (col / WIDTH_ELEMENTS)
//   where ROW_WORDS = ceil(ROW_STRIDE / WIDTH_ELEMENTS).
//   The constant-multiplier `mul_const_words` function implements row × ROW_WORDS
//   as a shift-add tree (synthesises cleanly when ROW_WORDS is a compile-time
//   parameter).
//
// Write-read forwarding:
//   When a write and read target the same physical address on the same cycle
//   the write data is forwarded directly to rd_data, preventing the one-cycle
//   read-old-data artefact that block-RAM WRITE_FIRST mode would otherwise
//   produce.  This matters during back-to-back DMA loads followed immediately
//   by SA feed.
//
// Usage in the system:
//   DMA preloads bias via the buffer_subsystem staging interface.  The SA
//   epilogue pipeline reads bias synchronously on each result row drain.
//   Bias is shared across all phases (separate row addresses per phase).
//
// Upstream: buffer_subsystem (DMA write path)
// Downstream: matmul_epilogue_pipeline (bias add in two_way_adder)
// =============================================================================
module bias_active_cache #(
    parameter int CACHE_DEPTH,
    parameter int WIDTH_ELEMENTS,
    parameter int DATA_WIDTH,
    parameter int COORD_ADDR_W,
    parameter int ROW_STRIDE = WIDTH_ELEMENTS,
    parameter int CACHE_ADDR_W = (CACHE_DEPTH > 1) ? $clog2(CACHE_DEPTH) : 1
) (
    input  logic                            clk,

    input  logic                            wr_en,
    input  logic [COORD_ADDR_W-1:0]         row_wr_addr,
    input  logic [COORD_ADDR_W-1:0]         col_wr_addr,
    input  logic signed [DATA_WIDTH-1:0]    wr_data [WIDTH_ELEMENTS],

    input  logic [COORD_ADDR_W-1:0]         row_rd_addr,
    input  logic [COORD_ADDR_W-1:0]         col_rd_addr,
    output logic signed [DATA_WIDTH-1:0]    rd_data [WIDTH_ELEMENTS]
);

    localparam int WORD_SHIFT = (WIDTH_ELEMENTS > 1) ? $clog2(WIDTH_ELEMENTS) : 0;
    localparam int ROW_WORDS  = (ROW_STRIDE + WIDTH_ELEMENTS - 1) / WIDTH_ELEMENTS;
    localparam int ELEM_ADDR_W = 2 * COORD_ADDR_W + 1;

    // mul_const_words: compile-time constant multiplier implemented as a shift-
    // add tree so the synthesiser can reduce it to a few adders rather than a
    // full multiplier.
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

    // physical_addr: computes the physical cache address for a given row and column
    function automatic logic [CACHE_ADDR_W-1:0] physical_addr(
        input logic [ELEM_ADDR_W-1:0] row_word_base,
        input logic [ELEM_ADDR_W-1:0] col_word_addr
    );
        automatic logic [ELEM_ADDR_W-1:0] word_addr;
        word_addr = row_word_base + col_word_addr;
        physical_addr = CACHE_ADDR_W'(word_addr);
    endfunction

    logic [ELEM_ADDR_W-1:0] wr_row_word_base;
    logic [ELEM_ADDR_W-1:0] rd_row_word_base;
    logic [ELEM_ADDR_W-1:0] wr_col_word_addr;
    logic [ELEM_ADDR_W-1:0] rd_col_word_addr;
    logic [CACHE_ADDR_W-1:0] wr_phys_addr;
    logic [CACHE_ADDR_W-1:0] rd_phys_addr;

    always_comb begin
        // mul const words mhtaga tthat f global package.
        wr_row_word_base = mul_const_words(ELEM_ADDR_W'(row_wr_addr), ROW_WORDS);
        rd_row_word_base = mul_const_words(ELEM_ADDR_W'(row_rd_addr), ROW_WORDS);
        wr_col_word_addr = ELEM_ADDR_W'(col_wr_addr) >> WORD_SHIFT;
        rd_col_word_addr = ELEM_ADDR_W'(col_rd_addr) >> WORD_SHIFT;

        // physical addresses 3shan nhot fl buffer 3latol
        wr_phys_addr = physical_addr(wr_row_word_base, wr_col_word_addr);
        rd_phys_addr = physical_addr(rd_row_word_base, rd_col_word_addr);
    end

    for (genvar lane = 0; lane < WIDTH_ELEMENTS; lane++) begin : g_lane
        (* ram_style = "block" *) logic signed [DATA_WIDTH-1:0] mem [CACHE_DEPTH];
        logic signed [DATA_WIDTH-1:0] rd_q;

        always_ff @(posedge clk) begin
            if (wr_en)
                mem[wr_phys_addr] <= wr_data[lane];
            // collision handling, bas dah by prevent from being synthesized as BRAM w byb2a Distributed LUT
            // probably can be changed since el write byt3ml el awel, eb2a test.
            rd_q <= (wr_en && (wr_phys_addr == rd_phys_addr)) ? wr_data[lane] : mem[rd_phys_addr];
        end

        assign rd_data[lane] = rd_q;
    end

endmodule