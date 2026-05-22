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

    input  logic [ADDR_WIDTH-1:0]           base_rd_a_addr,
    input  logic [ADDR_WIDTH-1:0]           row_rd_a_addr,
    input  logic [ADDR_WIDTH-1:0]           col_rd_a_addr,
    output logic signed [DATA_WIDTH-1:0]    rd_a_data [WIDTH_ELEMENTS],

    input  logic [ADDR_WIDTH-1:0]           base_rd_b_addr,
    input  logic [ADDR_WIDTH-1:0]           row_rd_b_addr,
    input  logic [ADDR_WIDTH-1:0]           col_rd_b_addr,
    output logic signed [DATA_WIDTH-1:0]    rd_b_data [WIDTH_ELEMENTS]
);

    localparam int WORD_SHIFT = (WIDTH_ELEMENTS > 1) ? $clog2(WIDTH_ELEMENTS) : 0;
    localparam int ROW_WORDS  = (ROW_STRIDE + WIDTH_ELEMENTS - 1) / WIDTH_ELEMENTS;
    localparam int ELEM_ADDR_W = 2 * ADDR_WIDTH + 1;

    logic [ADDR_WIDTH-1:0] wr_word_addr;
    logic [ADDR_WIDTH-1:0] rd_a_word_addr;
    logic [ADDR_WIDTH-1:0] rd_b_word_addr;
    logic [ADDR_WIDTH-1:0] port_a_addr;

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
    logic [ELEM_ADDR_W-1:0] rd_a_row_word_base;
    logic [ELEM_ADDR_W-1:0] rd_b_row_word_base;
    logic [ELEM_ADDR_W-1:0] wr_col_word_addr;
    logic [ELEM_ADDR_W-1:0] rd_a_col_word_addr;
    logic [ELEM_ADDR_W-1:0] rd_b_col_word_addr;

    always_comb begin
        wr_row_word_base   = mul_const_words(ELEM_ADDR_W'(row_wr_addr),   ROW_WORDS);
        rd_a_row_word_base = mul_const_words(ELEM_ADDR_W'(row_rd_a_addr), ROW_WORDS);
        rd_b_row_word_base = mul_const_words(ELEM_ADDR_W'(row_rd_b_addr), ROW_WORDS);

        wr_col_word_addr   = ELEM_ADDR_W'(col_wr_addr)   >> WORD_SHIFT;
        rd_a_col_word_addr = ELEM_ADDR_W'(col_rd_a_addr) >> WORD_SHIFT;
        rd_b_col_word_addr = ELEM_ADDR_W'(col_rd_b_addr) >> WORD_SHIFT;

        wr_word_addr   = row_word_addr(base_wr_addr,   wr_row_word_base,   wr_col_word_addr);
        rd_a_word_addr = row_word_addr(base_rd_a_addr, rd_a_row_word_base, rd_a_col_word_addr);
        rd_b_word_addr = row_word_addr(base_rd_b_addr, rd_b_row_word_base, rd_b_col_word_addr);
        port_a_addr    = wr_en ? wr_word_addr : rd_a_word_addr;
    end

    for (genvar bank = 0; bank < WIDTH_ELEMENTS; bank++) begin : g_bank
        (* ram_style = "block" *) logic signed [DATA_WIDTH-1:0] mem [DEPTH];
        logic signed [DATA_WIDTH-1:0] a_rd_q;
        logic signed [DATA_WIDTH-1:0] b_rd_q;

        always_ff @(posedge clk) begin
            if (wr_en)
                mem[port_a_addr] <= wr_data[bank];
            a_rd_q <= mem[port_a_addr];
        end

        always_ff @(posedge clk) begin
            b_rd_q <= mem[rd_b_word_addr];
        end

        assign rd_a_data[bank] = a_rd_q;
        assign rd_b_data[bank] = b_rd_q;
    end

endmodule