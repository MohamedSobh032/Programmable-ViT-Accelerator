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

    function automatic logic [ADDR_WIDTH-1:0] row_word_addr(
        input logic [ADDR_WIDTH-1:0] base_addr,
        input logic [ADDR_WIDTH-1:0] row_addr,
        input logic [ADDR_WIDTH-1:0] col_addr
    );
        automatic logic [ELEM_ADDR_W-1:0] word_offset;

        // OB only moves SA_DIM-aligned row vectors, so one packed word holds
        // one live access and the BRAM can stay completely bank-free.
        word_offset = (ELEM_ADDR_W'(row_addr) * ELEM_ADDR_W'(ROW_WORDS)) + (ELEM_ADDR_W'(col_addr) >> WORD_SHIFT);
        row_word_addr = ADDR_WIDTH'(ELEM_ADDR_W'(base_addr) + word_offset);
    endfunction

    assign wr_word_addr   = row_word_addr(base_wr_addr, row_wr_addr, col_wr_addr);
    assign rd_a_word_addr = row_word_addr(base_rd_a_addr, row_rd_a_addr, col_rd_a_addr);
    assign rd_b_word_addr = row_word_addr(base_rd_b_addr, row_rd_b_addr, col_rd_b_addr);
    assign port_a_addr    = wr_en ? wr_word_addr : rd_a_word_addr;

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