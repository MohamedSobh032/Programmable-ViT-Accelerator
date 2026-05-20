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
    input  logic                            wr_mode,
    input  logic [COORD_ADDR_W-1:0]         base_wr_addr,
    input  logic [COORD_ADDR_W-1:0]         row_wr_addr,
    input  logic [COORD_ADDR_W-1:0]         col_wr_addr,
    input  logic signed [DATA_WIDTH-1:0]    wr_data [WIDTH_ELEMENTS],

    input  logic                            rd_mode,
    input  logic [COORD_ADDR_W-1:0]         base_rd_addr,
    input  logic [COORD_ADDR_W-1:0]         row_rd_addr,
    input  logic [COORD_ADDR_W-1:0]         col_rd_addr,
    output logic signed [DATA_WIDTH-1:0]    rd_data [WIDTH_ELEMENTS]
);

    localparam int WORD_SHIFT = (WIDTH_ELEMENTS > 1) ? $clog2(WIDTH_ELEMENTS) : 0;
    localparam int ROW_WORDS  = (ROW_STRIDE + WIDTH_ELEMENTS - 1) / WIDTH_ELEMENTS;
    localparam int ELEM_ADDR_W = 2 * COORD_ADDR_W + 1;

    function automatic logic [CACHE_ADDR_W-1:0] physical_addr(
        input logic [COORD_ADDR_W-1:0] row_addr,
        input logic [COORD_ADDR_W-1:0] col_addr
    );
        automatic logic [ELEM_ADDR_W-1:0] word_addr;
        word_addr = (ELEM_ADDR_W'(row_addr) * ELEM_ADDR_W'(ROW_WORDS))
                  + (ELEM_ADDR_W'(col_addr) >> WORD_SHIFT);
        physical_addr = CACHE_ADDR_W'(word_addr);
    endfunction

    logic [CACHE_ADDR_W-1:0] wr_phys_addr;
    logic [CACHE_ADDR_W-1:0] rd_phys_addr;

    assign wr_phys_addr = physical_addr(row_wr_addr, col_wr_addr);
    assign rd_phys_addr = physical_addr(row_rd_addr, col_rd_addr);

    for (genvar lane = 0; lane < WIDTH_ELEMENTS; lane++) begin : g_lane
        (* ram_style = "block" *) logic signed [DATA_WIDTH-1:0] mem [CACHE_DEPTH];
        logic signed [DATA_WIDTH-1:0] rd_q;

        always_ff @(posedge clk) begin
            if (wr_en)
                mem[wr_phys_addr] <= wr_data[lane];
            rd_q <= (wr_en && (wr_phys_addr == rd_phys_addr)) ? wr_data[lane]
                                                              : mem[rd_phys_addr];
        end

        assign rd_data[lane] = rd_q;
    end

endmodule