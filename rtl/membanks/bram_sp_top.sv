module bram_sp_top #(
    parameter int DEPTH,                // Number of lines (power of 2)
    parameter int WIDTH_ELEMENTS,       // Structural elements per word line
    parameter int DATA_WIDTH,
    parameter int ADDR_WIDTH = $clog2(DEPTH),
    parameter int BANK_SEL_W = (WIDTH_ELEMENTS > 1) ? $clog2(WIDTH_ELEMENTS) : 1,
    // Logical row stride (in element units) used by the skewed-bank AGU.
    // Defaults to WIDTH_ELEMENTS for the block-only layout. Set to the
    // full row width (e.g. N_MAX) when the buffer holds more than one
    // SA_DIM-wide tile per logical row.
    parameter int ROW_STRIDE = WIDTH_ELEMENTS
) (
    input  logic                            clk,
    input  logic                            rst_n,

    input  logic                            wr_en,
    input  logic                            wr_mode,
    input  logic [ADDR_WIDTH-1:0]           base_wr_addr,
    input  logic [ADDR_WIDTH-1:0]           row_wr_addr,
    input  logic [ADDR_WIDTH-1:0]           col_wr_addr,
    input  logic signed [DATA_WIDTH-1:0]    wr_data [WIDTH_ELEMENTS],

    input logic                             rd_mode,
    input logic [ADDR_WIDTH-1:0]            base_rd_addr,
    input logic [ADDR_WIDTH-1:0]            row_rd_addr,
    input logic [ADDR_WIDTH-1:0]            col_rd_addr,
    output logic signed [DATA_WIDTH-1:0]    rd_data [WIDTH_ELEMENTS]
);

    logic [ADDR_WIDTH-1:0]     wr_addr [WIDTH_ELEMENTS];
    logic [BANK_SEL_W-1:0]     wr_bank [WIDTH_ELEMENTS];
    logic [ADDR_WIDTH-1:0]     rd_addr [WIDTH_ELEMENTS];
    logic [BANK_SEL_W-1:0]     rd_bank [WIDTH_ELEMENTS];

    skewed_bank_agu #(
        .WIDTH_ELEMENTS (WIDTH_ELEMENTS),
        .ADDR_WIDTH     (ADDR_WIDTH),
        .ROW_STRIDE     (ROW_STRIDE),
        .BANK_SEL_W     (BANK_SEL_W)
    ) u_wr_agu (
        .mode      (wr_mode),
        .base_addr (base_wr_addr),
        .row       (row_wr_addr),
        .col       (col_wr_addr),
        .bank_sel  (wr_bank),
        .bank_addr (wr_addr)
    );

    skewed_bank_agu #(
        .WIDTH_ELEMENTS (WIDTH_ELEMENTS),
        .ADDR_WIDTH     (ADDR_WIDTH),
        .ROW_STRIDE     (ROW_STRIDE),
        .BANK_SEL_W     (BANK_SEL_W)
    ) u_rd_agu (
        .mode      (rd_mode),
        .base_addr (base_rd_addr),
        .row       (row_rd_addr),
        .col       (col_rd_addr),
        .bank_sel  (rd_bank),
        .bank_addr (rd_addr)
    );

    bram_sp #(
        .DEPTH          (DEPTH),
        .WIDTH_ELEMENTS (WIDTH_ELEMENTS),
        .DATA_WIDTH     (DATA_WIDTH),
        .ADDR_W         (ADDR_WIDTH),
        .BANK_SEL_W     (BANK_SEL_W)
    ) u_bram_sp (
        .clk      (clk),
        .rst_n    (rst_n),
        .wr_en    (wr_en),
        .wr_addr  (wr_addr),
        .wr_bank  (wr_bank),
        .wr_data  (wr_data),
        .rd_addr  (rd_addr),
        .rd_bank  (rd_bank),
        .rd_data  (rd_data)
    );

endmodule
