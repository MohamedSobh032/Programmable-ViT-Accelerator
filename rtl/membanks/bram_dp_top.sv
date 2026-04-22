module bram_dp_top #(
    parameter int DEPTH,
    parameter int WIDTH_ELEMENTS,
    parameter int DATA_WIDTH,
    parameter int ADDR_WIDTH = $clog2(DEPTH),
    parameter int ROW_STRIDE = WIDTH_ELEMENTS,
    parameter string ACCESS_PATTERN = "ROW_MAJOR"
) (
    input  logic                            clk,
    input  logic                            rst_n,

    // ---- Write port (preload) ----
    input  logic                            wr_en,
    input  logic [ADDR_WIDTH-1:0]           base_wr_addr,
    input  logic [ADDR_WIDTH-1:0]           row_wr_addr,
    input  logic [ADDR_WIDTH-1:0]           col_wr_addr,
    input  logic signed [DATA_WIDTH-1:0]    wr_data [WIDTH_ELEMENTS],

    // ---- Read Port A (SA-input read) ----
    input  logic [ADDR_WIDTH-1:0]           base_rd_a_addr,
    input  logic [ADDR_WIDTH-1:0]           row_rd_a_addr,
    input  logic [ADDR_WIDTH-1:0]           col_rd_a_addr,
    output logic signed [DATA_WIDTH-1:0]    rd_a_data [WIDTH_ELEMENTS],

    // ---- Read Port B (residual-1 read) ----
    input  logic [ADDR_WIDTH-1:0]           base_rd_b_addr,
    input  logic [ADDR_WIDTH-1:0]           row_rd_b_addr,
    input  logic [ADDR_WIDTH-1:0]           col_rd_b_addr,
    output logic signed [DATA_WIDTH-1:0]    rd_b_data [WIDTH_ELEMENTS]
);

    logic [ADDR_WIDTH-1:0] wr_phys;
    logic [ADDR_WIDTH-1:0] rd_a_phys;
    logic [ADDR_WIDTH-1:0] rd_b_phys;
    logic [ADDR_WIDTH-1:0] a_phys;

    // ---- Write linearizer ----
    linearizer #(
        .WIDTH_ELEMENTS (WIDTH_ELEMENTS),
        .ADDR_WIDTH     (ADDR_WIDTH),
        .ROW_STRIDE     (ROW_STRIDE),
        .ACCESS_PATTERN (ACCESS_PATTERN)
    ) u_wr_lin (
        .base_addr   (base_wr_addr),
        .row         (row_wr_addr),
        .col         (col_wr_addr),
        .linear_addr (wr_phys)
    );

    // ---- Read-A linearizer ----
    linearizer #(
        .WIDTH_ELEMENTS (WIDTH_ELEMENTS),
        .ADDR_WIDTH     (ADDR_WIDTH),
        .ROW_STRIDE     (ROW_STRIDE),
        .ACCESS_PATTERN (ACCESS_PATTERN)
    ) u_rd_a_lin (
        .base_addr   (base_rd_a_addr),
        .row         (row_rd_a_addr),
        .col         (col_rd_a_addr),
        .linear_addr (rd_a_phys)
    );

    // ---- Read-B linearizer ----
    linearizer #(
        .WIDTH_ELEMENTS (WIDTH_ELEMENTS),
        .ADDR_WIDTH     (ADDR_WIDTH),
        .ROW_STRIDE     (ROW_STRIDE),
        .ACCESS_PATTERN (ACCESS_PATTERN)
    ) u_rd_b_lin (
        .base_addr   (base_rd_b_addr),
        .row         (row_rd_b_addr),
        .col         (col_rd_b_addr),
        .linear_addr (rd_b_phys)
    );

    bram_dp #(
        .DEPTH          (DEPTH),
        .WIDTH_ELEMENTS (WIDTH_ELEMENTS),
        .DATA_WIDTH     (DATA_WIDTH),
        .ADDR_W         (ADDR_WIDTH)
    ) u_bram_dp (
        .clk         (clk),
        .rst_n       (rst_n),
        // Port A: write or read-A
        .wr_en       (wr_en),
        .wr_addr     (wr_phys),
        .wr_data     (wr_data),
        .a_rd_addr   (rd_a_phys),
        .a_rd_data   (rd_a_data),
        // Port B: read-B only
        .b_rd_addr   (rd_b_phys),
        .b_rd_data   (rd_b_data)
    );

endmodule