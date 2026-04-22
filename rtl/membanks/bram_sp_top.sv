module bram_sp_top #(
    parameter int DEPTH,                // Number of lines (power of 2)
    parameter int WIDTH_ELEMENTS,       // Structural elements per word line
    parameter int DATA_WIDTH,
    parameter int ADDR_WIDTH = $clog2(DEPTH),
    // Logical row stride (in element units) used by the linearizer.
    // Defaults to WIDTH_ELEMENTS for the legacy block-only layout. Set to the
    // full row width (e.g. N_MAX) when the buffer holds more than one
    // SA_DIM-wide tile per logical row.
    parameter int ROW_STRIDE = WIDTH_ELEMENTS,
    parameter string ACCESS_PATTERN = "ROW_MAJOR"
) (
    input  logic                            clk,
    input  logic                            rst_n,

    input  logic                            wr_en,
    input  logic [ADDR_WIDTH-1:0]           base_wr_addr,
    input  logic [ADDR_WIDTH-1:0]           row_wr_addr,
    input  logic [ADDR_WIDTH-1:0]           col_wr_addr,
    input  logic signed [DATA_WIDTH-1:0]    wr_data [WIDTH_ELEMENTS],

    input logic [ADDR_WIDTH-1:0]            base_rd_addr,
    input logic [ADDR_WIDTH-1:0]            row_rd_addr,
    input logic [ADDR_WIDTH-1:0]            col_rd_addr,
    output logic signed [DATA_WIDTH-1:0]    rd_data [WIDTH_ELEMENTS]
);

    logic [ADDR_WIDTH-1:0] wr_physical_addr;
    logic [ADDR_WIDTH-1:0] rd_physical_addr;

    // Write Address Linearization
    linearizer #(
        .WIDTH_ELEMENTS (WIDTH_ELEMENTS),
        .ADDR_WIDTH     (ADDR_WIDTH),
        .ROW_STRIDE     (ROW_STRIDE),
        .ACCESS_PATTERN (ACCESS_PATTERN)
    ) u_wr_linearizer (
        .base_addr   (base_wr_addr),
        .row         (row_wr_addr),
        .col         (col_wr_addr),
        .linear_addr (wr_physical_addr)
    );

    // Read Address Linearization
    linearizer #(
        .WIDTH_ELEMENTS (WIDTH_ELEMENTS),
        .ADDR_WIDTH     (ADDR_WIDTH),
        .ROW_STRIDE     (ROW_STRIDE),
        .ACCESS_PATTERN (ACCESS_PATTERN)
    ) u_rd_linearizer (
        .base_addr   (base_rd_addr),
        .row         (row_rd_addr),
        .col         (col_rd_addr),
        .linear_addr (rd_physical_addr)
    );

    // Instantiate single-port BRAM with linearized addresses
    bram_sp #(
        .DEPTH          (DEPTH),
        .WIDTH_ELEMENTS (WIDTH_ELEMENTS),
        .DATA_WIDTH     (DATA_WIDTH),
        .ADDR_W         (ADDR_WIDTH)
    ) u_bram_sp (
        .clk      (clk),
        .rst_n    (rst_n),
        .wr_en    (wr_en),
        .wr_addr  (wr_physical_addr),
        .wr_data  (wr_data),
        .rd_addr  (rd_physical_addr),
        .rd_data  (rd_data)
    );

endmodule
