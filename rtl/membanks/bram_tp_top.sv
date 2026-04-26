// bram_tp_top — Skewed-Banked Triple-Read-Port BRAM Wrapper
// ----------------------------------------------------------------------------
// Wraps bram_tp with (base, row, col, mode) → per-lane bank/address AGUs for
// all four ports (write + three reads). Interface mirrors bram_dp_top but adds
// a third read port (C) for the dedicated external readback path.
//
// Diagonal mapping:
//   bank = (row + col + base) & (WIDTH_ELEMENTS - 1)
// ============================================================================

module bram_tp_top #(
    parameter int DEPTH,
    parameter int WIDTH_ELEMENTS,
    parameter int DATA_WIDTH,
    parameter int ADDR_WIDTH = $clog2(DEPTH),
    parameter int BANK_SEL_W = (WIDTH_ELEMENTS > 1) ? $clog2(WIDTH_ELEMENTS) : 1,
    parameter int ROW_STRIDE = WIDTH_ELEMENTS
) (
    input  logic                            clk,
    input  logic                            rst_n,

    // ---- Write port ----
    input  logic                            wr_en,
    input  logic                            wr_mode,
    input  logic [ADDR_WIDTH-1:0]           base_wr_addr,
    input  logic [ADDR_WIDTH-1:0]           row_wr_addr,
    input  logic [ADDR_WIDTH-1:0]           col_wr_addr,
    input  logic signed [DATA_WIDTH-1:0]    wr_data [WIDTH_ELEMENTS],

    // ---- Read Port A (Systolic Array input A) ----
    input  logic                            rd_a_mode,
    input  logic [ADDR_WIDTH-1:0]           base_rd_a_addr,
    input  logic [ADDR_WIDTH-1:0]           row_rd_a_addr,
    input  logic [ADDR_WIDTH-1:0]           col_rd_a_addr,
    output logic signed [DATA_WIDTH-1:0]    rd_a_data [WIDTH_ELEMENTS],

    // ---- Read Port B (Residual / Systolic Array input B) ----
    input  logic                            rd_b_mode,
    input  logic [ADDR_WIDTH-1:0]           base_rd_b_addr,
    input  logic [ADDR_WIDTH-1:0]           row_rd_b_addr,
    input  logic [ADDR_WIDTH-1:0]           col_rd_b_addr,
    output logic signed [DATA_WIDTH-1:0]    rd_b_data [WIDTH_ELEMENTS],

    // ---- Read Port C (External readback / ab_out_data) ----
    input  logic                            rd_c_mode,
    input  logic [ADDR_WIDTH-1:0]           base_rd_c_addr,
    input  logic [ADDR_WIDTH-1:0]           row_rd_c_addr,
    input  logic [ADDR_WIDTH-1:0]           col_rd_c_addr,
    output logic signed [DATA_WIDTH-1:0]    rd_c_data [WIDTH_ELEMENTS]
);

    logic [ADDR_WIDTH-1:0]     wr_addr [WIDTH_ELEMENTS];
    logic [BANK_SEL_W-1:0]     wr_bank [WIDTH_ELEMENTS];
    logic [ADDR_WIDTH-1:0]     rd_a_addr [WIDTH_ELEMENTS];
    logic [BANK_SEL_W-1:0]     rd_a_bank [WIDTH_ELEMENTS];
    logic [ADDR_WIDTH-1:0]     rd_b_addr [WIDTH_ELEMENTS];
    logic [BANK_SEL_W-1:0]     rd_b_bank [WIDTH_ELEMENTS];
    logic [ADDR_WIDTH-1:0]     rd_c_addr [WIDTH_ELEMENTS];
    logic [BANK_SEL_W-1:0]     rd_c_bank [WIDTH_ELEMENTS];

    // ---- Write skewed-bank AGU ----
    skewed_bank_agu #(
        .WIDTH_ELEMENTS (WIDTH_ELEMENTS),
        .ADDR_WIDTH     (ADDR_WIDTH),
        .ROW_STRIDE     (ROW_STRIDE),
        .BANK_SEL_W     (BANK_SEL_W)
    ) u_wr_lin (
        .mode      (wr_mode),
        .base_addr (base_wr_addr),
        .row       (row_wr_addr),
        .col       (col_wr_addr),
        .bank_sel  (wr_bank),
        .bank_addr (wr_addr)
    );

    // ---- Read-A skewed-bank AGU ----
    skewed_bank_agu #(
        .WIDTH_ELEMENTS (WIDTH_ELEMENTS),
        .ADDR_WIDTH     (ADDR_WIDTH),
        .ROW_STRIDE     (ROW_STRIDE),
        .BANK_SEL_W     (BANK_SEL_W)
    ) u_rd_a_lin (
        .mode      (rd_a_mode),
        .base_addr (base_rd_a_addr),
        .row       (row_rd_a_addr),
        .col       (col_rd_a_addr),
        .bank_sel  (rd_a_bank),
        .bank_addr (rd_a_addr)
    );

    // ---- Read-B skewed-bank AGU ----
    skewed_bank_agu #(
        .WIDTH_ELEMENTS (WIDTH_ELEMENTS),
        .ADDR_WIDTH     (ADDR_WIDTH),
        .ROW_STRIDE     (ROW_STRIDE),
        .BANK_SEL_W     (BANK_SEL_W)
    ) u_rd_b_lin (
        .mode      (rd_b_mode),
        .base_addr (base_rd_b_addr),
        .row       (row_rd_b_addr),
        .col       (col_rd_b_addr),
        .bank_sel  (rd_b_bank),
        .bank_addr (rd_b_addr)
    );

    // ---- Read-C skewed-bank AGU ----
    skewed_bank_agu #(
        .WIDTH_ELEMENTS (WIDTH_ELEMENTS),
        .ADDR_WIDTH     (ADDR_WIDTH),
        .ROW_STRIDE     (ROW_STRIDE),
        .BANK_SEL_W     (BANK_SEL_W)
    ) u_rd_c_lin (
        .mode      (rd_c_mode),
        .base_addr (base_rd_c_addr),
        .row       (row_rd_c_addr),
        .col       (col_rd_c_addr),
        .bank_sel  (rd_c_bank),
        .bank_addr (rd_c_addr)
    );

    bram_tp #(
        .DEPTH          (DEPTH),
        .WIDTH_ELEMENTS (WIDTH_ELEMENTS),
        .DATA_WIDTH     (DATA_WIDTH),
        .ADDR_W         (ADDR_WIDTH),
        .BANK_SEL_W     (BANK_SEL_W)
    ) u_bram_tp (
        .clk         (clk),
        .rst_n       (rst_n),
        .wr_en       (wr_en),
        .wr_addr     (wr_addr),
        .wr_bank     (wr_bank),
        .wr_data     (wr_data),
        .a_rd_addr   (rd_a_addr),
        .a_rd_bank   (rd_a_bank),
        .a_rd_data   (rd_a_data),
        .b_rd_addr   (rd_b_addr),
        .b_rd_bank   (rd_b_bank),
        .b_rd_data   (rd_b_data),
        .c_rd_addr   (rd_c_addr),
        .c_rd_bank   (rd_c_bank),
        .c_rd_data   (rd_c_data)
    );

endmodule
