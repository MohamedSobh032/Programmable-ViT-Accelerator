module systolic_array_core #(
    parameter int ROW,
    parameter int COL,
    parameter int DATA_WIDTH,
    parameter int ACC_WIDTH,
    parameter int DIM_WIDTH = 16
) (
    input  logic                                        clk,
    input  logic                                        rst_n,
    input  logic                                        clear_acc,
    input  logic                                        feed_valid,
    input  logic [DIM_WIDTH-1:0]                        K_size,
    input  logic [ROW-1:0]                              row_active,
    input  logic [COL-1:0]                              col_active,
    input  logic [COL-1:0]                              done_col_active,
    input  logic signed [DATA_WIDTH-1:0]                a_feed    [ROW],
    input  logic signed [DATA_WIDTH-1:0]                b_feed    [COL],
    output logic signed [ACC_WIDTH-1:0]                 acc_bank0 [ROW][COL],
    output logic signed [ACC_WIDTH-1:0]                 acc_bank1 [ROW][COL],
    output logic [ROW-1:0]                              row_done
);

    logic [ROW-1:0]               a_in_valid;
    logic [COL-1:0]               b_in_valid;
    logic signed [DATA_WIDTH-1:0] a_skew_out [ROW];
    logic [ROW-1:0]               a_skew_vld;
    logic signed [DATA_WIDTH-1:0] b_skew_out [COL];
    logic [COL-1:0]               b_skew_vld;

    assign a_in_valid = {ROW{feed_valid}} & row_active;
    assign b_in_valid = {COL{feed_valid}} & col_active;

    triangular_buffer #(
        .DATA_WIDTH    (DATA_WIDTH),
        .TRIANGULAR_DIM(ROW)
    ) u_a_skew (
        .clk      (clk),
        .rst_n    (rst_n),
        .data_in  (a_feed),
        .valid_in (a_in_valid),
        .data_out (a_skew_out),
        .valid_out(a_skew_vld)
    );

    triangular_buffer #(
        .DATA_WIDTH    (DATA_WIDTH),
        .TRIANGULAR_DIM(COL)
    ) u_b_skew (
        .clk      (clk),
        .rst_n    (rst_n),
        .data_in  (b_feed),
        .valid_in (b_in_valid),
        .data_out (b_skew_out),
        .valid_out(b_skew_vld)
    );

    systolic_array_grid #(
        .ROW       (ROW),
        .COL       (COL),
        .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH (ACC_WIDTH),
        .DIM_WIDTH (DIM_WIDTH)
    ) u_grid (
        .clk       (clk),
        .rst_n     (rst_n),
        .clear_acc (clear_acc),
        .K_size    (K_size),
        .done_col_active(done_col_active),
        .a_in      (a_skew_out),
        .b_in      (b_skew_out),
        .a_valid_in(a_skew_vld),
        .b_valid_in(b_skew_vld),
        .acc_bank0 (acc_bank0),
        .acc_bank1 (acc_bank1),
        .row_done  (row_done)
    );

endmodule
