module systolic_array_core #(
    parameter int ROW,
    parameter int COL,
    parameter int DATA_WIDTH,
    parameter int ACC_WIDTH,
    parameter int DIM_WIDTH = 16,
    parameter int ROW_IDX_W = (ROW > 1) ? $clog2(ROW) : 1,
    parameter int COL_IDX_W = (COL > 1) ? $clog2(COL) : 1
) (
    input  logic                          clk,
    input  logic                          rst_n,
    input  logic                          clear_acc,
    input  logic                          a_unsigned,
    input  logic                          feed_valid,
    input  logic                          feed_last,
    input  logic [COL-1:0]                col_active,
    input  logic [ROW_IDX_W-1:0]          done_row_index,
    input  logic [COL_IDX_W-1:0]          done_col_index,
    input  logic signed [DATA_WIDTH-1:0]  a_feed    [ROW],
    input  logic signed [DATA_WIDTH-1:0]  b_feed    [COL],
    output logic signed [ACC_WIDTH-1:0]   acc_bank0 [ROW][COL],
    output logic signed [ACC_WIDTH-1:0]   acc_bank1 [ROW][COL],
    output logic                          tile_done
);

    logic [ROW-1:0]               a_in_valid;
    logic [COL-1:0]               b_in_valid;
    logic signed [DATA_WIDTH+1:0] a_payload_in  [ROW];
    logic signed [DATA_WIDTH+1:0] a_payload_out [ROW];
    logic signed [DATA_WIDTH:0]   a_skew_out [ROW];
    logic [ROW-1:0]               a_skew_vld;
    logic [ROW-1:0]               a_last_skew;
    logic signed [DATA_WIDTH-1:0] b_skew_out [COL];
    logic [COL-1:0]               b_skew_vld;
    logic                         clear_acc_skew_q;

    always_ff @(posedge clk) begin
        if (!rst_n)
            clear_acc_skew_q <= 1'b0;
        else
            clear_acc_skew_q <= clear_acc;
    end

    assign a_in_valid = {ROW{feed_valid}};
    assign b_in_valid = {COL{feed_valid}} & col_active;

    always_comb begin
        for (int r = 0; r < ROW; r++) begin
            automatic logic signed [DATA_WIDTH:0] a_feed_ext;
            a_feed_ext = a_unsigned
                       ? $signed({1'b0, a_feed[r]})
                       : $signed({a_feed[r][DATA_WIDTH-1], a_feed[r]});
            a_payload_in[r] = {feed_last, a_feed_ext};
        end
    end

    triangular_buffer #(
        .DATA_WIDTH     (DATA_WIDTH + 2),
        .TRIANGULAR_DIM (ROW)
    ) u_a_skew (
        .clk       (clk),
        .rst_n     (rst_n),
        .clear     (clear_acc_skew_q),
        .data_in   (a_payload_in),
        .valid_in  (a_in_valid),
        .data_out  (a_payload_out),
        .valid_out (a_skew_vld)
    );

    always_comb begin
        for (int r = 0; r < ROW; r++) begin
            a_skew_out[r]  = $signed(a_payload_out[r][DATA_WIDTH:0]);
            a_last_skew[r] = a_payload_out[r][DATA_WIDTH+1];
        end
    end

    triangular_buffer #(
        .DATA_WIDTH     (DATA_WIDTH),
        .TRIANGULAR_DIM (COL)
    ) u_b_skew (
        .clk       (clk),
        .rst_n     (rst_n),
        .clear     (clear_acc_skew_q),
        .data_in   (b_feed),
        .valid_in  (b_in_valid),
        .data_out  (b_skew_out),
        .valid_out (b_skew_vld)
    );

    systolic_array_grid #(
        .ROW        (ROW),
        .COL        (COL),
        .DATA_WIDTH (DATA_WIDTH),
        .ACC_WIDTH  (ACC_WIDTH),
        .DIM_WIDTH  (DIM_WIDTH)
    ) u_grid (
        .clk             (clk),
        .rst_n           (rst_n),
        .clear_acc       (clear_acc),
        .done_row_index  (done_row_index),
        .done_col_index  (done_col_index),
        .a_in            (a_skew_out),
        .b_in            (b_skew_out),
        .a_valid_in      (a_skew_vld),
        .a_last_in       (a_last_skew),
        .b_valid_in      (b_skew_vld),
        .acc_bank0       (acc_bank0),
        .acc_bank1       (acc_bank1),
        .tile_done       (tile_done)
    );

endmodule
