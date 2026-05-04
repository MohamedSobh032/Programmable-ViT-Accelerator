`timescale 1ns/1ps

module tb_systolic_array_core;

    localparam int ROW        = 3;
    localparam int COL        = 3;
    localparam int DATA_WIDTH = 16;
    localparam int ACC_WIDTH  = 40;
    localparam int DIM_WIDTH  = 16;

    logic                                clk;
    logic                                rst_n;
    logic                                clear_acc;
    logic                                feed_valid;
    logic [DIM_WIDTH-1:0]                k_size;
    logic [ROW-1:0]                      row_active;
    logic [COL-1:0]                      col_active;
    logic signed [DATA_WIDTH-1:0]        a_feed [ROW];
    logic signed [DATA_WIDTH-1:0]        b_feed [COL];
    logic signed [ACC_WIDTH-1:0]         acc_bank0 [ROW][COL];
    logic signed [ACC_WIDTH-1:0]         acc_bank1 [ROW][COL];
    logic [ROW-1:0]                      row_done;

    systolic_array_core #(
        .ROW       (ROW),
        .COL       (COL),
        .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH (ACC_WIDTH),
        .DIM_WIDTH (DIM_WIDTH)
    ) dut (
        .clk       (clk),
        .rst_n     (rst_n),
        .clear_acc (clear_acc),
        .feed_valid(feed_valid),
        .K_size    (k_size),
        .row_active(row_active),
        .col_active(col_active),
        .a_feed    (a_feed),
        .b_feed    (b_feed),
        .acc_bank0 (acc_bank0),
        .acc_bank1 (acc_bank1),
        .row_done  (row_done)
    );

    always #5 clk = ~clk;

    initial begin
        clk        = 1'b0;
        rst_n      = 1'b0;
        clear_acc  = 1'b0;
        feed_valid = 1'b0;
        k_size     = DIM_WIDTH'(3);
        row_active = 3'b111;
        col_active = 3'b111;

        a_feed[0] = '0; a_feed[1] = '0; a_feed[2] = '0;
        b_feed[0] = '0; b_feed[1] = '0; b_feed[2] = '0;

        repeat (2) @(posedge clk);
        rst_n <= 1'b1;

        // Start a fresh accumulation window.
        @(posedge clk);
        clear_acc <= 1'b1;

        @(posedge clk);
        clear_acc <= 1'b0;
        feed_valid <= 1'b1;

        // 3x3 A times 3x3 B
        // A = [ [1,2,3], [4,5,6], [7,8,9] ]
        // B = [ [9,8,7], [6,5,4], [3,2,1] ]
        // k=0: A[:,0] with B[0,:]
        a_feed[0] <= 16'sd1;
        a_feed[1] <= 16'sd4;
        a_feed[2] <= 16'sd7;
        b_feed[0] <= 16'sd9;
        b_feed[1] <= 16'sd8;
        b_feed[2] <= 16'sd7;

        // k=1
        @(posedge clk);
        a_feed[0] <= 16'sd2;
        a_feed[1] <= 16'sd5;
        a_feed[2] <= 16'sd8;
        b_feed[0] <= 16'sd6;
        b_feed[1] <= 16'sd5;
        b_feed[2] <= 16'sd4;

        // k=2
        @(posedge clk);
        a_feed[0] <= 16'sd3;
        a_feed[1] <= 16'sd6;
        a_feed[2] <= 16'sd9;
        b_feed[0] <= 16'sd3;
        b_feed[1] <= 16'sd2;
        b_feed[2] <= 16'sd1;

        // Stop feeding and let the wave drain through the array.
        @(posedge clk);
        feed_valid <= 1'b0;
        a_feed[0] <= '0; a_feed[1] <= '0; a_feed[2] <= '0;
        b_feed[0] <= '0; b_feed[1] <= '0; b_feed[2] <= '0;

        repeat (8) @(posedge clk); 

        $display("INFO: Finished core simulation window. row_done=%b bank0[0][0]=%0d", row_done, acc_bank0[0][0]);
        $finish;
    end

endmodule
