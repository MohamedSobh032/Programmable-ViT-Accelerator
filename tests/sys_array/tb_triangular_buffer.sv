`timescale 1ns/1ps

module tb_triangular_buffer;

    localparam int DATA_WIDTH     = 8;
    localparam int TRIANGULAR_DIM = 4;

    logic clk;
    logic rst_n;

    logic signed [DATA_WIDTH-1:0] data_in [TRIANGULAR_DIM];
    logic [TRIANGULAR_DIM-1:0]    valid_in;

    logic signed [DATA_WIDTH-1:0] data_out [TRIANGULAR_DIM];
    logic [TRIANGULAR_DIM-1:0]    valid_out;

    // Flat aliases for easier manual wave viewing.
    logic signed [DATA_WIDTH-1:0] din0, din1, din2, din3;
    logic signed [DATA_WIDTH-1:0] dout0, dout1, dout2, dout3;
    logic vout0, vout1, vout2, vout3;

    triangular_buffer #(
        .DATA_WIDTH    (DATA_WIDTH),
        .TRIANGULAR_DIM(TRIANGULAR_DIM)
    ) dut (
        .clk      (clk),
        .rst_n    (rst_n),
        .data_in  (data_in),
        .valid_in (valid_in),
        .data_out (data_out),
        .valid_out(valid_out)
    );

    always #5 clk = ~clk;

    always_comb begin
        data_in[0] = din0;
        data_in[1] = din1;
        data_in[2] = din2;
        data_in[3] = din3;

        dout0 = data_out[0];
        dout1 = data_out[1];
        dout2 = data_out[2];
        dout3 = data_out[3];

        vout0 = valid_out[0];
        vout1 = valid_out[1];
        vout2 = valid_out[2];
        vout3 = valid_out[3];
    end

    task automatic cycle_step(
        input logic [3:0] ev,
        input logic signed [DATA_WIDTH-1:0] e0,
        input logic signed [DATA_WIDTH-1:0] e1,
        input logic signed [DATA_WIDTH-1:0] e2,
        input logic signed [DATA_WIDTH-1:0] e3,
        input logic [3:0] nv,
        input logic signed [DATA_WIDTH-1:0] n0,
        input logic signed [DATA_WIDTH-1:0] n1,
        input logic signed [DATA_WIDTH-1:0] n2,
        input logic signed [DATA_WIDTH-1:0] n3,
        input string label
    );
        begin
            @(posedge clk);
            #1ps;

            if (valid_out !== ev) begin
                $display("FAIL %s: valid_out got=%b exp=%b", label, valid_out, ev);
            end

            if (ev[0] && (dout0 !== e0)) begin
                $display("FAIL %s lane0: got=%0d exp=%0d", label, dout0, e0);
            end
            if (ev[1] && (dout1 !== e1)) begin
                $display("FAIL %s lane1: got=%0d exp=%0d", label, dout1, e1);
            end
            if (ev[2] && (dout2 !== e2)) begin
                $display("FAIL %s lane2: got=%0d exp=%0d", label, dout2, e2);
            end
            if (ev[3] && (dout3 !== e3)) begin
                $display("FAIL %s lane3: got=%0d exp=%0d", label, dout3, e3);
            end

            valid_in <= nv;
            din0 <= n0;
            din1 <= n1;
            din2 <= n2;
            din3 <= n3;
        end
    endtask

    initial begin
        clk     = 1'b0;
        rst_n   = 1'b0;
        valid_in= 4'b0000;
        din0    = '0;
        din1    = '0;
        din2    = '0;
        din3    = '0;

        repeat (2) @(posedge clk);
        rst_n <= 1'b1;

        // Feed a 4x4 matrix by rows over 4 cycles:
        // [ 1  2  3  4 ]
        // [ 5  6  7  8 ]
        // [ 9 10 11 12 ]
        // [13 14 15 16 ]
        cycle_step(4'b0000, 0,   0,   0,   0,   4'b1111,  1,  2,  3,  4,  "c1");
        cycle_step(4'b0001, 1,   0,   0,   0,   4'b1111,  5,  6,  7,  8,  "c2");
        cycle_step(4'b0011, 5,   2,   0,   0,   4'b1111,  9, 10, 11, 12,  "c3");
        cycle_step(4'b0111, 9,   6,   3,   0,   4'b1111, 13, 14, 15, 16,  "c4");
        cycle_step(4'b1111, 13, 10,   7,   4,   4'b0000,  0,  0,  0,  0,  "c5");
        cycle_step(4'b1110, 0,  14,  11,   8,   4'b0000,  0,  0,  0,  0,  "c6");
        cycle_step(4'b1100, 0,   0,  15,  12,   4'b0000,  0,  0,  0,  0,  "c7");
        cycle_step(4'b1000, 0,   0,   0,  16,   4'b0000,  0,  0,  0,  0,  "c8");

        $display("PASS: tb_triangular_buffer");
        $finish;
    end

endmodule
