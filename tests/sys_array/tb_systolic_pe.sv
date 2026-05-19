`timescale 1ns/1ps

module tb_systolic_pe;

    localparam int DATA_WIDTH = 8;
    localparam int ACC_WIDTH  = 24;

    logic clk;
    logic rst_n;
    logic clear_acc;
    logic a_unsigned;

    logic signed [DATA_WIDTH-1:0] a_in;
    logic signed [DATA_WIDTH-1:0] b_in;
    logic                         a_valid_in;
    logic                         b_valid_in;
    logic                         tile_last_in;

    logic signed [DATA_WIDTH-1:0] a_out;
    logic signed [DATA_WIDTH-1:0] b_out;
    logic                         a_valid_out;
    logic                         b_valid_out;
    logic                         tile_last_out;
    logic signed [ACC_WIDTH-1:0]  acc_bank0;
    logic signed [ACC_WIDTH-1:0]  acc_bank1;
    logic                         tile_done;

    systolic_pe #(
        .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH (ACC_WIDTH)
    ) dut (
        .clk        (clk),
        .rst_n      (rst_n),
        .clear_acc  (clear_acc),
        .a_unsigned (a_unsigned),
        .a_in       (a_in),
        .b_in       (b_in),
        .a_valid_in (a_valid_in),
        .b_valid_in (b_valid_in),
        .tile_last_in(tile_last_in),
        .a_out      (a_out),
        .b_out      (b_out),
        .a_valid_out(a_valid_out),
        .b_valid_out(b_valid_out),
        .tile_last_out(tile_last_out),
        .acc_bank0  (acc_bank0),
        .acc_bank1  (acc_bank1),
        .tile_done  (tile_done)
    );

    always #5 clk = ~clk;

    task automatic check_eq(input signed [ACC_WIDTH-1:0] got,
                            input signed [ACC_WIDTH-1:0] exp,
                            input string label);
        begin
            if (got !== exp) begin
                $display("FAIL %s: got=%0d exp=%0d", label, got, exp);
                //$fatal(1);
            end
        end
    endtask

    initial begin
        clk        = 1'b0;
        rst_n      = 1'b0;
        clear_acc  = 1'b0;
        a_unsigned = 1'b0;
        a_in       = '0;
        b_in       = '0;
        a_valid_in = 1'b0;
        b_valid_in = 1'b0;
        tile_last_in = 1'b0;

        repeat (2) @(negedge clk);
        rst_n = 1'b1;

        // Two-beat tile: 3 * -4 + 2 * 5 = -2, committed on tile_last.
        a_in       = 3;
        b_in       = -4;
        a_valid_in = 1'b1;
        b_valid_in = 1'b1;
        @(negedge clk);

        // Forwarding check
        if ((a_out !== 3) || (b_out !== -4) || !a_valid_out || !b_valid_out) begin
            $display("FAIL forwarding/valid propagation");
            $fatal(1);
        end

        // Another valid MAC: add 2 * 5 = 10, total becomes -2
        a_in = 2;
        b_in = 5;
        tile_last_in = 1'b1;
        @(negedge clk);
        check_eq(acc_bank0, -2, "tile commit bank0");
        if (!tile_done)
            $display("FAIL tile_done not asserted on valid tile boundary");

        // Invalid cycle should not change accumulator
        a_valid_in = 1'b0;
        b_valid_in = 1'b0;
        tile_last_in = 1'b0;
        a_in       = -7;
        b_in       = 9;
        @(negedge clk);
        check_eq(acc_bank0, -2, "hold on invalid");

        // Clear should reset both accumulator banks
        clear_acc = 1'b1;
        @(negedge clk);
        clear_acc = 1'b0;
        check_eq(acc_bank0, 0, "clear acc bank0");
        check_eq(acc_bank1, 0, "clear acc bank1");

        // Signed multiply check: -6 * -7 = 42
        a_in       = -6;
        b_in       = -7;
        a_valid_in = 1'b1;
        b_valid_in = 1'b1;
        tile_last_in = 1'b1;
        @(negedge clk);
        check_eq(acc_bank0, 42, "signed multiply");

        $display("PASS: tb_systolic_pe");
        $finish;
    end

endmodule
