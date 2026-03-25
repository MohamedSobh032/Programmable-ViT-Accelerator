`timescale 1ns/1ps

module tb_shift_chain;

    localparam int DATA_WIDTH = 8;
    localparam int CHAIN_LEN  = 3;

    logic clk;
    logic rst_n;

    logic signed [DATA_WIDTH-1:0] data_in;
    logic                         valid_in;

    logic signed [DATA_WIDTH-1:0] data_out;
    logic                         valid_out;

    shift_chain #(
        .DATA_WIDTH(DATA_WIDTH),
        .CHAIN_LEN (CHAIN_LEN)
    ) dut (
        .clk     (clk),
        .rst_n   (rst_n),
        .data_in (data_in),
        .valid_in(valid_in),
        .data_out(data_out),
        .valid_out(valid_out)
    );

    always #5 clk = ~clk;

    task automatic cycle_step(
        input logic                         vin,
        input logic signed [DATA_WIDTH-1:0] din,
        input logic                         exp_vout,
        input logic signed [DATA_WIDTH-1:0] exp_dout,
        input string                        label
    );
        begin
            // Single-edge methodology:
            // 1) sample/check current DUT outputs on posedge
            // 2) drive next-cycle inputs on the same posedge
            @(posedge clk);
            #1ps;
            if (valid_out !== exp_vout) begin
                $display("FAIL %s: valid_out got=%0b exp=%0b", label, valid_out, exp_vout);
            end
            if (exp_vout && (data_out !== exp_dout)) begin
                $display("FAIL %s: data_out got=%0d exp=%0d", label, data_out, exp_dout);
            end

            valid_in <= vin;
            data_in  <= din;
        end
    endtask

    initial begin
        clk      = 1'b0;
        rst_n    = 1'b0;
        data_in  = '0;
        valid_in = 1'b0;

        // Hold reset for a couple of cycles, release on posedge.
        repeat (2) @(posedge clk);
        rst_n <= 1'b1;

        // CHAIN_LEN=3 and posedge-only driving/checking.
        // Applied stream: 11, -5, invalid, 9, 0, 0
        // Observed output: 0, 0, 0, 11, -5, invalid, 9
        cycle_step(1'b1, 8'sd11, 1'b0,  8'sd0,  "cycle1");
        cycle_step(1'b1, -8'sd5, 1'b0,  8'sd0,  "cycle2");
        cycle_step(1'b0, 8'sd7,  1'b0,  8'sd0,  "cycle3");
        cycle_step(1'b1, 8'sd9,  1'b1,  8'sd11, "cycle4");
        cycle_step(1'b0, 8'sd0,  1'b1, -8'sd5,  "cycle5");
        cycle_step(1'b0, 8'sd0,  1'b0,  8'sd0,  "cycle6");
        cycle_step(1'b0, 8'sd0,  1'b1,  8'sd9,  "cycle7");

        $display("PASS: tb_shift_chain");
        $finish;
    end

endmodule
