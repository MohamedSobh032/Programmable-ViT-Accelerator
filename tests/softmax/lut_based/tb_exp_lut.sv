`timescale 1ns / 1ps

module tb_exp_lut;
    localparam DATA_WIDTH = 8;
    localparam ADDR_WIDTH = 6;
    localparam VECTOR_SIZE = 1;
    localparam ROM_FILE = "./rtl/softmax/lut_based/exp_lut.mem";

    logic [DATA_WIDTH-1:0] in_vector [VECTOR_SIZE-1:0];
    logic [DATA_WIDTH-1:0] out_vector [VECTOR_SIZE-1:0];

    exp_lut #(
        .DATA_WIDTH(DATA_WIDTH),
        .ADDR_WIDTH(ADDR_WIDTH),
        .VECTOR_SIZE(VECTOR_SIZE),
        .ROM_FILE(ROM_FILE)
    ) dut (
        .in_vector(in_vector),
        .out_vector(out_vector)
    );

    int fd_in, fd_out;
    int scan_in, scan_out;
    logic [DATA_WIDTH-1:0] expected;
    int err_cnt = 0;
    int total_cnt = 0;

    initial begin
        fd_in = $fopen("./tests/softmax/lut_based/exp_input_stimulus.txt", "r");
        fd_out = $fopen("./tests/softmax/lut_based/exp_golden_output.txt", "r");

        if (fd_in == 0 || fd_out == 0) begin
            $display("Error: Could not open stimulus or golden output files.");
            $finish;
        end

        while (!$feof(fd_in) && !$feof(fd_out)) begin
            scan_in = $fscanf(fd_in, "%h\n", in_vector[0]);
            scan_out = $fscanf(fd_out, "%h\n", expected);

            if (scan_in == 1 && scan_out == 1) begin
                #1; // Wait for combinational logic propagation
                total_cnt++;
                if (out_vector[0] !== expected) begin
                    $display("MISMATCH at %0d: in=%h, expected=%h, got=%h", total_cnt, in_vector[0], expected, out_vector[0]);
                    err_cnt++;
                end else begin
                    // $display("MATCH at %0d: in=%h, expected=%h, got=%h", total_cnt, in_vector[0], expected, out_vector[0]);
                end
            end
        end

        $display("\n==============================");
        if (err_cnt == 0) begin
            $display("  EXP LUT TEST PASSED!        ");
            $display("  Tested %0d cases", total_cnt);
        end else begin
            $display("  EXP LUT TEST FAILED!        ");
            $display("  %0d mismatches out of %0d cases", err_cnt, total_cnt);
        end
        $display("==============================\n");

        $fclose(fd_in);
        $fclose(fd_out);
        $finish;
    end

endmodule
