`timescale 1ns / 1ps

module tb_softmax_input_vectors;
    localparam int VECTOR_DIM = 8;
    localparam int DATA_WIDTH = 8;

    logic signed [DATA_WIDTH-1:0] in_data  [VECTOR_DIM-1:0];
    logic                         mask     [VECTOR_DIM-1:0];
    logic signed [DATA_WIDTH-1:0] out_data [VECTOR_DIM-1:0];

    int errors = 0;

    softmax_input_vectors #(
        .VECTOR_DIM(VECTOR_DIM),
        .DATA_WIDTH(DATA_WIDTH)
    ) dut (
        .in_data(in_data),
        .mask(mask),
        .out_data(out_data)
    );

    function automatic logic signed [DATA_WIDTH-1:0] find_max(
        input logic signed [DATA_WIDTH-1:0] vec [VECTOR_DIM-1:0],
        input logic                         msk [VECTOR_DIM-1:0]
    );
        logic signed [DATA_WIDTH-1:0] max_val;
        begin
            max_val = -8'sd128;
            for (int i = 0; i < VECTOR_DIM; i++) begin
                if (!msk[i] && (vec[i] > max_val))
                    max_val = vec[i];
            end
            return max_val;
        end
    endfunction

    task automatic run_case(
        input logic signed [DATA_WIDTH-1:0] vec [VECTOR_DIM-1:0],
        input logic                         msk [VECTOR_DIM-1:0]
    );
        logic signed [DATA_WIDTH-1:0] expected_max;
        logic signed [DATA_WIDTH-1:0] expected;
        begin
            in_data = vec;
            mask = msk;
            #1;

            expected_max = find_max(vec, msk);
            for (int i = 0; i < VECTOR_DIM; i++) begin
                expected = $signed(vec[i]) - $signed(expected_max);
                if (out_data[i] !== expected) begin
                    $error("Mismatch idx=%0d: in=%0d mask=%0d max=%0d out=%0d expected=%0d",
                           i, vec[i], msk[i], expected_max, out_data[i], expected);
                    errors++;
                end
            end

            $display("Case checked. max=%0d in=%p mask=%p out=%p", expected_max, in_data, mask, out_data);
        end
    endtask

    initial begin
        $display("Starting softmax_input_vectors test...");

        // Mask semantics in comb_find_max: 1 = masked/excluded, 0 = active.
        run_case(
            '{ 8'sd1,  8'sd5,  8'sd3,  8'sd2,  8'sd0, -8'sd2,  8'sd4,  8'sd5},
            '{ 1'b0,   1'b0,   1'b0,   1'b0,   1'b0,   1'b0,   1'b0,   1'b0}
        );
        run_case(
            '{-8'sd8, -8'sd3, -8'sd7, -8'sd6, -8'sd1, -8'sd9, -8'sd2, -8'sd5},
            '{ 1'b1,   1'b1,   1'b1,   1'b1,   1'b0,   1'b1,   1'b1,   1'b1}
        );
        run_case(
            '{ 8'sd50, -8'sd20, 8'sd0, 8'sd49, 8'sd10, 8'sd50, -8'sd30, 8'sd1},
            '{ 1'b1,    1'b0,   1'b0,  1'b0,   1'b0,   1'b1,    1'b0,   1'b0}
        );

        if (errors == 0)
            $display("All softmax_input_vectors tests passed.");
        else
            $fatal(1, "softmax_input_vectors failed with %0d error(s).", errors);

        $finish;
    end
endmodule
