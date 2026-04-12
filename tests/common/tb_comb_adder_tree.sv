module tb_comb_adder_tree;
    localparam int VECTOR_DIM = 49;
    localparam int DATA_WIDTH = 8;
    localparam int OUT_WIDTH = DATA_WIDTH + $clog2(VECTOR_DIM);

    logic signed [DATA_WIDTH-1:0] in_data [VECTOR_DIM-1:0];
    logic                         mask    [VECTOR_DIM-1:0];
    logic signed [OUT_WIDTH-1:0]  out_sum;

    comb_adder_tree #(
        .VECTOR_DIM(VECTOR_DIM),
        .DATA_WIDTH(DATA_WIDTH),
        .OUT_WIDTH(OUT_WIDTH)
    ) dut (
        .in_data(in_data),
        .mask(mask),
        .out_sum(out_sum)
    );

    initial begin
        $display("Starting comb_adder_tree test...");
        
        // Test 1: all ones without mask
        for (int i = 0; i < VECTOR_DIM; i++) begin
            mask[i] = 1'b0;
        end
        for (int i = 0; i < VECTOR_DIM; i++) begin
            in_data[i] = 8'd1;
        end
        #10;
        $display("Test 1 Result (Expected 49): %d", out_sum);

        // Test 2: alternating positive and negative
        for (int i = 0; i < VECTOR_DIM; i++) begin
            in_data[i] = (i % 2 == 0) ? 8'd2 : -8'd1;
        end
        #10;
        $display("Test 2 Result (Expected 26): %d", out_sum);

        // Test 3: masked elements
        for (int i = 0; i < VECTOR_DIM; i++) begin
            mask[i] = 1'b1; // Set all mask bits to 1 (add 0 instead)
        end
        mask[0] = 1'b0; // except index 0 (keep value)
        mask[1] = 1'b0; // except index 1 (keep value)
        #10;
        $display("Test 3 Result with Mask (Expected 1): %d", out_sum); // 2 + (-1) = 1

        $display("Test complete.");
        $finish;
    end
endmodule
