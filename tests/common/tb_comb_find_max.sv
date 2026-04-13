module tb_comb_find_max;
    localparam int VECTOR_DIM = 49;
    localparam int DATA_WIDTH = 8;

    logic signed [DATA_WIDTH-1:0] in_data [VECTOR_DIM-1:0];
    logic                         mask    [VECTOR_DIM-1:0];
    logic signed [DATA_WIDTH-1:0] out_max;

    comb_find_max #(
        .VECTOR_DIM(VECTOR_DIM),
        .DATA_WIDTH(DATA_WIDTH)
    ) dut (
        .in_data(in_data),
        .mask(mask),
        .out_max(out_max)
    );

    initial begin
        $display("Starting comb_find_max test...");
        
        // Test 1: sequential without mask
        for (int i = 0; i < VECTOR_DIM; i++) begin
            mask[i] = 1'b0;
        end
        for (int i = 0; i < VECTOR_DIM; i++) begin
            in_data[i] = i;
        end
        #10;
        $display("Test 1 Result (Expected 48): %d", out_max);

        // Test 2: one extreme positive
        for (int i = 0; i < VECTOR_DIM; i++) begin
            in_data[i] = -8'd50;
        end
        in_data[24] = 8'd120;
        #10;
        $display("Test 2 Result (Expected 120): %d", out_max);

        // Test 3: masked high value
        mask[24] = 1'b1; // mask out the maximum index
        in_data[23] = 8'd30; // new max after masking out index 24
        #10;
        $display("Test 3 Result with Mask (Expected 30): %d", out_max);

        // Test 4: everything masked (should output min value)
        for (int i = 0; i < VECTOR_DIM; i++) begin
            mask[i] = 1'b1;
        end
        #10;
        $display("Test 4 Result All Masked (Expected -128): %d", out_max);

        $display("Test complete.");
        $finish;
    end
endmodule
