// =============================================================================
// base_relu
// =============================================================================
// Single-lane INT8 ReLU.  Pure combinational: clamps negative values to 0
// by testing the sign bit.  Zero is not clamped (passes through).
//
// Used as a building block in relu_vector and directly in non_linear_block
// for the NL_OP_RELU path (P_MLP_GEMM1 intermediate activations).
//
// Upstream: non_linear_block post-data source mux
// Downstream: non_linear_block --> AB write path
// =============================================================================
module base_relu #(
    parameter int DATA_WIDTH = 8
) (
    input  logic signed [DATA_WIDTH-1:0] data_in,
    output logic signed [DATA_WIDTH-1:0] data_out
);

    always_comb begin
        // Negative: MSB set - clamp to zero.
        // Positive: pass through unchanged.
        if (data_in[DATA_WIDTH-1] == 1'b1) begin
            data_out = '0;
        end else begin
            data_out = data_in;
        end
    end

endmodule
