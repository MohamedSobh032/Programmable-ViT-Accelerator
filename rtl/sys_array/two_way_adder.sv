// =============================================================================
// two_way_adder  (TWA)
// =============================================================================
// Purely combinational bias-add stage placed immediately after the SA result
// bus in matmul_epilogue_pipeline.
//
// When add_bias == 1 each SA_DIM lane is incremented by its corresponding bias
// word sign-extended to ACC_WIDTH.  When add_bias == 0 the SA output passes
// through unchanged (bias_ext contribution is zero).
//
// The gate add_bias is only asserted for phases that carry a per-output-channel
// bias:  P_QKV_Q/K/V, P_PROJ, P_MLP_GEMM1/2.  For P_S and P_V it is
// deasserted so that the raw attention scores are sent to requantization.
// Note: relative position bias for P_S is handled separately in the epilogue
// pipeline after this stage.
//
// Upstream: matmul_epilogue_pipeline (sa_output from SA drain bus)
// Downstream: matmul_epilogue_pipeline (result --> requantizer input latch)
// =============================================================================
module two_way_adder #(
    parameter int SA_DIM,
    parameter int ACC_WIDTH,
    parameter int BIAS_WIDTH
) (
    // Control
    input logic add_bias,

    // Data interface
    input  logic signed [ACC_WIDTH-1:0]   sa_output  [SA_DIM],
    input  logic signed [BIAS_WIDTH-1:0]  bias       [SA_DIM],
    output logic signed [ACC_WIDTH-1:0]   result     [SA_DIM]
);

    logic signed [ACC_WIDTH-1:0] bias_ext [SA_DIM];

    always_comb begin
        for (int i = 0; i < SA_DIM; i++) begin
            // Sign-extend BIAS_WIDTH to ACC_WIDTH before adding.
            bias_ext[i] = {{(ACC_WIDTH-BIAS_WIDTH){bias[i][BIAS_WIDTH-1]}}, bias[i]};
            result[i] = sa_output[i] + (add_bias ? bias_ext[i] : '0);
        end
    end

endmodule
