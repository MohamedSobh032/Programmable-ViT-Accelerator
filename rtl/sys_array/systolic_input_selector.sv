// =============================================================================
// systolic_input_selector
// =============================================================================
// Combinational source mux for the systolic array A (row) and B (column)
// input vectors.  Selected by a 2-bit mode control:
//
//   mode 2'b00 - FMIB (feature-map input buffer) × Weights
//                Used for P_NORM1 (direct layer-norm output fed into SA)
//
//   mode 2'b01 - AB port-B × Weights
//                Used for P_QKV_Q/K/V, P_PROJ, P_MLP_GEMM1/2 (AB_B = post-norm
//                activations held in the activation buffer)
//
//   mode 2'b10 - AB port-A × AB port-B
//                Used for P_S (Q×Kᵀ score: A=Q, B=Kᵀ) and P_V (S_prob×V:
//                A=softmax outputs, B=V vectors).  a_unsigned=1 in P_V.
//
// The A output is SA_DIM wide (row operands).  For modes 00/01 the A path
// takes fmib_input or activation_input_2 respectively; for mode 10 it takes
// activation_input_1 (the A-port slice of AB).
//
// Upstream: systolic_array_driver request (via processing_core port wiring)
// Downstream: systolic_array_driver a_row_data / b_col_data inputs
// =============================================================================

module systolic_input_selector #(
    parameter int SA_DIM,
    parameter int DATA_WIDTH = 8
) (
    input logic [1:0]                    mode,

    input logic signed [DATA_WIDTH-1:0]  fmib_input         [SA_DIM],
    input logic signed [DATA_WIDTH-1:0]  weights_input      [SA_DIM],
    input logic signed [DATA_WIDTH-1:0]  activation_input_1 [SA_DIM],
    input logic signed [DATA_WIDTH-1:0]  activation_input_2 [SA_DIM],

    output logic signed [DATA_WIDTH-1:0] a_out [SA_DIM],
    output logic signed [DATA_WIDTH-1:0] b_out [SA_DIM]
);

    always_comb begin
        for (int i = 0; i < SA_DIM; i++) begin
            if (mode[1])
                a_out[i] = activation_input_1[i];
            else if (mode[0])
                a_out[i] = activation_input_2[i];
            else
                a_out[i] = fmib_input[i];

            // B always comes from weights unless mode==2'b10 (AB×AB multiply).
            if (mode[1])
                b_out[i] = activation_input_2[i];
            else
                b_out[i] = weights_input[i];
        end
    end

endmodule
