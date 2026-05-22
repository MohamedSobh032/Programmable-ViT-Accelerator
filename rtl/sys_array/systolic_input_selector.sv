// ============================================================================
// systolic_input_selector
// ----------------------------------------------------------------------------
// Combinational source selector for Systolic Array A/B inputs.
//
// Source options:
//   2'b00: FMIB * Weights path             (post-normalization)
//   2'b01: Activation Port B * Weights path (pre-normalization)
//   2'b10: Activation Port A * Activation Port B path (projection)
//
// Notes:
// - A output is SA_ROW-wide, B output is SA_COL-wide.
// - Activation/Residual inputs are SA_COL-wide; A path consumes the first
//   SA_ROW lanes and zero-fills if SA_ROW > SA_COL.
// ============================================================================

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

    logic sel_a_fmib;
    logic sel_b_weights;
    logic sel_b_activation;

    assign sel_a_fmib       = (mode == 2'b00);
    assign sel_b_weights    = !mode[1];
    assign sel_b_activation = (mode == 2'b10);

    always_comb begin
        for (int i = 0; i < SA_DIM; i++) begin
            if (sel_a_fmib)
                a_out[i] = fmib_input[i];
            else if (mode == 2'b01)
                a_out[i] = activation_input_2[i];
            else if (mode == 2'b10)
                a_out[i] = activation_input_1[i];
            else
                a_out[i] = '0;

            if (sel_b_weights)
                b_out[i] = weights_input[i];
            else if (sel_b_activation)
                b_out[i] = activation_input_2[i];
            else
                b_out[i] = '0;
        end
    end

endmodule
