// ============================================================================
// systolic_input_selector
// ----------------------------------------------------------------------------
// Combinational source selector for Systolic Array A/B inputs.
//
// Source options:
//   2'b00: FMIB * Weights path             (post-normalization)
//   2'b01: Activation * Weights path       (pre-normalization)
//   2'b10: Activation * Activation path    (projection)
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

    always_comb begin
        for (int i = 0; i < SA_DIM; i++) begin
            a_out[i] = '0;
            b_out[i] = '0;
        end

        unique case (mode)
            // FMIB * Weights path (post-normalization)
            2'b00: begin
                a_out = fmib_input;
                b_out = weights_input;
            end

            // Activation * Weights path (pre-normalization)
            2'b01: begin
                a_out = activation_input_1;
                b_out = weights_input;
            end

            // Activation * Activation path (projection)
            2'b10: begin
                a_out = activation_input_1;
                b_out = activation_input_2;
            end

            default: ;
        endcase
    end

endmodule
