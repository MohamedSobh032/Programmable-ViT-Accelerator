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
            bias_ext[i] = {{(ACC_WIDTH-BIAS_WIDTH){bias[i][BIAS_WIDTH-1]}}, bias[i]};
            result[i] = sa_output[i] + (add_bias ? bias_ext[i] : '0);
        end
    end

endmodule
