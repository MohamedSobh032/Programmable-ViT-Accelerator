module two_way_adder #(
    parameter int SA_DIM,
    parameter int ACC_WIDTH,
    parameter int BIAS_WIDTH,      // bias precision (INT8)
    parameter int RES_WIDTH       // residual precision (INT8)
) (
    // Control
    input logic mode[1:0], // [00] = passthrough, [01] = add bias, [10] = add residual_1, [11] = add bias + residual_2
    
    // Data interface
    input logic signed [ACC_WIDTH-1:0]  sa_output  [SA_DIM],
    input logic signed [BIAS_WIDTH-1:0] bias       [SA_DIM],
    input logic signed [RES_WIDTH-1:0]  residual_1 [SA_DIM],
    input logic signed [RES_WIDTH-1:0]  residual_2 [SA_DIM],
    output logic signed [ACC_WIDTH-1:0] result     [SA_DIM]
);

    always_comb begin
        case (mode)
            
            // Passthrough
            2'b00: begin
                for (int i = 0; i < SA_DIM; i++)
                    result[i] = sa_output[i];
            end

            // Add bias only
            2'b01: begin
                for (int i = 0; i < SA_DIM; i++)
                    result[i] = sa_output[i] + ACC_WIDTH'(bias[i]);
            end
            
            // add residual_1 only
            2'b10: begin
                for (int i = 0; i < SA_DIM; i++)
                    result[i] = sa_output[i] + ACC_WIDTH'(residual_1[i]);
            end

            // add bias + residual_2
            2'b11: begin
                for (int i = 0; i < SA_DIM; i++)
                    result[i] = sa_output[i] + ACC_WIDTH'(bias[i]) + ACC_WIDTH'(residual_2[i]);
            end

            default:;
        endcase
    end

endmodule
