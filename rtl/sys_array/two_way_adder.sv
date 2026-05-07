module two_way_adder #(
    parameter int SA_DIM,
    parameter int ACC_WIDTH,
    parameter int BIAS_WIDTH,       // bias precision (INT8)
    parameter int RES_WIDTH,        // residual precision (INT8)
    parameter int RES_2_WIDTH       // second residual precision (INT32)
) (
    // Control
    input logic [1:0] mode, // [00] = passthrough, [01] = add bias, [10] = add residual_1, [11] = add bias + residual_2

    // Data interface
    input  logic signed [ACC_WIDTH-1:0]   sa_output  [SA_DIM],
    input  logic signed [BIAS_WIDTH-1:0]  bias       [SA_DIM],
    input  logic signed [RES_WIDTH-1:0]   residual_1 [SA_DIM],
    input  logic signed [RES_2_WIDTH-1:0] residual_2 [SA_DIM],
    output logic signed [ACC_WIDTH-1:0]   result     [SA_DIM]
);

    logic signed [ACC_WIDTH-1:0] bias_ext      [SA_DIM];
    logic signed [ACC_WIDTH-1:0] residual_1_ext[SA_DIM];
    logic signed [ACC_WIDTH-1:0] residual_2_ext[SA_DIM];

    always_comb begin
        for (int i = 0; i < SA_DIM; i++) begin
            bias_ext[i]       = {{(ACC_WIDTH-BIAS_WIDTH){bias[i][BIAS_WIDTH-1]}}, bias[i]};
            residual_1_ext[i] = {{(ACC_WIDTH-RES_WIDTH){residual_1[i][RES_WIDTH-1]}}, residual_1[i]};
            residual_2_ext[i] = {{(ACC_WIDTH-RES_2_WIDTH){residual_2[i][RES_2_WIDTH-1]}}, residual_2[i]};
        end
    end

    always_comb begin
        for (int i = 0; i < SA_DIM; i++)
            result[i] = sa_output[i];

        case (mode)

            // Passthrough
            2'b00: begin
                for (int i = 0; i < SA_DIM; i++)
                    result[i] = sa_output[i];
            end

            // Add bias only
            2'b01: begin
                for (int i = 0; i < SA_DIM; i++)
                    result[i] = sa_output[i] + bias_ext[i];
            end

            // add residual_1 only
            2'b10: begin
                for (int i = 0; i < SA_DIM; i++)
                    result[i] = sa_output[i] + residual_1_ext[i];
            end

            // add bias + residual_2
            2'b11: begin
                for (int i = 0; i < SA_DIM; i++)
                    result[i] = sa_output[i] + bias_ext[i] + residual_2_ext[i];
            end

            default: ;
        endcase
    end

endmodule
