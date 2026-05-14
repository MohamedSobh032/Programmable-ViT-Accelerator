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

    logic signed [ACC_WIDTH-1:0] addend_a [SA_DIM];
    logic signed [ACC_WIDTH-1:0] addend_b [SA_DIM];

    always_comb begin
        for (int i = 0; i < SA_DIM; i++) begin
            addend_a[i] = '0;
            addend_b[i] = '0;

            unique case (mode)
                2'b01: begin
                    addend_a[i] = {{(ACC_WIDTH-BIAS_WIDTH){bias[i][BIAS_WIDTH-1]}}, bias[i]};
                end

                2'b10: begin
                    addend_a[i] = {{(ACC_WIDTH-RES_WIDTH){residual_1[i][RES_WIDTH-1]}}, residual_1[i]};
                end

                2'b11: begin
                    addend_a[i] = {{(ACC_WIDTH-BIAS_WIDTH){bias[i][BIAS_WIDTH-1]}}, bias[i]};
                    addend_b[i] = {{(ACC_WIDTH-RES_2_WIDTH){residual_2[i][RES_2_WIDTH-1]}}, residual_2[i]};
                end

                default: begin
                    addend_a[i] = '0;
                    addend_b[i] = '0;
                end
            endcase

            result[i] = sa_output[i] + addend_a[i] + addend_b[i];
        end
    end

endmodule
