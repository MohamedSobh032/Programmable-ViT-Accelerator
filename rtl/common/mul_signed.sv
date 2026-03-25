module mul_signed #(
    parameter int DATA_WIDTH = 8,
    parameter int OUT_WIDTH = DATA_WIDTH + DATA_WIDTH
) (
    input  logic signed [DATA_WIDTH-1:0] a,
    input  logic signed [DATA_WIDTH-1:0] b,
    output logic signed [OUT_WIDTH-1:0]  p
);

    assign p = a * b;

endmodule
