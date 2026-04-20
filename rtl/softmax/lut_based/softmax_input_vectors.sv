module softmax_input_vectors #(
    parameter int VECTOR_DIM = 64,
    parameter int DATA_WIDTH = 8
) (
    input  logic signed [DATA_WIDTH-1:0] in_data  [VECTOR_DIM-1:0],
    input  logic                         mask     [VECTOR_DIM-1:0],
    output logic signed [DATA_WIDTH-1:0] out_data [VECTOR_DIM-1:0]
);

    logic signed [DATA_WIDTH-1:0] out_max;

    comb_find_max #(
        .VECTOR_DIM(VECTOR_DIM),
        .DATA_WIDTH(DATA_WIDTH)
    ) i_comb_find_max (
        .in_data(in_data),
        .mask(mask),
        .out_max(out_max)
    );

    subtract_signed_vector #(
        .DATA_WIDTH(DATA_WIDTH),
        .VECTOR_SIZE(VECTOR_DIM)
    ) i_subtract_signed_vector (
        .a(in_data),
        .b(out_max),
        .diff(out_data)
    );

endmodule
