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

    genvar i;
    generate
        for (i = 0; i < VECTOR_DIM; i++) begin : gen_subtract_max
            assign out_data[i] = $signed(in_data[i]) - $signed(out_max);
        end
    endgenerate

endmodule
