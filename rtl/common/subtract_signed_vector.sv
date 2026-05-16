module subtract_signed_vector #(
    parameter int DATA_WIDTH = 8,
    parameter int VECTOR_SIZE = 4
) (
    input  logic signed [DATA_WIDTH-1:0] a    [VECTOR_SIZE-1:0],
    input  logic signed [DATA_WIDTH-1:0] b,
    output logic signed [DATA_WIDTH-1:0] diff [VECTOR_SIZE-1:0]
);

    genvar i;
    generate
        for (i = 0; i < VECTOR_SIZE; i++) begin : subtract_loop
            assign diff[i] = $signed(a[i]) - $signed(b);
        end
    endgenerate

endmodule;
