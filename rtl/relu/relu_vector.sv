// =============================================================================
// relu_vector
// =============================================================================
// VECTOR_SIZE-wide parallel ReLU.  Instantiates one base_relu per lane;
// there is no shared state so the entire array is purely combinational.
//
// Upstream: non_linear_block unary_consume path
// Downstream: non_linear_block pipeline output --> AB/OB write
// =============================================================================
module relu_vector #(
    parameter int DATA_WIDTH = 8,
    parameter int VECTOR_SIZE = 16
) (
    input  logic signed [DATA_WIDTH-1:0] data_in  [VECTOR_SIZE],
    output logic signed [DATA_WIDTH-1:0] data_out [VECTOR_SIZE]
);

    genvar i;
    generate
        for (i = 0; i < VECTOR_SIZE; i++) begin : gen_relu
            base_relu #(
                .DATA_WIDTH (DATA_WIDTH)
            ) u_base_relu (
                .data_in  (data_in[i]),
                .data_out (data_out[i])
            );
        end
    endgenerate

endmodule
