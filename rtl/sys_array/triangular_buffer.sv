// =============================================================================
// triangular_buffer
// =============================================================================
// Skew network that staggers a TRIANGULAR_DIM-wide input vector so that data
// element [i] arrives at the systolic PE grid exactly i cycles after element
// [0].  This implements the classic "diagonal wavefront" feed pattern required
// for correct outer-product accumulation across a square array of PEs.
//
// Structural composition: one shift_chain per lane, where lane i has a depth
// of exactly i registers.  Lane 0 is a passthrough (CHAIN_LEN=0).
//
// Both A (row feed) and B (column feed) paths use their own triangular_buffer
// instance inside systolic_array_core.  DATA_WIDTH is widened by 2 bits for
// the A path to carry the tile_last flag alongside the data sample.
//
// Upstream: systolic_array_core
// Downstream: systolic_array_grid (PE boundary inputs)
// =============================================================================
module triangular_buffer #(
    parameter int DATA_WIDTH,
    parameter int TRIANGULAR_DIM
) (
    input logic                          clk,
    input logic                          rst_n,
    input logic                          clear,
    input logic signed [DATA_WIDTH-1:0]  data_in[TRIANGULAR_DIM],
    input logic [TRIANGULAR_DIM-1:0]     valid_in,
    output logic signed [DATA_WIDTH-1:0] data_out[TRIANGULAR_DIM],
    output logic [TRIANGULAR_DIM-1:0]    valid_out
);
    generate
        for (genvar i = 0; i < TRIANGULAR_DIM; i++) begin : GEN_TRIANGULAR_BUFFER
            shift_chain #(
                .DATA_WIDTH (DATA_WIDTH),
                .CHAIN_LEN  (i)
            ) shift_chain_inst (
                .clk       (clk),
                .rst_n     (rst_n),
                .clear     (clear),
                .data_in   (data_in[i]),
                .valid_in  (valid_in[i]),
                .data_out  (data_out[i]),
                .valid_out (valid_out[i])
            );
        end
    endgenerate

endmodule