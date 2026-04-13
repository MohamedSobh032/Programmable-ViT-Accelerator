// =============================================================================
// Module  : i_gelu_vector
// =============================================================================
// Parallel I-BERT GELU activation for VECTOR_SIZE elements.
//
// Pure activation unit — no requantization.
// All instances share the same runtime constants (q_scale, q_b, q_upper)
// which are loaded once per layer by the Control Unit.
//
// Input:  VECTOR_SIZE x INT32 (from two_way_adder)
// Output: VECTOR_SIZE x INT32 (GELU-activated, same scale as input)
// Latency: 3 cycles (fully pipelined)
// =============================================================================

module i_gelu_vector #(
    parameter int VECTOR_SIZE = 16,
    parameter int DATA_W      = 32
) (
    input  logic                        clk,
    input  logic                        rst_n,

    // Runtime constants (shared by all lanes)
    input  logic signed [15:0]          q_scale,
    input  logic signed [15:0]          q_b,
    input  logic signed [15:0]          q_upper,

    // Datapath
    input  logic                        valid_in,
    input  logic signed [DATA_W-1:0]    data_in  [VECTOR_SIZE],
    output logic signed [DATA_W-1:0]    data_out [VECTOR_SIZE],
    output logic                        valid_out
);

    logic [VECTOR_SIZE-1:0] valid_per_lane;

    genvar i;
    generate
        for (i = 0; i < VECTOR_SIZE; i++) begin : gen_gelu
            i_gelu #(
                .DATA_W (DATA_W)
            ) u_gelu (
                .clk       (clk),
                .rst_n     (rst_n),
                .q_scale   (q_scale),
                .q_b       (q_b),
                .q_upper   (q_upper),
                .valid_i   (valid_in),
                .q_in      (data_in[i]),
                .q_out     (data_out[i]),
                .valid_o   (valid_per_lane[i])
            );
        end
    endgenerate

    assign valid_out = valid_per_lane[0];

endmodule
