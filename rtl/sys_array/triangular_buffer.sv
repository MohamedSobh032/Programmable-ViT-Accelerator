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