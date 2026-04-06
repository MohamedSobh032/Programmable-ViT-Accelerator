module base_relu #(
    parameter int DATA_WIDTH = 8
) (
    input  logic signed [DATA_WIDTH-1:0] data_in,
    output logic signed [DATA_WIDTH-1:0] data_out
);

    always_comb begin
        // simple mux
        if (data_in[DATA_WIDTH-1] == 1'b1) begin
            data_out = '0;
        end else begin
            data_out = data_in;
        end
    end

endmodule
