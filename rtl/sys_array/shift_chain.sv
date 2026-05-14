module shift_chain #(
    parameter int DATA_WIDTH,
    parameter int CHAIN_LEN
) (
    input logic                          clk,
    input logic                          rst_n,
    input logic                          clear,

    input logic signed [DATA_WIDTH-1:0]  data_in,
    input logic                          valid_in,

    output logic signed [DATA_WIDTH-1:0] data_out,
    output logic                         valid_out
);

generate
    if (CHAIN_LEN == 0) begin : passthrough
        assign data_out  = clear ? '0 : data_in;
        assign valid_out = clear ? 1'b0 : valid_in;

    end else begin : shift_chain
        (* shreg_extract = "yes" *) logic signed [DATA_WIDTH-1:0] shift_data [CHAIN_LEN-1:0];
        logic                         shift_valid[CHAIN_LEN-1:0];

        always_ff @(posedge clk or negedge rst_n) begin
            integer i;
            if (!rst_n) begin
                for (i = 0; i < CHAIN_LEN; i++) begin
                    shift_data[i]  <= '0;
                    shift_valid[i] <= 1'b0;
                end
            end else if (clear) begin
                for (i = 0; i < CHAIN_LEN; i++) begin
                    shift_valid[i] <= 1'b0;
                end
            end else begin
                shift_data[0]  <= data_in;
                shift_valid[0] <= valid_in;
                for (i = 1; i < CHAIN_LEN; i++) begin
                    shift_data[i]  <= shift_data[i-1];
                    shift_valid[i] <= shift_valid[i-1];
                end
            end
        end

        assign data_out  = shift_data[CHAIN_LEN-1];
        assign valid_out = shift_valid[CHAIN_LEN-1];
    end
endgenerate

endmodule
