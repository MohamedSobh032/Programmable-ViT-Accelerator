`timescale 1ns / 1ps

`ifdef SYNTHESIS
    `define GELU_ROM_FILE "gelu_lut.mem"
`else
    `define GELU_ROM_FILE "./rtl/gelu/lut_based/gelu_lut.mem"
`endif

module gelu_vector #(
    parameter int VECTOR_SIZE = 16,
    parameter int DATA_WIDTH  = 8,
    parameter int LOAD_BUS_W  = 64,
    parameter string ROM_FILE = `GELU_ROM_FILE
) (
    input  logic                        clk,
    input  logic                        rst_n,
    input  logic                        valid_in,
    input  logic                        gelu_lut_wr_en,
    input  logic [DATA_WIDTH-1:0]      gelu_lut_wr_beat_idx,
    input  logic [LOAD_BUS_W-1:0]      gelu_lut_wr_data,
    input  logic signed [DATA_WIDTH-1:0] data_in  [VECTOR_SIZE-1:0],
    output logic signed [DATA_WIDTH-1:0] data_out [VECTOR_SIZE-1:0],
    output logic                        valid_out
);

    logic signed [DATA_WIDTH-1:0] lut_out [VECTOR_SIZE-1:0];

    gelu_lut_based #(
        .DATA_WIDTH  (DATA_WIDTH),
        .VECTOR_SIZE (VECTOR_SIZE),
        .LOAD_BUS_W  (LOAD_BUS_W),
        .ROM_FILE    (ROM_FILE)
    ) u_gelu_lut_based (
        .clk                  (clk),
        .in_vector            (data_in),
        .gelu_lut_wr_en       (gelu_lut_wr_en),
        .gelu_lut_wr_beat_idx (gelu_lut_wr_beat_idx),
        .gelu_lut_wr_data     (gelu_lut_wr_data),
        .out_vector           (lut_out)
    );

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_out <= 1'b0;
            for (int i = 0; i < VECTOR_SIZE; i++) begin
                data_out[i] <= '0;
            end
        end else begin
            valid_out <= valid_in;
            for (int i = 0; i < VECTOR_SIZE; i++) begin
                data_out[i] <= lut_out[i];
            end
        end
    end

endmodule
