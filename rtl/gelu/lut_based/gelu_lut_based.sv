`timescale 1ns / 1ps

`ifdef SYNTHESIS
    `define GELU_ROM_FILE "gelu_lut.mem"
`else
    `define GELU_ROM_FILE "./rtl/gelu/lut_based/gelu_lut.mem"
`endif

module gelu_lut_based #(
    parameter int DATA_WIDTH  = 8,
    parameter int VECTOR_SIZE = 16,
    parameter string ROM_FILE = `GELU_ROM_FILE
) (
    input  logic signed [DATA_WIDTH-1:0] in_vector  [VECTOR_SIZE-1:0],
    output logic signed [DATA_WIDTH-1:0] out_vector [VECTOR_SIZE-1:0]
);

    localparam int ROM_DEPTH = 1 << DATA_WIDTH;
    localparam logic [DATA_WIDTH-1:0] ADDR_BIAS = {
        1'b1, {(DATA_WIDTH-1){1'b0}}
    };

    // One shared ROM image fans out across all vector lanes.
    (* rom_style = "distributed" *)
    logic [DATA_WIDTH-1:0] rom_data [0:ROM_DEPTH-1];

    initial begin
        $readmemh(ROM_FILE, rom_data);
    end

    genvar i;
    generate
        for (i = 0; i < VECTOR_SIZE; i = i + 1) begin : g_parallel_gelu
            logic [DATA_WIDTH-1:0] index;

            // Bias signed INT8 input into the ROM address space [0, 255].
            assign index = $unsigned(in_vector[i]) + ADDR_BIAS;
            assign out_vector[i] = $signed(rom_data[index]);
        end
    endgenerate

endmodule