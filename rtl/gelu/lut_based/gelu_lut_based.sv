`timescale 1ns / 1ps

`ifdef SYNTHESIS
    `define GELU_ROM_FILE "gelu_lut.mem"
`else
    `define GELU_ROM_FILE "./rtl/gelu/lut_based/gelu_lut.mem"
`endif

module gelu_lut_based #(
    parameter int DATA_WIDTH  = 8,
    parameter int VECTOR_SIZE = 16,
    parameter int LOAD_BUS_W  = 64,
    parameter string ROM_FILE = `GELU_ROM_FILE
) (
    input  logic                        clk,
    input  logic signed [DATA_WIDTH-1:0] in_vector  [VECTOR_SIZE-1:0],
    input  logic                        gelu_lut_wr_en,
    input  logic [DATA_WIDTH-1:0]      gelu_lut_wr_beat_idx,
    input  logic [LOAD_BUS_W-1:0]      gelu_lut_wr_data,
    output logic signed [DATA_WIDTH-1:0] out_vector [VECTOR_SIZE-1:0]
);

    localparam int ROM_DEPTH = 1 << DATA_WIDTH;
    localparam int LOAD_ELEMS = LOAD_BUS_W / DATA_WIDTH;
    localparam logic [DATA_WIDTH-1:0] ADDR_BIAS = {
        1'b1, {(DATA_WIDTH-1){1'b0}}
    };

    // One shared distributed LUT image fans out across all vector lanes.
    (* ram_style = "distributed" *)
    logic [DATA_WIDTH-1:0] rom_data [0:ROM_DEPTH-1];

    initial begin
        $readmemh(ROM_FILE, rom_data);
    end

    always_ff @(posedge clk) begin
        if (gelu_lut_wr_en) begin
            automatic int base_idx;

            base_idx = int'(gelu_lut_wr_beat_idx) * LOAD_ELEMS;
            for (int lane = 0; lane < LOAD_ELEMS; lane++) begin
                if ((base_idx + lane) < ROM_DEPTH)
                    rom_data[base_idx + lane] <= gelu_lut_wr_data[lane * DATA_WIDTH +: DATA_WIDTH];
            end
        end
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