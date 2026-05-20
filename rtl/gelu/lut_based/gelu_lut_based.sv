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
    localparam int BANK_SEL_BITS = (LOAD_ELEMS > 1) ? $clog2(LOAD_ELEMS) : 0;
    localparam int BANK_SEL_W = (BANK_SEL_BITS > 0) ? BANK_SEL_BITS : 1;
    localparam int ROW_ADDR_W = DATA_WIDTH - BANK_SEL_BITS;
    localparam int ROW_DEPTH = 1 << ROW_ADDR_W;
    localparam logic [DATA_WIDTH-1:0] ADDR_BIAS = {
        1'b1, {(DATA_WIDTH-1){1'b0}}
    };

`ifndef SYNTHESIS
    logic [DATA_WIDTH-1:0] rom_data [0:ROM_DEPTH-1];

    initial begin
        $readmemh(ROM_FILE, rom_data);
    end
`endif

    genvar lane_idx;
    genvar bank_idx;
    generate
        for (lane_idx = 0; lane_idx < VECTOR_SIZE; lane_idx = lane_idx + 1) begin : g_lane_lut
            logic [DATA_WIDTH-1:0] index;
            logic [BANK_SEL_W-1:0] read_bank;
            logic [ROW_ADDR_W-1:0] read_row;
            logic [DATA_WIDTH-1:0] bank_rd_data [0:LOAD_ELEMS-1];

            assign index = $unsigned(in_vector[lane_idx]) + ADDR_BIAS;
            assign read_row = index[DATA_WIDTH-1:BANK_SEL_BITS];

            if (BANK_SEL_BITS > 0) begin : g_read_bank_select
                assign read_bank = index[BANK_SEL_BITS-1:0];
            end else begin : g_single_bank_select
                assign read_bank = '0;
            end

            for (bank_idx = 0; bank_idx < LOAD_ELEMS; bank_idx = bank_idx + 1) begin : g_bank
                (* ram_style = "distributed" *)
                logic [DATA_WIDTH-1:0] bank_mem [0:ROW_DEPTH-1];

`ifndef SYNTHESIS
                initial begin
                    #0;
                    for (int row_idx = 0; row_idx < ROW_DEPTH; row_idx++) begin
                        if (((row_idx * LOAD_ELEMS) + bank_idx) < ROM_DEPTH)
                            bank_mem[row_idx] = rom_data[(row_idx * LOAD_ELEMS) + bank_idx];
                        else
                            bank_mem[row_idx] = '0;
                    end
                end
`else
                logic [DATA_WIDTH-1:0] bank_init_data [0:ROM_DEPTH-1];

                initial begin
                    $readmemh(ROM_FILE, bank_init_data);
                    for (int row_idx = 0; row_idx < ROW_DEPTH; row_idx++) begin
                        if (((row_idx * LOAD_ELEMS) + bank_idx) < ROM_DEPTH)
                            bank_mem[row_idx] = bank_init_data[(row_idx * LOAD_ELEMS) + bank_idx];
                        else
                            bank_mem[row_idx] = '0;
                    end
                end
`endif

                always @(posedge clk) begin
                    if (gelu_lut_wr_en && (int'(gelu_lut_wr_beat_idx) < ROW_DEPTH))
                        bank_mem[gelu_lut_wr_beat_idx[ROW_ADDR_W-1:0]] <= gelu_lut_wr_data[bank_idx * DATA_WIDTH +: DATA_WIDTH];
                end

                assign bank_rd_data[bank_idx] = bank_mem[read_row];
            end

            always_comb begin
                out_vector[lane_idx] = '0;
                for (int bank_sel = 0; bank_sel < LOAD_ELEMS; bank_sel++) begin
                    if (read_bank == BANK_SEL_W'(bank_sel))
                        out_vector[lane_idx] = $signed(bank_rd_data[bank_sel]);
                end
            end
        end
    endgenerate

endmodule