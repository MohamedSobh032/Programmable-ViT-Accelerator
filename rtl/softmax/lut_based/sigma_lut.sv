`timescale 1ns / 1ps

// =============================================================================
// sigma_lut
// =============================================================================
// Combinational 2D LUT that implements the final softmax normalisation:
//   out_i = exp_i / sum(exp_j)
// approximated as a joint lookup over {MSBs(exp_i), MSBs(sum)}.
//
// Address formation (2D --> 1D ROM):
//   addr = {idx_sum[ADDR2_WIDTH-1:0], idx_element[ADDR1_WIDTH-1:0]}
//   where idx_sum = MSBs of sum_in, idx_element = MSBs of in_vector[i].
//   Default: ADDR1_WIDTH=4, ADDR2_WIDTH=6 --> 10-bit address, 1024 entries.
//
// The sum index is shared across all VECTOR_SIZE lanes (one MSB extraction).
// The element index is per-lane.
//
// ROM contents loaded from sigma_lut.mem.
// (* rom_style = "distributed" *) - combinational, zero latency.
//
// Upstream: softmax_chunked_engine SM_DRAIN state
// Downstream: softmax_chunked_engine final INT8 probability output
// =============================================================================
module sigma_lut #(
    parameter int DATA_WIDTH  = 8,
    parameter int SUM_WIDTH   = 16,
    parameter int ADDR1_WIDTH = 4,  // MSB slice for the 1st index (e.g., e^x_i)
    parameter int ADDR2_WIDTH = 6,  // MSB slice for the 2nd index (e.g., \Sigma e^x_j)
    parameter int VECTOR_SIZE = 49,
    parameter string ROM_FILE = "sigma_lut.mem"
) (
    input  logic [DATA_WIDTH-1:0] in_vector [VECTOR_SIZE-1:0],
    input  logic [SUM_WIDTH-1:0]  sum_in,
    output logic [DATA_WIDTH-1:0] out_vector [VECTOR_SIZE-1:0]
);

    // The ROM depth is 2^(ADDR1_WIDTH + ADDR2_WIDTH)
    // 4 bits + 6 bits = 10 bits = 1024 entries, mapping perfectly to LUTs
    localparam int ROM_DEPTH = 1 << (ADDR1_WIDTH + ADDR2_WIDTH);

    // Distributed RAM forced for fully combinational mapping
    (* rom_style = "distributed" *) 
    logic [DATA_WIDTH-1:0] rom_data [0:ROM_DEPTH-1];

    initial begin
`ifdef SYNTHESIS
        $readmemh(ROM_FILE, rom_data);
`else
        int rom_fd;
        rom_fd = $fopen(ROM_FILE, "r");
        if (rom_fd != 0) begin
            $fclose(rom_fd);
            $readmemh(ROM_FILE, rom_data);
        end else begin
            $readmemh("rtl/softmax/lut_based/sigma_lut.mem", rom_data);
        end
`endif
    end

    // Extract the 2nd index (MSBs of the sum) once, as it is shared across all 49 lanes
    logic [ADDR2_WIDTH-1:0] idx_sum;
    assign idx_sum = sum_in[SUM_WIDTH-1 : SUM_WIDTH-ADDR2_WIDTH];

    genvar i;
    generate
        for (i = 0; i < VECTOR_SIZE; i = i + 1) begin : g_parallel_sigma
            logic [ADDR1_WIDTH-1:0] idx_element;
            logic [(ADDR1_WIDTH + ADDR2_WIDTH)-1:0] rom_address;
            
            // Extract the 1st index (MSBs of the individual element)
            assign idx_element = in_vector[i][DATA_WIDTH-1 : DATA_WIDTH-ADDR1_WIDTH];
            
            // Concatenate the sum index and element index to map the 2D lookup into a 1D address
            assign rom_address = {idx_sum, idx_element};
            
            // Fetch the final approximated softmax value
            assign out_vector[i] = rom_data[rom_address];
        end
    endgenerate

endmodule