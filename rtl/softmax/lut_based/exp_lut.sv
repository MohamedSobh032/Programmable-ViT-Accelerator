module exp_lut #(
    parameter int DATA_WIDTH  = 8,
    parameter int ADDR_WIDTH  = 6, // quantization boundary (e.g., 3 bits for 8 entries)
    parameter int VECTOR_SIZE = 49,
    parameter string ROM_FILE = "exp_lut.mem"
) (
    input  logic [DATA_WIDTH-1:0] in_vector  [VECTOR_SIZE-1:0],
    output logic [DATA_WIDTH-1:0] out_vector [VECTOR_SIZE-1:0]
);

    localparam int ROM_DEPTH = 1 << ADDR_WIDTH;
    
    // Distributed RAM forced for combinational LUT mapping
    (* rom_style = "distributed" *) 
    logic [DATA_WIDTH-1:0] rom_data [0:ROM_DEPTH-1];

    // Load the pre-computed exponential values
    initial begin
        $readmemh(ROM_FILE, rom_data);
    end

    // Parallel combinational mapping across the entire vector
    genvar i;
    generate
        for (i = 0; i < VECTOR_SIZE; i = i + 1) begin : g_parallel_lookup
            logic [ADDR_WIDTH-1:0] index;
            
            // Extract the Most Significant Bits (MSBs) to serve as the LUT index
            assign index = in_vector[i][DATA_WIDTH-1 : DATA_WIDTH-ADDR_WIDTH];
            
            // Fetch the approximated exponential value
            assign out_vector[i] = rom_data[index];
        end
    endgenerate

endmodule
