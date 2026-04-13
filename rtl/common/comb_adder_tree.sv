module comb_adder_tree #(
    parameter int VECTOR_DIM = 49,
    parameter int DATA_WIDTH = 8,
    parameter int OUT_WIDTH = DATA_WIDTH + $clog2(VECTOR_DIM)
) (
    input  logic signed [DATA_WIDTH-1:0] in_data [VECTOR_DIM-1:0],
    input  logic                         mask    [VECTOR_DIM-1:0],
    output logic signed [OUT_WIDTH-1:0]  out_sum
);

    // Calculate depth of the tree
    localparam int LEVELS = $clog2(VECTOR_DIM);

    // We use a generate block to create unique widths for each level
    // to minimize LUT usage. 
    // Level 0: DATA_WIDTH
    // Level 1: DATA_WIDTH + 1 ... and so on.
    
    // We define a series of arrays to hold the intermediate sums.
    // The number of elements halves (roughly) at each level.
    
    generate
        // Level 0: The masked input data
        logic signed [OUT_WIDTH-1:0] level_data [LEVELS+1][VECTOR_DIM]; 
        
        for (genvar i = 0; i < VECTOR_DIM; i++) begin : init_level
            assign level_data[0][i] = mask[i] ? '0 : $signed(in_data[i]);
        end

        // Build the tree levels
        for (genvar l = 0; l < LEVELS; l++) begin : tree_levels
            localparam int NUM_INPUTS = (l == 0) ? VECTOR_DIM : ( (VECTOR_DIM + (1 << l) - 1) >> l );
            localparam int NUM_OUTPUTS = (NUM_INPUTS + 1) / 2;
            
            // This array holds the sums for the NEXT level safely bounded at OUT_WIDTH
            logic signed [OUT_WIDTH-1 : 0] next_level_data [NUM_OUTPUTS-1:0];

            for (genvar j = 0; j < NUM_INPUTS / 2; j++) begin : adders
                assign next_level_data[j] = level_data[l][2*j] + level_data[l][2*j+1];
            end

            // Handle the "Odd Man Out" if the number of inputs at this level is odd
            if (NUM_INPUTS % 2 != 0) begin : odd_handler
                assign next_level_data[NUM_OUTPUTS-1] = level_data[l][NUM_INPUTS-1];
            end

            // Pass to the next level seamlessly
            for (genvar k = 0; k < NUM_OUTPUTS; k++) begin : pass_up
                assign level_data[l+1][k] = next_level_data[k];
            end
        end
        
        assign out_sum = level_data[LEVELS][0];
    endgenerate

endmodule
