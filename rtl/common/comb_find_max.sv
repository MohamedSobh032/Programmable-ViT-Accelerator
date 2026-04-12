module comb_find_max #(
    parameter int VECTOR_DIM = 49,
    parameter int DATA_WIDTH = 8
) (
    input  logic signed [DATA_WIDTH-1:0] in_data [VECTOR_DIM-1:0],
    input  logic                         mask    [VECTOR_DIM-1:0],
    output logic signed [DATA_WIDTH-1:0] out_max
);

    localparam int POW2_DIM = 1 << $clog2(VECTOR_DIM);
    
    // 1D Array for perfect binary tree avoiding rectangular waste
    // Root is at index 1.
    // Left child of node i is 2*i. Right child is 2*i+1.
    // Leaves are at indices POW2_DIM through 2*POW2_DIM - 1.
    logic signed [DATA_WIDTH-1:0] tree [2*POW2_DIM];
    localparam logic signed [DATA_WIDTH-1:0] MIN_VAL = {1'b1, {(DATA_WIDTH-1){1'b0}}};

    // Initialize leaves
    genvar j;
    generate
        for (j = 0; j < POW2_DIM; j++) begin : gen_leaves
            if (j < VECTOR_DIM) begin
                // Part-selects from a packed array are unsigned by default in SystemVerilog.
                // We MUST explicitly cast it to signed.
                assign tree[POW2_DIM + j] = mask[j] ? MIN_VAL : $signed(in_data[j]);
            end else begin
                assign tree[POW2_DIM + j] = MIN_VAL; // padded with minimum possible value
            end
        end
    endgenerate

    // Tree generation
    genvar i;
    generate
        for (i = POW2_DIM - 1; i > 0; i--) begin : gen_max
            assign tree[i] = (tree[2*i] > tree[2*i+1]) ? tree[2*i] : tree[2*i+1];
        end
    endgenerate

    assign out_max = tree[1];

endmodule
