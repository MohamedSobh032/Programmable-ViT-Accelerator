module comb_find_max #(
    parameter int VECTOR_DIM = 49,
    parameter int DATA_WIDTH = 8
) (
    input  logic                          clk,
    input  logic                          rst_n,
    input  logic                          valid_in,
    input  logic signed [DATA_WIDTH-1:0] in_data [VECTOR_DIM-1:0],
    input  logic                         mask    [VECTOR_DIM-1:0],
    output logic                         valid_out,
    output logic signed [DATA_WIDTH-1:0] out_max
);

    localparam int POW2_DIM = 1 << $clog2(VECTOR_DIM);
    localparam int LEVELS = $clog2(POW2_DIM);

    logic signed [DATA_WIDTH-1:0] level_q [0:LEVELS][0:POW2_DIM-1];
    logic                         valid_q [0:LEVELS];
    localparam logic signed [DATA_WIDTH-1:0] MIN_VAL = {1'b1, {(DATA_WIDTH-1){1'b0}}};

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int level = 0; level <= LEVELS; level++) begin
                valid_q[level] <= 1'b0;
                for (int node = 0; node < POW2_DIM; node++)
                    level_q[level][node] <= MIN_VAL;
            end
        end else begin
            valid_q[0] <= valid_in;
            for (int node = 0; node < POW2_DIM; node++) begin
                if (node < VECTOR_DIM)
                    level_q[0][node] <= mask[node] ? MIN_VAL : $signed(in_data[node]);
                else
                    level_q[0][node] <= MIN_VAL;
            end

            for (int level = 1; level <= LEVELS; level++) begin
                valid_q[level] <= valid_q[level-1];
                for (int node = 0; node < (POW2_DIM >> level); node++) begin
                    level_q[level][node] <= (level_q[level-1][2*node] > level_q[level-1][2*node+1])
                                           ? level_q[level-1][2*node]
                                           : level_q[level-1][2*node+1];
                end
            end
        end
    end

    assign valid_out = valid_q[LEVELS];
    assign out_max   = level_q[LEVELS][0];

endmodule
