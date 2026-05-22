module softmax_row_scheduler #(
    parameter int VECTOR_DIM = 49,
    parameter int ROW_LEN_W = $clog2(VECTOR_DIM + 1)
) (
    input  logic                 row_ready_i [VECTOR_DIM-1:0],
    input  logic                 engine_busy_i,
    output logic                 launch_valid_o,
    output logic [ROW_LEN_W-1:0] launch_row_o
);

    localparam int READY_TREE_LEVELS = $clog2(VECTOR_DIM);
    localparam int READY_TREE_SIZE   = 1 << READY_TREE_LEVELS;

    logic                 ready_tree [0:READY_TREE_LEVELS][0:READY_TREE_SIZE-1];
    logic [ROW_LEN_W-1:0] row_tree   [0:READY_TREE_LEVELS][0:READY_TREE_SIZE-1];

    always_comb begin
        for (int row = 0; row < READY_TREE_SIZE; row++) begin
            if (row < VECTOR_DIM) begin
                ready_tree[0][row] = row_ready_i[row];
                row_tree[0][row]   = ROW_LEN_W'(row);
            end else begin
                ready_tree[0][row] = 1'b0;
                row_tree[0][row]   = '0;
            end
        end

        for (int level = 0; level < READY_TREE_LEVELS; level++) begin
            for (int row = 0; row < READY_TREE_SIZE; row++) begin
                if (row < (READY_TREE_SIZE >> (level + 1))) begin
                    ready_tree[level + 1][row] = ready_tree[level][2*row] || ready_tree[level][2*row + 1];
                    if (ready_tree[level][2*row])
                        row_tree[level + 1][row] = row_tree[level][2*row];
                    else
                        row_tree[level + 1][row] = row_tree[level][2*row + 1];
                end else begin
                    ready_tree[level + 1][row] = 1'b0;
                    row_tree[level + 1][row]   = '0;
                end
            end
        end

        launch_valid_o = !engine_busy_i && ready_tree[READY_TREE_LEVELS][0];
        launch_row_o   = launch_valid_o ? row_tree[READY_TREE_LEVELS][0] : '0;
    end

endmodule