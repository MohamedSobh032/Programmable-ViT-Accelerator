module softmax_chunk_mask_stage #(
    parameter int DATA_WIDTH = 8,
    parameter int SA_DIM = 16,
    parameter int VECTOR_DIM = 49,
    parameter int ROW_LEN_W = $clog2(VECTOR_DIM + 1),
    parameter int WINDOW_SIZE_M = 7,
    parameter int SHIFT_SIZE_S = 3,
    parameter logic signed [DATA_WIDTH-1:0] MIN_VAL = {1'b1, {(DATA_WIDTH-1){1'b0}}}
) (
    input  logic                         use_shift_win_i,
    input  logic                         is_last_row_win_i,
    input  logic                         is_last_col_win_i,
    input  logic                         query_row_shift_i,
    input  logic                         query_col_shift_i,
    input  logic [ROW_LEN_W-1:0]         col_i,
    input  logic signed [DATA_WIDTH-1:0] data_i [SA_DIM],
    output logic signed [DATA_WIDTH-1:0] data_o [SA_DIM],
    output logic                         pass_o [SA_DIM],
    output logic signed [DATA_WIDTH-1:0] chunk_max_o
);

    localparam int MAX_TREE_LEVELS = $clog2(SA_DIM);
    localparam int MAX_TREE_SIZE   = 1 << MAX_TREE_LEVELS;

    logic lane_active [SA_DIM];
    logic signed [DATA_WIDTH-1:0] max_tree [0:MAX_TREE_LEVELS][0:MAX_TREE_SIZE-1];

    always_comb begin
        for (int i = 0; i < SA_DIM; i++) begin
            automatic int lane_idx;

            lane_idx = int'(col_i) + i;
            lane_active[i] = (lane_idx < VECTOR_DIM);
        end
    end

    attnmask_chunk #(
        .VECTOR_SIZE   (SA_DIM),
        .DATA_WIDTH    (DATA_WIDTH),
        .INDEX_WIDTH   (ROW_LEN_W),
        .WINDOW_SIZE_M (WINDOW_SIZE_M),
        .SHIFT_SIZE_S  (SHIFT_SIZE_S),
        .MIN_VAL       (MIN_VAL)
    ) u_attnmask_chunk (
        .use_shift_win  (use_shift_win_i),
        .is_last_row_win(is_last_row_win_i),
        .is_last_col_win(is_last_col_win_i),
        .query_row_shift_i(query_row_shift_i),
        .query_col_shift_i(query_col_shift_i),
        .col_base_i     (col_i),
        .lane_active_i  (lane_active),
        .data_in        (data_i),
        .data_out       (data_o),
        .pass_mask_o    (pass_o)
    );

    always_comb begin
        for (int i = 0; i < MAX_TREE_SIZE; i++) begin
            if ((i < SA_DIM) && pass_o[i])
                max_tree[0][i] = data_o[i];
            else
                max_tree[0][i] = MIN_VAL;
        end

        for (int level = 0; level < MAX_TREE_LEVELS; level++) begin
            for (int i = 0; i < MAX_TREE_SIZE; i++) begin
                if (i < (MAX_TREE_SIZE >> (level + 1))) begin
                    if (max_tree[level][2*i] > max_tree[level][2*i + 1])
                        max_tree[level + 1][i] = max_tree[level][2*i];
                    else
                        max_tree[level + 1][i] = max_tree[level][2*i + 1];
                end else begin
                    max_tree[level + 1][i] = MIN_VAL;
                end
            end
        end

        chunk_max_o = max_tree[MAX_TREE_LEVELS][0];
    end

endmodule