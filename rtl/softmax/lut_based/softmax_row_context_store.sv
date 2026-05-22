module softmax_row_context_store #(
    parameter int DATA_WIDTH = 8,
    parameter int SA_DIM = 16,
    parameter int VECTOR_DIM = 49,
    parameter int ROW_LEN_W = $clog2(VECTOR_DIM + 1),
    parameter logic signed [DATA_WIDTH-1:0] MIN_VAL = {1'b1, {(DATA_WIDTH-1){1'b0}}}
) (
    input  logic                         clk,
    input  logic                         rst_n,
    input  logic                         clear_i,
    input  logic                         capture_valid_i,
    input  logic [ROW_LEN_W-1:0]         capture_row_i,
    input  logic [ROW_LEN_W-1:0]         capture_col_i,
    input  logic signed [DATA_WIDTH-1:0] capture_data_i [SA_DIM],
    input  logic                         capture_pass_i [SA_DIM],
    input  logic signed [DATA_WIDTH-1:0] capture_chunk_max_i,
    output logic                         capture_ready_o,
    output logic                         row_ready_o [VECTOR_DIM-1:0],
    input  logic [ROW_LEN_W-1:0]         read_row_i,
    input  logic [ROW_LEN_W-1:0]         read_col_i,
    output logic signed [DATA_WIDTH-1:0] read_data_o [SA_DIM],
    output logic                         read_pass_o [SA_DIM],
    output logic signed [DATA_WIDTH-1:0] read_row_max_o,
    input  logic                         release_valid_i,
    input  logic [ROW_LEN_W-1:0]         release_row_i
);

    localparam logic [ROW_LEN_W-1:0] LAST_COL =
        (VECTOR_DIM > SA_DIM) ? ROW_LEN_W'(VECTOR_DIM - SA_DIM) : '0;
    localparam int COL_CHUNKS = (VECTOR_DIM + SA_DIM - 1) / SA_DIM;
    localparam int COL_CHUNK_W = (COL_CHUNKS <= 1) ? 1 : $clog2(COL_CHUNKS);

    logic signed [DATA_WIDTH-1:0] row_data_q [VECTOR_DIM-1:0][COL_CHUNKS-1:0][SA_DIM-1:0];
    logic                         row_pass_q [VECTOR_DIM-1:0][COL_CHUNKS-1:0][SA_DIM-1:0];
    logic signed [DATA_WIDTH-1:0] row_max_q  [VECTOR_DIM-1:0];
    logic [COL_CHUNK_W-1:0]       read_chunk_idx;
    logic [COL_CHUNK_W-1:0]       capture_chunk_idx;

    function automatic logic [COL_CHUNK_W-1:0] col_chunk_index(
        input logic [ROW_LEN_W-1:0] col
    );
        begin
            col_chunk_index = '0;
            for (int chunk = 0; chunk < COL_CHUNKS; chunk++) begin
                if ((int'(col) >= (chunk * SA_DIM)) &&
                    (int'(col) < ((chunk + 1) * SA_DIM))) begin
                    col_chunk_index = COL_CHUNK_W'(chunk);
                end
            end
        end
    endfunction

    assign capture_ready_o = !row_ready_o[capture_row_i];
    assign read_row_max_o  = row_max_q[read_row_i];
    assign read_chunk_idx = col_chunk_index(read_col_i);
    assign capture_chunk_idx = col_chunk_index(capture_col_i);

    always_comb begin
        for (int i = 0; i < SA_DIM; i++) begin
            automatic int lane_idx;

            lane_idx = int'(read_col_i) + i;
            if (lane_idx < VECTOR_DIM) begin
                read_data_o[i] = row_data_q[read_row_i][read_chunk_idx][i];
                read_pass_o[i] = row_pass_q[read_row_i][read_chunk_idx][i];
            end else begin
                read_data_o[i] = '0;
                read_pass_o[i] = 1'b0;
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            for (int row = 0; row < VECTOR_DIM; row++) begin
                row_ready_o[row] <= 1'b0;
                row_max_q[row]   <= MIN_VAL;
            end
        end else if (clear_i) begin
            for (int row = 0; row < VECTOR_DIM; row++) begin
                row_ready_o[row] <= 1'b0;
                row_max_q[row]   <= MIN_VAL;
            end
        end else begin
            if (release_valid_i) begin
                row_ready_o[release_row_i] <= 1'b0;
                row_max_q[release_row_i]   <= MIN_VAL;
            end

            if (capture_valid_i && capture_ready_o) begin
                automatic logic signed [DATA_WIDTH-1:0] next_row_max;

                next_row_max = row_max_q[capture_row_i];
                if (capture_chunk_max_i > next_row_max)
                    next_row_max = capture_chunk_max_i;

                for (int i = 0; i < SA_DIM; i++) begin
                    automatic int lane_idx;

                    lane_idx = int'(capture_col_i) + i;
                    if (lane_idx < VECTOR_DIM) begin
                        row_data_q[capture_row_i][capture_chunk_idx][i] <= capture_data_i[i];
                        row_pass_q[capture_row_i][capture_chunk_idx][i] <= capture_pass_i[i];
                    end
                end

                row_max_q[capture_row_i] <= next_row_max;
                if (capture_col_i >= LAST_COL)
                    row_ready_o[capture_row_i] <= 1'b1;
            end
        end
    end

endmodule