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
    output logic                         row_ready_valid_o,
    output logic [ROW_LEN_W-1:0]         row_ready_row_o,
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

    logic signed [DATA_WIDTH-1:0] row_data_q [VECTOR_DIM-1:0];
    logic                         row_pass_q [VECTOR_DIM-1:0];
    logic signed [DATA_WIDTH-1:0] row_max_q;
    logic                         row_active_q;
    logic                         row_full_q;
    logic [ROW_LEN_W-1:0]         active_row_q;
    logic [ROW_LEN_W-1:0]         expected_col_q;

    function automatic logic last_col(
        input logic [ROW_LEN_W-1:0] col
    );
        begin
            last_col = (col >= LAST_COL);
        end
    endfunction

    function automatic logic [ROW_LEN_W-1:0] next_col(
        input logic [ROW_LEN_W-1:0] col
    );
        begin
            if (last_col(col))
                next_col = '0;
            else
                next_col = col + ROW_LEN_W'(SA_DIM);
        end
    endfunction

    assign capture_ready_o = !row_full_q
                          && ((!row_active_q && (capture_col_i == '0))
                           || (row_active_q && (capture_row_i == active_row_q)
                                           && (capture_col_i == expected_col_q)));
    assign read_row_max_o  = (row_active_q && (read_row_i == active_row_q)) ? row_max_q : MIN_VAL;
    assign row_ready_valid_o = row_active_q && row_full_q;
    assign row_ready_row_o   = row_ready_valid_o ? active_row_q : '0;

    genvar read_lane;
    generate
        for (read_lane = 0; read_lane < SA_DIM; read_lane = read_lane + 1) begin : g_read_lane
            always_comb begin
                read_data_o[read_lane] = '0;
                read_pass_o[read_lane] = 1'b0;

                if (row_active_q && (read_row_i == active_row_q)) begin
                    for (int chunk = 0; chunk < COL_CHUNKS; chunk++) begin
                        automatic int lane_idx;

                        lane_idx = (chunk * SA_DIM) + read_lane;
                        if ((read_col_i == ROW_LEN_W'(chunk * SA_DIM)) && (lane_idx < VECTOR_DIM)) begin
                            read_data_o[read_lane] = row_data_q[lane_idx];
                            read_pass_o[read_lane] = row_pass_q[lane_idx];
                        end
                    end
                end
            end
        end
    endgenerate

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            row_active_q   <= 1'b0;
            row_full_q     <= 1'b0;
            active_row_q   <= '0;
            expected_col_q <= '0;
            row_max_q      <= MIN_VAL;
            for (int idx = 0; idx < VECTOR_DIM; idx++) begin
                row_data_q[idx] <= '0;
                row_pass_q[idx] <= 1'b0;
            end
        end else if (clear_i) begin
            row_active_q   <= 1'b0;
            row_full_q     <= 1'b0;
            active_row_q   <= '0;
            expected_col_q <= '0;
            row_max_q      <= MIN_VAL;
            for (int idx = 0; idx < VECTOR_DIM; idx++) begin
                row_data_q[idx] <= '0;
                row_pass_q[idx] <= 1'b0;
            end
        end else begin
            if (release_valid_i && row_active_q && (release_row_i == active_row_q)) begin
                row_active_q   <= 1'b0;
                row_full_q     <= 1'b0;
                active_row_q   <= '0;
                expected_col_q <= '0;
                row_max_q      <= MIN_VAL;
            end

            if (capture_valid_i && capture_ready_o) begin
                automatic logic signed [DATA_WIDTH-1:0] next_row_max;

                next_row_max = row_active_q ? row_max_q : MIN_VAL;
                if (capture_chunk_max_i > next_row_max)
                    next_row_max = capture_chunk_max_i;

                row_active_q   <= 1'b1;
                active_row_q   <= capture_row_i;
                expected_col_q <= next_col(capture_col_i);

                for (int i = 0; i < SA_DIM; i++) begin
                    automatic int lane_idx;

                    lane_idx = int'(capture_col_i) + i;
                    if (lane_idx < VECTOR_DIM) begin
                        row_data_q[lane_idx] <= capture_data_i[i];
                        row_pass_q[lane_idx] <= capture_pass_i[i];
                    end
                end

                row_max_q <= next_row_max;
                if (last_col(capture_col_i))
                    row_full_q <= 1'b1;
            end
        end
    end

endmodule