module softmax_chunked_engine #(
    parameter int DATA_WIDTH = 8,
    parameter int SA_DIM = 16,
    parameter int VECTOR_DIM = 49,
    parameter int ROW_LEN_W = $clog2(VECTOR_DIM + 1),
    parameter int WINDOW_SIZE_M = 7,
    parameter int SHIFT_SIZE_S = 3,
    parameter int EXP_ADDR_WIDTH = 6,
    parameter int SIGMA_ADDR1_WIDTH = 6,
    parameter int SIGMA_ADDR2_WIDTH = 8,
    parameter int SUM_WIDTH = DATA_WIDTH + $clog2(VECTOR_DIM) + 1,
    parameter string EXP_ROM_FILE = "./rtl/softmax/lut_based/exp_lut.mem",
    parameter string SIGMA_ROM_FILE = "./rtl/softmax/lut_based/sigma_lut.mem"
) (
    input  logic                             clk,
    input  logic                             rst_n,
    input  logic                             start_mat_i,
    input  logic                             use_shift_win_i,
    input  logic                             is_last_row_win_i,
    input  logic                             is_last_col_win_i,
    input  logic                             chunk_valid_i,
    input  logic [ROW_LEN_W-1:0]             chunk_row_i,
    input  logic [ROW_LEN_W-1:0]             chunk_col_i,
    input  logic signed [DATA_WIDTH-1:0]     chunk_data_i [SA_DIM],
    input  logic signed [31:0]               input_scale_m_i,
    input  logic signed [7:0]                input_scale_shift_i,
    output logic                             chunk_ready_o,
    output logic                             busy_window_o,
    output logic                             matrix_done_o,
    output logic                             out_valid_o,
    output logic [ROW_LEN_W-1:0]             out_row_o,
    output logic [ROW_LEN_W-1:0]             out_col_o,
    output logic signed [DATA_WIDTH-1:0]     out_data_o [SA_DIM]
);

    localparam int DRAINED_ROW_COUNT_W = $clog2(VECTOR_DIM + 1);
    localparam logic signed [DATA_WIDTH-1:0] MIN_VAL = {1'b1, {(DATA_WIDTH-1){1'b0}}};

    logic signed [DATA_WIDTH-1:0] masked_chunk_data [SA_DIM];
    logic                         masked_chunk_pass [SA_DIM];
    logic signed [DATA_WIDTH-1:0] masked_chunk_max;
    logic                         capture_fire;

    logic                         row_ready [VECTOR_DIM-1:0];
    logic signed [DATA_WIDTH-1:0] context_data [SA_DIM];
    logic                         context_pass [SA_DIM];
    logic signed [DATA_WIDTH-1:0] context_row_max;
    logic [ROW_LEN_W-1:0]         context_read_row;
    logic [ROW_LEN_W-1:0]         context_read_col;

    logic                         launch_valid;
    logic [ROW_LEN_W-1:0]         launch_row;
    logic                         datapath_busy;
    logic                         datapath_done;
    logic [ROW_LEN_W-1:0]         datapath_context_row;
    logic [ROW_LEN_W-1:0]         datapath_context_col;
    logic [DRAINED_ROW_COUNT_W-1:0] drained_row_count_q;
    logic                         any_row_ready;

    assign capture_fire = chunk_valid_i && chunk_ready_o;
    assign context_read_row = datapath_busy ? datapath_context_row : launch_row;
    assign context_read_col = datapath_context_col;

    always_comb begin
        any_row_ready = 1'b0;
        for (int row = 0; row < VECTOR_DIM; row++) begin
            any_row_ready = any_row_ready || row_ready[row];
        end
    end

    assign busy_window_o = datapath_busy || launch_valid || any_row_ready;

    softmax_chunk_mask_stage #(
        .DATA_WIDTH    (DATA_WIDTH),
        .SA_DIM        (SA_DIM),
        .VECTOR_DIM    (VECTOR_DIM),
        .ROW_LEN_W     (ROW_LEN_W),
        .WINDOW_SIZE_M (WINDOW_SIZE_M),
        .SHIFT_SIZE_S  (SHIFT_SIZE_S),
        .MIN_VAL       (MIN_VAL)
    ) u_chunk_mask_stage (
        .use_shift_win_i  (use_shift_win_i),
        .is_last_row_win_i(is_last_row_win_i),
        .is_last_col_win_i(is_last_col_win_i),
        .row_i            (chunk_row_i),
        .col_i            (chunk_col_i),
        .data_i           (chunk_data_i),
        .data_o           (masked_chunk_data),
        .pass_o           (masked_chunk_pass),
        .chunk_max_o      (masked_chunk_max)
    );

    softmax_row_context_store #(
        .DATA_WIDTH (DATA_WIDTH),
        .SA_DIM     (SA_DIM),
        .VECTOR_DIM (VECTOR_DIM),
        .ROW_LEN_W  (ROW_LEN_W),
        .MIN_VAL    (MIN_VAL)
    ) u_row_context_store (
        .clk              (clk),
        .rst_n            (rst_n),
        .clear_i          (start_mat_i),
        .capture_valid_i  (capture_fire),
        .capture_row_i    (chunk_row_i),
        .capture_col_i    (chunk_col_i),
        .capture_data_i   (masked_chunk_data),
        .capture_pass_i   (masked_chunk_pass),
        .capture_chunk_max_i(masked_chunk_max),
        .capture_ready_o  (chunk_ready_o),
        .row_ready_o      (row_ready),
        .read_row_i       (context_read_row),
        .read_col_i       (context_read_col),
        .read_data_o      (context_data),
        .read_pass_o      (context_pass),
        .read_row_max_o   (context_row_max),
        .release_valid_i  (datapath_done),
        .release_row_i    (out_row_o)
    );

    softmax_row_scheduler #(
        .VECTOR_DIM (VECTOR_DIM),
        .ROW_LEN_W  (ROW_LEN_W)
    ) u_row_scheduler (
        .row_ready_i   (row_ready),
        .engine_busy_i (datapath_busy),
        .launch_valid_o(launch_valid),
        .launch_row_o  (launch_row)
    );

    softmax_chunk_datapath #(
        .DATA_WIDTH        (DATA_WIDTH),
        .SA_DIM            (SA_DIM),
        .VECTOR_DIM        (VECTOR_DIM),
        .ROW_LEN_W         (ROW_LEN_W),
        .EXP_ADDR_WIDTH    (EXP_ADDR_WIDTH),
        .SIGMA_ADDR1_WIDTH (SIGMA_ADDR1_WIDTH),
        .SIGMA_ADDR2_WIDTH (SIGMA_ADDR2_WIDTH),
        .SUM_WIDTH         (SUM_WIDTH),
        .EXP_ROM_FILE      (EXP_ROM_FILE),
        .SIGMA_ROM_FILE    (SIGMA_ROM_FILE)
    ) u_chunk_datapath (
        .clk                (clk),
        .rst_n              (rst_n),
        .start_i            (launch_valid),
        .start_row_i        (launch_row),
        .start_row_max_i    (context_row_max),
        .context_data_i     (context_data),
        .context_pass_i     (context_pass),
        .input_scale_m_i    (input_scale_m_i),
        .input_scale_shift_i(input_scale_shift_i),
        .context_row_o      (datapath_context_row),
        .context_col_o      (datapath_context_col),
        .busy_o             (datapath_busy),
        .done_o             (datapath_done),
        .out_valid_o        (out_valid_o),
        .out_row_o          (out_row_o),
        .out_col_o          (out_col_o),
        .out_data_o         (out_data_o)
    );

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            drained_row_count_q <= '0;
            matrix_done_o       <= 1'b0;
        end else if (start_mat_i) begin
            drained_row_count_q <= '0;
            matrix_done_o       <= 1'b0;
        end else begin
            matrix_done_o <= 1'b0;
            if (datapath_done) begin
                if (drained_row_count_q == DRAINED_ROW_COUNT_W'(VECTOR_DIM - 1)) begin
                    drained_row_count_q <= '0;
                    matrix_done_o       <= 1'b1;
                end else begin
                    drained_row_count_q <= drained_row_count_q + 1'b1;
                end
            end
        end
    end

endmodule
