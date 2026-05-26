module non_linear_block #(
    parameter int DATA_WIDTH      = 8,
    parameter int SA_DIM          = 16,
    parameter int GELU_LUT_LOAD_W = 64,
    parameter int LN_MAX_CHUNKS   = 96,
    parameter int LN_CHUNK_CNT_W  = $clog2(LN_MAX_CHUNKS + 1),
    parameter int SM_VECTOR_DIM   = 49,
    parameter int SM_ROW_LEN_W    = $clog2(SM_VECTOR_DIM + 1)
) (
    input  logic                             clk,
    input  logic                             rst_n,
    input  logic                             soft_reset,
    input  logic signed [DATA_WIDTH-1:0]     nl_src_data [SA_DIM],
    input  logic                             ctrl_nl_valid,
    input  logic [2:0]                       ctrl_nl_mode,
    input  logic                             ctrl_nl_direct,
    input  logic [SM_ROW_LEN_W-1:0]          ctrl_nl_row,
    input  logic [SM_ROW_LEN_W-1:0]          ctrl_nl_col,
    input  logic [LN_CHUNK_CNT_W-1:0]        ctrl_ln_num_chunks,
    input  logic signed [7:0]                ctrl_ln_z_x,
    input  logic signed [7:0]                ctrl_ln_z_y,
    input  logic        [4:0]                ctrl_ln_n_gamma,
    output logic [LN_CHUNK_CNT_W-1:0]        ln_param_rd_addr,
    input  logic signed [DATA_WIDTH-1:0]     ln_param_gamma [SA_DIM],
    input  logic signed [15:0]               ln_param_beta  [SA_DIM],
    input  logic                             gelu_lut_wr_en,
    input  logic [DATA_WIDTH-1:0]            gelu_lut_wr_beat_idx,
    input  logic [GELU_LUT_LOAD_W-1:0]       gelu_lut_wr_data,
    input  logic                             ctrl_am_start_mat,
    input  logic                             ctrl_am_use_shift_win,
    input  logic                             ctrl_am_is_last_row_win,
    input  logic                             ctrl_am_is_last_col_win,
    input  logic signed [31:0]               ctrl_softmax_input_scale_m,
    input  logic signed [7:0]                ctrl_softmax_input_scale_shift,
    output logic                             nl_busy,
    output logic                             nl_out_valid,
    output logic signed [DATA_WIDTH-1:0]     nl_out_data [SA_DIM],
    output logic                             softmax_stream_active_o,
    output logic                             softmax_out_valid_o,
    output logic [SM_ROW_LEN_W-1:0]          softmax_out_row_o,
    output logic [SM_ROW_LEN_W-1:0]          softmax_out_col_o
);

    localparam logic [2:0] NL_MODE_PASSTHROUGH = 3'd0;
    localparam logic [2:0] NL_MODE_LAYER_NORM  = 3'd1;
    localparam logic [2:0] NL_MODE_RELU        = 3'd2;
    localparam logic [2:0] NL_MODE_GELU        = 3'd3;
    localparam logic [2:0] NL_MODE_SOFTMAX     = 3'd4;
    localparam int SM_WINDOW_SIZE = 7;
    localparam int SM_SHIFT_SIZE  = 3;
    localparam int SM_SHIFT_BOUNDARY = SM_WINDOW_SIZE - SM_SHIFT_SIZE;
    localparam int SM_ROW_SHIFT_BASE = SM_WINDOW_SIZE * SM_SHIFT_BOUNDARY;

    logic signed [DATA_WIDTH-1:0]    nl_pipe_data_q [SA_DIM];
    logic                            nl_pipe_valid_q;
    logic [2:0]                      nl_pipe_mode_q;
    logic                            nl_pipe_direct_q;
    logic [SM_ROW_LEN_W-1:0]         nl_pipe_row_q;
    logic [SM_ROW_LEN_W-1:0]         nl_pipe_col_q;
    logic                            nl_pipe_query_row_shift_q;
    logic                            nl_pipe_query_col_shift_q;
    logic                            nl_pipe_ready;
    logic                            nl_pipe_accept;
    logic                            nl_pipe_consume;
    logic                            pipe_is_passthrough;
    logic                            pipe_is_ln;
    logic                            pipe_is_relu;
    logic                            pipe_is_gelu;
    logic                            pipe_is_softmax;

    logic                            unary_consume;
    logic                            unary_valid_q;
    logic                            unary_relu_q;
    logic signed [DATA_WIDTH-1:0]    unary_data_q [SA_DIM];
    logic signed [DATA_WIDTH-1:0]    relu_out [SA_DIM];

    logic                            gelu_consume;
    logic signed [DATA_WIDTH-1:0]    gelu_out [SA_DIM];
    logic                            gelu_valid;

    logic                            ln_consume;
    logic                            ln_ready;
    logic                            ln_valid_out;
    logic signed [DATA_WIDTH-1:0]    ln_out [SA_DIM];

    logic                            softmax_consume;
    logic                            softmax_chunk_ready;
    logic                            softmax_busy_window;
    logic                            softmax_matrix_done;
    logic                            softmax_out_valid;
    logic [SM_ROW_LEN_W-1:0]         softmax_out_row;
    logic [SM_ROW_LEN_W-1:0]         softmax_out_col;
    logic signed [DATA_WIDTH-1:0]    softmax_out_data [SA_DIM];
    logic                            softmax_use_shift_win_q;
    logic                            softmax_is_last_row_win_q;
    logic                            softmax_is_last_col_win_q;
    logic signed [31:0]              softmax_input_scale_m_q;
    logic signed [7:0]               softmax_input_scale_shift_q;

    function automatic logic softmax_query_row_shift_region(
        input logic [SM_ROW_LEN_W-1:0] token_idx
    );
        begin
            softmax_query_row_shift_region = (int'(token_idx) >= SM_ROW_SHIFT_BASE);
        end
    endfunction

    function automatic logic softmax_query_col_shift_region(
        input logic [SM_ROW_LEN_W-1:0] token_idx
    );
        begin
            softmax_query_col_shift_region = ((int'(token_idx) % SM_WINDOW_SIZE) >= SM_SHIFT_BOUNDARY);
        end
    endfunction

    assign pipe_is_passthrough = (nl_pipe_mode_q == NL_MODE_PASSTHROUGH);
    assign pipe_is_ln          = (nl_pipe_mode_q == NL_MODE_LAYER_NORM);
    assign pipe_is_relu        = (nl_pipe_mode_q == NL_MODE_RELU);
    assign pipe_is_gelu        = (nl_pipe_mode_q == NL_MODE_GELU);
    assign pipe_is_softmax     = (nl_pipe_mode_q == NL_MODE_SOFTMAX);

    assign unary_consume       = nl_pipe_valid_q && (pipe_is_passthrough || pipe_is_relu);
    assign gelu_consume        = nl_pipe_valid_q && pipe_is_gelu;
    assign ln_consume          = nl_pipe_valid_q && pipe_is_ln && ln_ready;

    assign softmax_consume           = nl_pipe_valid_q && pipe_is_softmax && softmax_chunk_ready;
    assign nl_pipe_consume           = unary_consume || gelu_consume || ln_consume || softmax_consume;
    assign nl_pipe_ready             = !nl_pipe_valid_q || nl_pipe_consume;
    assign nl_pipe_accept            = ctrl_nl_valid && !soft_reset && nl_pipe_ready;
    assign nl_busy                   = !soft_reset && (!nl_pipe_ready || softmax_busy_window);

    assign softmax_stream_active_o    = softmax_out_valid && !soft_reset;
    assign softmax_out_valid_o        = softmax_out_valid && !soft_reset;
    assign softmax_out_row_o          = softmax_out_row;
    assign softmax_out_col_o          = softmax_out_col;

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            nl_pipe_valid_q  <= 1'b0;
            nl_pipe_mode_q   <= NL_MODE_PASSTHROUGH;
            nl_pipe_direct_q <= 1'b0;
            nl_pipe_row_q    <= '0;
            nl_pipe_col_q    <= '0;
            nl_pipe_query_row_shift_q <= 1'b0;
            nl_pipe_query_col_shift_q <= 1'b0;
            for (int i = 0; i < SA_DIM; i++)
                nl_pipe_data_q[i] <= '0;
        end else if (nl_pipe_accept) begin
            nl_pipe_valid_q  <= 1'b1;
            nl_pipe_mode_q   <= ctrl_nl_mode;
            nl_pipe_direct_q <= ctrl_nl_direct;
            nl_pipe_row_q    <= ctrl_nl_row;
            nl_pipe_col_q    <= ctrl_nl_col;
            nl_pipe_query_row_shift_q <= softmax_query_row_shift_region(ctrl_nl_row);
            nl_pipe_query_col_shift_q <= softmax_query_col_shift_region(ctrl_nl_row);
            for (int i = 0; i < SA_DIM; i++)
                nl_pipe_data_q[i] <= nl_src_data[i];
        end else if (nl_pipe_consume) begin
            nl_pipe_valid_q <= 1'b0;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            softmax_use_shift_win_q     <= 1'b0;
            softmax_is_last_row_win_q   <= 1'b0;
            softmax_is_last_col_win_q   <= 1'b0;
            softmax_input_scale_m_q     <= '0;
            softmax_input_scale_shift_q <= '0;
        end else if (ctrl_am_start_mat) begin
            softmax_use_shift_win_q     <= ctrl_am_use_shift_win;
            softmax_is_last_row_win_q   <= ctrl_am_is_last_row_win;
            softmax_is_last_col_win_q   <= ctrl_am_is_last_col_win;
            softmax_input_scale_m_q     <= ctrl_softmax_input_scale_m;
            softmax_input_scale_shift_q <= ctrl_softmax_input_scale_shift;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            unary_valid_q <= 1'b0;
            unary_relu_q  <= 1'b0;
            for (int i = 0; i < SA_DIM; i++)
                unary_data_q[i] <= '0;
        end else begin
            unary_valid_q <= unary_consume;
            if (unary_consume) begin
                unary_relu_q <= pipe_is_relu;
                for (int i = 0; i < SA_DIM; i++)
                    unary_data_q[i] <= nl_pipe_data_q[i];
            end
        end
    end

    relu_vector #(
        .VECTOR_SIZE (SA_DIM),
        .DATA_WIDTH  (DATA_WIDTH)
    ) u_relu (
        .data_in   (unary_data_q),
        .data_out  (relu_out)
    );

    gelu_vector #(
        .VECTOR_SIZE (SA_DIM),
        .DATA_WIDTH  (DATA_WIDTH),
        .LOAD_BUS_W  (GELU_LUT_LOAD_W)
    ) u_gelu (
        .clk                  (clk),
        .rst_n                (rst_n),
        .valid_in             (gelu_consume),
        .gelu_lut_wr_en       (gelu_lut_wr_en),
        .gelu_lut_wr_beat_idx (gelu_lut_wr_beat_idx),
        .gelu_lut_wr_data     (gelu_lut_wr_data),
        .data_in              (nl_pipe_data_q),
        .data_out             (gelu_out),
        .valid_out            (gelu_valid)
    );

    layer_norm #(
        .DATA_W      (DATA_WIDTH),
        .CHUNK_SIZE  (SA_DIM),
        .MAX_CHUNKS  (LN_MAX_CHUNKS),
        .CHUNK_CNT_W (LN_CHUNK_CNT_W)
    ) u_ln (
        .clk             (clk),
        .rst_n           (rst_n),
        .num_chunks      (ctrl_ln_num_chunks),
        .cfg_z_x         (ctrl_ln_z_x),
        .cfg_z_y         (ctrl_ln_z_y),
        .cfg_n_gamma     (ctrl_ln_n_gamma),
        .chunk_valid     (ln_consume),
        .ready           (ln_ready),
        .chunk_in        (nl_pipe_data_q),
        .valid_out       (ln_valid_out),
        .data_out        (ln_out),
        .param_rd_addr   (ln_param_rd_addr),
        .param_gamma     (ln_param_gamma),
        .param_beta      (ln_param_beta)
    );

    softmax_chunked_engine #(
        .DATA_WIDTH    (DATA_WIDTH),
        .SA_DIM        (SA_DIM),
        .VECTOR_DIM    (SM_VECTOR_DIM),
        .ROW_LEN_W     (SM_ROW_LEN_W),
        .WINDOW_SIZE_M (SM_WINDOW_SIZE),
        .SHIFT_SIZE_S  (SM_SHIFT_SIZE)
    ) u_softmax_engine (
        .clk                  (clk),
        .rst_n                (rst_n),
        .start_mat_i          (ctrl_am_start_mat),
        .use_shift_win_i      (softmax_use_shift_win_q),
        .is_last_row_win_i    (softmax_is_last_row_win_q),
        .is_last_col_win_i    (softmax_is_last_col_win_q),
        .query_row_shift_i    (nl_pipe_query_row_shift_q),
        .query_col_shift_i    (nl_pipe_query_col_shift_q),
        .chunk_valid_i        (softmax_consume),
        .chunk_row_i          (nl_pipe_row_q),
        .chunk_col_i          (nl_pipe_col_q),
        .chunk_data_i         (nl_pipe_data_q),
        .input_scale_m_i      (softmax_input_scale_m_q),
        .input_scale_shift_i  (softmax_input_scale_shift_q),
        .chunk_ready_o        (softmax_chunk_ready),
        .busy_window_o        (softmax_busy_window),
        .matrix_done_o        (softmax_matrix_done),
        .out_valid_o          (softmax_out_valid),
        .out_row_o            (softmax_out_row),
        .out_col_o            (softmax_out_col),
        .out_data_o           (softmax_out_data)
    );

    always_comb begin
        nl_out_valid = 1'b0;
        for (int i = 0; i < SA_DIM; i++)
            nl_out_data[i] = '0;

        if (soft_reset) begin
            nl_out_valid = 1'b0;
        end else if (unary_valid_q) begin
            nl_out_valid = 1'b1;
            for (int i = 0; i < SA_DIM; i++) begin
                if (unary_relu_q)
                    nl_out_data[i] = relu_out[i];
                else
                    nl_out_data[i] = unary_data_q[i];
            end
        end else if (ln_valid_out) begin
            nl_out_valid = 1'b1;
            for (int i = 0; i < SA_DIM; i++)
                nl_out_data[i] = ln_out[i];
        end else if (gelu_valid) begin
            nl_out_valid = 1'b1;
            for (int i = 0; i < SA_DIM; i++)
                nl_out_data[i] = gelu_out[i];
        end else if (softmax_out_valid) begin
            nl_out_valid = 1'b1;
            for (int i = 0; i < SA_DIM; i++)
                nl_out_data[i] = softmax_out_data[i];
        end
    end

endmodule