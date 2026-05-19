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
    localparam int SM_CTX_COUNT  = SM_VECTOR_DIM;
    localparam int SM_WINDOW_SIZE = 7;
    localparam int SM_SHIFT_SIZE  = 3;
    localparam logic [SM_ROW_LEN_W-1:0] SM_LAST_COL =
        (SM_VECTOR_DIM > SA_DIM) ? SM_ROW_LEN_W'(SM_VECTOR_DIM - SA_DIM) : '0;

    logic signed [DATA_WIDTH-1:0]    nl_pipe_data_q [SA_DIM];
    logic                            nl_pipe_valid_q;
    logic [2:0]                      nl_pipe_mode_q;
    logic                            nl_pipe_direct_q;
    logic [SM_ROW_LEN_W-1:0]         nl_pipe_row_q;
    logic [SM_ROW_LEN_W-1:0]         nl_pipe_col_q;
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

    logic signed [DATA_WIDTH-1:0]    sm_ctx_data_q [SM_CTX_COUNT-1:0][SM_VECTOR_DIM-1:0];
    logic                            sm_ctx_mask_q [SM_CTX_COUNT-1:0][SM_VECTOR_DIM-1:0];
    logic                            sm_ctx_ready_q [SM_CTX_COUNT-1:0];
    logic [SM_ROW_LEN_W-1:0]         sm_capture_row_q;
    logic [SM_ROW_LEN_W-1:0]         sm_eval_row_q;
    logic [SM_ROW_LEN_W-1:0]         sm_stream_buf_q;
    logic [SM_ROW_LEN_W-1:0]         sm_stream_col_q;
    logic                            sm_eval_pending_q;
    logic                            sm_stream_active_q;
    logic                            sm_eval_launch;
    logic                            sm_eval_valid_out;

    logic                            softmax_consume;
    logic                            softmax_can_accept_chunk;
    logic                            softmax_capture_last_chunk;
    logic                            softmax_stream_last_chunk;
    logic                            sm_launch_valid;
    logic [SM_ROW_LEN_W-1:0]         sm_launch_buf;

    logic                            sm_capture_prev_ready;
    logic                            sm_lane_active [SA_DIM];
    logic signed [DATA_WIDTH-1:0]    sm_masked_chunk_data [SA_DIM];
    logic                            sm_masked_chunk_pass [SA_DIM];
    logic                            sm_capture_lane_valid [SA_DIM];
    logic                            sm_capture_lane_mask [SA_DIM];
    logic signed [DATA_WIDTH-1:0]    sm_capture_lane_data [SA_DIM];
    logic signed [DATA_WIDTH-1:0]    sm_eval_data [SM_VECTOR_DIM];
    logic                            sm_eval_mask [SM_VECTOR_DIM];
    logic [DATA_WIDTH-1:0]           sm_out_unsigned [SM_VECTOR_DIM];

    assign pipe_is_passthrough = (nl_pipe_mode_q == NL_MODE_PASSTHROUGH);
    assign pipe_is_ln          = (nl_pipe_mode_q == NL_MODE_LAYER_NORM);
    assign pipe_is_relu        = (nl_pipe_mode_q == NL_MODE_RELU);
    assign pipe_is_gelu        = (nl_pipe_mode_q == NL_MODE_GELU);
    assign pipe_is_softmax     = (nl_pipe_mode_q == NL_MODE_SOFTMAX);

    assign unary_consume       = nl_pipe_valid_q && (pipe_is_passthrough || pipe_is_relu);
    assign gelu_consume        = nl_pipe_valid_q && pipe_is_gelu;
    assign ln_consume          = nl_pipe_valid_q && pipe_is_ln && ln_ready;

    assign sm_capture_row_q          = nl_pipe_row_q;
    assign sm_capture_prev_ready     = sm_ctx_ready_q[sm_capture_row_q];
    assign softmax_can_accept_chunk  = !sm_capture_prev_ready;
    assign softmax_consume           = nl_pipe_valid_q && pipe_is_softmax && softmax_can_accept_chunk;
    assign nl_pipe_consume           = unary_consume || gelu_consume || ln_consume || softmax_consume;
    assign nl_pipe_ready             = !nl_pipe_valid_q || nl_pipe_consume;
    assign nl_pipe_accept            = ctrl_nl_valid && nl_pipe_ready;
    assign nl_busy                   = !nl_pipe_ready;

    assign softmax_capture_last_chunk = (nl_pipe_col_q >= SM_LAST_COL);
    assign softmax_stream_last_chunk  = (sm_stream_col_q >= SM_LAST_COL);
    assign sm_eval_launch             = !sm_eval_pending_q && sm_launch_valid;
    assign softmax_stream_active_o    = sm_eval_pending_q;
    assign softmax_out_valid_o        = sm_stream_active_q;
    assign softmax_out_row_o          = sm_stream_buf_q;
    assign softmax_out_col_o          = sm_stream_col_q;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            nl_pipe_valid_q  <= 1'b0;
            nl_pipe_mode_q   <= NL_MODE_PASSTHROUGH;
            nl_pipe_direct_q <= 1'b0;
            nl_pipe_row_q    <= '0;
            nl_pipe_col_q    <= '0;
            for (int i = 0; i < SA_DIM; i++)
                nl_pipe_data_q[i] <= '0;
        end else if (nl_pipe_accept) begin
            nl_pipe_valid_q  <= 1'b1;
            nl_pipe_mode_q   <= ctrl_nl_mode;
            nl_pipe_direct_q <= ctrl_nl_direct;
            nl_pipe_row_q    <= ctrl_nl_row;
            nl_pipe_col_q    <= ctrl_nl_col;
            for (int i = 0; i < SA_DIM; i++)
                nl_pipe_data_q[i] <= nl_src_data[i];
        end else if (nl_pipe_consume) begin
            nl_pipe_valid_q <= 1'b0;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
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

    always_comb begin
        for (int i = 0; i < SM_VECTOR_DIM; i++) begin
            sm_eval_data[i] = sm_ctx_data_q[sm_eval_row_q][i];
            sm_eval_mask[i] = sm_ctx_mask_q[sm_eval_row_q][i];
        end
    end

    softmax_top #(
        .VECTOR_DIM (SM_VECTOR_DIM),
        .DATA_WIDTH (DATA_WIDTH)
    ) u_softmax (
        .clk               (clk),
        .rst_n             (rst_n),
        .valid_in          (sm_eval_launch),
        .in_data           (sm_eval_data),
        .mask              (sm_eval_mask),
        .input_scale_m     (ctrl_softmax_input_scale_m),
        .input_scale_shift (ctrl_softmax_input_scale_shift),
        .valid_out         (sm_eval_valid_out),
        .out_data          (sm_out_unsigned)
    );

    always_comb begin
        for (int i = 0; i < SA_DIM; i++) begin
            automatic int lane_idx;

            lane_idx = int'(nl_pipe_col_q) + i;
            sm_lane_active[i] = (lane_idx < SM_VECTOR_DIM);
        end
    end

    attnmask_chunk #(
        .VECTOR_SIZE   (SA_DIM),
        .DATA_WIDTH    (DATA_WIDTH),
        .INDEX_WIDTH   (SM_ROW_LEN_W),
        .WINDOW_SIZE_M (SM_WINDOW_SIZE),
        .SHIFT_SIZE_S  (SM_SHIFT_SIZE)
    ) u_attnmask_chunk (
        .use_shift_win  (ctrl_am_use_shift_win),
        .is_last_row_win(ctrl_am_is_last_row_win),
        .is_last_col_win(ctrl_am_is_last_col_win),
        .row_idx_i      (nl_pipe_row_q),
        .col_base_i     (nl_pipe_col_q),
        .lane_active_i  (sm_lane_active),
        .data_in        (nl_pipe_data_q),
        .data_out       (sm_masked_chunk_data),
        .pass_mask_o    (sm_masked_chunk_pass)
    );

    always_comb begin
        for (int i = 0; i < SA_DIM; i++) begin
            sm_capture_lane_valid[i] = sm_masked_chunk_pass[i];
            sm_capture_lane_mask[i] = !sm_masked_chunk_pass[i];
            sm_capture_lane_data[i] = sm_masked_chunk_data[i];
        end
    end

    always_comb begin
        sm_launch_valid = 1'b0;
        sm_launch_buf = '0;
        for (int row = 0; row < SM_CTX_COUNT; row++) begin
            if (!sm_launch_valid && sm_ctx_ready_q[row]) begin
                sm_launch_valid = 1'b1;
                sm_launch_buf = SM_ROW_LEN_W'(row);
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sm_eval_row_q      <= '0;
            sm_stream_buf_q    <= '0;
            sm_stream_col_q    <= '0;
            sm_eval_pending_q  <= 1'b0;
            sm_stream_active_q <= 1'b0;
            for (int ctx = 0; ctx < SM_CTX_COUNT; ctx++) begin
                sm_ctx_ready_q[ctx] <= 1'b0;
                for (int idx = 0; idx < SM_VECTOR_DIM; idx++) begin
                    sm_ctx_data_q[ctx][idx] <= '0;
                    sm_ctx_mask_q[ctx][idx] <= 1'b1;
                end
            end
        end else if (ctrl_am_start_mat) begin
            sm_eval_row_q      <= '0;
            sm_stream_buf_q    <= '0;
            sm_stream_col_q    <= '0;
            sm_eval_pending_q  <= 1'b0;
            sm_stream_active_q <= 1'b0;
            for (int ctx = 0; ctx < SM_CTX_COUNT; ctx++) begin
                sm_ctx_ready_q[ctx] <= 1'b0;
                for (int idx = 0; idx < SM_VECTOR_DIM; idx++) begin
                    sm_ctx_data_q[ctx][idx] <= '0;
                    sm_ctx_mask_q[ctx][idx] <= 1'b1;
                end
            end
        end else begin
            if (softmax_consume) begin
                for (int i = 0; i < SA_DIM; i++) begin
                    automatic int lane_idx;

                    lane_idx = int'(nl_pipe_col_q) + i;
                    if (lane_idx < SM_VECTOR_DIM) begin
                        sm_ctx_data_q[sm_capture_row_q][lane_idx] <= sm_capture_lane_data[i];
                        sm_ctx_mask_q[sm_capture_row_q][lane_idx] <= !sm_capture_lane_valid[i];
                    end
                end

                if (softmax_capture_last_chunk)
                    sm_ctx_ready_q[sm_capture_row_q] <= 1'b1;
            end

            if (!sm_eval_pending_q) begin
                if (sm_launch_valid) begin
                    sm_eval_pending_q <= 1'b1;
                    sm_eval_row_q <= sm_launch_buf;
                end
            end else if (!sm_stream_active_q) begin
                if (sm_eval_valid_out) begin
                    sm_stream_active_q <= 1'b1;
                    sm_stream_buf_q <= sm_eval_row_q;
                    sm_stream_col_q <= '0;
                end
            end else if (softmax_stream_last_chunk) begin
                sm_eval_pending_q <= 1'b0;
                sm_stream_active_q <= 1'b0;
                sm_stream_col_q <= '0;
                sm_ctx_ready_q[sm_stream_buf_q] <= 1'b0;
            end else begin
                sm_stream_col_q <= sm_stream_col_q + SM_ROW_LEN_W'(SA_DIM);
            end
        end
    end

    always_comb begin
        nl_out_valid = 1'b0;
        for (int i = 0; i < SA_DIM; i++)
            nl_out_data[i] = '0;

        if (unary_valid_q) begin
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
        end else if (sm_stream_active_q) begin
            nl_out_valid = 1'b1;
            for (int i = 0; i < SA_DIM; i++) begin
                automatic int stream_idx;

                stream_idx = int'(sm_stream_col_q) + i;
                if ((stream_idx < SM_VECTOR_DIM) && !sm_ctx_mask_q[sm_stream_buf_q][stream_idx])
                    nl_out_data[i] = DATA_WIDTH'(sm_out_unsigned[stream_idx]);
                else
                    nl_out_data[i] = '0;
            end
        end
    end

endmodule