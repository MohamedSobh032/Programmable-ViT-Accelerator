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
    output logic                             softmax_stream_active_o
);

    localparam logic [2:0] NL_MODE_PASSTHROUGH = 3'd0;
    localparam logic [2:0] NL_MODE_LAYER_NORM  = 3'd1;
    localparam logic [2:0] NL_MODE_RELU        = 3'd2;
    localparam logic [2:0] NL_MODE_GELU        = 3'd3;
    localparam logic [2:0] NL_MODE_SOFTMAX     = 3'd4;
    localparam int SM_OUT_CHUNKS = (SM_VECTOR_DIM + SA_DIM - 1) / SA_DIM;
    localparam int SM_OUT_CHUNK_W = (SM_OUT_CHUNKS > 1) ? $clog2(SM_OUT_CHUNKS) : 1;
    localparam int SM_DIRECT_BANKS = (SM_VECTOR_DIM + SA_DIM - 1) / SA_DIM;
    localparam int SM_DIRECT_BANK_W = (SM_DIRECT_BANKS > 1) ? $clog2(SM_DIRECT_BANKS) : 1;
    localparam logic [SM_ROW_LEN_W-1:0] SM_LAST_COL =
        (SM_VECTOR_DIM > SA_DIM) ? SM_ROW_LEN_W'(SM_VECTOR_DIM - SA_DIM) : '0;

    typedef enum logic [2:0] {
        SOFTMAX_IDLE    = 3'd0,
        SOFTMAX_WAIT_ROW= 3'd1,
        SOFTMAX_LATCH   = 3'd2,
        SOFTMAX_CAPTURE = 3'd3,
        SOFTMAX_STREAM  = 3'd4
    } softmax_state_t;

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

    logic signed [DATA_WIDTH-1:0]    svb_dispatch_data [SM_VECTOR_DIM-1:0];
    logic [SM_ROW_LEN_W-1:0]         svb_count;
    logic                            svb_row_ready;
    logic                            softmax_consume;
    logic                            softmax_dispatch_ready;
    logic                            softmax_launch_row;
    logic                            am_row_valid_in;
    logic signed [DATA_WIDTH-1:0]    am_data_out [SM_VECTOR_DIM-1:0];
    logic [SM_VECTOR_DIM-1:0]        am_gating_mask;
    logic                            am_row_valid_out;
    logic [DATA_WIDTH-1:0]           sm_stream_buf [SM_VECTOR_DIM-1:0];
    logic signed [DATA_WIDTH-1:0]    sm_eval_data [SM_VECTOR_DIM-1:0];
    logic                            sm_eval_mask [SM_VECTOR_DIM-1:0];
    logic [DATA_WIDTH-1:0]           sm_out_unsigned [SM_VECTOR_DIM-1:0];
    logic                            sm_mask_in [SM_VECTOR_DIM-1:0];
    logic [SM_OUT_CHUNK_W-1:0]       sm_stream_chunk;
    logic                            sm_stream_active;
    logic                            softmax_last_chunk;
    softmax_state_t                  softmax_state_q;
    logic signed [DATA_WIDTH-1:0]    svb_direct_buf [SM_DIRECT_BANKS][SA_DIM][SM_VECTOR_DIM-1:0];
    logic                            svb_direct_row_ready [SM_DIRECT_BANKS][SA_DIM];
    logic [SM_ROW_LEN_W-1:0]         svb_direct_dispatch_row;
    logic [SM_DIRECT_BANK_W-1:0]     svb_direct_write_bank;
    logic [SM_DIRECT_BANK_W-1:0]     svb_direct_dispatch_bank;
    logic [$clog2(SA_DIM)-1:0]       svb_direct_write_slot;
    logic [$clog2(SA_DIM)-1:0]       svb_direct_dispatch_slot;

    assign pipe_is_passthrough = (nl_pipe_mode_q == NL_MODE_PASSTHROUGH);
    assign pipe_is_ln          = (nl_pipe_mode_q == NL_MODE_LAYER_NORM);
    assign pipe_is_relu        = (nl_pipe_mode_q == NL_MODE_RELU);
    assign pipe_is_gelu        = (nl_pipe_mode_q == NL_MODE_GELU);
    assign pipe_is_softmax     = (nl_pipe_mode_q == NL_MODE_SOFTMAX);

    assign unary_consume       = nl_pipe_valid_q && (pipe_is_passthrough || pipe_is_relu);
    assign gelu_consume        = nl_pipe_valid_q && pipe_is_gelu;
    assign ln_consume          = nl_pipe_valid_q && pipe_is_ln && ln_ready;
    assign softmax_consume     = nl_pipe_valid_q && pipe_is_softmax;
    assign nl_pipe_consume     = unary_consume || gelu_consume || ln_consume || softmax_consume;
    assign nl_pipe_ready       = !nl_pipe_valid_q || nl_pipe_consume;
    assign nl_pipe_accept      = ctrl_nl_valid && nl_pipe_ready;
    assign nl_busy             = !nl_pipe_ready;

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

    assign svb_direct_write_bank    = SM_DIRECT_BANK_W'(nl_pipe_row_q >> $clog2(SA_DIM));
    assign svb_direct_dispatch_bank = SM_DIRECT_BANK_W'(svb_direct_dispatch_row >> $clog2(SA_DIM));
    assign svb_direct_write_slot    = nl_pipe_row_q[$clog2(SA_DIM)-1:0];
    assign svb_direct_dispatch_slot = svb_direct_dispatch_row[$clog2(SA_DIM)-1:0];
    assign softmax_dispatch_ready   = (softmax_state_q == SOFTMAX_IDLE)
                                   && (svb_direct_dispatch_row < SM_ROW_LEN_W'(SM_VECTOR_DIM))
                                   && svb_direct_row_ready[svb_direct_dispatch_bank][svb_direct_dispatch_slot];
    assign svb_count          = svb_direct_dispatch_row;
    assign svb_row_ready      = softmax_dispatch_ready;
    assign softmax_launch_row = softmax_dispatch_ready;
    assign am_row_valid_in   = softmax_launch_row;
    assign softmax_last_chunk = (sm_stream_chunk == SM_OUT_CHUNK_W'(SM_OUT_CHUNKS - 1));
    assign sm_stream_active  = (softmax_state_q == SOFTMAX_STREAM);
    assign softmax_stream_active_o = sm_stream_active;

    always_comb begin
        for (int i = 0; i < SM_VECTOR_DIM; i++)
            svb_dispatch_data[i] = svb_direct_buf[svb_direct_dispatch_bank][svb_direct_dispatch_slot][i];
    end

    attnmask #(
        .VECTOR_SIZE   (SM_VECTOR_DIM),
        .DATA_WIDTH    (DATA_WIDTH),
        .WINDOW_SIZE_M (7),
        .SHIFT_SIZE_S  (3)
    ) u_attnmask (
        .clk              (clk),
        .rst_n            (rst_n),
        .start_mat        (ctrl_am_start_mat),
        .use_shift_win    (ctrl_am_use_shift_win),
        .is_last_row_win  (ctrl_am_is_last_row_win),
        .is_last_col_win  (ctrl_am_is_last_col_win),
        .row_valid_in     (am_row_valid_in),
        .data_in          (svb_dispatch_data),
        .data_out         (am_data_out),
        .gating_mask      (am_gating_mask),
        .row_valid_out    (am_row_valid_out)
    );

    always_comb begin
        for (int i = 0; i < SM_VECTOR_DIM; i++)
            sm_mask_in[i] = ~am_gating_mask[i];
    end

    softmax_top #(
        .VECTOR_DIM (SM_VECTOR_DIM),
        .DATA_WIDTH (DATA_WIDTH)
    ) u_softmax (
        .in_data           (sm_eval_data),
        .mask              (sm_eval_mask),
        .input_scale_m     (ctrl_softmax_input_scale_m),
        .input_scale_shift (ctrl_softmax_input_scale_shift),
        .out_data          (sm_out_unsigned)
    );

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            softmax_state_q       <= SOFTMAX_IDLE;
            svb_direct_dispatch_row <= '0;
            sm_stream_chunk       <= '0;
            for (int i = 0; i < SM_VECTOR_DIM; i++) begin
                sm_stream_buf[i] <= '0;
                sm_eval_data[i]  <= '0;
                sm_eval_mask[i]  <= 1'b1;
            end
            for (int bank = 0; bank < SM_DIRECT_BANKS; bank++) begin
                for (int row = 0; row < SA_DIM; row++) begin
                    svb_direct_row_ready[bank][row] <= 1'b0;
                end
            end
        end else if (ctrl_am_start_mat) begin
            softmax_state_q         <= SOFTMAX_IDLE;
            svb_direct_dispatch_row <= '0;
            sm_stream_chunk         <= '0;
            for (int i = 0; i < SM_VECTOR_DIM; i++) begin
                sm_stream_buf[i] <= '0;
                sm_eval_data[i]  <= '0;
                sm_eval_mask[i]  <= 1'b1;
            end
            for (int bank = 0; bank < SM_DIRECT_BANKS; bank++) begin
                for (int row = 0; row < SA_DIM; row++) begin
                    svb_direct_row_ready[bank][row] <= 1'b0;
                end
            end
        end else begin
            if (softmax_consume) begin
                for (int i = 0; i < SA_DIM; i++) begin
                    if ((int'(nl_pipe_col_q) + i) < SM_VECTOR_DIM)
                        svb_direct_buf[svb_direct_write_bank][svb_direct_write_slot][int'(nl_pipe_col_q) + i] <= nl_pipe_data_q[i];
                end

                if (nl_pipe_col_q >= SM_LAST_COL)
                    svb_direct_row_ready[svb_direct_write_bank][svb_direct_write_slot] <= 1'b1;
            end

            unique case (softmax_state_q)
                SOFTMAX_IDLE: begin
                    sm_stream_chunk <= '0;
                    if (softmax_launch_row) begin
                        softmax_state_q <= SOFTMAX_WAIT_ROW;
                        svb_direct_row_ready[svb_direct_dispatch_bank][svb_direct_dispatch_slot] <= 1'b0;
                        svb_direct_dispatch_row <= svb_direct_dispatch_row + SM_ROW_LEN_W'(1);
                    end
                end
                SOFTMAX_WAIT_ROW: begin
                    sm_stream_chunk <= '0;
                    if (am_row_valid_out)
                        softmax_state_q <= SOFTMAX_LATCH;
                end
                SOFTMAX_LATCH: begin
                    sm_stream_chunk <= '0;
                    for (int i = 0; i < SM_VECTOR_DIM; i++) begin
                        sm_eval_data[i] <= am_data_out[i];
                        sm_eval_mask[i] <= sm_mask_in[i];
                    end
                    softmax_state_q <= SOFTMAX_CAPTURE;
                end
                SOFTMAX_CAPTURE: begin
                    sm_stream_chunk <= '0;
                    for (int i = 0; i < SM_VECTOR_DIM; i++)
                        sm_stream_buf[i] <= sm_out_unsigned[i];
                    softmax_state_q <= SOFTMAX_STREAM;
                end
                SOFTMAX_STREAM: begin
                    if (softmax_last_chunk) begin
                        softmax_state_q <= SOFTMAX_IDLE;
                        sm_stream_chunk <= '0;
                    end else begin
                        sm_stream_chunk <= sm_stream_chunk + SM_OUT_CHUNK_W'(1);
                    end
                end
                default: begin
                    softmax_state_q <= SOFTMAX_IDLE;
                    sm_stream_chunk <= '0;
                end
            endcase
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
        end else if (sm_stream_active) begin
            nl_out_valid = 1'b1;
            for (int i = 0; i < SA_DIM; i++) begin
                automatic int sm_idx = int'(sm_stream_chunk) * SA_DIM + i;
                if (sm_idx < SM_VECTOR_DIM)
                    nl_out_data[i] = DATA_WIDTH'(sm_stream_buf[sm_idx]);
                else
                    nl_out_data[i] = '0;
            end
        end
    end

endmodule
