import pc_datapath_pkg::*;

// =============================================================================
// non_linear_block
// =============================================================================
// Post-GEMM activation dispatcher for the ViA² processing_core.
// Receives SA_DIM-wide INT8 streams from the systolic array epilogue or the
// feature map input buffer, routes them through the appropriate non-linear
// activation unit, and emits a tagged output stream for AB writeback.
//
// Supported operations (nl_op_e):
//   NL_OP_PASS       - passthrough (no activation, used for P_PROJ result flow)
//   NL_OP_LAYER_NORM - I-BERT C2 layer normalization (layer_norm module)
//   NL_OP_RELU       - element-wise ReLU (relu_vector)
//   NL_OP_GELU       - LUT-based GELU (gelu_vector)
//   NL_OP_SOFTMAX    - chunked INT8 softmax (softmax_chunked_engine)
//
// Input sources:
//   post_data  - SA epilogue stream (P_QKV/P_MLP phases)
//   fmib_data  - FMIB row read (P_NORM1 phase, feeds layer_norm)
//   ob_data    - OB row read (P_S softmax scores)
//   nl_direct  - when 1, selects ob_data; when 0, selects post_data or fmib_data
//
// Pipeline arbitration:
//   ReLU and GELU share a 1-cycle unary pipeline.
//   Layer norm is a multi-cycle FSM (state machine inside layer_norm).
//   Softmax is a 3-state chunked engine with busy_window / matrix_done handshake.
//   The NLB asserts nl_busy whenever any operation is in progress.
//
// Output:
//   nl_out_valid / nl_out_meta / nl_out_data - consumed by processing_core
//   to write the result back to the Activation Buffer at (meta.row, meta.col).
//
// Upstream: processing_core (nl_in_valid, nl_op, post/fmib/ob_data)
// Downstream: processing_core (nl_out --> AB write port)
// =============================================================================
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

    // Non-linear configurations
    input  softmax_cfg_t                     softmax_cfg,
    input  layer_norm_cfg_t                  layer_norm_cfg,

    // Non-linear operation interface
    input  logic                             nl_in_valid,
    input  pc_meta_t                         nl_meta,
    input  nl_op_e                           nl_op,
    input  logic                             nl_direct,

    // Data inputs
    input  logic signed [DATA_WIDTH-1:0]     post_data [SA_DIM],
    input  logic signed [DATA_WIDTH-1:0]     fmib_data [SA_DIM],
    input  logic signed [DATA_WIDTH-1:0]     ob_data [SA_DIM],

    // Layer norm parameter read interface
    output logic [LN_CHUNK_CNT_W-1:0]        ln_param_rd_addr,
    input  logic signed [DATA_WIDTH-1:0]     ln_param_gamma [SA_DIM-1:0],
    input  logic signed [15:0]               ln_param_beta  [SA_DIM-1:0],

    // GELU LUT write interface
    input  logic                             gelu_lut_wr_en,
    input  logic [DATA_WIDTH-1:0]            gelu_lut_wr_beat_idx,
    input  logic [GELU_LUT_LOAD_W-1:0]       gelu_lut_wr_data,

    input  logic                             softmax_start,
    output logic                             nl_busy,
    output logic                             nl_out_valid,
    output logic                             nl_out_addr_valid,
    output pc_meta_t                         nl_out_meta,
    output logic signed [DATA_WIDTH-1:0]     nl_out_data [SA_DIM]
);

    logic                            nl_pipe_valid_q;
    nl_op_e                          nl_pipe_op_q;
    logic                            nl_pipe_ready;
    logic                            nl_pipe_accept;
    logic                            nl_pipe_consume;
    logic                            pipe_is_passthrough;
    logic                            pipe_is_ln;
    logic                            pipe_is_relu;
    logic                            pipe_is_gelu;

    logic                            unary_consume;
    logic                            unary_valid_q;
    logic                            unary_relu_q;
    logic signed [DATA_WIDTH-1:0]    unary_pipe_data_q [SA_DIM];
    logic signed [DATA_WIDTH-1:0]    unary_data_q [SA_DIM];
    logic signed [DATA_WIDTH-1:0]    relu_out [SA_DIM];

    logic                            gelu_consume;
    logic signed [DATA_WIDTH-1:0]    gelu_data_q [SA_DIM];
    logic signed [DATA_WIDTH-1:0]    gelu_out [SA_DIM];
    logic                            gelu_valid;

    logic                            ln_consume;
    logic                            ln_ready;
    logic                            ln_valid_out;
    logic signed [DATA_WIDTH-1:0]    ln_data_q [SA_DIM];
    logic signed [DATA_WIDTH-1:0]    ln_out [SA_DIM];

    logic                            softmax_busy_window;
    logic                            softmax_matrix_done;
    logic                            softmax_out_valid;
    logic [SM_ROW_LEN_W-1:0]         softmax_out_row;
    logic [SM_ROW_LEN_W-1:0]         softmax_out_col;
    logic signed [DATA_WIDTH-1:0]    softmax_out_data [SA_DIM];
    logic                            softmax_input_valid;
    logic signed [DATA_WIDTH-1:0]    passthrough_data_d [SA_DIM];
    layer_norm_cfg_t                 layer_norm_cfg_q;

    // clean coding b2a w kda, instead of spaghetti if conditions.
    assign pipe_is_passthrough = (nl_pipe_op_q == NL_OP_PASS);
    assign pipe_is_ln          = (nl_pipe_op_q == NL_OP_LAYER_NORM);
    assign pipe_is_relu        = (nl_pipe_op_q == NL_OP_RELU);
    assign pipe_is_gelu        = (nl_pipe_op_q == NL_OP_GELU);
    assign softmax_input_valid = nl_in_valid && (nl_op == NL_OP_SOFTMAX);

    // unary means 1 cycle pipelined element-wise ops.
    assign unary_consume       = nl_pipe_valid_q && (pipe_is_passthrough || pipe_is_relu);
    assign gelu_consume        = nl_pipe_valid_q && pipe_is_gelu;
    assign ln_consume          = nl_pipe_valid_q && pipe_is_ln && ln_ready;

    assign nl_pipe_consume     = unary_consume || gelu_consume || ln_consume;
    assign nl_pipe_ready       = !nl_pipe_valid_q || nl_pipe_consume;
    assign nl_pipe_accept      = nl_in_valid && !soft_reset && !softmax_input_valid && nl_pipe_ready;
    assign nl_busy             = !soft_reset && (!nl_pipe_ready || softmax_busy_window);

    always_comb begin
        for (int i = 0; i < SA_DIM; i++) begin
            if (nl_direct)
                passthrough_data_d[i] = post_data[i];
            else
                passthrough_data_d[i] = ob_data[i];
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            nl_pipe_valid_q  <= 1'b0;
            nl_pipe_op_q     <= nl_op_e'('0);
            layer_norm_cfg_q <= '0;
            for (int i = 0; i < SA_DIM; i++) begin
                unary_pipe_data_q[i] <= '0;
                gelu_data_q[i] <= '0;
                ln_data_q[i] <= '0;
            end
        end else begin
            if (nl_pipe_accept) begin
                nl_pipe_valid_q  <= 1'b1;
                nl_pipe_op_q     <= nl_op;
                layer_norm_cfg_q <= layer_norm_cfg;
                for (int i = 0; i < SA_DIM; i++) begin
                    unary_pipe_data_q[i] <= passthrough_data_d[i];
                    gelu_data_q[i] <= post_data[i];
                    ln_data_q[i] <= fmib_data[i];
                end
            end else if (nl_pipe_consume) begin
                nl_pipe_valid_q <= 1'b0;
            end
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
                    unary_data_q[i] <= unary_pipe_data_q[i];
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
        .data_in              (gelu_data_q),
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
        .num_chunks      (LN_CHUNK_CNT_W'(layer_norm_cfg.ln_num_chunks)),
        .cfg_z_x         (layer_norm_cfg.ln_z_x),
        .cfg_z_y         (layer_norm_cfg.ln_z_y),
        .cfg_n_gamma     (layer_norm_cfg.ln_n_gamma),
        .chunk_valid     (ln_consume),
        .ready           (ln_ready),
        .chunk_in        (ln_data_q),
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
        .WINDOW_SIZE_M (7),
        .SHIFT_SIZE_S  (3)
    ) u_softmax_engine (
        .clk                  (clk),
        .rst_n                (rst_n),
        .start_mat_i          (softmax_start),
        .use_shift_win_i      (softmax_cfg.use_shift_win),
        .is_last_row_win_i    (softmax_cfg.is_last_row_win),
        .is_last_col_win_i    (softmax_cfg.is_last_col_win),
        .score_valid_i        (softmax_input_valid),
        .score_row_i          (SM_ROW_LEN_W'(nl_meta.row)),
        .score_col_i          (SM_ROW_LEN_W'(nl_meta.col)),
        .score_data_i         (ob_data),
        .input_scale_m_i      (softmax_cfg.input_scale_m),
        .input_scale_shift_i  (softmax_cfg.input_scale_shift),
        .busy_window_o        (softmax_busy_window),
        .matrix_done_o        (softmax_matrix_done),
        .out_valid_o          (softmax_out_valid),
        .out_row_o            (softmax_out_row),
        .out_col_o            (softmax_out_col),
        .out_data_o           (softmax_out_data)
    );

    // final output system
    always_comb begin
        nl_out_valid = 1'b0;
        nl_out_addr_valid = 1'b0;
        nl_out_meta = '0;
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
            nl_out_addr_valid = 1'b1;
            nl_out_meta.row = PC_DIM_WIDTH'(softmax_out_row);
            nl_out_meta.col = PC_DIM_WIDTH'(softmax_out_col);
            for (int i = 0; i < SA_DIM; i++)
                nl_out_data[i] = softmax_out_data[i];
        end

    end

endmodule
