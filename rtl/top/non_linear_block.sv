import pc_datapath_pkg::*;

module non_linear_block #(
    parameter int DATA_WIDTH      = 8,
    parameter int SA_DIM          = 16,
    parameter int GELU_LUT_LOAD_W = 64,
    parameter int LN_MAX_CHUNKS   = 96,
    parameter int LN_CHUNK_CNT_W  = $clog2(LN_MAX_CHUNKS + 1),
    parameter int SM_VECTOR_DIM   = 49,
    parameter int SM_ROW_LEN_W    = $clog2(SM_VECTOR_DIM + 1),
    parameter int NL_DSP_LANES    = SA_DIM,
    parameter int NL_DSP_A_W      = 25,
    parameter int NL_DSP_B_W      = 18,
    parameter int NL_DSP_P_W      = NL_DSP_A_W + NL_DSP_B_W,
    parameter int NL_DSP_TAG_W    = 8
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
    output ln_param_rd_req_t                 ln_param_rd_req,
    input  ln_param_rd_rsp_t                 ln_param_rd_rsp,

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
    logic [LN_CHUNK_CNT_W-1:0]       ln_param_rd_addr;
    logic signed [DATA_WIDTH-1:0]    ln_param_gamma [SA_DIM];
    logic signed [15:0]              ln_param_beta  [SA_DIM];
    logic signed [DATA_WIDTH-1:0]    ln_out [SA_DIM];

    logic [NL_DSP_LANES-1:0]         ln_dsp_req_valid;
    logic [NL_DSP_LANES-1:0]         ln_dsp_req_a_signed;
    logic [NL_DSP_LANES-1:0]         ln_dsp_req_b_signed;
    logic [NL_DSP_A_W-1:0]           ln_dsp_req_a [NL_DSP_LANES];
    logic [NL_DSP_B_W-1:0]           ln_dsp_req_b [NL_DSP_LANES];
    logic [NL_DSP_TAG_W-1:0]         ln_dsp_req_tag [NL_DSP_LANES];
    logic [NL_DSP_LANES-1:0]         ln_dsp_resp_valid;
    logic signed [NL_DSP_P_W-1:0]    ln_dsp_resp_product [NL_DSP_LANES];
    logic [NL_DSP_TAG_W-1:0]         ln_dsp_resp_tag [NL_DSP_LANES];

    logic [NL_DSP_LANES-1:0]         sm_dsp_req_valid;
    logic [NL_DSP_LANES-1:0]         sm_dsp_req_a_signed;
    logic [NL_DSP_LANES-1:0]         sm_dsp_req_b_signed;
    logic [NL_DSP_A_W-1:0]           sm_dsp_req_a [NL_DSP_LANES];
    logic [NL_DSP_B_W-1:0]           sm_dsp_req_b [NL_DSP_LANES];
    logic [NL_DSP_TAG_W-1:0]         sm_dsp_req_tag [NL_DSP_LANES];
    logic [NL_DSP_LANES-1:0]         sm_dsp_resp_valid;
    logic signed [NL_DSP_P_W-1:0]    sm_dsp_resp_product [NL_DSP_LANES];
    logic [NL_DSP_TAG_W-1:0]         sm_dsp_resp_tag [NL_DSP_LANES];

    logic [NL_DSP_LANES-1:0]         shared_dsp_req_valid;
    logic [NL_DSP_LANES-1:0]         shared_dsp_req_a_signed;
    logic [NL_DSP_LANES-1:0]         shared_dsp_req_b_signed;
    logic [NL_DSP_A_W-1:0]           shared_dsp_req_a [NL_DSP_LANES];
    logic [NL_DSP_B_W-1:0]           shared_dsp_req_b [NL_DSP_LANES];
    logic [NL_DSP_TAG_W-1:0]         shared_dsp_req_tag [NL_DSP_LANES];
    logic [NL_DSP_LANES-1:0]         shared_dsp_resp_valid;
    logic signed [NL_DSP_P_W-1:0]    shared_dsp_resp_product [NL_DSP_LANES];
    logic [NL_DSP_TAG_W-1:0]         shared_dsp_resp_tag [NL_DSP_LANES];
    logic                            ln_dsp_request_active;
    logic                            sm_dsp_request_active;

    typedef enum logic [1:0] {
        DSP_OWNER_NONE = 2'd0,
        DSP_OWNER_LN   = 2'd1,
        DSP_OWNER_SM   = 2'd2
    } dsp_owner_e;
    dsp_owner_e dsp_owner_q;
    logic       dsp_owner_valid_q;

    logic                            softmax_busy_window;
    logic                            softmax_matrix_done;
    logic                            softmax_out_valid;
    logic [SM_ROW_LEN_W-1:0]         softmax_out_row;
    logic [SM_ROW_LEN_W-1:0]         softmax_out_col;
    logic signed [DATA_WIDTH-1:0]    softmax_out_data [SA_DIM];
    logic                            softmax_input_valid;
    logic signed [DATA_WIDTH-1:0]    passthrough_data_d [SA_DIM];
    layer_norm_cfg_t                 layer_norm_cfg_q;

    assign pipe_is_passthrough = (nl_pipe_op_q == NL_OP_PASS);
    assign pipe_is_ln          = (nl_pipe_op_q == NL_OP_LAYER_NORM);
    assign pipe_is_relu        = (nl_pipe_op_q == NL_OP_RELU);
    assign pipe_is_gelu        = (nl_pipe_op_q == NL_OP_GELU);
    assign softmax_input_valid = nl_in_valid && (nl_op == NL_OP_SOFTMAX);

    assign unary_consume       = nl_pipe_valid_q && (pipe_is_passthrough || pipe_is_relu);
    assign gelu_consume        = nl_pipe_valid_q && pipe_is_gelu;
    assign ln_consume          = nl_pipe_valid_q && pipe_is_ln && ln_ready;

    assign nl_pipe_consume     = unary_consume || gelu_consume || ln_consume;
    assign nl_pipe_ready       = !nl_pipe_valid_q || nl_pipe_consume;
    assign nl_pipe_accept      = nl_in_valid && !soft_reset && !softmax_input_valid && nl_pipe_ready;
    assign nl_busy             = !soft_reset && (!nl_pipe_ready || softmax_busy_window);

    assign ln_param_rd_req.addr    = PC_ADDR_W'(ln_param_rd_addr);
    assign ln_param_rd_req.meta    = '0;

    always_comb begin
        for (int i = 0; i < SA_DIM; i++) begin
            if (nl_direct)
                passthrough_data_d[i] = post_data[i];
            else
                passthrough_data_d[i] = ob_data[i];
        end
    end

    always_comb begin
        for (int i = 0; i < SA_DIM; i++) begin
            ln_param_gamma[i] = ln_param_rd_rsp.gamma[i];
            ln_param_beta[i]  = ln_param_rd_rsp.beta[i];
        end
    end

    assign ln_dsp_request_active = |ln_dsp_req_valid;
    assign sm_dsp_request_active = |sm_dsp_req_valid;

    always_comb begin
        if (ln_dsp_request_active) begin
            shared_dsp_req_valid    = ln_dsp_req_valid;
            shared_dsp_req_a_signed = ln_dsp_req_a_signed;
            shared_dsp_req_b_signed = ln_dsp_req_b_signed;
            shared_dsp_req_a        = ln_dsp_req_a;
            shared_dsp_req_b        = ln_dsp_req_b;
            shared_dsp_req_tag      = ln_dsp_req_tag;
        end else begin
            shared_dsp_req_valid    = sm_dsp_req_valid;
            shared_dsp_req_a_signed = sm_dsp_req_a_signed;
            shared_dsp_req_b_signed = sm_dsp_req_b_signed;
            shared_dsp_req_a        = sm_dsp_req_a;
            shared_dsp_req_b        = sm_dsp_req_b;
            shared_dsp_req_tag      = sm_dsp_req_tag;
        end
    end

    always_comb begin
        ln_dsp_resp_valid = '0;
        sm_dsp_resp_valid = '0;
        if (dsp_owner_valid_q) begin
            if (dsp_owner_q == DSP_OWNER_LN)
                ln_dsp_resp_valid = shared_dsp_resp_valid;
            else if (dsp_owner_q == DSP_OWNER_SM)
                sm_dsp_resp_valid = shared_dsp_resp_valid;
        end

        ln_dsp_resp_product = shared_dsp_resp_product;
        ln_dsp_resp_tag     = shared_dsp_resp_tag;
        sm_dsp_resp_product = shared_dsp_resp_product;
        sm_dsp_resp_tag     = shared_dsp_resp_tag;
    end

    shared_dsp_lanes #(
        .DSP_LANES (NL_DSP_LANES),
        .A_W       (NL_DSP_A_W),
        .B_W       (NL_DSP_B_W),
        .P_W       (NL_DSP_P_W),
        .TAG_W     (NL_DSP_TAG_W)
    ) u_shared_dsp_lanes (
        .clk            (clk),
        .rst_n          (rst_n),
        .clear_i        (soft_reset),
        .req_valid_i    (shared_dsp_req_valid),
        .req_a_signed_i (shared_dsp_req_a_signed),
        .req_b_signed_i (shared_dsp_req_b_signed),
        .req_a_i        (shared_dsp_req_a),
        .req_b_i        (shared_dsp_req_b),
        .req_tag_i      (shared_dsp_req_tag),
        .resp_valid_o   (shared_dsp_resp_valid),
        .resp_product_o (shared_dsp_resp_product),
        .resp_tag_o     (shared_dsp_resp_tag)
    );

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            dsp_owner_q       <= DSP_OWNER_NONE;
            dsp_owner_valid_q <= 1'b0;
        end else begin
            if (|shared_dsp_req_valid) begin
                dsp_owner_valid_q <= 1'b1;
                if (ln_dsp_request_active)
                    dsp_owner_q <= DSP_OWNER_LN;
                else
                    dsp_owner_q <= DSP_OWNER_SM;
            end else begin
                dsp_owner_q       <= DSP_OWNER_NONE;
                dsp_owner_valid_q <= 1'b0;
            end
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
        .CHUNK_CNT_W (LN_CHUNK_CNT_W),
        .DSP_LANES   (NL_DSP_LANES),
        .DSP_A_W     (NL_DSP_A_W),
        .DSP_B_W     (NL_DSP_B_W),
        .DSP_P_W     (NL_DSP_P_W),
        .DSP_TAG_W   (NL_DSP_TAG_W)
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
        .param_beta      (ln_param_beta),
        .dsp_req_valid   (ln_dsp_req_valid),
        .dsp_req_a_signed(ln_dsp_req_a_signed),
        .dsp_req_b_signed(ln_dsp_req_b_signed),
        .dsp_req_a       (ln_dsp_req_a),
        .dsp_req_b       (ln_dsp_req_b),
        .dsp_req_tag     (ln_dsp_req_tag),
        .dsp_resp_valid  (ln_dsp_resp_valid),
        .dsp_resp_product(ln_dsp_resp_product),
        .dsp_resp_tag    (ln_dsp_resp_tag)
    );

    softmax_chunked_engine #(
        .DATA_WIDTH    (DATA_WIDTH),
        .SA_DIM        (SA_DIM),
        .VECTOR_DIM    (SM_VECTOR_DIM),
        .ROW_LEN_W     (SM_ROW_LEN_W),
        .WINDOW_SIZE_M (7),
        .SHIFT_SIZE_S  (3),
        .DSP_LANES     (NL_DSP_LANES),
        .DSP_A_W       (NL_DSP_A_W),
        .DSP_B_W       (NL_DSP_B_W),
        .DSP_P_W       (NL_DSP_P_W),
        .DSP_TAG_W     (NL_DSP_TAG_W)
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
        .out_data_o           (softmax_out_data),
        .dsp_req_valid        (sm_dsp_req_valid),
        .dsp_req_a_signed     (sm_dsp_req_a_signed),
        .dsp_req_b_signed     (sm_dsp_req_b_signed),
        .dsp_req_a            (sm_dsp_req_a),
        .dsp_req_b            (sm_dsp_req_b),
        .dsp_req_tag          (sm_dsp_req_tag),
        .dsp_resp_valid       (sm_dsp_resp_valid),
        .dsp_resp_product     (sm_dsp_resp_product),
        .dsp_resp_tag         (sm_dsp_resp_tag)
    );

`ifndef SYNTHESIS
    always_ff @(posedge clk) begin
        if (rst_n && !soft_reset) begin
            if (ln_dsp_request_active && sm_dsp_request_active)
                $error("non_linear_block shared DSP requested by LayerNorm and SoftMax in same cycle");
            if ((|shared_dsp_resp_valid) && !dsp_owner_valid_q)
                $error("non_linear_block shared DSP response has no registered owner");
            for (int lane = 0; lane < NL_DSP_LANES; lane++) begin
                if (ln_dsp_resp_valid[lane] && (shared_dsp_resp_tag[lane][7:4] == 4'h5))
                    $error("non_linear_block routed SoftMax DSP tag to LayerNorm");
                if (sm_dsp_resp_valid[lane] && (shared_dsp_resp_tag[lane][7:4] != 4'h5))
                    $error("non_linear_block routed non-SoftMax DSP tag to SoftMax");
            end
        end
    end
`endif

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
