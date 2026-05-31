module matmul_epilogue_pipeline #(
    parameter int DATA_WIDTH = 8,
    parameter int ACC_WIDTH = 32,
    parameter int DIM_WIDTH = 16,
    parameter int BIAS_WIDTH = 32,
    parameter int SA_DIM = 16,
    parameter int OB_ADDR_W = 10
) (
    input  logic                            clk,
    input  logic                            rst_n,
    input  logic                            soft_reset,

    input  logic                            acc_valid_i,
    input  logic                            acc_last_i,
    input  logic                            post_bias_add_i,
    input  logic [1:0]                      residual_sel_i,
    input  logic                            write_ob_i,
    input  logic                            write_fmib_i,
    input  logic [DIM_WIDTH-1:0]            acc_row_i,
    input  logic [DIM_WIDTH-1:0]            acc_col_i,
    input  logic signed [ACC_WIDTH-1:0]     acc_data_i [SA_DIM],
    input  logic                            twa_add_bias_i,
    input  logic [OB_ADDR_W-1:0]            ob_base_i,

    input  logic signed [BIAS_WIDTH-1:0]    bias_data_i [SA_DIM],
    input  logic signed [DATA_WIDTH-1:0]    residual_fmib_data_i [SA_DIM],

    input  logic signed [31:0]              requant_multiplier_i [SA_DIM],
    input  logic [7:0]                      requant_shift_i [SA_DIM],
    input  logic signed [DATA_WIDTH-1:0]    requant_zero_point_i [SA_DIM],
    input  logic                            requant_use_dyadic_i [SA_DIM],

    input  logic                            residual_enable_i [0:1],
    input  logic signed [31:0]              residual_a_multiplier_i [0:1],
    input  logic [7:0]                      residual_a_shift_i [0:1],
    input  logic signed [DATA_WIDTH-1:0]    residual_a_zero_point_i [0:1],
    input  logic signed [31:0]              residual_b_multiplier_i [0:1],
    input  logic [7:0]                      residual_b_shift_i [0:1],
    input  logic signed [DATA_WIDTH-1:0]    residual_b_zero_point_i [0:1],
    input  logic signed [DATA_WIDTH-1:0]    residual_out_zero_point_i [0:1],

    output logic                            out_valid_o,
    output logic                            out_last_o,
    output logic                            out_write_ob_o,
    output logic                            out_write_fmib_o,
    output logic [OB_ADDR_W-1:0]            out_ob_base_o,
    output logic [OB_ADDR_W-1:0]            out_ob_row_o,
    output logic [OB_ADDR_W-1:0]            out_ob_col_o,
    output logic signed [DATA_WIDTH-1:0]    out_data_o [SA_DIM]
);

    localparam int RESID_CENTER_W  = DATA_WIDTH + 1;
    localparam int RESID_PRODUCT_W = RESID_CENTER_W + 32;
    localparam int RESID_RESULT_W  = RESID_PRODUCT_W + 1;
    localparam int RESID_SUM_W     = RESID_RESULT_W + 2;
    localparam int BIAS_SUM_W      = ((BIAS_WIDTH > DATA_WIDTH) ? BIAS_WIDTH : DATA_WIDTH) + 1;
    localparam int FINAL_SUM_W     = (RESID_SUM_W > BIAS_SUM_W) ? RESID_SUM_W : BIAS_SUM_W;

    typedef struct packed {
        logic       post_bias_add;
        logic [1:0] residual_sel;
        logic       write_ob;
        logic       write_fmib;
    } epilogue_ctrl_t;

    logic                          sa_pipe_valid_q;
    logic                          sa_pipe_last_q;
    logic [DIM_WIDTH-1:0]          sa_res_row_addr_q;
    logic [DIM_WIDTH-1:0]          sa_res_col_addr_q;
    logic signed [ACC_WIDTH-1:0]   sa_res_data_q [SA_DIM];
    logic                          ctrl_twa_add_bias_q;
    logic [OB_ADDR_W-1:0]          agu_wr_ob_base_q;

    logic signed [ACC_WIDTH-1:0]   twa_res_data [SA_DIM];
    logic signed [ACC_WIDTH-1:0]   twa_result_q [SA_DIM];
    logic                          twa_result_valid_q;
    logic                          twa_result_last_q;
    epilogue_ctrl_t                sa_pipe_ctrl_q;
    epilogue_ctrl_t                twa_result_ctrl_q;
    logic [OB_ADDR_W-1:0]          twa_result_ob_base_q;
    logic [OB_ADDR_W-1:0]          twa_result_ob_row_q;
    logic [OB_ADDR_W-1:0]          twa_result_ob_col_q;
    logic signed [31:0]            twa_result_requant_multiplier_q [SA_DIM];
    logic [7:0]                    twa_result_requant_shift_q [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  twa_result_requant_zero_point_q [SA_DIM];
    logic                          twa_result_requant_use_dyadic_q [SA_DIM];

    logic                          requant_last_q;
    logic                          requant_last_qq;
    logic                          requant_last_qqq;
    epilogue_ctrl_t                requant_ctrl_pipe [3];
    logic [OB_ADDR_W-1:0]          requant_ob_base_q;
    logic [OB_ADDR_W-1:0]          requant_ob_base_qq;
    logic [OB_ADDR_W-1:0]          requant_ob_base_qqq;
    logic [OB_ADDR_W-1:0]          requant_ob_row_q;
    logic [OB_ADDR_W-1:0]          requant_ob_row_qq;
    logic [OB_ADDR_W-1:0]          requant_ob_row_qqq;
    logic [OB_ADDR_W-1:0]          requant_ob_col_q;
    logic [OB_ADDR_W-1:0]          requant_ob_col_qq;
    logic [OB_ADDR_W-1:0]          requant_ob_col_qqq;

    logic signed [DATA_WIDTH-1:0]  twa_requant_data [SA_DIM];
    logic                          twa_requant_valid;
    logic signed [DATA_WIDTH-1:0]  residual_a_data_q [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  residual_a_data_qq [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  residual_a_data_qqq [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  residual_a_data_qqqq [SA_DIM];
    logic signed [BIAS_WIDTH-1:0]  post_bias_data_q [SA_DIM];
    logic signed [BIAS_WIDTH-1:0]  post_bias_data_qq [SA_DIM];
    logic signed [BIAS_WIDTH-1:0]  post_bias_data_qqq [SA_DIM];

    logic                          residual_post_enable;
    logic signed [31:0]            residual_a_multiplier_sel;
    logic [7:0]                    residual_a_shift_sel;
    logic signed [DATA_WIDTH-1:0]  residual_a_zero_point_sel;
    logic signed [31:0]            residual_b_multiplier_sel;
    logic [7:0]                    residual_b_shift_sel;
    logic signed [DATA_WIDTH-1:0]  residual_b_zero_point_sel;
    logic signed [DATA_WIDTH-1:0]  residual_out_zero_point_sel;

    logic                          post_prep_valid_q;
    logic                          post_prep_last_q;
    logic                          post_prep_residual_enable_q;
    epilogue_ctrl_t                post_prep_ctrl_q;
    logic [7:0]                    post_prep_residual_a_shift_q;
    logic [7:0]                    post_prep_residual_b_shift_q;
    logic signed [31:0]            post_prep_residual_a_multiplier_q;
    logic signed [31:0]            post_prep_residual_b_multiplier_q;
    logic signed [DATA_WIDTH-1:0]  post_prep_residual_out_zero_point_q;
    logic [OB_ADDR_W-1:0]          post_prep_ob_base_q;
    logic [OB_ADDR_W-1:0]          post_prep_ob_row_q;
    logic [OB_ADDR_W-1:0]          post_prep_ob_col_q;
    logic signed [DATA_WIDTH-1:0]  post_prep_twa_data_q [SA_DIM];
    logic signed [BIAS_WIDTH-1:0]  post_prep_bias_data_q [SA_DIM];
    logic signed [RESID_CENTER_W-1:0] post_prep_residual_a_centered_q [SA_DIM];
    logic signed [RESID_CENTER_W-1:0] post_prep_residual_b_centered_q [SA_DIM];

    logic                          post_pipe_valid_q;
    logic                          post_pipe_last_q;
    logic                          post_pipe_residual_enable_q;
    epilogue_ctrl_t                post_pipe_ctrl_q;
    logic [7:0]                    post_pipe_residual_a_shift_q;
    logic [7:0]                    post_pipe_residual_b_shift_q;
    logic signed [DATA_WIDTH-1:0]  post_pipe_residual_out_zero_point_q;
    logic [OB_ADDR_W-1:0]          post_pipe_ob_base_q;
    logic [OB_ADDR_W-1:0]          post_pipe_ob_row_q;
    logic [OB_ADDR_W-1:0]          post_pipe_ob_col_q;
    logic signed [DATA_WIDTH-1:0]  post_pipe_twa_data_q [SA_DIM];
    logic signed [BIAS_WIDTH-1:0]  post_pipe_bias_data_q [SA_DIM];
    logic signed [RESID_PRODUCT_W-1:0] post_prep_residual_a_product [SA_DIM];
    logic signed [RESID_PRODUCT_W-1:0] post_prep_residual_b_product [SA_DIM];
    logic signed [RESID_PRODUCT_W-1:0] post_pipe_residual_a_product_q [SA_DIM];
    logic signed [RESID_PRODUCT_W-1:0] post_pipe_residual_b_product_q [SA_DIM];

    logic                          post_shift_valid_q;
    logic                          post_shift_last_q;
    logic                          post_shift_residual_enable_q;
    epilogue_ctrl_t                post_shift_ctrl_q;
    logic signed [DATA_WIDTH-1:0]  post_shift_residual_out_zero_point_q;
    logic [OB_ADDR_W-1:0]          post_shift_ob_base_q;
    logic [OB_ADDR_W-1:0]          post_shift_ob_row_q;
    logic [OB_ADDR_W-1:0]          post_shift_ob_col_q;
    logic signed [DATA_WIDTH-1:0]  post_shift_twa_data_q [SA_DIM];
    logic signed [BIAS_WIDTH-1:0]  post_shift_bias_data_q [SA_DIM];
    logic signed [RESID_RESULT_W-1:0] post_shift_residual_a_value_q [SA_DIM];
    logic signed [RESID_RESULT_W-1:0] post_shift_residual_b_value_q [SA_DIM];

    logic                          post_sum_valid_q;
    logic                          post_sum_last_q;
    epilogue_ctrl_t                post_sum_ctrl_q;
    logic [OB_ADDR_W-1:0]          post_sum_ob_base_q;
    logic [OB_ADDR_W-1:0]          post_sum_ob_row_q;
    logic [OB_ADDR_W-1:0]          post_sum_ob_col_q;
    logic signed [FINAL_SUM_W-1:0] post_sum_data_q [SA_DIM];

    two_way_adder #(
        .SA_DIM      (SA_DIM),
        .ACC_WIDTH   (ACC_WIDTH),
        .BIAS_WIDTH  (BIAS_WIDTH)
    ) u_two_way_adder (
        .add_bias   (ctrl_twa_add_bias_q),
        .sa_output  (sa_res_data_q),
        .bias       (bias_data_i),
        .result     (twa_res_data)
    );

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            sa_pipe_valid_q      <= 1'b0;
            sa_pipe_last_q       <= 1'b0;
            sa_pipe_ctrl_q       <= '0;
            sa_res_row_addr_q    <= '0;
            sa_res_col_addr_q    <= '0;
            ctrl_twa_add_bias_q  <= 1'b0;
            agu_wr_ob_base_q     <= '0;
            requant_last_q       <= 1'b0;
            requant_last_qq      <= 1'b0;
            requant_last_qqq     <= 1'b0;
            for (int stage = 0; stage < 3; stage++) begin
                requant_ctrl_pipe[stage] <= '0;
            end
            requant_ob_base_q    <= '0;
            requant_ob_base_qq   <= '0;
            requant_ob_base_qqq  <= '0;
            requant_ob_row_q     <= '0;
            requant_ob_row_qq    <= '0;
            requant_ob_row_qqq   <= '0;
            requant_ob_col_q     <= '0;
            requant_ob_col_qq    <= '0;
            requant_ob_col_qqq   <= '0;
            twa_result_valid_q   <= 1'b0;
            twa_result_last_q    <= 1'b0;
            twa_result_ctrl_q    <= '0;
            twa_result_ob_base_q <= '0;
            twa_result_ob_row_q  <= '0;
            twa_result_ob_col_q  <= '0;
        end else begin
            sa_pipe_valid_q      <= acc_valid_i;
            sa_pipe_last_q       <= acc_last_i;
            sa_pipe_ctrl_q.post_bias_add <= post_bias_add_i;
            sa_pipe_ctrl_q.residual_sel  <= residual_sel_i;
            sa_pipe_ctrl_q.write_ob      <= write_ob_i;
            sa_pipe_ctrl_q.write_fmib    <= write_fmib_i;
            sa_res_row_addr_q    <= acc_row_i;
            sa_res_col_addr_q    <= acc_col_i;
            ctrl_twa_add_bias_q  <= twa_add_bias_i;
            agu_wr_ob_base_q     <= ob_base_i;
            twa_result_valid_q   <= sa_pipe_valid_q;
            twa_result_last_q    <= sa_pipe_last_q;
            twa_result_ctrl_q    <= sa_pipe_ctrl_q;
            twa_result_ob_base_q <= agu_wr_ob_base_q;
            twa_result_ob_row_q  <= OB_ADDR_W'(sa_res_row_addr_q);
            twa_result_ob_col_q  <= OB_ADDR_W'(sa_res_col_addr_q);
            requant_last_q       <= twa_result_last_q;
            requant_last_qq      <= requant_last_q;
            requant_last_qqq     <= requant_last_qq;
            requant_ctrl_pipe[0] <= twa_result_ctrl_q;
            requant_ctrl_pipe[1] <= requant_ctrl_pipe[0];
            requant_ctrl_pipe[2] <= requant_ctrl_pipe[1];
            requant_ob_base_q    <= twa_result_ob_base_q;
            requant_ob_base_qq   <= requant_ob_base_q;
            requant_ob_base_qqq  <= requant_ob_base_qq;
            requant_ob_row_q     <= twa_result_ob_row_q;
            requant_ob_row_qq    <= requant_ob_row_q;
            requant_ob_row_qqq   <= requant_ob_row_qq;
            requant_ob_col_q     <= twa_result_ob_col_q;
            requant_ob_col_qq    <= requant_ob_col_q;
            requant_ob_col_qqq   <= requant_ob_col_qq;
        end

        begin
            for (int i = 0; i < SA_DIM; i++) begin
                sa_res_data_q[i] <= acc_data_i[i];
                twa_result_q[i] <= twa_res_data[i];
                twa_result_requant_multiplier_q[i] <= requant_multiplier_i[i];
                twa_result_requant_shift_q[i] <= requant_shift_i[i];
                twa_result_requant_zero_point_q[i] <= requant_zero_point_i[i];
                twa_result_requant_use_dyadic_q[i] <= requant_use_dyadic_i[i];
                residual_a_data_q[i] <= residual_fmib_data_i[i];
                residual_a_data_qq[i] <= residual_a_data_q[i];
                residual_a_data_qqq[i] <= residual_a_data_qq[i];
                residual_a_data_qqqq[i] <= residual_a_data_qqq[i];
                post_bias_data_q[i] <= bias_data_i[i];
                post_bias_data_qq[i] <= post_bias_data_q[i];
                post_bias_data_qqq[i] <= post_bias_data_qq[i];
            end
        end
    end

    requantizer_vector #(
        .NUM_ELEMENTS (SA_DIM),
        .IN_WIDTH     (ACC_WIDTH),
        .MULT_WIDTH   (32),
        .OUT_WIDTH    (DATA_WIDTH)
    ) u_twa_requant (
        .clk         (clk),
        .rst_n       (rst_n),
        .right_shift (twa_result_requant_shift_q),
        .multiplier  (twa_result_requant_multiplier_q),
        .zero_point  (twa_result_requant_zero_point_q),
        .use_dyadic  (twa_result_requant_use_dyadic_q),
        .data_in     (twa_result_q),
        .valid_in    (twa_result_valid_q),
        .data_out    (twa_requant_data),
        .valid_out   (twa_requant_valid)
    );

    genvar residual_lane;
    generate
        for (residual_lane = 0; residual_lane < SA_DIM; residual_lane++) begin : gen_residual_products
            residual_multiplier_split #(
                .CENTER_W  (RESID_CENTER_W),
                .PRODUCT_W (RESID_PRODUCT_W)
            ) u_residual_a_mul (
                .centered_i   (post_prep_residual_a_centered_q[residual_lane]),
                .multiplier_i (post_prep_residual_a_multiplier_q),
                .product_o    (post_prep_residual_a_product[residual_lane])
            );

            residual_multiplier_split #(
                .CENTER_W  (RESID_CENTER_W),
                .PRODUCT_W (RESID_PRODUCT_W)
            ) u_residual_b_mul (
                .centered_i   (post_prep_residual_b_centered_q[residual_lane]),
                .multiplier_i (post_prep_residual_b_multiplier_q),
                .product_o    (post_prep_residual_b_product[residual_lane])
            );
        end
    endgenerate

    always_comb begin
        residual_post_enable        = 1'b0;
        residual_a_multiplier_sel   = '0;
        residual_a_shift_sel        = '0;
        residual_a_zero_point_sel   = '0;
        residual_b_multiplier_sel   = '0;
        residual_b_shift_sel        = '0;
        residual_b_zero_point_sel   = '0;
        residual_out_zero_point_sel = '0;

        if (requant_ctrl_pipe[2].residual_sel[0] && residual_enable_i[0]) begin
            residual_post_enable        = 1'b1;
            residual_a_multiplier_sel   = residual_a_multiplier_i[0];
            residual_a_shift_sel        = residual_a_shift_i[0];
            residual_a_zero_point_sel   = residual_a_zero_point_i[0];
            residual_b_multiplier_sel   = residual_b_multiplier_i[0];
            residual_b_shift_sel        = residual_b_shift_i[0];
            residual_b_zero_point_sel   = residual_b_zero_point_i[0];
            residual_out_zero_point_sel = residual_out_zero_point_i[0];
        end else if (requant_ctrl_pipe[2].residual_sel[1] && residual_enable_i[1]) begin
            residual_post_enable        = 1'b1;
            residual_a_multiplier_sel   = residual_a_multiplier_i[1];
            residual_a_shift_sel        = residual_a_shift_i[1];
            residual_a_zero_point_sel   = residual_a_zero_point_i[1];
            residual_b_multiplier_sel   = residual_b_multiplier_i[1];
            residual_b_shift_sel        = residual_b_shift_i[1];
            residual_b_zero_point_sel   = residual_b_zero_point_i[1];
            residual_out_zero_point_sel = residual_out_zero_point_i[1];
        end
    end

    function automatic logic signed [DATA_WIDTH-1:0] clamp_to_data_width(
        input logic signed [FINAL_SUM_W-1:0] value
    );
        logic overflow;
        begin
            if (FINAL_SUM_W == DATA_WIDTH) begin
                clamp_to_data_width = value[DATA_WIDTH-1:0];
            end else begin
                overflow = |(value[FINAL_SUM_W-1:DATA_WIDTH]
                           ^ {(FINAL_SUM_W-DATA_WIDTH){value[DATA_WIDTH-1]}});
                if (overflow) begin
                    if (value[FINAL_SUM_W-1])
                        clamp_to_data_width = {1'b1, {(DATA_WIDTH-1){1'b0}}};
                    else
                        clamp_to_data_width = {1'b0, {(DATA_WIDTH-1){1'b1}}};
                end else begin
                    clamp_to_data_width = value[DATA_WIDTH-1:0];
                end
            end
        end
    endfunction

    function automatic logic signed [RESID_RESULT_W-1:0] residual_round_shift(
        input logic signed [RESID_PRODUCT_W-1:0] product,
        input logic [7:0] shift
    );
        logic signed [RESID_RESULT_W-1:0] product_ext;
        logic signed [RESID_RESULT_W-1:0] shifted_sum;
        int shift_amt;
        begin
            product_ext = {{(RESID_RESULT_W-RESID_PRODUCT_W){product[RESID_PRODUCT_W-1]}}, product};
            shift_amt   = int'(shift);
            if (shift_amt >= RESID_RESULT_W)
                shift_amt = RESID_RESULT_W - 1;

            shifted_sum = product_ext >>> shift_amt;
            if (shift_amt > 0)
                shifted_sum = shifted_sum + product_ext[shift_amt - 1];

            residual_round_shift = shifted_sum;
        end
    endfunction

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            post_prep_valid_q                   <= 1'b0;
            post_prep_last_q                    <= 1'b0;
            post_prep_residual_enable_q         <= 1'b0;
            post_prep_ctrl_q                    <= '0;
            post_prep_residual_a_shift_q        <= '0;
            post_prep_residual_b_shift_q        <= '0;
            post_prep_residual_a_multiplier_q   <= '0;
            post_prep_residual_b_multiplier_q   <= '0;
            post_prep_residual_out_zero_point_q <= '0;
            post_prep_ob_base_q                 <= '0;
            post_prep_ob_row_q                  <= '0;
            post_prep_ob_col_q                  <= '0;
        end else begin
            post_prep_valid_q                   <= twa_requant_valid;
            post_prep_last_q                    <= requant_last_qqq;
            post_prep_residual_enable_q         <= residual_post_enable;
            post_prep_ctrl_q                    <= requant_ctrl_pipe[2];
            post_prep_residual_a_shift_q        <= residual_a_shift_sel;
            post_prep_residual_b_shift_q        <= residual_b_shift_sel;
            post_prep_residual_a_multiplier_q   <= residual_a_multiplier_sel;
            post_prep_residual_b_multiplier_q   <= residual_b_multiplier_sel;
            post_prep_residual_out_zero_point_q <= residual_out_zero_point_sel;
            post_prep_ob_base_q                 <= requant_ob_base_qqq;
            post_prep_ob_row_q                  <= requant_ob_row_qqq;
            post_prep_ob_col_q                  <= requant_ob_col_qqq;
        end

        begin
            for (int i = 0; i < SA_DIM; i++) begin
                automatic logic signed [RESID_CENTER_W-1:0] residual_a_centered;
                automatic logic signed [RESID_CENTER_W-1:0] residual_b_centered;
                automatic logic signed [DATA_WIDTH-1:0] residual_a_sample;

                post_prep_twa_data_q[i]  <= twa_requant_data[i];
                post_prep_bias_data_q[i] <= post_bias_data_qqq[i];

                if (residual_post_enable) begin
                    residual_a_sample = residual_a_data_qqqq[i];
                    residual_a_centered = $signed({residual_a_sample[DATA_WIDTH-1], residual_a_sample})
                                        - $signed({residual_a_zero_point_sel[DATA_WIDTH-1], residual_a_zero_point_sel});
                    residual_b_centered = $signed({twa_requant_data[i][DATA_WIDTH-1], twa_requant_data[i]})
                                        - $signed({residual_b_zero_point_sel[DATA_WIDTH-1], residual_b_zero_point_sel});
                    post_prep_residual_a_centered_q[i] <= residual_a_centered;
                    post_prep_residual_b_centered_q[i] <= residual_b_centered;
                end else begin
                    post_prep_residual_a_centered_q[i] <= '0;
                    post_prep_residual_b_centered_q[i] <= '0;
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            post_pipe_valid_q                   <= 1'b0;
            post_pipe_last_q                    <= 1'b0;
            post_pipe_residual_enable_q         <= 1'b0;
            post_pipe_ctrl_q                    <= '0;
            post_pipe_residual_a_shift_q        <= '0;
            post_pipe_residual_b_shift_q        <= '0;
            post_pipe_residual_out_zero_point_q <= '0;
            post_pipe_ob_base_q                 <= '0;
            post_pipe_ob_row_q                  <= '0;
            post_pipe_ob_col_q                  <= '0;
        end else begin
            post_pipe_valid_q                   <= post_prep_valid_q;
            post_pipe_last_q                    <= post_prep_last_q;
            post_pipe_residual_enable_q         <= post_prep_residual_enable_q;
            post_pipe_ctrl_q                    <= post_prep_ctrl_q;
            post_pipe_residual_a_shift_q        <= post_prep_residual_a_shift_q;
            post_pipe_residual_b_shift_q        <= post_prep_residual_b_shift_q;
            post_pipe_residual_out_zero_point_q <= post_prep_residual_out_zero_point_q;
            post_pipe_ob_base_q                 <= post_prep_ob_base_q;
            post_pipe_ob_row_q                  <= post_prep_ob_row_q;
            post_pipe_ob_col_q                  <= post_prep_ob_col_q;
        end

        begin
            for (int i = 0; i < SA_DIM; i++) begin
                post_pipe_twa_data_q[i]  <= post_prep_twa_data_q[i];
                post_pipe_bias_data_q[i] <= post_prep_bias_data_q[i];

                if (post_prep_residual_enable_q) begin
                    post_pipe_residual_a_product_q[i] <= post_prep_residual_a_product[i];
                    post_pipe_residual_b_product_q[i] <= post_prep_residual_b_product[i];
                end else begin
                    post_pipe_residual_a_product_q[i] <= '0;
                    post_pipe_residual_b_product_q[i] <= '0;
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            post_shift_valid_q                   <= 1'b0;
            post_shift_last_q                    <= 1'b0;
            post_shift_residual_enable_q         <= 1'b0;
            post_shift_ctrl_q                    <= '0;
            post_shift_residual_out_zero_point_q <= '0;
            post_shift_ob_base_q                 <= '0;
            post_shift_ob_row_q                  <= '0;
            post_shift_ob_col_q                  <= '0;
        end else begin
            post_shift_valid_q                   <= post_pipe_valid_q;
            post_shift_last_q                    <= post_pipe_last_q;
            post_shift_residual_enable_q         <= post_pipe_residual_enable_q;
            post_shift_ctrl_q                    <= post_pipe_ctrl_q;
            post_shift_residual_out_zero_point_q <= post_pipe_residual_out_zero_point_q;
            post_shift_ob_base_q                 <= post_pipe_ob_base_q;
            post_shift_ob_row_q                  <= post_pipe_ob_row_q;
            post_shift_ob_col_q                  <= post_pipe_ob_col_q;
        end

        begin
            for (int i = 0; i < SA_DIM; i++) begin
                post_shift_twa_data_q[i] <= post_pipe_twa_data_q[i];
                post_shift_bias_data_q[i] <= post_pipe_bias_data_q[i];
                if (post_pipe_residual_enable_q) begin
                    post_shift_residual_a_value_q[i] <= residual_round_shift(
                        post_pipe_residual_a_product_q[i],
                        post_pipe_residual_a_shift_q
                    );
                    post_shift_residual_b_value_q[i] <= residual_round_shift(
                        post_pipe_residual_b_product_q[i],
                        post_pipe_residual_b_shift_q
                    );
                end else begin
                    post_shift_residual_a_value_q[i] <= '0;
                    post_shift_residual_b_value_q[i] <= '0;
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            post_sum_valid_q   <= 1'b0;
            post_sum_last_q    <= 1'b0;
            post_sum_ctrl_q    <= '0;
            post_sum_ob_base_q <= '0;
            post_sum_ob_row_q  <= '0;
            post_sum_ob_col_q  <= '0;
        end else begin
            post_sum_valid_q   <= post_shift_valid_q;
            post_sum_last_q    <= post_shift_last_q;
            post_sum_ctrl_q    <= post_shift_ctrl_q;
            post_sum_ob_base_q <= post_shift_ob_base_q;
            post_sum_ob_row_q  <= post_shift_ob_row_q;
            post_sum_ob_col_q  <= post_shift_ob_col_q;
        end

        begin
            for (int i = 0; i < SA_DIM; i++) begin
                automatic logic signed [FINAL_SUM_W-1:0] twa_ext;
                automatic logic signed [FINAL_SUM_W-1:0] bias_ext;
                automatic logic signed [FINAL_SUM_W-1:0] residual_a_ext;
                automatic logic signed [FINAL_SUM_W-1:0] residual_b_ext;
                automatic logic signed [FINAL_SUM_W-1:0] residual_zp_ext;

                twa_ext         = {{(FINAL_SUM_W-DATA_WIDTH){post_shift_twa_data_q[i][DATA_WIDTH-1]}}, post_shift_twa_data_q[i]};
                bias_ext        = {{(FINAL_SUM_W-BIAS_WIDTH){post_shift_bias_data_q[i][BIAS_WIDTH-1]}}, post_shift_bias_data_q[i]};
                residual_a_ext  = {{(FINAL_SUM_W-RESID_RESULT_W){post_shift_residual_a_value_q[i][RESID_RESULT_W-1]}}, post_shift_residual_a_value_q[i]};
                residual_b_ext  = {{(FINAL_SUM_W-RESID_RESULT_W){post_shift_residual_b_value_q[i][RESID_RESULT_W-1]}}, post_shift_residual_b_value_q[i]};
                residual_zp_ext = {{(FINAL_SUM_W-DATA_WIDTH){post_shift_residual_out_zero_point_q[DATA_WIDTH-1]}}, post_shift_residual_out_zero_point_q};

                post_sum_data_q[i] <= twa_ext;
                if (post_shift_ctrl_q.post_bias_add) begin
                    post_sum_data_q[i] <= twa_ext + bias_ext;
                end else if (post_shift_residual_enable_q) begin
                    post_sum_data_q[i] <= residual_a_ext + residual_b_ext + residual_zp_ext;
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            out_valid_o  <= 1'b0;
            out_last_o   <= 1'b0;
            out_write_ob_o <= 1'b0;
            out_write_fmib_o <= 1'b0;
            out_ob_base_o <= '0;
            out_ob_row_o <= '0;
            out_ob_col_o <= '0;
        end else begin
            out_valid_o      <= post_sum_valid_q;
            out_last_o       <= post_sum_last_q;
            out_write_ob_o   <= post_sum_ctrl_q.write_ob;
            out_write_fmib_o <= post_sum_ctrl_q.write_fmib;
            out_ob_base_o    <= post_sum_ob_base_q;
            out_ob_row_o     <= post_sum_ob_row_q;
            out_ob_col_o     <= post_sum_ob_col_q;
        end

        begin
            for (int i = 0; i < SA_DIM; i++) begin
                out_data_o[i] <= clamp_to_data_width(post_sum_data_q[i]);
            end
        end
    end

endmodule

module residual_multiplier_split #(
    parameter int CENTER_W = 9,
    parameter int PRODUCT_W = CENTER_W + 32
) (
    input  logic signed [CENTER_W-1:0] centered_i,
    input  logic signed [31:0]         multiplier_i,
    output logic signed [PRODUCT_W-1:0] product_o
);

    localparam int HIGH_W         = 18;
    localparam int LOW_W          = 32 - HIGH_W;
    localparam int HIGH_PRODUCT_W = CENTER_W + HIGH_W;
    localparam int LOW_PRODUCT_W  = CENTER_W + LOW_W + 1;

    logic signed [HIGH_W-1:0] multiplier_high;
    logic signed [LOW_W:0]    multiplier_low;
    (* use_dsp = "yes" *) logic signed [HIGH_PRODUCT_W-1:0] product_high;
    (* use_dsp = "yes" *) logic signed [LOW_PRODUCT_W-1:0] product_low;
    logic signed [PRODUCT_W-1:0] product_high_ext;
    logic signed [PRODUCT_W-1:0] product_low_ext;

    assign multiplier_high = multiplier_i[31:LOW_W];
    assign multiplier_low  = $signed({1'b0, multiplier_i[LOW_W-1:0]});
    assign product_high    = centered_i * multiplier_high;
    assign product_low     = centered_i * multiplier_low;

    assign product_high_ext = {product_high, {LOW_W{1'b0}}};
    assign product_low_ext  = {{(PRODUCT_W-LOW_PRODUCT_W){product_low[LOW_PRODUCT_W-1]}}, product_low};
    assign product_o        = product_high_ext + product_low_ext;

endmodule
