// =============================================================================
// matmul_epilogue_pipeline
// =============================================================================
// Post-SA processing pipeline that transforms each SA drain row (SA_DIM wide
// INT32 values) into INT8 output activations ready for the activation buffer
// (AB) or the output buffer (OB).
//
// Pipeline stages (cycle-by-cycle, lower latency paths first):
//   S0 (sa_pipe_*_q): Register the raw SA result row and decode control signals.
//   S1 (twa_result_*_q): two_way_adder bias-add result; also latches requant params.
//      For P_S, relative-position-bias from BIAS buffer is added here.
//   S2-S4 (twa_requant_valid): requantizer_vector - 3-cycle INT32-->INT8 pipeline.
//      The _q/_qq/_qqq suffix chain tracks the row/col/OB addresses alongside.
//   S5 (post_prep_*_q): Residual centering - subtract zero_point to bring values
//      back to a zero-mean domain before the cross-path scale multiply.
//   S6 (post_pipe_*_q): Residual multiply - multiply centered A and B residuals
//      by their respective integer-quantized scale factors.
//   S7 (post_shift_*_q): Residual shift - arithmetic right-shift each product
//      by its respective shift amount.
//   S8 (post_sum_*_q): Sum residual and main path; add out_zero_point.
//   S9 (out_*_o): Saturating clip to DATA_WIDTH bits (output stage).
//
// Residual selector (residual_sel_i):
//   2'b00 - no residual (pure SA-->requant path)
//   2'b01 - FMIB residual: adds the original input feature map (X before LN1)
//            Used for P_PROJ (X + Attention(X))
//   2'b10 - AB residual: adds NORM1 output (X after LN1) from the activation buf
//            Used for P_MLP_GEMM2 (X' + MLP(X'))
//
// P_S special case:
//   The TWA stage is repurposed: post_bias_add_i=1 adds the relative-position-
//   bias stored in the BIAS buffer to raw Q·Kᵀ attention scores before requant.
//
// Upstream: systolic_array_driver (acc_data_i/row/col, acc_valid/last)
//           processing_core (bias, requant params, residual data)
// Downstream: processing_core (out_data_o written to OB or FMIB)
// =============================================================================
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

    // bias addition, aw RPB addition for P_S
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

    // allignment registers, 3-clock cycle delays so 3 registers for each signal needed --> *qqq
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

    // requant two-way-adder output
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

    // requant residual path selector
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

    // helper function to clamp a wider signed value to the DATA_WIDTH range with saturation
    function automatic logic signed [DATA_WIDTH-1:0] clamp_to_data_width(
        input logic signed [FINAL_SUM_W-1:0] value
    );
        logic signed [FINAL_SUM_W-1:0] sat_pos;
        logic signed [FINAL_SUM_W-1:0] sat_neg;
        begin
            sat_pos = {{(FINAL_SUM_W-DATA_WIDTH){1'b0}}, 1'b0, {(DATA_WIDTH-1){1'b1}}};
            sat_neg = {{(FINAL_SUM_W-DATA_WIDTH){1'b1}}, 1'b1, {(DATA_WIDTH-1){1'b0}}};
            if (value > sat_pos)
                clamp_to_data_width = {1'b0, {(DATA_WIDTH-1){1'b1}}};
            else if (value < sat_neg)
                clamp_to_data_width = {1'b1, {(DATA_WIDTH-1){1'b0}}};
            else
                clamp_to_data_width = value[DATA_WIDTH-1:0];
        end
    endfunction

    // helper function to perform the residual centering, multiplication, and shifting in one step
    function automatic logic signed [RESID_RESULT_W-1:0] residual_round_shift(
        input logic signed [RESID_PRODUCT_W-1:0] product,
        input logic [7:0] shift
    );
        logic signed [RESID_RESULT_W-1:0] product_ext;
        logic signed [RESID_RESULT_W-1:0] shifted;
        logic signed [RESID_RESULT_W-1:0] round_inc;
        int shift_amt;
        begin
            product_ext = {{(RESID_RESULT_W-RESID_PRODUCT_W){product[RESID_PRODUCT_W-1]}}, product};
            shift_amt   = int'(shift);
            if (shift_amt >= RESID_RESULT_W)
                shift_amt = RESID_RESULT_W - 1;

            shifted   = product_ext >>> shift_amt;
            round_inc = '0;
            if (shift_amt > 0)
                round_inc = {{(RESID_RESULT_W-1){1'b0}}, product_ext[shift_amt - 1]};

            residual_round_shift = shifted + round_inc;
        end
    endfunction

    // preparing registered values for the post-processing stages: residual centering, multiplication, and shift prep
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

        // residual centering prep: subtract zero points from TWA requant output and residual input to bring them back to a zero-mean domain before the cross-path scale multiply in the next stage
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
            // resiudal multipleay
            for (int i = 0; i < SA_DIM; i++) begin
                post_pipe_twa_data_q[i]  <= post_prep_twa_data_q[i];
                post_pipe_bias_data_q[i] <= post_prep_bias_data_q[i];

                if (post_prep_residual_enable_q) begin
                    post_pipe_residual_a_product_q[i] <= post_prep_residual_a_centered_q[i] * post_prep_residual_a_multiplier_q;
                    post_pipe_residual_b_product_q[i] <= post_prep_residual_b_centered_q[i] * post_prep_residual_b_multiplier_q;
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
            // residual shift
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
            // final sum: add residual path back to main path, add out_zero_point, then prepare for output saturation
            for (int i = 0; i < SA_DIM; i++) begin
                post_sum_data_q[i] <= {{(FINAL_SUM_W-DATA_WIDTH){post_shift_twa_data_q[i][DATA_WIDTH-1]}}, post_shift_twa_data_q[i]};
                if (post_shift_ctrl_q.post_bias_add) begin
                    post_sum_data_q[i] <= {{(FINAL_SUM_W-DATA_WIDTH){post_shift_twa_data_q[i][DATA_WIDTH-1]}}, post_shift_twa_data_q[i]}
                                        + {{(FINAL_SUM_W-BIAS_WIDTH){post_shift_bias_data_q[i][BIAS_WIDTH-1]}}, post_shift_bias_data_q[i]};
                end else if (post_shift_residual_enable_q) begin
                    post_sum_data_q[i] <= {{(FINAL_SUM_W-RESID_RESULT_W){post_shift_residual_a_value_q[i][RESID_RESULT_W-1]}}, post_shift_residual_a_value_q[i]}
                                        + {{(FINAL_SUM_W-RESID_RESULT_W){post_shift_residual_b_value_q[i][RESID_RESULT_W-1]}}, post_shift_residual_b_value_q[i]}
                                        + {{(FINAL_SUM_W-DATA_WIDTH){post_shift_residual_out_zero_point_q[DATA_WIDTH-1]}}, post_shift_residual_out_zero_point_q};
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
            // final output stage: clamp the final sums to the output data width with saturation before writing to OB or FMIB or to GELU aw ay haga y3ny m4 mohem
            for (int i = 0; i < SA_DIM; i++) begin
                out_data_o[i] <= clamp_to_data_width(post_sum_data_q[i]);
            end
        end
    end

endmodule
