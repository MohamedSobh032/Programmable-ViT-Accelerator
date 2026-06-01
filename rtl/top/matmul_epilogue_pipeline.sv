module matmul_epilogue_pipeline #(
    parameter int DATA_WIDTH = 8,
    parameter int ACC_WIDTH = 32,
    parameter int DIM_WIDTH = 16,
    parameter int BIAS_WIDTH = 32,
    parameter int SA_DIM = 16,
    parameter int OB_ADDR_W = 10,
    parameter int EPILOGUE_MUL_LANES = 8
) (
    input  logic                            clk,
    input  logic                            rst_n,
    input  logic                            soft_reset,

    input  logic                            acc_valid_i,
    output logic                            acc_ready_o,
    output logic                            busy_o,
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

    localparam int SHARED_MUL_A_W   = 25;
    localparam int SHARED_MUL_B_W   = 32;
    localparam int SHARED_PRODUCT_W = SHARED_MUL_A_W + SHARED_MUL_B_W;
    localparam int REQUANT_ROUND_W  = ((SHARED_PRODUCT_W > ACC_WIDTH) ? SHARED_PRODUCT_W : ACC_WIDTH) + 1;
    localparam int REQUANT_SHIFT_W  = (REQUANT_ROUND_W > 1) ? $clog2(REQUANT_ROUND_W) : 1;
    localparam int RESID_CENTER_W   = DATA_WIDTH + 1;
    localparam int RESID_PRODUCT_W  = RESID_CENTER_W + 32;
    localparam int RESID_RESULT_W   = RESID_PRODUCT_W + 1;
    localparam int RESID_SHIFT_W    = (RESID_RESULT_W > 1) ? $clog2(RESID_RESULT_W) : 1;
    localparam int RESID_SUM_W      = RESID_RESULT_W + 2;
    localparam int BIAS_SUM_W       = ((BIAS_WIDTH > DATA_WIDTH) ? BIAS_WIDTH : DATA_WIDTH) + 1;
    localparam int FINAL_SUM_W      = (RESID_SUM_W > BIAS_SUM_W) ? RESID_SUM_W : BIAS_SUM_W;
    localparam int EPILOGUE_GROUPS  = (SA_DIM + EPILOGUE_MUL_LANES - 1) / EPILOGUE_MUL_LANES;
    localparam int GROUP_COUNT_W    = (EPILOGUE_GROUPS > 1) ? $clog2(EPILOGUE_GROUPS + 1) : 1;
    localparam int LANE_IDX_W       = (SA_DIM > 1) ? $clog2(SA_DIM) : 1;
    localparam int MUL_OP_W         = 2;
    localparam int MUL_TAG_W        = MUL_OP_W + LANE_IDX_W;

    typedef struct packed {
        logic       post_bias_add;
        logic [1:0] residual_sel;
        logic       write_ob;
        logic       write_fmib;
    } epilogue_ctrl_t;

    typedef enum logic [2:0] {
        EPI_IDLE,
        EPI_REQUANT,
        EPI_RESID_A,
        EPI_RESID_B,
        EPI_FINISH
    } epilogue_state_t;

    typedef enum logic [1:0] {
        MUL_OP_REQUANT = 2'd0,
        MUL_OP_RESID_A = 2'd1,
        MUL_OP_RESID_B = 2'd2
    } mul_op_e;

    initial begin
        if (EPILOGUE_MUL_LANES <= 0)
            $error("matmul_epilogue_pipeline requires EPILOGUE_MUL_LANES > 0");
        if (EPILOGUE_MUL_LANES > SA_DIM)
            $error("matmul_epilogue_pipeline requires EPILOGUE_MUL_LANES <= SA_DIM");
        if ((EPILOGUE_MUL_LANES & (EPILOGUE_MUL_LANES - 1)) != 0)
            $error("matmul_epilogue_pipeline requires power-of-two EPILOGUE_MUL_LANES");
        if ((SA_DIM % EPILOGUE_MUL_LANES) != 0)
            $error("matmul_epilogue_pipeline requires EPILOGUE_MUL_LANES to divide SA_DIM");
        if (SHARED_PRODUCT_W < RESID_PRODUCT_W)
            $error("matmul_epilogue_pipeline shared product is too narrow for residual products");
    end

    epilogue_state_t                    state_q;
    logic [GROUP_COUNT_W-1:0]           issue_group_q;
    logic [GROUP_COUNT_W-1:0]           resp_group_q;

    logic                               pre_valid_q;
    logic                               pre_last_q;
    epilogue_ctrl_t                     pre_ctrl_q;
    logic [DIM_WIDTH-1:0]               pre_row_q;
    logic [DIM_WIDTH-1:0]               pre_col_q;
    logic [OB_ADDR_W-1:0]               pre_ob_base_q;
    logic                               pre_twa_add_bias_q;
    logic signed [ACC_WIDTH-1:0]        pre_acc_data_q [SA_DIM];
    logic signed [ACC_WIDTH-1:0]        pre_twa_data [SA_DIM];

    epilogue_ctrl_t                     ctx_ctrl_q;
    logic                               ctx_last_q;
    logic [OB_ADDR_W-1:0]               ctx_ob_base_q;
    logic [OB_ADDR_W-1:0]               ctx_ob_row_q;
    logic [OB_ADDR_W-1:0]               ctx_ob_col_q;
    logic                               ctx_residual_enable_q;
    logic signed [31:0]                 ctx_residual_a_multiplier_q;
    logic [7:0]                         ctx_residual_a_shift_q;
    logic signed [DATA_WIDTH-1:0]       ctx_residual_a_zero_point_q;
    logic signed [31:0]                 ctx_residual_b_multiplier_q;
    logic [7:0]                         ctx_residual_b_shift_q;
    logic signed [DATA_WIDTH-1:0]       ctx_residual_b_zero_point_q;
    logic signed [DATA_WIDTH-1:0]       ctx_residual_out_zero_point_q;
    logic signed [ACC_WIDTH-1:0]        ctx_twa_data_q [SA_DIM];
    logic signed [BIAS_WIDTH-1:0]       ctx_bias_data_q [SA_DIM];
    logic signed [DATA_WIDTH-1:0]       ctx_residual_a_data_q [SA_DIM];
    logic signed [31:0]                 ctx_requant_multiplier_q [SA_DIM];
    logic [7:0]                         ctx_requant_shift_q [SA_DIM];
    logic signed [DATA_WIDTH-1:0]       ctx_requant_zero_point_q [SA_DIM];
    logic                               ctx_requant_use_dyadic_q [SA_DIM];
    logic signed [DATA_WIDTH-1:0]       twa_requant_data_q [SA_DIM];
    logic signed [RESID_RESULT_W-1:0]   residual_a_value_q [SA_DIM];
    logic signed [RESID_RESULT_W-1:0]   residual_b_value_q [SA_DIM];

    logic [EPILOGUE_MUL_LANES-1:0]      mul_req_valid;
    logic signed [SHARED_MUL_A_W-1:0]   mul_req_a [EPILOGUE_MUL_LANES];
    logic signed [SHARED_MUL_B_W-1:0]   mul_req_b [EPILOGUE_MUL_LANES];
    logic [MUL_TAG_W-1:0]               mul_req_tag [EPILOGUE_MUL_LANES];
    logic [EPILOGUE_MUL_LANES-1:0]      mul_resp_valid;
    logic signed [SHARED_PRODUCT_W-1:0] mul_resp_product [EPILOGUE_MUL_LANES];
    logic [MUL_TAG_W-1:0]               mul_resp_tag [EPILOGUE_MUL_LANES];

    logic                               acc_accept;
    logic                               ctx_load;
    logic                               phase_active;
    logic                               mul_issue_fire;
    logic                               mul_resp_fire;
    logic                               phase_resp_last;
    mul_op_e                            mul_req_op;

    assign acc_ready_o     = (state_q == EPI_IDLE) && !pre_valid_q;
    assign busy_o          = !acc_ready_o;
    assign acc_accept      = acc_valid_i && acc_ready_o;
    assign ctx_load        = pre_valid_q && (state_q == EPI_IDLE);
    assign phase_active    = (state_q == EPI_REQUANT) || (state_q == EPI_RESID_A) || (state_q == EPI_RESID_B);
    assign mul_issue_fire  = phase_active && (issue_group_q < GROUP_COUNT_W'(EPILOGUE_GROUPS));
    assign mul_resp_fire   = |mul_resp_valid;
    assign phase_resp_last = mul_resp_fire && (resp_group_q == GROUP_COUNT_W'(EPILOGUE_GROUPS - 1));

    always_comb begin
        case (state_q)
            EPI_RESID_A: mul_req_op = MUL_OP_RESID_A;
            EPI_RESID_B: mul_req_op = MUL_OP_RESID_B;
            default:     mul_req_op = MUL_OP_REQUANT;
        endcase
    end

    two_way_adder #(
        .SA_DIM      (SA_DIM),
        .ACC_WIDTH   (ACC_WIDTH),
        .BIAS_WIDTH  (BIAS_WIDTH)
    ) u_two_way_adder (
        .add_bias   (pre_twa_add_bias_q),
        .sa_output  (pre_acc_data_q),
        .bias       (bias_data_i),
        .result     (pre_twa_data)
    );

    epilogue_split_mul_lanes #(
        .LANES     (EPILOGUE_MUL_LANES),
        .A_W       (SHARED_MUL_A_W),
        .B_W       (SHARED_MUL_B_W),
        .PRODUCT_W (SHARED_PRODUCT_W),
        .TAG_W     (MUL_TAG_W)
    ) u_shared_mul (
        .clk            (clk),
        .rst_n          (rst_n),
        .clear_i        (soft_reset),
        .req_valid_i    (mul_req_valid),
        .req_a_i        (mul_req_a),
        .req_b_i        (mul_req_b),
        .req_tag_i      (mul_req_tag),
        .resp_valid_o   (mul_resp_valid),
        .resp_product_o (mul_resp_product),
        .resp_tag_o     (mul_resp_tag)
    );

    function automatic logic signed [SHARED_MUL_A_W-1:0] acc_to_mul_a(
        input logic signed [ACC_WIDTH-1:0] value
    );
        begin
            acc_to_mul_a = value[SHARED_MUL_A_W-1:0];
        end
    endfunction

    function automatic logic signed [SHARED_MUL_A_W-1:0] resid_to_mul_a(
        input logic signed [RESID_CENTER_W-1:0] value
    );
        begin
            resid_to_mul_a = {{(SHARED_MUL_A_W-RESID_CENTER_W){value[RESID_CENTER_W-1]}}, value};
        end
    endfunction

    function automatic logic [REQUANT_SHIFT_W-1:0] clamp_requant_shift(
        input logic [7:0] shift
    );
        begin
            if (int'(shift) >= REQUANT_ROUND_W)
                clamp_requant_shift = REQUANT_SHIFT_W'(REQUANT_ROUND_W - 1);
            else
                clamp_requant_shift = REQUANT_SHIFT_W'(shift);
        end
    endfunction

    function automatic logic [RESID_SHIFT_W-1:0] clamp_residual_shift(
        input logic [7:0] shift
    );
        begin
            if (int'(shift) >= RESID_RESULT_W)
                clamp_residual_shift = RESID_SHIFT_W'(RESID_RESULT_W - 1);
            else
                clamp_residual_shift = RESID_SHIFT_W'(shift);
        end
    endfunction

    function automatic logic signed [DATA_WIDTH-1:0] saturate_requant(
        input logic signed [REQUANT_ROUND_W-1:0] value
    );
        logic signed [REQUANT_ROUND_W-1:0] sat_pos;
        logic signed [REQUANT_ROUND_W-1:0] sat_neg;
        begin
            sat_pos = {{(REQUANT_ROUND_W-DATA_WIDTH){1'b0}}, 1'b0, {(DATA_WIDTH-1){1'b1}}};
            sat_neg = {{(REQUANT_ROUND_W-DATA_WIDTH){1'b1}}, 1'b1, {(DATA_WIDTH-1){1'b0}}};
            if (value > sat_pos)
                saturate_requant = {1'b0, {(DATA_WIDTH-1){1'b1}}};
            else if (value < sat_neg)
                saturate_requant = {1'b1, {(DATA_WIDTH-1){1'b0}}};
            else
                saturate_requant = value[DATA_WIDTH-1:0];
        end
    endfunction

    function automatic logic signed [DATA_WIDTH-1:0] requant_round_saturate(
        input logic signed [SHARED_PRODUCT_W-1:0] product,
        input logic signed [ACC_WIDTH-1:0]        passthrough,
        input logic [7:0]                         shift,
        input logic signed [DATA_WIDTH-1:0]       zero_point,
        input logic                               use_dyadic
    );
        logic signed [REQUANT_ROUND_W-1:0] product_ext;
        logic signed [REQUANT_ROUND_W-1:0] passthrough_ext;
        logic signed [REQUANT_ROUND_W-1:0] shift_source;
        logic signed [REQUANT_ROUND_W-1:0] shifted_value;
        logic signed [REQUANT_ROUND_W-1:0] zero_point_ext;
        logic [REQUANT_SHIFT_W-1:0]        shift_amt;
        begin
            product_ext     = {{(REQUANT_ROUND_W-SHARED_PRODUCT_W){product[SHARED_PRODUCT_W-1]}}, product};
            passthrough_ext = {{(REQUANT_ROUND_W-ACC_WIDTH){passthrough[ACC_WIDTH-1]}}, passthrough};
            zero_point_ext  = {{(REQUANT_ROUND_W-DATA_WIDTH){zero_point[DATA_WIDTH-1]}}, zero_point};
            shift_amt       = clamp_requant_shift(shift);
            shift_source    = use_dyadic ? product_ext : passthrough_ext;
            shifted_value   = shift_source >>> shift_amt;

            if (use_dyadic && (shift_amt != '0))
                shifted_value = shifted_value + {{(REQUANT_ROUND_W-1){1'b0}}, product_ext[shift_amt - 1'b1]};
            if (use_dyadic)
                shifted_value = shifted_value + zero_point_ext;

            requant_round_saturate = saturate_requant(shifted_value);
        end
    endfunction

    function automatic logic signed [RESID_RESULT_W-1:0] residual_round_shift_shared(
        input logic signed [SHARED_PRODUCT_W-1:0] product,
        input logic [7:0]                         shift
    );
        logic signed [RESID_PRODUCT_W-1:0] product_narrow;
        logic signed [RESID_RESULT_W-1:0]  product_ext;
        logic signed [RESID_RESULT_W-1:0]  shifted_sum;
        logic [RESID_SHIFT_W-1:0]          shift_amt;
        begin
            product_narrow = product[RESID_PRODUCT_W-1:0];
            product_ext    = {{(RESID_RESULT_W-RESID_PRODUCT_W){product_narrow[RESID_PRODUCT_W-1]}}, product_narrow};
            shift_amt      = clamp_residual_shift(shift);
            shifted_sum    = product_ext >>> shift_amt;
            if (shift_amt != '0)
                shifted_sum = shifted_sum + product_ext[shift_amt - 1'b1];
            residual_round_shift_shared = shifted_sum;
        end
    endfunction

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

    always_comb begin
        for (int lane = 0; lane < EPILOGUE_MUL_LANES; lane++) begin
            automatic int logical_lane;
            automatic logic signed [RESID_CENTER_W-1:0] residual_centered;

            logical_lane        = int'(issue_group_q) * EPILOGUE_MUL_LANES + lane;
            residual_centered   = '0;
            mul_req_valid[lane] = mul_issue_fire && (logical_lane < SA_DIM);
            mul_req_a[lane]     = '0;
            mul_req_b[lane]     = '0;
            mul_req_tag[lane]   = {MUL_OP_W'(mul_req_op), LANE_IDX_W'(logical_lane)};

            if (logical_lane < SA_DIM) begin
                case (mul_req_op)
                    MUL_OP_RESID_A: begin
                        residual_centered = $signed({ctx_residual_a_data_q[logical_lane][DATA_WIDTH-1], ctx_residual_a_data_q[logical_lane]})
                                          - $signed({ctx_residual_a_zero_point_q[DATA_WIDTH-1], ctx_residual_a_zero_point_q});
                        mul_req_a[lane] = resid_to_mul_a(residual_centered);
                        mul_req_b[lane] = ctx_residual_a_multiplier_q;
                    end
                    MUL_OP_RESID_B: begin
                        residual_centered = $signed({twa_requant_data_q[logical_lane][DATA_WIDTH-1], twa_requant_data_q[logical_lane]})
                                          - $signed({ctx_residual_b_zero_point_q[DATA_WIDTH-1], ctx_residual_b_zero_point_q});
                        mul_req_a[lane] = resid_to_mul_a(residual_centered);
                        mul_req_b[lane] = ctx_residual_b_multiplier_q;
                    end
                    default: begin
                        mul_req_a[lane] = acc_to_mul_a(ctx_twa_data_q[logical_lane]);
                        mul_req_b[lane] = ctx_requant_multiplier_q[logical_lane];
                    end
                endcase
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            state_q                         <= EPI_IDLE;
            issue_group_q                   <= '0;
            resp_group_q                    <= '0;
            pre_valid_q                     <= 1'b0;
            pre_last_q                      <= 1'b0;
            pre_ctrl_q                      <= '0;
            pre_row_q                       <= '0;
            pre_col_q                       <= '0;
            pre_ob_base_q                   <= '0;
            pre_twa_add_bias_q              <= 1'b0;
            ctx_ctrl_q                      <= '0;
            ctx_last_q                      <= 1'b0;
            ctx_ob_base_q                   <= '0;
            ctx_ob_row_q                    <= '0;
            ctx_ob_col_q                    <= '0;
            ctx_residual_enable_q           <= 1'b0;
            ctx_residual_a_multiplier_q     <= '0;
            ctx_residual_a_shift_q          <= '0;
            ctx_residual_a_zero_point_q     <= '0;
            ctx_residual_b_multiplier_q     <= '0;
            ctx_residual_b_shift_q          <= '0;
            ctx_residual_b_zero_point_q     <= '0;
            ctx_residual_out_zero_point_q   <= '0;
            out_valid_o                     <= 1'b0;
            out_last_o                      <= 1'b0;
            out_write_ob_o                  <= 1'b0;
            out_write_fmib_o                <= 1'b0;
            out_ob_base_o                   <= '0;
            out_ob_row_o                    <= '0;
            out_ob_col_o                    <= '0;
        end else begin
            out_valid_o <= 1'b0;
            out_last_o  <= 1'b0;

            if (acc_accept) begin
                pre_valid_q        <= 1'b1;
                pre_last_q         <= acc_last_i;
                pre_ctrl_q.post_bias_add <= post_bias_add_i;
                pre_ctrl_q.residual_sel  <= residual_sel_i;
                pre_ctrl_q.write_ob      <= write_ob_i;
                pre_ctrl_q.write_fmib    <= write_fmib_i;
                pre_row_q          <= acc_row_i;
                pre_col_q          <= acc_col_i;
                pre_ob_base_q      <= ob_base_i;
                pre_twa_add_bias_q <= twa_add_bias_i;
                for (int i = 0; i < SA_DIM; i++) begin
                    pre_acc_data_q[i] <= acc_data_i[i];
                end
            end

            if (ctx_load) begin
                pre_valid_q                   <= 1'b0;
                state_q                       <= EPI_REQUANT;
                issue_group_q                 <= '0;
                resp_group_q                  <= '0;
                ctx_last_q                    <= pre_last_q;
                ctx_ctrl_q                    <= pre_ctrl_q;
                ctx_ob_base_q                 <= pre_ob_base_q;
                ctx_ob_row_q                  <= OB_ADDR_W'(pre_row_q);
                ctx_ob_col_q                  <= OB_ADDR_W'(pre_col_q);
                ctx_residual_enable_q         <= 1'b0;
                ctx_residual_a_multiplier_q   <= '0;
                ctx_residual_a_shift_q        <= '0;
                ctx_residual_a_zero_point_q   <= '0;
                ctx_residual_b_multiplier_q   <= '0;
                ctx_residual_b_shift_q        <= '0;
                ctx_residual_b_zero_point_q   <= '0;
                ctx_residual_out_zero_point_q <= '0;

                if (pre_ctrl_q.residual_sel[0] && residual_enable_i[0]) begin
                    ctx_residual_enable_q         <= 1'b1;
                    ctx_residual_a_multiplier_q   <= residual_a_multiplier_i[0];
                    ctx_residual_a_shift_q        <= residual_a_shift_i[0];
                    ctx_residual_a_zero_point_q   <= residual_a_zero_point_i[0];
                    ctx_residual_b_multiplier_q   <= residual_b_multiplier_i[0];
                    ctx_residual_b_shift_q        <= residual_b_shift_i[0];
                    ctx_residual_b_zero_point_q   <= residual_b_zero_point_i[0];
                    ctx_residual_out_zero_point_q <= residual_out_zero_point_i[0];
                end else if (pre_ctrl_q.residual_sel[1] && residual_enable_i[1]) begin
                    ctx_residual_enable_q         <= 1'b1;
                    ctx_residual_a_multiplier_q   <= residual_a_multiplier_i[1];
                    ctx_residual_a_shift_q        <= residual_a_shift_i[1];
                    ctx_residual_a_zero_point_q   <= residual_a_zero_point_i[1];
                    ctx_residual_b_multiplier_q   <= residual_b_multiplier_i[1];
                    ctx_residual_b_shift_q        <= residual_b_shift_i[1];
                    ctx_residual_b_zero_point_q   <= residual_b_zero_point_i[1];
                    ctx_residual_out_zero_point_q <= residual_out_zero_point_i[1];
                end

                for (int i = 0; i < SA_DIM; i++) begin
                    ctx_twa_data_q[i]           <= pre_twa_data[i];
                    ctx_bias_data_q[i]          <= bias_data_i[i];
                    ctx_residual_a_data_q[i]    <= residual_fmib_data_i[i];
                    ctx_requant_multiplier_q[i] <= requant_multiplier_i[i];
                    ctx_requant_shift_q[i]      <= requant_shift_i[i];
                    ctx_requant_zero_point_q[i] <= requant_zero_point_i[i];
                    ctx_requant_use_dyadic_q[i] <= requant_use_dyadic_i[i];
                end
            end else begin
                if (ctx_ctrl_q.post_bias_add && (state_q == EPI_REQUANT) && (issue_group_q == '0)) begin
                    for (int i = 0; i < SA_DIM; i++) begin
                        ctx_bias_data_q[i] <= bias_data_i[i];
                    end
                end

                if (mul_issue_fire)
                    issue_group_q <= issue_group_q + 1'b1;

                if (mul_resp_fire) begin
                    resp_group_q <= resp_group_q + 1'b1;
                    for (int lane = 0; lane < EPILOGUE_MUL_LANES; lane++) begin
                        if (mul_resp_valid[lane]) begin
                            automatic logic [LANE_IDX_W-1:0] resp_idx;
                            automatic mul_op_e resp_op;

                            resp_idx = mul_resp_tag[lane][LANE_IDX_W-1:0];
                            resp_op  = mul_op_e'(mul_resp_tag[lane][MUL_TAG_W-1:LANE_IDX_W]);
                            case (resp_op)
                                MUL_OP_RESID_A: begin
                                    residual_a_value_q[int'(resp_idx)] <= residual_round_shift_shared(
                                        mul_resp_product[lane],
                                        ctx_residual_a_shift_q
                                    );
                                end
                                MUL_OP_RESID_B: begin
                                    residual_b_value_q[int'(resp_idx)] <= residual_round_shift_shared(
                                        mul_resp_product[lane],
                                        ctx_residual_b_shift_q
                                    );
                                end
                                default: begin
                                    twa_requant_data_q[int'(resp_idx)] <= requant_round_saturate(
                                        mul_resp_product[lane],
                                        ctx_twa_data_q[int'(resp_idx)],
                                        ctx_requant_shift_q[int'(resp_idx)],
                                        ctx_requant_zero_point_q[int'(resp_idx)],
                                        ctx_requant_use_dyadic_q[int'(resp_idx)]
                                    );
                                end
                            endcase
                        end
                    end
                end

                if (phase_resp_last) begin
                    case (state_q)
                        EPI_REQUANT: begin
                            if (ctx_ctrl_q.post_bias_add || !ctx_residual_enable_q) begin
                                state_q <= EPI_FINISH;
                            end else begin
                                state_q       <= EPI_RESID_A;
                                issue_group_q <= '0;
                                resp_group_q  <= '0;
                            end
                        end
                        EPI_RESID_A: begin
                            state_q       <= EPI_RESID_B;
                            issue_group_q <= '0;
                            resp_group_q  <= '0;
                        end
                        EPI_RESID_B: begin
                            state_q <= EPI_FINISH;
                        end
                        default: begin
                            state_q <= EPI_IDLE;
                        end
                    endcase
                end else if (state_q == EPI_FINISH) begin
                    out_valid_o      <= 1'b1;
                    out_last_o       <= ctx_last_q;
                    out_write_ob_o   <= ctx_ctrl_q.write_ob;
                    out_write_fmib_o <= ctx_ctrl_q.write_fmib;
                    out_ob_base_o    <= ctx_ob_base_q;
                    out_ob_row_o     <= ctx_ob_row_q;
                    out_ob_col_o     <= ctx_ob_col_q;
                    state_q          <= EPI_IDLE;

                    for (int i = 0; i < SA_DIM; i++) begin
                        automatic logic signed [FINAL_SUM_W-1:0] twa_ext;
                        automatic logic signed [FINAL_SUM_W-1:0] bias_ext;
                        automatic logic signed [FINAL_SUM_W-1:0] residual_a_ext;
                        automatic logic signed [FINAL_SUM_W-1:0] residual_b_ext;
                        automatic logic signed [FINAL_SUM_W-1:0] residual_zp_ext;
                        automatic logic signed [FINAL_SUM_W-1:0] final_sum;

                        twa_ext         = {{(FINAL_SUM_W-DATA_WIDTH){twa_requant_data_q[i][DATA_WIDTH-1]}}, twa_requant_data_q[i]};
                        bias_ext        = {{(FINAL_SUM_W-BIAS_WIDTH){ctx_bias_data_q[i][BIAS_WIDTH-1]}}, ctx_bias_data_q[i]};
                        residual_a_ext  = {{(FINAL_SUM_W-RESID_RESULT_W){residual_a_value_q[i][RESID_RESULT_W-1]}}, residual_a_value_q[i]};
                        residual_b_ext  = {{(FINAL_SUM_W-RESID_RESULT_W){residual_b_value_q[i][RESID_RESULT_W-1]}}, residual_b_value_q[i]};
                        residual_zp_ext = {{(FINAL_SUM_W-DATA_WIDTH){ctx_residual_out_zero_point_q[DATA_WIDTH-1]}}, ctx_residual_out_zero_point_q};

                        final_sum = twa_ext;
                        if (ctx_ctrl_q.post_bias_add)
                            final_sum = twa_ext + bias_ext;
                        else if (ctx_residual_enable_q)
                            final_sum = residual_a_ext + residual_b_ext + residual_zp_ext;

                        out_data_o[i] <= clamp_to_data_width(final_sum);
                    end
                end
            end
        end
    end

`ifndef SYNTHESIS
    generate
        if (ACC_WIDTH > SHARED_MUL_A_W) begin : gen_requant_prune_assert
            always_ff @(posedge clk) begin
                if (rst_n && !soft_reset && (state_q == EPI_REQUANT) && mul_issue_fire) begin
                    for (int lane = 0; lane < EPILOGUE_MUL_LANES; lane++) begin
                        automatic int logical_lane;

                        logical_lane = int'(issue_group_q) * EPILOGUE_MUL_LANES + lane;
                        if (logical_lane < SA_DIM) begin
                            assert (ctx_twa_data_q[logical_lane][ACC_WIDTH-1:SHARED_MUL_A_W] ==
                                    {(ACC_WIDTH-SHARED_MUL_A_W){ctx_twa_data_q[logical_lane][SHARED_MUL_A_W-1]}})
                                else $error("matmul_epilogue_pipeline accumulator exceeds signed %0d-bit range at lane %0d: %0d",
                                            SHARED_MUL_A_W, logical_lane, ctx_twa_data_q[logical_lane]);
                        end
                    end
                end
            end
        end

        if (SHARED_PRODUCT_W > RESID_PRODUCT_W) begin : gen_residual_product_assert
            always_ff @(posedge clk) begin
                if (rst_n && !soft_reset && mul_resp_fire) begin
                    for (int lane = 0; lane < EPILOGUE_MUL_LANES; lane++) begin
                        automatic mul_op_e resp_op;

                        resp_op = mul_op_e'(mul_resp_tag[lane][MUL_TAG_W-1:LANE_IDX_W]);
                        if (mul_resp_valid[lane] && (resp_op != MUL_OP_REQUANT)) begin
                            assert (mul_resp_product[lane][SHARED_PRODUCT_W-1:RESID_PRODUCT_W] ==
                                    {(SHARED_PRODUCT_W-RESID_PRODUCT_W){mul_resp_product[lane][RESID_PRODUCT_W-1]}})
                                else $error("matmul_epilogue_pipeline residual product exceeds signed %0d-bit range", RESID_PRODUCT_W);
                        end
                    end
                end
            end
        end
    endgenerate
`endif

endmodule

module epilogue_split_mul_lanes #(
    parameter int LANES = 8,
    parameter int A_W = 25,
    parameter int B_W = 32,
    parameter int PRODUCT_W = A_W + B_W,
    parameter int TAG_W = 8
) (
    input  logic                         clk,
    input  logic                         rst_n,
    input  logic                         clear_i,

    input  logic [LANES-1:0]             req_valid_i,
    input  logic signed [A_W-1:0]        req_a_i [LANES],
    input  logic signed [B_W-1:0]        req_b_i [LANES],
    input  logic [TAG_W-1:0]             req_tag_i [LANES],

    output logic [LANES-1:0]             resp_valid_o,
    output logic signed [PRODUCT_W-1:0]  resp_product_o [LANES],
    output logic [TAG_W-1:0]             resp_tag_o [LANES]
);

    localparam int LOW_W          = 14;
    localparam int HIGH_W         = 18;
    localparam int HIGH_PRODUCT_W = A_W + HIGH_W;
    localparam int LOW_PRODUCT_W  = A_W + LOW_W + 1;

    logic [LANES-1:0]             stage1_valid_q;
    logic [TAG_W-1:0]             stage1_tag_q [LANES];
    (* use_dsp = "yes" *) logic signed [HIGH_PRODUCT_W-1:0] product_high_q [LANES];
    (* use_dsp = "yes" *) logic signed [LOW_PRODUCT_W-1:0] product_low_q [LANES];

    initial begin
        if (B_W != 32)
            $error("epilogue_split_mul_lanes requires B_W == 32");
        if (PRODUCT_W != A_W + B_W)
            $error("epilogue_split_mul_lanes requires PRODUCT_W == A_W + B_W");
    end

    always_ff @(posedge clk) begin
        if (!rst_n || clear_i) begin
            stage1_valid_q <= '0;
        end else begin
            stage1_valid_q <= req_valid_i;
            for (int lane = 0; lane < LANES; lane++) begin
                product_high_q[lane] <= req_a_i[lane] * $signed(req_b_i[lane][B_W-1:LOW_W]);
                product_low_q[lane]  <= req_a_i[lane] * $signed({1'b0, req_b_i[lane][LOW_W-1:0]});
                stage1_tag_q[lane]   <= req_tag_i[lane];
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || clear_i) begin
            resp_valid_o <= '0;
        end else begin
            resp_valid_o <= stage1_valid_q;
            for (int lane = 0; lane < LANES; lane++) begin
                automatic logic signed [PRODUCT_W-1:0] high_ext;
                automatic logic signed [PRODUCT_W-1:0] low_ext;

                high_ext = {product_high_q[lane], {LOW_W{1'b0}}};
                low_ext  = {{(PRODUCT_W-LOW_PRODUCT_W){product_low_q[lane][LOW_PRODUCT_W-1]}}, product_low_q[lane]};
                resp_product_o[lane] <= high_ext + low_ext;
                resp_tag_o[lane]     <= stage1_tag_q[lane];
            end
        end
    end

endmodule