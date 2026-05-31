module softmax_scale_pipeline #(
    parameter int DATA_WIDTH = 8,
    parameter int SA_DIM = 16,
    parameter int VECTOR_DIM = 49,
    parameter int ROW_LEN_W = $clog2(VECTOR_DIM + 1),
    parameter int DSP_LANES = SA_DIM,
    parameter int DSP_A_W = 25,
    parameter int DSP_B_W = 18,
    parameter int DSP_P_W = DSP_A_W + DSP_B_W,
    parameter int DSP_TAG_W = 8
) (
    input  logic                         clk,
    input  logic                         rst_n,
    input  logic                         clear_i,
    input  logic                         req_valid_i,
    output logic                         req_ready_o,
    input  logic [ROW_LEN_W-1:0]         req_col_i,
    input  logic signed [DATA_WIDTH-1:0] req_row_max_i,
    input  logic signed [DATA_WIDTH-1:0] masked_row_i [VECTOR_DIM],
    input  logic                         pass_row_i [VECTOR_DIM],
    input  logic signed [31:0]           input_scale_m_i,
    input  logic signed [7:0]            input_scale_shift_i,
    output logic                         out_valid_o,
    output logic                         out_last_o,
    output logic [ROW_LEN_W-1:0]         out_col_o,
    output logic [DATA_WIDTH-1:0]        out_chunk_o [SA_DIM],
    output logic                         out_pass_o [SA_DIM],

    output logic [DSP_LANES-1:0]         dsp_req_valid,
    output logic [DSP_LANES-1:0]         dsp_req_a_signed,
    output logic [DSP_LANES-1:0]         dsp_req_b_signed,
    output logic [DSP_A_W-1:0]           dsp_req_a [DSP_LANES],
    output logic [DSP_B_W-1:0]           dsp_req_b [DSP_LANES],
    output logic [DSP_TAG_W-1:0]         dsp_req_tag [DSP_LANES],

    input  logic [DSP_LANES-1:0]         dsp_resp_valid,
    input  logic signed [DSP_P_W-1:0]    dsp_resp_product [DSP_LANES],
    input  logic [DSP_TAG_W-1:0]         dsp_resp_tag [DSP_LANES]
);

    localparam logic [ROW_LEN_W-1:0] LAST_COL =
        (VECTOR_DIM > SA_DIM) ? ROW_LEN_W'(VECTOR_DIM - SA_DIM) : '0;
    localparam int MAX_CODE = (1 << DATA_WIDTH) - 1;
    localparam int DIFF_WIDTH = DATA_WIDTH + 1;
    localparam int PRODUCT_WIDTH = DIFF_WIDTH + 32;
    localparam int PRODUCT_EXT_WIDTH = PRODUCT_WIDTH + 1;
    localparam int SHIFT_LIMIT = PRODUCT_EXT_WIDTH;
    localparam int SHIFT_AMT_WIDTH = $clog2(SHIFT_LIMIT + 1);
    localparam int SHIFT_LOW_BITS = 3;
    localparam int SHIFT_HIGH_BITS = SHIFT_AMT_WIDTH - SHIFT_LOW_BITS;
    localparam int SHIFT_LOW_SPAN = 1 << SHIFT_LOW_BITS;
    localparam int HIGH_W = 18;
    localparam int LOW_W = 32 - HIGH_W;
    localparam int LOW_PRODUCT_W = DIFF_WIDTH + LOW_W + 1;
    localparam int LANE_GROUPS = (SA_DIM + DSP_LANES - 1) / DSP_LANES;
    localparam int GROUP_W = (LANE_GROUPS > 1) ? $clog2(LANE_GROUPS) : 1;

    localparam logic [DSP_TAG_W-1:0] TAG_SCALE_LOW  = DSP_TAG_W'(8'h51);
    localparam logic [DSP_TAG_W-1:0] TAG_SCALE_HIGH = DSP_TAG_W'(8'h52);

    initial begin
        if (DSP_LANES <= 0)
            $error("softmax_scale_pipeline requires DSP_LANES > 0");
        if (DSP_LANES > SA_DIM)
            $error("softmax_scale_pipeline expects DSP_LANES <= SA_DIM");
        if (DSP_A_W < 25 || DSP_B_W < 18)
            $error("softmax_scale_pipeline shared DSP lane widths must cover signed 25x18 requests");
    end

    typedef enum logic [1:0] {
        SCALE_IDLE       = 2'd0,
        SCALE_ISSUE_HIGH = 2'd1,
        SCALE_STORE      = 2'd2
    } scale_state_t;

    scale_state_t state_q;
    logic [GROUP_W-1:0] group_q;

    logic                         req_fire;
    logic                         group_last;
    logic                         issue_low;
    logic                         issue_high;
    logic                         issue_from_input;
    logic [GROUP_W-1:0]           issue_group;

    logic                         scale_last_q;
    logic [ROW_LEN_W-1:0]         scale_col_q;
    logic signed [31:0]           scale_m_q;
    logic signed [7:0]            scale_shift_q;
    logic signed [DIFF_WIDTH-1:0] scale_diff_q [SA_DIM];
    logic                         scale_pass_q [SA_DIM];
    logic signed [PRODUCT_WIDTH-1:0] scale_product_low_q [SA_DIM];

    logic                         scale_shift_right_q;
    logic                         scale_shift_left_q;
    logic [SHIFT_LOW_BITS-1:0]    scale_shift_low_q;
    logic [SHIFT_HIGH_BITS-1:0]   scale_shift_high_q;
    logic                         scale_right_drop_q;
    logic [PRODUCT_EXT_WIDTH-1:0] scale_round_bias_q;
    logic [PRODUCT_EXT_WIDTH-1:0] scale_left_threshold_q;

    logic                         scale_norm_valid_q;
    logic                         scale_norm_last_q;
    logic [ROW_LEN_W-1:0]         scale_norm_col_q;
    logic [DATA_WIDTH-1:0]        scale_norm_chunk_q [SA_DIM];
    logic                         scale_norm_pass_q [SA_DIM];
    logic                         valid_out_expected_q;

    function automatic int group_base(input logic [GROUP_W-1:0] group);
        group_base = int'(group) * DSP_LANES;
    endfunction

    function automatic logic signed [63:0] sext_dsp_product(
        input logic signed [DSP_P_W-1:0] product
    );
        sext_dsp_product = {{(64-DSP_P_W){product[DSP_P_W-1]}}, product};
    endfunction

    function automatic logic last_col(input logic [ROW_LEN_W-1:0] col);
        begin
            last_col = (col >= LAST_COL);
        end
    endfunction

    function automatic logic [PRODUCT_EXT_WIDTH-1:0] round_bias_for_shift(
        input logic                         shift_right,
        input logic [SHIFT_AMT_WIDTH-1:0]   shift_amt
    );
        begin
            round_bias_for_shift = '0;
            if (shift_right && (shift_amt != '0) && (shift_amt < SHIFT_AMT_WIDTH'(SHIFT_LIMIT)))
                round_bias_for_shift[shift_amt - 1'b1] = 1'b1;
        end
    endfunction

    function automatic logic [PRODUCT_EXT_WIDTH-1:0] left_threshold_for_shift(
        input logic                         shift_left,
        input logic [SHIFT_AMT_WIDTH-1:0]   shift_amt
    );
        begin
            if (!shift_left)
                left_threshold_for_shift = PRODUCT_EXT_WIDTH'(MAX_CODE);
            else if (shift_amt >= SHIFT_AMT_WIDTH'(DATA_WIDTH))
                left_threshold_for_shift = '0;
            else
                left_threshold_for_shift = PRODUCT_EXT_WIDTH'(MAX_CODE) >> shift_amt;
        end
    endfunction

    function automatic logic [PRODUCT_EXT_WIDTH-1:0] scale_product_to_shift_stage(
        input logic signed [PRODUCT_WIDTH-1:0] product,
        input logic                            shift_right,
        input logic                            shift_left,
        input logic                            right_drop,
        input logic [SHIFT_LOW_BITS-1:0]       shift_low,
        input logic [PRODUCT_EXT_WIDTH-1:0]    round_bias,
        input logic [PRODUCT_EXT_WIDTH-1:0]    left_threshold
    );
        logic [PRODUCT_EXT_WIDTH-1:0] product_u;
        logic [PRODUCT_EXT_WIDTH-1:0] rounded_u;
        begin
            product_u = PRODUCT_EXT_WIDTH'(product);
            rounded_u = '0;

            if ((product <= '0) || right_drop) begin
                scale_product_to_shift_stage = '0;
            end else if (shift_right) begin
                rounded_u = product_u + round_bias;
                scale_product_to_shift_stage = rounded_u >> shift_low;
            end else if (shift_left) begin
                if (product_u > left_threshold)
                    scale_product_to_shift_stage = PRODUCT_EXT_WIDTH'(MAX_CODE + 1);
                else
                    scale_product_to_shift_stage = product_u << shift_low;
            end else begin
                scale_product_to_shift_stage = product_u;
            end
        end
    endfunction

    function automatic logic [DATA_WIDTH-1:0] clamp_lut_domain(input logic [PRODUCT_EXT_WIDTH-1:0] value);
        begin
            if (value > PRODUCT_EXT_WIDTH'(MAX_CODE))
                clamp_lut_domain = DATA_WIDTH'(MAX_CODE);
            else
                clamp_lut_domain = value[DATA_WIDTH-1:0];
        end
    endfunction

    function automatic logic [DATA_WIDTH-1:0] scale_shift_high_to_lut_domain(
        input logic [PRODUCT_EXT_WIDTH-1:0] value,
        input logic                         shift_right,
        input logic                         shift_left,
        input logic [SHIFT_HIGH_BITS-1:0]   shift_high
    );
        logic [PRODUCT_EXT_WIDTH-1:0] shifted_u;
        begin
            shifted_u = value;
            if (shift_right) begin
                unique case (shift_high)
                    SHIFT_HIGH_BITS'(0): shifted_u = value;
                    SHIFT_HIGH_BITS'(1): shifted_u = value >> SHIFT_LOW_SPAN;
                    SHIFT_HIGH_BITS'(2): shifted_u = value >> (2 * SHIFT_LOW_SPAN);
                    SHIFT_HIGH_BITS'(3): shifted_u = value >> (3 * SHIFT_LOW_SPAN);
                    SHIFT_HIGH_BITS'(4): shifted_u = value >> (4 * SHIFT_LOW_SPAN);
                    SHIFT_HIGH_BITS'(5): shifted_u = value >> (5 * SHIFT_LOW_SPAN);
                    default:             shifted_u = '0;
                endcase
            end else if (shift_left && (shift_high != '0)) begin
                if (value != '0)
                    shifted_u = PRODUCT_EXT_WIDTH'(MAX_CODE + 1);
                else
                    shifted_u = '0;
            end

            scale_shift_high_to_lut_domain = clamp_lut_domain(shifted_u);
        end
    endfunction

    function automatic logic [SHIFT_AMT_WIDTH-1:0] bounded_shift_amt(input logic signed [7:0] shift);
        int signed shift_int;
        int unsigned abs_shift;
        begin
            shift_int = int'(shift);
            if (shift_int < 0)
                abs_shift = unsigned'(-shift_int);
            else
                abs_shift = unsigned'(shift_int);

            if (abs_shift >= SHIFT_LIMIT)
                bounded_shift_amt = SHIFT_AMT_WIDTH'(SHIFT_LIMIT);
            else
                bounded_shift_amt = SHIFT_AMT_WIDTH'(abs_shift);
        end
    endfunction

    assign req_ready_o = (state_q == SCALE_IDLE);
    assign req_fire = req_valid_i && req_ready_o;
    assign group_last = (group_q == GROUP_W'(LANE_GROUPS - 1));
    assign issue_low = req_fire || ((state_q == SCALE_STORE) && !group_last);
    assign issue_high = (state_q == SCALE_ISSUE_HIGH);
    assign issue_from_input = req_fire;
    assign issue_group = req_fire ? '0 : (group_q + GROUP_W'(1));

    assign out_valid_o = scale_norm_valid_q;
    assign out_last_o  = scale_norm_last_q;
    assign out_col_o   = scale_norm_col_q;

    always_comb begin
        for (int lane = 0; lane < SA_DIM; lane++) begin
            out_chunk_o[lane] = scale_norm_chunk_q[lane];
            out_pass_o[lane] = scale_norm_pass_q[lane];
        end
    end

    always_comb begin
        dsp_req_valid = '0;
        dsp_req_a_signed = '0;
        dsp_req_b_signed = '0;
        for (int lane = 0; lane < DSP_LANES; lane++) begin
            automatic int elem_idx;
            automatic int row_idx;
            automatic int signed abs_diff;
            automatic logic signed [DIFF_WIDTH-1:0] diff_value;
            automatic logic pass_value;

            dsp_req_a[lane] = '0;
            dsp_req_b[lane] = '0;
            dsp_req_tag[lane] = '0;

            elem_idx = group_base(issue_high ? group_q : issue_group) + lane;
            row_idx = int'(req_col_i) + elem_idx;
            abs_diff = 0;
            diff_value = '0;
            pass_value = 1'b0;

            if (elem_idx < SA_DIM) begin
                if (issue_from_input) begin
                    if ((row_idx < VECTOR_DIM) && pass_row_i[row_idx]) begin
                        abs_diff = int'(req_row_max_i) - int'(masked_row_i[row_idx]);
                        diff_value = DIFF_WIDTH'(abs_diff);
                        pass_value = 1'b1;
                    end
                end else begin
                    diff_value = scale_diff_q[elem_idx];
                    pass_value = scale_pass_q[elem_idx];
                end
            end

            if ((elem_idx < SA_DIM) && pass_value && issue_low) begin
                dsp_req_valid[lane] = 1'b1;
                dsp_req_a_signed[lane] = 1'b1;
                dsp_req_b_signed[lane] = 1'b0;
                dsp_req_a[lane] = {{(DSP_A_W-DIFF_WIDTH){diff_value[DIFF_WIDTH-1]}}, diff_value};
                dsp_req_b[lane] = DSP_B_W'({1'b0, (issue_from_input ? input_scale_m_i[LOW_W-1:0] : scale_m_q[LOW_W-1:0])});
                dsp_req_tag[lane] = TAG_SCALE_LOW;
            end else if ((elem_idx < SA_DIM) && pass_value && issue_high) begin
                automatic logic signed [HIGH_W-1:0] multiplier_high;

                multiplier_high = scale_m_q[31:LOW_W];
                dsp_req_valid[lane] = 1'b1;
                dsp_req_a_signed[lane] = 1'b1;
                dsp_req_b_signed[lane] = 1'b1;
                dsp_req_a[lane] = {{(DSP_A_W-DIFF_WIDTH){diff_value[DIFF_WIDTH-1]}}, diff_value};
                dsp_req_b[lane] = {{(DSP_B_W-HIGH_W){multiplier_high[HIGH_W-1]}}, multiplier_high};
                dsp_req_tag[lane] = TAG_SCALE_HIGH;
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || clear_i) begin
            state_q <= SCALE_IDLE;
            group_q <= '0;
            scale_last_q <= 1'b0;
            scale_col_q <= '0;
            scale_m_q <= '0;
            scale_shift_q <= '0;
            scale_shift_right_q <= 1'b0;
            scale_shift_left_q <= 1'b0;
            scale_shift_low_q <= '0;
            scale_shift_high_q <= '0;
            scale_right_drop_q <= 1'b0;
            scale_round_bias_q <= '0;
            scale_left_threshold_q <= '0;
            scale_norm_valid_q <= 1'b0;
            scale_norm_last_q <= 1'b0;
            scale_norm_col_q <= '0;
            valid_out_expected_q <= 1'b0;

            for (int lane = 0; lane < SA_DIM; lane++) begin
                scale_diff_q[lane] <= '0;
                scale_pass_q[lane] <= 1'b0;
                scale_product_low_q[lane] <= '0;
                scale_norm_chunk_q[lane] <= '0;
                scale_norm_pass_q[lane] <= 1'b0;
            end
        end else begin
            scale_norm_valid_q <= 1'b0;
            valid_out_expected_q <= (state_q == SCALE_STORE) && group_last;

            unique case (state_q)
                SCALE_IDLE: begin
                    if (req_fire) begin
                        automatic logic [SHIFT_AMT_WIDTH-1:0] shift_amt;

                        shift_amt = bounded_shift_amt(input_scale_shift_i);
                        scale_last_q <= last_col(req_col_i);
                        scale_col_q <= req_col_i;
                        scale_m_q <= input_scale_m_i;
                        scale_shift_q <= input_scale_shift_i;
                        scale_shift_right_q <= (input_scale_shift_i > 0);
                        scale_shift_left_q <= (input_scale_shift_i < 0);
                        scale_shift_low_q <= shift_amt[SHIFT_LOW_BITS-1:0];
                        scale_shift_high_q <= shift_amt[SHIFT_AMT_WIDTH-1:SHIFT_LOW_BITS];
                        scale_right_drop_q <= (input_scale_shift_i > 0) && (shift_amt >= SHIFT_AMT_WIDTH'(SHIFT_LIMIT));
                        scale_round_bias_q <= round_bias_for_shift((input_scale_shift_i > 0), shift_amt);
                        scale_left_threshold_q <= left_threshold_for_shift((input_scale_shift_i < 0), shift_amt);
                        group_q <= '0;

                        for (int lane = 0; lane < SA_DIM; lane++) begin
                            automatic int row_idx;
                            automatic int signed abs_diff;

                            row_idx = int'(req_col_i) + lane;
                            if ((row_idx < VECTOR_DIM) && pass_row_i[row_idx]) begin
                                abs_diff = int'(req_row_max_i) - int'(masked_row_i[row_idx]);
                                scale_diff_q[lane] <= DIFF_WIDTH'(abs_diff);
                                scale_pass_q[lane] <= 1'b1;
                            end else begin
                                scale_diff_q[lane] <= '0;
                                scale_pass_q[lane] <= 1'b0;
                            end
                            scale_product_low_q[lane] <= '0;
                            scale_norm_chunk_q[lane] <= '0;
                            scale_norm_pass_q[lane] <= 1'b0;
                        end

                        state_q <= SCALE_ISSUE_HIGH;
                    end
                end

                SCALE_ISSUE_HIGH: begin
                    for (int lane = 0; lane < DSP_LANES; lane++) begin
                        automatic int elem_idx;

                        elem_idx = group_base(group_q) + lane;
                        if ((elem_idx < SA_DIM) && dsp_resp_valid[lane] && (dsp_resp_tag[lane] == TAG_SCALE_LOW))
                            scale_product_low_q[elem_idx] <= {{(PRODUCT_WIDTH-LOW_PRODUCT_W){dsp_resp_product[lane][LOW_PRODUCT_W-1]}}, dsp_resp_product[lane][LOW_PRODUCT_W-1:0]};
                    end
                    state_q <= SCALE_STORE;
                end

                SCALE_STORE: begin
                    for (int lane = 0; lane < DSP_LANES; lane++) begin
                        automatic int elem_idx;
                        automatic logic signed [PRODUCT_WIDTH-1:0] product_high_ext;
                        automatic logic signed [PRODUCT_WIDTH-1:0] product;
                        automatic logic [PRODUCT_EXT_WIDTH-1:0] shift_value;

                        elem_idx = group_base(group_q) + lane;
                        if ((elem_idx < SA_DIM) && dsp_resp_valid[lane] && (dsp_resp_tag[lane] == TAG_SCALE_HIGH)) begin
                            product_high_ext = PRODUCT_WIDTH'(sext_dsp_product(dsp_resp_product[lane]) <<< LOW_W);
                            product = product_high_ext + scale_product_low_q[elem_idx];
                            shift_value = scale_product_to_shift_stage(
                                product,
                                scale_shift_right_q,
                                scale_shift_left_q,
                                scale_right_drop_q,
                                scale_shift_low_q,
                                scale_round_bias_q,
                                scale_left_threshold_q
                            );

                            if (scale_pass_q[elem_idx]) begin
                                scale_norm_chunk_q[elem_idx] <= scale_shift_high_to_lut_domain(
                                    shift_value,
                                    scale_shift_right_q,
                                    scale_shift_left_q,
                                    scale_shift_high_q
                                );
                                scale_norm_pass_q[elem_idx] <= 1'b1;
                            end else begin
                                scale_norm_chunk_q[elem_idx] <= '0;
                                scale_norm_pass_q[elem_idx] <= 1'b0;
                            end
                        end
                    end

                    if (group_last) begin
                        scale_norm_valid_q <= 1'b1;
                        scale_norm_last_q <= scale_last_q;
                        scale_norm_col_q <= scale_col_q;
                        group_q <= '0;
                        state_q <= SCALE_IDLE;
                    end else begin
                        group_q <= group_q + GROUP_W'(1);
                        state_q <= SCALE_ISSUE_HIGH;
                    end
                end

                default: begin
                    state_q <= SCALE_IDLE;
                end
            endcase
        end
    end

`ifndef SYNTHESIS
    always_ff @(posedge clk) begin
        if (rst_n && !clear_i) begin
            if (out_valid_o && !valid_out_expected_q)
                $error("softmax_scale_pipeline emitted folded chunk outside final group");
            for (int lane = 0; lane < DSP_LANES; lane++) begin
                if (dsp_resp_valid[lane]) begin
                    unique case (dsp_resp_tag[lane])
                        TAG_SCALE_LOW, TAG_SCALE_HIGH: begin
                        end
                        default: $error("softmax_scale_pipeline consumed unexpected DSP tag %0h", dsp_resp_tag[lane]);
                    endcase
                end
            end
        end
    end
`endif

endmodule