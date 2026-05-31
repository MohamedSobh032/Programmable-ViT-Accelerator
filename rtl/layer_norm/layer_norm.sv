module layer_norm #(
    parameter int DATA_W      = 8,
    parameter int CHUNK_SIZE  = 16,
    parameter int MAX_CHUNKS  = 96,
    parameter int CHUNK_CNT_W = $clog2(MAX_CHUNKS + 1),
    parameter int DSP_LANES   = CHUNK_SIZE,
    parameter int DSP_A_W     = 25,
    parameter int DSP_B_W     = 18,
    parameter int DSP_P_W     = DSP_A_W + DSP_B_W,
    parameter int DSP_TAG_W   = 8
)(
    input  logic                            clk,
    input  logic                            rst_n,

    input  logic [CHUNK_CNT_W-1:0]          num_chunks,
    input  logic signed [7:0]               cfg_z_x,
    input  logic signed [7:0]               cfg_z_y,
    input  logic        [4:0]               cfg_n_gamma,

    input  logic                            chunk_valid,
    output logic                            ready,
    input  logic signed [DATA_W-1:0]        chunk_in [CHUNK_SIZE],

    output logic                            valid_out,
    output logic signed [DATA_W-1:0]        data_out [CHUNK_SIZE],

    output logic [CHUNK_CNT_W-1:0]          param_rd_addr,
    input  logic signed [DATA_W-1:0]        param_gamma [CHUNK_SIZE],
    input  logic signed [15:0]              param_beta  [CHUNK_SIZE],

    output logic [DSP_LANES-1:0]            dsp_req_valid,
    output logic [DSP_LANES-1:0]            dsp_req_a_signed,
    output logic [DSP_LANES-1:0]            dsp_req_b_signed,
    output logic [DSP_A_W-1:0]              dsp_req_a [DSP_LANES],
    output logic [DSP_B_W-1:0]              dsp_req_b [DSP_LANES],
    output logic [DSP_TAG_W-1:0]            dsp_req_tag [DSP_LANES],

    input  logic [DSP_LANES-1:0]            dsp_resp_valid,
    input  logic signed [DSP_P_W-1:0]       dsp_resp_product [DSP_LANES],
    input  logic [DSP_TAG_W-1:0]            dsp_resp_tag [DSP_LANES]
);

    localparam int SHIFT_LEN = $clog2(CHUNK_SIZE);
    localparam int LANE_GROUPS = (CHUNK_SIZE + DSP_LANES - 1) / DSP_LANES;
    localparam int GROUP_W = (LANE_GROUPS > 1) ? $clog2(LANE_GROUPS) : 1;

    localparam int DEV_W = 21;
    localparam int PROD_W = DEV_W + 16;
    localparam int PROD_LOW_W = 16;
    localparam int PROD_HIGH_W = PROD_W - PROD_LOW_W;
    localparam int C_QC_PRODUCT_W = 13 + 10;

    localparam int VAR_OPS = 5;
    localparam int VAR_OP_W = 3;
    localparam int ACC_SUM_SQ_LOW_W = 14;
    localparam int ABS_SUM_LOW_W = 17;

    localparam logic [DSP_TAG_W-1:0] TAG_LOAD_SQ    = DSP_TAG_W'(8'h11);
    localparam logic [DSP_TAG_W-1:0] TAG_VAR_C_LO   = DSP_TAG_W'(8'h21);
    localparam logic [DSP_TAG_W-1:0] TAG_VAR_C_HI   = DSP_TAG_W'(8'h22);
    localparam logic [DSP_TAG_W-1:0] TAG_VAR_SUM_LO = DSP_TAG_W'(8'h23);
    localparam logic [DSP_TAG_W-1:0] TAG_VAR_SUM_HL = DSP_TAG_W'(8'h24);
    localparam logic [DSP_TAG_W-1:0] TAG_VAR_SUM_HI = DSP_TAG_W'(8'h25);
    localparam logic [DSP_TAG_W-1:0] TAG_OUT_DEV    = DSP_TAG_W'(8'h31);
    localparam logic [DSP_TAG_W-1:0] TAG_OUT_G_LO   = DSP_TAG_W'(8'h32);
    localparam logic [DSP_TAG_W-1:0] TAG_OUT_G_HI   = DSP_TAG_W'(8'h33);

    initial begin
        if ((CHUNK_SIZE <= 0) || ((CHUNK_SIZE & (CHUNK_SIZE - 1)) != 0))
            $error("layer_norm requires power-of-two CHUNK_SIZE for reduction sizing");
        if (DSP_LANES <= 0)
            $error("layer_norm requires DSP_LANES > 0");
        if (DSP_LANES > CHUNK_SIZE)
            $error("layer_norm expects DSP_LANES <= CHUNK_SIZE");
        if (DSP_A_W < 25 || DSP_B_W < 18)
            $error("layer_norm shared DSP lane widths must cover signed 25x18 requests");
    end

    typedef enum logic [3:0] {
        IDLE            = 4'd0,
        LOAD_ACC        = 4'd1,
        VAR_ISSUE       = 4'd2,
        VAR_WAIT        = 4'd3,
        VAR_FINISH      = 4'd4,
        ISQRT_WAIT      = 4'd5,
        OUT_PREFETCH    = 4'd6,
        OUT_DEV         = 4'd7,
        OUT_GAMMA_LO    = 4'd8,
        OUT_GAMMA_HI    = 4'd9,
        OUT_EMIT_GROUP  = 4'd10
    } state_t;

    state_t current_state;

    logic [CHUNK_CNT_W-1:0]      max_chunks_reg;
    logic signed [7:0]           z_x_reg;
    logic signed [7:0]           z_y_reg;
    logic        [4:0]           n_gamma_reg;
    logic signed [12:0]          c_reg;

    logic [CHUNK_SIZE*DATA_W-1:0] row_fifo [MAX_CHUNKS];
    logic [CHUNK_CNT_W-1:0]       wr_ptr;
    logic [CHUNK_CNT_W-1:0]       rd_ptr;
    logic                         row_fifo_wr_en;
    logic [CHUNK_CNT_W-1:0]       row_fifo_wr_addr;
    logic [CHUNK_SIZE*DATA_W-1:0] row_fifo_wr_data;

    logic signed [31:0]           acc_sum;
    logic signed [31:0]           acc_sum_sq;

    logic signed [9:0]            load_q_buf [CHUNK_SIZE];
    logic [GROUP_W-1:0]           load_group_q;
    logic                         load_fold_active;
    logic                         load_resp_valid_q;
    logic signed [13:0]           load_resp_sum_q;
    logic                         load_resp_last_group_q;
    logic                         load_resp_last_chunk_q;

    logic [VAR_OP_W-1:0]          var_issue_idx;
    logic [VAR_OP_W-1:0]          var_resp_count;
    logic [63:0]                  var_sum_sq_x_C_acc;
    logic [63:0]                  var_sum_squared_acc;

    logic        [39:0]           reg_var;
    logic        [15:0]           reg_isqrt;
    logic signed [31:0]           reg_acc_sum;
    logic signed [12:0]           reg_C_lat;

    logic signed [DATA_W-1:0]     out_gamma_q [CHUNK_SIZE];
    logic signed [15:0]           out_beta_q [CHUNK_SIZE];
    logic signed [PROD_W-1:0]     out_prod_q [CHUNK_SIZE];
    logic signed [63:0]           out_prod_g_low_q [CHUNK_SIZE];
    logic [GROUP_W-1:0]           out_group_q;

    logic                         input_accept;
    logic                         load_issue_valid;
    logic [GROUP_W-1:0]           load_issue_group;
    logic signed [13:0]           load_issue_sum;
    logic                         load_issue_last_group;
    logic                         load_issue_last_chunk;
    logic [CHUNK_CNT_W-1:0]       active_chunk_count;
    logic [CHUNK_CNT_W-1:0]       accepted_chunk_index;

    logic                         dev_launch;
    logic [CHUNK_CNT_W-1:0]       dev_launch_addr;
    logic [GROUP_W-1:0]           dev_launch_group;
    logic                         out_group_last;
    logic                         out_chunk_last;
    logic signed [DATA_W-1:0]     emit_norm [DSP_LANES];

    logic [VAR_OP_W-1:0]          var_issue_count;
    logic [VAR_OP_W-1:0]          var_resp_hits;
    logic [63:0]                  var_sum_sq_x_C_add;
    logic [63:0]                  var_sum_squared_add;
    logic [39:0]                  var_clamped;
    logic signed [63:0]           var_signed;
    logic [39:0]                  var_lut_in;
    logic [15:0]                  isqrt_data;
    logic                         valid_out_expected_q;

    function automatic int group_base(input logic [GROUP_W-1:0] group);
        group_base = int'(group) * DSP_LANES;
    endfunction

    function automatic logic signed [9:0] centered_q(
        input logic signed [DATA_W-1:0] raw,
        input logic signed [7:0] z
    );
        centered_q = $signed({{2{raw[DATA_W-1]}}, raw}) - $signed({{2{z[7]}}, z});
    endfunction

    function automatic logic signed [63:0] sext_dsp_product(
        input logic signed [DSP_P_W-1:0] product
    );
        sext_dsp_product = {{(64-DSP_P_W){product[DSP_P_W-1]}}, product};
    endfunction

    function automatic logic signed [DATA_W-1:0] clamp_i8(input logic signed [31:0] value);
        begin
            if (value > 32'sd127)
                clamp_i8 = 8'sd127;
            else if (value < -32'sd128)
                clamp_i8 = -8'sd128;
            else
                clamp_i8 = value[DATA_W-1:0];
        end
    endfunction

    function automatic logic signed [DATA_W-1:0] norm_from_prod_g(
        input logic signed [63:0] prod_g,
        input logic signed [15:0] beta,
        input logic signed [7:0] z_y,
        input logic [4:0] n_gamma
    );
        logic [5:0] total_s;
        logic signed [63:0] shifted64;
        logic signed [31:0] shifted32;
        logic round_bit;
        logic signed [31:0] y_int;
        begin
            total_s = 6'd16 + 6'(n_gamma);
            shifted64 = prod_g >>> total_s;
            shifted32 = shifted64[31:0];
            round_bit = prod_g[total_s - 1'b1];
            y_int = shifted32 + 32'(round_bit) + 32'(signed'(beta)) + 32'(signed'(z_y));
            norm_from_prod_g = clamp_i8(y_int);
        end
    endfunction

    always_comb begin
        row_fifo_wr_en   = input_accept;
        row_fifo_wr_addr = (current_state == IDLE) ? '0 : wr_ptr;
        row_fifo_wr_data = '0;
        for (int i = 0; i < CHUNK_SIZE; i++)
            row_fifo_wr_data[i*DATA_W +: DATA_W] = chunk_in[i];
    end

    always_ff @(posedge clk) begin
        if (row_fifo_wr_en)
            row_fifo[row_fifo_wr_addr] <= row_fifo_wr_data;
    end

    assign active_chunk_count   = (current_state == IDLE) ? num_chunks : max_chunks_reg;
    assign accepted_chunk_index = (current_state == IDLE) ? '0 : wr_ptr;
    assign ready = (current_state == IDLE)
                || ((current_state == LOAD_ACC) && !load_fold_active && (wr_ptr < max_chunks_reg));
    assign input_accept = chunk_valid && ready;

    always_comb begin
        load_issue_valid = 1'b0;
        load_issue_group = load_group_q;
        load_issue_sum = '0;
        load_issue_last_group = 1'b0;
        load_issue_last_chunk = 1'b0;

        if (input_accept) begin
            load_issue_valid = 1'b1;
            load_issue_group = '0;
            load_issue_last_group = (LANE_GROUPS == 1);
            load_issue_last_chunk = (accepted_chunk_index == (active_chunk_count - CHUNK_CNT_W'(1)));
        end else if ((current_state == LOAD_ACC) && load_fold_active) begin
            load_issue_valid = 1'b1;
            load_issue_group = load_group_q;
            load_issue_last_group = (load_group_q == GROUP_W'(LANE_GROUPS - 1));
            load_issue_last_chunk = (wr_ptr == max_chunks_reg);
        end

        if (load_issue_valid) begin
            for (int lane = 0; lane < DSP_LANES; lane++) begin
                automatic int elem_idx;
                automatic logic signed [9:0] q_value;

                elem_idx = group_base(load_issue_group) + lane;
                q_value = '0;
                if (elem_idx < CHUNK_SIZE) begin
                    if (input_accept)
                        q_value = centered_q(chunk_in[elem_idx], (current_state == IDLE) ? cfg_z_x : z_x_reg);
                    else
                        q_value = load_q_buf[elem_idx];
                    load_issue_sum += 14'(q_value);
                end
            end
        end
    end

    assign out_group_last = (out_group_q == GROUP_W'(LANE_GROUPS - 1));
    assign out_chunk_last = (rd_ptr == max_chunks_reg - CHUNK_CNT_W'(1));

    always_comb begin
        dev_launch = 1'b0;
        dev_launch_addr = rd_ptr;
        dev_launch_group = out_group_q;

        if (current_state == OUT_DEV) begin
            dev_launch = 1'b1;
            dev_launch_addr = rd_ptr;
            dev_launch_group = '0;
        end else if ((current_state == OUT_EMIT_GROUP) && !(out_group_last && out_chunk_last)) begin
            dev_launch = 1'b1;
            if (out_group_last) begin
                dev_launch_addr = rd_ptr + CHUNK_CNT_W'(1);
                dev_launch_group = '0;
            end else begin
                dev_launch_addr = rd_ptr;
                dev_launch_group = out_group_q + GROUP_W'(1);
            end
        end
    end

    always_comb begin
        param_rd_addr = rd_ptr;
        if (current_state == OUT_GAMMA_HI && out_group_last && !out_chunk_last)
            param_rd_addr = rd_ptr + CHUNK_CNT_W'(1);
        else if (current_state == VAR_ISSUE || current_state == VAR_WAIT || current_state == VAR_FINISH || current_state == ISQRT_WAIT)
            param_rd_addr = '0;
    end

    always_comb begin
        dsp_req_valid = '0;
        dsp_req_a_signed = '0;
        dsp_req_b_signed = '0;
        for (int lane = 0; lane < DSP_LANES; lane++) begin
            dsp_req_a[lane] = '0;
            dsp_req_b[lane] = '0;
            dsp_req_tag[lane] = '0;
        end

        if (load_issue_valid) begin
            for (int lane = 0; lane < DSP_LANES; lane++) begin
                automatic int elem_idx;
                automatic logic signed [9:0] q_value;

                elem_idx = group_base(load_issue_group) + lane;
                if (elem_idx < CHUNK_SIZE) begin
                    if (input_accept)
                        q_value = centered_q(chunk_in[elem_idx], (current_state == IDLE) ? cfg_z_x : z_x_reg);
                    else
                        q_value = load_q_buf[elem_idx];
                    dsp_req_valid[lane] = 1'b1;
                    dsp_req_a_signed[lane] = 1'b1;
                    dsp_req_b_signed[lane] = 1'b1;
                    dsp_req_a[lane] = {{(DSP_A_W-10){q_value[9]}}, q_value};
                    dsp_req_b[lane] = {{(DSP_B_W-10){q_value[9]}}, q_value};
                    dsp_req_tag[lane] = TAG_LOAD_SQ;
                end
            end
        end else if (current_state == VAR_ISSUE) begin
            for (int lane = 0; lane < DSP_LANES; lane++) begin
                automatic int op_idx;
                automatic logic [31:0] abs_sum;

                op_idx = int'(var_issue_idx) + lane;
                abs_sum = acc_sum[31] ? unsigned'(-acc_sum) : unsigned'(acc_sum);
                if (op_idx < VAR_OPS) begin
                    dsp_req_valid[lane] = 1'b1;
                    dsp_req_a_signed[lane] = 1'b0;
                    dsp_req_b_signed[lane] = 1'b0;
                    unique case (op_idx[VAR_OP_W-1:0])
                        3'd0: begin
                            dsp_req_a[lane] = DSP_A_W'(acc_sum_sq[ACC_SUM_SQ_LOW_W-1:0]);
                            dsp_req_b[lane] = DSP_B_W'(c_reg);
                            dsp_req_tag[lane] = TAG_VAR_C_LO;
                        end
                        3'd1: begin
                            dsp_req_a[lane] = DSP_A_W'(acc_sum_sq[31:ACC_SUM_SQ_LOW_W]);
                            dsp_req_b[lane] = DSP_B_W'(c_reg);
                            dsp_req_tag[lane] = TAG_VAR_C_HI;
                        end
                        3'd2: begin
                            dsp_req_a[lane] = DSP_A_W'(abs_sum[ABS_SUM_LOW_W-1:0]);
                            dsp_req_b[lane] = DSP_B_W'(abs_sum[ABS_SUM_LOW_W-1:0]);
                            dsp_req_tag[lane] = TAG_VAR_SUM_LO;
                        end
                        3'd3: begin
                            dsp_req_a[lane] = DSP_A_W'(abs_sum[31:ABS_SUM_LOW_W]);
                            dsp_req_b[lane] = DSP_B_W'(abs_sum[ABS_SUM_LOW_W-1:0]);
                            dsp_req_tag[lane] = TAG_VAR_SUM_HL;
                        end
                        default: begin
                            dsp_req_a[lane] = DSP_A_W'(abs_sum[31:ABS_SUM_LOW_W]);
                            dsp_req_b[lane] = DSP_B_W'(abs_sum[31:ABS_SUM_LOW_W]);
                            dsp_req_tag[lane] = TAG_VAR_SUM_HI;
                        end
                    endcase
                end
            end
        end else if (dev_launch) begin
            for (int lane = 0; lane < DSP_LANES; lane++) begin
                automatic int elem_idx;
                automatic logic signed [DATA_W-1:0] raw_value;
                automatic logic signed [9:0] q_value;
                (* use_dsp = "no" *) automatic logic signed [C_QC_PRODUCT_W-1:0] c_qc_product;
                automatic logic signed [31:0] c_qc_ext;
                automatic logic signed [31:0] dev_ext;
                automatic logic signed [DEV_W-1:0] dev_value;

                elem_idx = group_base(dev_launch_group) + lane;
                if (elem_idx < CHUNK_SIZE) begin
                    raw_value = row_fifo[dev_launch_addr][elem_idx*DATA_W +: DATA_W];
                    q_value = centered_q(raw_value, z_x_reg);
                    c_qc_product = $signed(reg_C_lat) * $signed(q_value);
                    c_qc_ext = {{(32-C_QC_PRODUCT_W){c_qc_product[C_QC_PRODUCT_W-1]}}, c_qc_product};
                    dev_ext = c_qc_ext - reg_acc_sum;
                    dev_value = dev_ext[DEV_W-1:0];
                    dsp_req_valid[lane] = 1'b1;
                    dsp_req_a_signed[lane] = 1'b1;
                    dsp_req_b_signed[lane] = 1'b0;
                    dsp_req_a[lane] = {{(DSP_A_W-DEV_W){dev_value[DEV_W-1]}}, dev_value};
                    dsp_req_b[lane] = DSP_B_W'(reg_isqrt);
                    dsp_req_tag[lane] = TAG_OUT_DEV;
                end
            end
        end else if (current_state == OUT_GAMMA_LO) begin
            for (int lane = 0; lane < DSP_LANES; lane++) begin
                automatic int elem_idx;
                automatic logic [PROD_LOW_W-1:0] prod_low;

                elem_idx = group_base(out_group_q) + lane;
                if ((elem_idx < CHUNK_SIZE) && dsp_resp_valid[lane]) begin
                    prod_low = dsp_resp_product[lane][PROD_LOW_W-1:0];
                    dsp_req_valid[lane] = 1'b1;
                    dsp_req_a_signed[lane] = 1'b0;
                    dsp_req_b_signed[lane] = 1'b1;
                    dsp_req_a[lane] = DSP_A_W'(prod_low);
                    dsp_req_b[lane] = {{(DSP_B_W-DATA_W){out_gamma_q[elem_idx][DATA_W-1]}}, out_gamma_q[elem_idx]};
                    dsp_req_tag[lane] = TAG_OUT_G_LO;
                end
            end
        end else if (current_state == OUT_GAMMA_HI) begin
            for (int lane = 0; lane < DSP_LANES; lane++) begin
                automatic int elem_idx;
                automatic logic signed [PROD_HIGH_W-1:0] prod_high;

                elem_idx = group_base(out_group_q) + lane;
                if (elem_idx < CHUNK_SIZE) begin
                    prod_high = out_prod_q[elem_idx][PROD_W-1:PROD_LOW_W];
                    dsp_req_valid[lane] = 1'b1;
                    dsp_req_a_signed[lane] = 1'b1;
                    dsp_req_b_signed[lane] = 1'b1;
                    dsp_req_a[lane] = {{(DSP_A_W-PROD_HIGH_W){prod_high[PROD_HIGH_W-1]}}, prod_high};
                    dsp_req_b[lane] = {{(DSP_B_W-DATA_W){out_gamma_q[elem_idx][DATA_W-1]}}, out_gamma_q[elem_idx]};
                    dsp_req_tag[lane] = TAG_OUT_G_HI;
                end
            end
        end
    end

    always_comb begin
        var_issue_count = '0;
        if (current_state == VAR_ISSUE) begin
            for (int lane = 0; lane < DSP_LANES; lane++) begin
                if ((int'(var_issue_idx) + lane) < VAR_OPS)
                    var_issue_count++;
            end
        end

        var_resp_hits = '0;
        var_sum_sq_x_C_add = '0;
        var_sum_squared_add = '0;
        if (current_state == VAR_ISSUE || current_state == VAR_WAIT) begin
            for (int lane = 0; lane < DSP_LANES; lane++) begin
                if (dsp_resp_valid[lane]) begin
                    unique case (dsp_resp_tag[lane])
                        TAG_VAR_C_LO: begin
                            var_resp_hits++;
                            var_sum_sq_x_C_add += 64'($unsigned(dsp_resp_product[lane]));
                        end
                        TAG_VAR_C_HI: begin
                            var_resp_hits++;
                            var_sum_sq_x_C_add += 64'($unsigned(dsp_resp_product[lane])) << ACC_SUM_SQ_LOW_W;
                        end
                        TAG_VAR_SUM_LO: begin
                            var_resp_hits++;
                            var_sum_squared_add += 64'($unsigned(dsp_resp_product[lane]));
                        end
                        TAG_VAR_SUM_HL: begin
                            var_resp_hits++;
                            var_sum_squared_add += 64'($unsigned(dsp_resp_product[lane])) << (ABS_SUM_LOW_W + 1);
                        end
                        TAG_VAR_SUM_HI: begin
                            var_resp_hits++;
                            var_sum_squared_add += 64'($unsigned(dsp_resp_product[lane])) << (2 * ABS_SUM_LOW_W);
                        end
                        default: begin
                        end
                    endcase
                end
            end
        end
    end

    always_comb begin
        var_signed = $signed({1'b0, var_sum_sq_x_C_acc[62:0]}) - $signed({1'b0, var_sum_squared_acc[62:0]});
        if (var_signed < 0)
            var_clamped = 40'd0;
        else if (var_signed > 64'sd1099511627775)
            var_clamped = {40{1'b1}};
        else
            var_clamped = var_signed[39:0];
    end

    assign var_lut_in = (current_state == VAR_FINISH) ? var_clamped : reg_var;

    isqrt_log_lut u_isqrt_log_lut (
        .clk    (clk),
        .rst_n  (rst_n),
        .var_in (var_lut_in),
        .data   (isqrt_data)
    );

    always_comb begin
        for (int lane = 0; lane < DSP_LANES; lane++) begin
            automatic int elem_idx;
            automatic logic signed [63:0] prod_g_high;
            automatic logic signed [63:0] prod_g;

            elem_idx = group_base(out_group_q) + lane;
            prod_g_high = sext_dsp_product(dsp_resp_product[lane]) <<< PROD_LOW_W;
            prod_g = prod_g_high + out_prod_g_low_q[elem_idx];
            if (elem_idx < CHUNK_SIZE)
                emit_norm[lane] = norm_from_prod_g(prod_g, out_beta_q[elem_idx], z_y_reg, n_gamma_reg);
            else
                emit_norm[lane] = '0;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            current_state <= IDLE;
            max_chunks_reg <= CHUNK_CNT_W'(6);
            z_x_reg <= 8'sd0;
            z_y_reg <= 8'sd0;
            n_gamma_reg <= 5'd7;
            c_reg <= 13'sd96;
            acc_sum <= '0;
            acc_sum_sq <= '0;
            wr_ptr <= '0;
            rd_ptr <= '0;
            load_group_q <= '0;
            load_fold_active <= 1'b0;
            load_resp_valid_q <= 1'b0;
            load_resp_sum_q <= '0;
            load_resp_last_group_q <= 1'b0;
            load_resp_last_chunk_q <= 1'b0;
            var_issue_idx <= '0;
            var_resp_count <= '0;
            var_sum_sq_x_C_acc <= '0;
            var_sum_squared_acc <= '0;
            reg_var <= '0;
            reg_isqrt <= '0;
            reg_acc_sum <= '0;
            reg_C_lat <= 13'sd96;
            out_group_q <= '0;
            valid_out <= 1'b0;
            valid_out_expected_q <= 1'b0;
            for (int i = 0; i < CHUNK_SIZE; i++) begin
                load_q_buf[i] <= '0;
                out_gamma_q[i] <= '0;
                out_beta_q[i] <= '0;
                out_prod_q[i] <= '0;
                out_prod_g_low_q[i] <= '0;
                data_out[i] <= '0;
            end
        end else begin
            valid_out <= 1'b0;
            valid_out_expected_q <= (current_state == OUT_EMIT_GROUP) && out_group_last;

            load_resp_valid_q <= load_issue_valid;
            load_resp_sum_q <= load_issue_sum;
            load_resp_last_group_q <= load_issue_last_group;
            load_resp_last_chunk_q <= load_issue_last_chunk;

            if (input_accept) begin
                for (int i = 0; i < CHUNK_SIZE; i++)
                    load_q_buf[i] <= centered_q(chunk_in[i], (current_state == IDLE) ? cfg_z_x : z_x_reg);
            end

            if (load_resp_valid_q) begin
                automatic logic [21:0] group_sum_sq;

                group_sum_sq = '0;
                for (int lane = 0; lane < DSP_LANES; lane++) begin
                    if (dsp_resp_valid[lane] && (dsp_resp_tag[lane] == TAG_LOAD_SQ))
                        group_sum_sq += 22'(dsp_resp_product[lane][21:0]);
                end
                acc_sum <= acc_sum + 32'(load_resp_sum_q);
                acc_sum_sq <= acc_sum_sq + 32'(group_sum_sq);
            end

            if (current_state == VAR_ISSUE || current_state == VAR_WAIT) begin
                var_sum_sq_x_C_acc <= var_sum_sq_x_C_acc + var_sum_sq_x_C_add;
                var_sum_squared_acc <= var_sum_squared_acc + var_sum_squared_add;
                var_resp_count <= var_resp_count + var_resp_hits;
            end

            unique case (current_state)
                IDLE: begin
                    if (input_accept) begin
                        max_chunks_reg <= num_chunks;
                        z_x_reg <= cfg_z_x;
                        z_y_reg <= cfg_z_y;
                        n_gamma_reg <= cfg_n_gamma;
                        c_reg <= 13'(num_chunks) <<< SHIFT_LEN;
                        acc_sum <= '0;
                        acc_sum_sq <= '0;
                        wr_ptr <= CHUNK_CNT_W'(1);
                        rd_ptr <= '0;
                        load_group_q <= (LANE_GROUPS > 1) ? GROUP_W'(1) : '0;
                        load_fold_active <= (LANE_GROUPS > 1);
                        current_state <= LOAD_ACC;
                    end
                end

                LOAD_ACC: begin
                    if (input_accept) begin
                        wr_ptr <= wr_ptr + CHUNK_CNT_W'(1);
                        load_group_q <= (LANE_GROUPS > 1) ? GROUP_W'(1) : '0;
                        load_fold_active <= (LANE_GROUPS > 1);
                    end else if (load_fold_active && load_issue_valid) begin
                        if (load_group_q == GROUP_W'(LANE_GROUPS - 1)) begin
                            load_group_q <= '0;
                            load_fold_active <= 1'b0;
                        end else begin
                            load_group_q <= load_group_q + GROUP_W'(1);
                        end
                    end

                    if (load_resp_valid_q && load_resp_last_group_q && load_resp_last_chunk_q) begin
                        var_issue_idx <= '0;
                        var_resp_count <= '0;
                        var_sum_sq_x_C_acc <= '0;
                        var_sum_squared_acc <= '0;
                        current_state <= VAR_ISSUE;
                    end
                end

                VAR_ISSUE: begin
                    var_issue_idx <= var_issue_idx + var_issue_count;
                    if ((int'(var_issue_idx) + int'(var_issue_count)) >= VAR_OPS)
                        current_state <= VAR_WAIT;
                end

                VAR_WAIT: begin
                    if ((int'(var_resp_count) + int'(var_resp_hits)) >= VAR_OPS)
                        current_state <= VAR_FINISH;
                end

                VAR_FINISH: begin
                    reg_var <= var_clamped;
                    reg_acc_sum <= acc_sum;
                    reg_C_lat <= c_reg;
                    current_state <= ISQRT_WAIT;
                end

                ISQRT_WAIT: begin
                    reg_isqrt <= isqrt_data;
                    rd_ptr <= '0;
                    out_group_q <= '0;
                    current_state <= OUT_PREFETCH;
                end

                OUT_PREFETCH: begin
                    current_state <= OUT_DEV;
                end

                OUT_DEV: begin
                    for (int i = 0; i < CHUNK_SIZE; i++) begin
                        out_gamma_q[i] <= param_gamma[i];
                        out_beta_q[i] <= param_beta[i];
                    end
                    out_group_q <= '0;
                    current_state <= OUT_GAMMA_LO;
                end

                OUT_GAMMA_LO: begin
                    for (int lane = 0; lane < DSP_LANES; lane++) begin
                        automatic int elem_idx;

                        elem_idx = group_base(out_group_q) + lane;
                        if ((elem_idx < CHUNK_SIZE) && dsp_resp_valid[lane] && (dsp_resp_tag[lane] == TAG_OUT_DEV))
                            out_prod_q[elem_idx] <= dsp_resp_product[lane][PROD_W-1:0];
                    end
                    current_state <= OUT_GAMMA_HI;
                end

                OUT_GAMMA_HI: begin
                    for (int lane = 0; lane < DSP_LANES; lane++) begin
                        automatic int elem_idx;

                        elem_idx = group_base(out_group_q) + lane;
                        if ((elem_idx < CHUNK_SIZE) && dsp_resp_valid[lane] && (dsp_resp_tag[lane] == TAG_OUT_G_LO))
                            out_prod_g_low_q[elem_idx] <= sext_dsp_product(dsp_resp_product[lane]);
                    end
                    current_state <= OUT_EMIT_GROUP;
                end

                OUT_EMIT_GROUP: begin
                    for (int lane = 0; lane < DSP_LANES; lane++) begin
                        automatic int elem_idx;

                        elem_idx = group_base(out_group_q) + lane;
                        if ((elem_idx < CHUNK_SIZE) && dsp_resp_valid[lane] && (dsp_resp_tag[lane] == TAG_OUT_G_HI))
                            data_out[elem_idx] <= emit_norm[lane];
                    end

                    if (out_group_last)
                        valid_out <= 1'b1;

                    if (out_group_last && out_chunk_last) begin
                        current_state <= IDLE;
                        wr_ptr <= '0;
                        rd_ptr <= '0;
                        out_group_q <= '0;
                    end else begin
                        current_state <= OUT_GAMMA_LO;
                        if (out_group_last) begin
                            rd_ptr <= rd_ptr + CHUNK_CNT_W'(1);
                            out_group_q <= '0;
                            for (int i = 0; i < CHUNK_SIZE; i++) begin
                                out_gamma_q[i] <= param_gamma[i];
                                out_beta_q[i] <= param_beta[i];
                            end
                        end else begin
                            out_group_q <= out_group_q + GROUP_W'(1);
                        end
                    end
                end

                default: begin
                    current_state <= IDLE;
                end
            endcase
        end
    end

`ifndef SYNTHESIS
    always_ff @(posedge clk) begin
        if (rst_n) begin
            if (valid_out && !valid_out_expected_q)
                $error("layer_norm valid_out outside output emit state");
            for (int lane = 0; lane < DSP_LANES; lane++) begin
                if (dsp_resp_valid[lane]) begin
                    unique case (dsp_resp_tag[lane])
                        TAG_LOAD_SQ, TAG_VAR_C_LO, TAG_VAR_C_HI, TAG_VAR_SUM_LO,
                        TAG_VAR_SUM_HL, TAG_VAR_SUM_HI, TAG_OUT_DEV, TAG_OUT_G_LO,
                        TAG_OUT_G_HI: begin
                        end
                        default: $error("layer_norm consumed unexpected DSP tag %0h", dsp_resp_tag[lane]);
                    endcase
                end
            end
        end
    end
`endif

endmodule