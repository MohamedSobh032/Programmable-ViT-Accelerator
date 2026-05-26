module softmax_chunk_datapath #(
    parameter int DATA_WIDTH = 8,
    parameter int SA_DIM = 16,
    parameter int VECTOR_DIM = 49,
    parameter int ROW_LEN_W = $clog2(VECTOR_DIM + 1),
    parameter int EXP_ADDR_WIDTH = 6,
    parameter int SIGMA_ADDR1_WIDTH = 6,
    parameter int SIGMA_ADDR2_WIDTH = 8,
    parameter int SUM_WIDTH = DATA_WIDTH + $clog2(VECTOR_DIM) + 1,
    parameter string EXP_ROM_FILE = "exp_lut.mem",
    parameter string SIGMA_ROM_FILE = "sigma_lut.mem"
) (
    input  logic                         clk,
    input  logic                         rst_n,
    input  logic                         start_i,
    input  logic [ROW_LEN_W-1:0]         start_row_i,
    input  logic signed [DATA_WIDTH-1:0] start_row_max_i,
    input  logic signed [DATA_WIDTH-1:0] context_data_i [SA_DIM],
    input  logic                         context_pass_i [SA_DIM],
    input  logic signed [31:0]           input_scale_m_i,
    input  logic signed [7:0]            input_scale_shift_i,
    output logic [ROW_LEN_W-1:0]         context_row_o,
    output logic [ROW_LEN_W-1:0]         context_col_o,
    output logic                         busy_o,
    output logic                         done_o,
    output logic                         out_valid_o,
    output logic [ROW_LEN_W-1:0]         out_row_o,
    output logic [ROW_LEN_W-1:0]         out_col_o,
    output logic signed [DATA_WIDTH-1:0] out_data_o [SA_DIM]
);

    typedef enum logic [1:0] {
        SM_IDLE  = 2'd0,
        SM_SUM   = 2'd1,
        SM_DRAIN = 2'd2
    } sm_state_e;

    localparam logic [ROW_LEN_W-1:0] LAST_COL =
        (VECTOR_DIM > SA_DIM) ? ROW_LEN_W'(VECTOR_DIM - SA_DIM) : '0;
    localparam int MAX_CODE = (1 << DATA_WIDTH) - 1;
    localparam int DIFF_WIDTH = DATA_WIDTH + 1;
    localparam int PRODUCT_WIDTH = DIFF_WIDTH + 32;
    localparam int PRODUCT_EXT_WIDTH = PRODUCT_WIDTH + 1;
    localparam int SHIFT_LIMIT = PRODUCT_EXT_WIDTH;
    localparam int SHIFT_AMT_WIDTH = $clog2(SHIFT_LIMIT + 1);
    localparam int SUM_TREE_LEVELS = $clog2(SA_DIM);
    localparam int SUM_TREE_SIZE = 1 << SUM_TREE_LEVELS;

    sm_state_e                    proc_state_q;
    logic [ROW_LEN_W-1:0]         proc_row_q;
    logic [ROW_LEN_W-1:0]         proc_col_q;
    logic signed [DATA_WIDTH-1:0] proc_row_max_q;
    logic [SUM_WIDTH-1:0]         proc_sum_q;
    logic                         sum_req_done_q;
    logic                         drain_req_done_q;

    logic                         scale_req_valid;
    logic                         scale_req_drain;
    logic [ROW_LEN_W-1:0]         scale_req_col;
    logic signed [DATA_WIDTH-1:0] scale_req_row_max;
    logic                         scale_ctx_valid_q;
    logic                         scale_ctx_drain_q;
    logic                         scale_ctx_last_q;
    logic [ROW_LEN_W-1:0]         scale_ctx_col_q;
    logic signed [31:0]           scale_ctx_m_q;
    logic signed [7:0]            scale_ctx_shift_q;
    logic signed [DIFF_WIDTH-1:0] scale_ctx_diff_q [SA_DIM];
    logic                         scale_ctx_pass_q [SA_DIM];
    logic                         scale_prod_valid_q;
    logic                         scale_prod_drain_q;
    logic                         scale_prod_last_q;
    logic [ROW_LEN_W-1:0]         scale_prod_col_q;
    logic signed [PRODUCT_WIDTH-1:0] scale_product_q [SA_DIM];
    logic                         scale_prod_pass_q [SA_DIM];
    logic                         scale_prod_shift_right_q [SA_DIM];
    logic                         scale_prod_shift_left_q [SA_DIM];
    logic [SHIFT_AMT_WIDTH-1:0]   scale_prod_shift_amt_q [SA_DIM];
    logic [DATA_WIDTH-1:0]        scale_out_chunk [SA_DIM];
    logic                         scale_out_sum_valid;
    logic                         scale_out_drain_valid;
    logic [DATA_WIDTH-1:0]        sum_scaled_chunk_q [SA_DIM];
    logic                         sum_pass_q [SA_DIM];
    logic [DATA_WIDTH-1:0]        sum_exp_chunk [SA_DIM];
    logic [SUM_WIDTH-1:0]         sum_tree [0:SUM_TREE_LEVELS][0:SUM_TREE_SIZE-1];
    logic [SUM_WIDTH-1:0]         sum_chunk_sum;
    logic [DATA_WIDTH-1:0]        drain_scaled_chunk_q [SA_DIM];
    logic                         drain_pass_q [SA_DIM];
    logic [DATA_WIDTH-1:0]        drain_sigma_chunk [SA_DIM];
    logic                         sum_pipe_valid_q;
    logic                         sum_pipe_last_q;
    logic                         drain_pipe_valid_q;
    logic                         drain_pipe_last_q;
    logic [ROW_LEN_W-1:0]         drain_out_col_q;
    logic                         sum_result_fire;
    logic                         sum_result_last;
    logic                         drain_result_fire;
    logic                         drain_result_last;

    function automatic logic [DATA_WIDTH-1:0] scale_product_to_lut_domain(
        input logic signed [PRODUCT_WIDTH-1:0] product,
        input logic                         shift_right,
        input logic                         shift_left,
        input logic [SHIFT_AMT_WIDTH-1:0]   shift_amt
    );
        logic [PRODUCT_EXT_WIDTH-1:0] product_u;
        logic [PRODUCT_EXT_WIDTH-1:0] bias_u;
        logic [PRODUCT_EXT_WIDTH-1:0] rounded_u;
        logic [PRODUCT_EXT_WIDTH-1:0] shifted_u;
        logic [PRODUCT_EXT_WIDTH-1:0] threshold_u;
        begin
            product_u = PRODUCT_EXT_WIDTH'(product);
            bias_u = '0;
            rounded_u = '0;
            shifted_u = '0;
            threshold_u = PRODUCT_EXT_WIDTH'(MAX_CODE);

            if (product <= '0) begin
                scale_product_to_lut_domain = '0;
            end else if (shift_right) begin
                if (shift_amt >= SHIFT_AMT_WIDTH'(SHIFT_LIMIT)) begin
                    scale_product_to_lut_domain = '0;
                end else begin
                    if (shift_amt != '0)
                        bias_u[shift_amt - 1'b1] = 1'b1;
                    rounded_u = product_u + bias_u;
                    shifted_u = rounded_u >> shift_amt;
                    if (shifted_u > PRODUCT_EXT_WIDTH'(MAX_CODE))
                        scale_product_to_lut_domain = DATA_WIDTH'(MAX_CODE);
                    else
                        scale_product_to_lut_domain = shifted_u[DATA_WIDTH-1:0];
                end
            end else if (shift_left) begin
                if (shift_amt >= SHIFT_AMT_WIDTH'(DATA_WIDTH)) begin
                    scale_product_to_lut_domain = DATA_WIDTH'(MAX_CODE);
                end else begin
                    threshold_u = PRODUCT_EXT_WIDTH'(MAX_CODE) >> shift_amt;
                    if (product_u > threshold_u)
                        scale_product_to_lut_domain = DATA_WIDTH'(MAX_CODE);
                    else
                        scale_product_to_lut_domain = DATA_WIDTH'(product_u << shift_amt);
                end
            end else if (product_u > PRODUCT_EXT_WIDTH'(MAX_CODE)) begin
                scale_product_to_lut_domain = DATA_WIDTH'(MAX_CODE);
            end else begin
                scale_product_to_lut_domain = product_u[DATA_WIDTH-1:0];
            end
        end
    endfunction

    function automatic logic [SHIFT_AMT_WIDTH-1:0] bounded_shift_amt(
        input logic signed [7:0] shift
    );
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

    function automatic logic last_col(
        input logic [ROW_LEN_W-1:0] col
    );
        begin
            last_col = (col >= LAST_COL);
        end
    endfunction

    function automatic logic [ROW_LEN_W-1:0] next_col(
        input logic [ROW_LEN_W-1:0] col
    );
        begin
            if (last_col(col))
                next_col = '0;
            else
                next_col = col + ROW_LEN_W'(SA_DIM);
        end
    endfunction

    assign busy_o        = (proc_state_q != SM_IDLE);
    assign out_valid_o   = (proc_state_q == SM_DRAIN) && drain_pipe_valid_q;
    assign done_o        = out_valid_o && drain_pipe_last_q;
    assign context_row_o = proc_row_q;
    assign context_col_o = scale_req_col;
    assign out_row_o     = proc_row_q;
    assign out_col_o     = drain_out_col_q;
    assign sum_result_fire = sum_pipe_valid_q;
    assign sum_result_last = sum_pipe_valid_q && sum_pipe_last_q;
    assign drain_result_fire = drain_pipe_valid_q;
    assign drain_result_last = drain_pipe_valid_q && drain_pipe_last_q;

    exp_lut #(
        .DATA_WIDTH  (DATA_WIDTH),
        .ADDR_WIDTH  (EXP_ADDR_WIDTH),
        .VECTOR_SIZE (SA_DIM),
        .ROM_FILE    (EXP_ROM_FILE)
    ) u_sum_exp (
        .in_vector  (sum_scaled_chunk_q),
        .out_vector (sum_exp_chunk)
    );

    sigma_lut #(
        .DATA_WIDTH  (DATA_WIDTH),
        .SUM_WIDTH   (SUM_WIDTH),
        .ADDR1_WIDTH (SIGMA_ADDR1_WIDTH),
        .ADDR2_WIDTH (SIGMA_ADDR2_WIDTH),
        .VECTOR_SIZE (SA_DIM),
        .ROM_FILE    (SIGMA_ROM_FILE)
    ) u_drain_sigma (
        .in_vector  (drain_scaled_chunk_q),
        .sum_in     (proc_sum_q),
        .out_vector (drain_sigma_chunk)
    );

    assign scale_req_row_max = ((proc_state_q == SM_IDLE) && start_i) ? start_row_max_i : proc_row_max_q;
    assign scale_out_sum_valid = scale_prod_valid_q && !scale_prod_drain_q;
    assign scale_out_drain_valid = scale_prod_valid_q && scale_prod_drain_q;

    always_comb begin
        scale_req_valid = 1'b0;
        scale_req_drain = 1'b0;
        scale_req_col   = proc_col_q;

        unique case (proc_state_q)
            SM_IDLE: begin
                if (start_i) begin
                    scale_req_valid = 1'b1;
                    scale_req_drain = 1'b0;
                    scale_req_col   = '0;
                end
            end

            SM_SUM: begin
                if (sum_result_last) begin
                    scale_req_valid = 1'b1;
                    scale_req_drain = 1'b1;
                    scale_req_col   = '0;
                end else if (!sum_req_done_q) begin
                    scale_req_valid = 1'b1;
                    scale_req_drain = 1'b0;
                    scale_req_col   = proc_col_q;
                end
            end

            SM_DRAIN: begin
                if (!drain_req_done_q) begin
                    scale_req_valid = 1'b1;
                    scale_req_drain = 1'b1;
                    scale_req_col   = proc_col_q;
                end
            end

            default: begin
                scale_req_valid = 1'b0;
                scale_req_drain = 1'b0;
                scale_req_col   = '0;
            end
        endcase
    end

    always_comb begin
        for (int i = 0; i < SA_DIM; i++) begin
            if (scale_prod_pass_q[i])
                scale_out_chunk[i] = scale_product_to_lut_domain(
                    scale_product_q[i],
                    scale_prod_shift_right_q[i],
                    scale_prod_shift_left_q[i],
                    scale_prod_shift_amt_q[i]
                );
            else
                scale_out_chunk[i] = '0;
        end
    end

    always_comb begin
        for (int i = 0; i < SUM_TREE_SIZE; i++) begin
            if ((i < SA_DIM) && sum_pass_q[i])
                sum_tree[0][i] = SUM_WIDTH'(sum_exp_chunk[i]);
            else
                sum_tree[0][i] = '0;
        end

        for (int level = 0; level < SUM_TREE_LEVELS; level++) begin
            for (int i = 0; i < SUM_TREE_SIZE; i++) begin
                if (i < (SUM_TREE_SIZE >> (level + 1)))
                    sum_tree[level + 1][i] = sum_tree[level][2*i] + sum_tree[level][2*i + 1];
                else
                    sum_tree[level + 1][i] = '0;
            end
        end

        sum_chunk_sum = sum_tree[SUM_TREE_LEVELS][0];
    end

    always_comb begin
        for (int i = 0; i < SA_DIM; i++) begin
            if (out_valid_o && drain_pass_q[i])
                out_data_o[i] = $signed(drain_sigma_chunk[i]);
            else
                out_data_o[i] = '0;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            proc_state_q   <= SM_IDLE;
            proc_row_q     <= '0;
            proc_col_q     <= '0;
            proc_row_max_q <= '0;
            proc_sum_q     <= '0;
            sum_req_done_q     <= 1'b1;
            drain_req_done_q   <= 1'b1;
            scale_ctx_valid_q  <= 1'b0;
            scale_ctx_drain_q  <= 1'b0;
            scale_ctx_last_q   <= 1'b0;
            scale_ctx_col_q    <= '0;
            scale_ctx_m_q      <= '0;
            scale_ctx_shift_q  <= '0;
            scale_prod_valid_q <= 1'b0;
            scale_prod_drain_q <= 1'b0;
            scale_prod_last_q  <= 1'b0;
            scale_prod_col_q   <= '0;
            sum_pipe_valid_q   <= 1'b0;
            sum_pipe_last_q    <= 1'b0;
            drain_pipe_valid_q <= 1'b0;
            drain_pipe_last_q  <= 1'b0;
            drain_out_col_q    <= '0;
            for (int i = 0; i < SA_DIM; i++) begin
                scale_ctx_diff_q[i]     <= '0;
                scale_ctx_pass_q[i]     <= 1'b0;
                scale_product_q[i]      <= '0;
                scale_prod_pass_q[i]    <= 1'b0;
                scale_prod_shift_right_q[i] <= 1'b0;
                scale_prod_shift_left_q[i]  <= 1'b0;
                scale_prod_shift_amt_q[i]   <= '0;
                sum_scaled_chunk_q[i]   <= '0;
                sum_pass_q[i]           <= 1'b0;
                drain_scaled_chunk_q[i] <= '0;
                drain_pass_q[i]         <= 1'b0;
            end
        end else begin
            scale_ctx_valid_q <= scale_req_valid;
            scale_ctx_drain_q <= scale_req_drain;
            scale_ctx_last_q  <= last_col(scale_req_col);
            scale_ctx_col_q   <= scale_req_col;
            scale_ctx_m_q     <= input_scale_m_i;
            scale_ctx_shift_q <= input_scale_shift_i;
            for (int i = 0; i < SA_DIM; i++) begin
                automatic int signed abs_diff;

                abs_diff = int'(scale_req_row_max) - int'(context_data_i[i]);
                scale_ctx_diff_q[i] <= DIFF_WIDTH'(abs_diff);
                scale_ctx_pass_q[i] <= scale_req_valid && context_pass_i[i];
            end

            scale_prod_valid_q <= scale_ctx_valid_q;
            scale_prod_drain_q <= scale_ctx_drain_q;
            scale_prod_last_q  <= scale_ctx_last_q;
            scale_prod_col_q   <= scale_ctx_col_q;
            for (int i = 0; i < SA_DIM; i++) begin
                scale_product_q[i]   <= scale_ctx_diff_q[i] * scale_ctx_m_q;
                scale_prod_pass_q[i] <= scale_ctx_pass_q[i];
                scale_prod_shift_right_q[i] <= (scale_ctx_shift_q > 0);
                scale_prod_shift_left_q[i]  <= (scale_ctx_shift_q < 0);
                scale_prod_shift_amt_q[i]   <= bounded_shift_amt(scale_ctx_shift_q);
            end

            unique case (proc_state_q)
                SM_IDLE: begin
                    proc_col_q          <= '0;
                    proc_sum_q          <= '0;
                    sum_req_done_q      <= 1'b1;
                    drain_req_done_q    <= 1'b1;
                    sum_pipe_valid_q    <= 1'b0;
                    sum_pipe_last_q     <= 1'b0;
                    drain_pipe_valid_q  <= 1'b0;
                    drain_pipe_last_q   <= 1'b0;
                    drain_out_col_q     <= '0;
                    if (start_i) begin
                        proc_state_q      <= SM_SUM;
                        proc_row_q        <= start_row_i;
                        proc_row_max_q    <= start_row_max_i;
                        proc_col_q        <= next_col('0);
                        sum_req_done_q    <= last_col('0);
                        drain_req_done_q  <= 1'b1;
                    end
                end

                SM_SUM: begin
                    if (sum_result_fire)
                        proc_sum_q <= proc_sum_q + sum_chunk_sum;

                    if (sum_result_last) begin
                        proc_state_q         <= SM_DRAIN;
                        proc_col_q           <= next_col('0);
                        sum_req_done_q       <= 1'b1;
                        drain_req_done_q     <= last_col('0);
                        sum_pipe_valid_q     <= 1'b0;
                        sum_pipe_last_q      <= 1'b0;
                        drain_pipe_valid_q   <= 1'b0;
                        drain_pipe_last_q    <= 1'b0;
                    end else begin
                        if (!sum_req_done_q) begin
                            proc_col_q <= next_col(proc_col_q);
                            if (last_col(proc_col_q))
                                sum_req_done_q <= 1'b1;
                        end

                        if (scale_out_sum_valid) begin
                            sum_pipe_valid_q <= 1'b1;
                            sum_pipe_last_q  <= scale_prod_last_q;
                            for (int i = 0; i < SA_DIM; i++) begin
                                sum_scaled_chunk_q[i] <= scale_out_chunk[i];
                                sum_pass_q[i]         <= scale_prod_pass_q[i];
                            end
                        end else begin
                            sum_pipe_valid_q <= 1'b0;
                            sum_pipe_last_q  <= 1'b0;
                        end
                    end
                end

                SM_DRAIN: begin
                    if (drain_result_last) begin
                        proc_state_q        <= SM_IDLE;
                        proc_col_q          <= '0;
                        sum_req_done_q      <= 1'b1;
                        drain_req_done_q    <= 1'b1;
                        drain_pipe_valid_q  <= 1'b0;
                        drain_pipe_last_q   <= 1'b0;
                    end else begin
                        if (!drain_req_done_q) begin
                            proc_col_q <= next_col(proc_col_q);
                            if (last_col(proc_col_q))
                                drain_req_done_q <= 1'b1;
                        end

                        if (scale_out_drain_valid) begin
                            drain_pipe_valid_q <= 1'b1;
                            drain_pipe_last_q  <= scale_prod_last_q;
                            drain_out_col_q    <= scale_prod_col_q;
                            for (int i = 0; i < SA_DIM; i++) begin
                                drain_scaled_chunk_q[i] <= scale_out_chunk[i];
                                drain_pass_q[i]         <= scale_prod_pass_q[i];
                            end
                        end else begin
                            drain_pipe_valid_q <= 1'b0;
                            drain_pipe_last_q  <= 1'b0;
                        end
                    end
                end

                default: begin
                    proc_state_q        <= SM_IDLE;
                    sum_req_done_q      <= 1'b1;
                    drain_req_done_q    <= 1'b1;
                    sum_pipe_valid_q    <= 1'b0;
                    drain_pipe_valid_q  <= 1'b0;
                end
            endcase
        end
    end

endmodule