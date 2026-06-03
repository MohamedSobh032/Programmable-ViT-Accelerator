// =============================================================================
// softmax_scale_pipeline
// =============================================================================
// 5-stage pipeline that scales each score element (x_i − row_max) by a
// runtime-configurable quantized scale factor before the exp_lut lookup.
//
// This implements:  scaled_i = round( (x_i − max) × M / 2^S )
// where M = input_scale_m_i (INT32) and S = input_scale_shift_i (INT8).
// The result is clamped to [0, MAX_CODE] so that exp_lut receives a valid
// address regardless of rounding artefacts.
//
// Pipeline stages:
//   S0 (scale_req_*_q)   : register input vector, row_max, scale params
//   S1 (scale_ctx_*_q)   : compute diff = x_i − max (signed, DIFF_WIDTH)
//   S2 (scale_prod_*_q)  : multiply diff × M, pre-compute shift decomposition:
//                           shift_right vs shift_left, high/low shift bits
//   S3 (scale_shift_*_q) : partial right-shift by low bits, left-shift branch
//   S4 (scale_norm_*_q)  : final high-bit shift + clamp to [0, MAX_CODE]
//
// Shift decomposition (SHIFT_LOW_BITS = 3):
//   The full shift S is split into (S_high, S_low) so the right-shift hardware
//   can be pipelined across S3/S4 rather than requiring a wide barrel shifter.
//   If S ≤ 0 the operation becomes a left shift (for very small scale factors).
//
// out_last_o: high when the last SA_DIM-wide chunk of the row has been processed,
//   triggering the softmax_chunked_engine to transition SM_EXP --> SM_DRAIN.
//
// Upstream: softmax_chunked_engine SM_EXP state (masked_row_i, pass_row_i)
// Downstream: exp_lut --> softmax_chunked_engine exp accumulation
// =============================================================================
module softmax_scale_pipeline #(
    parameter int DATA_WIDTH = 8,
    parameter int SA_DIM = 16,
    parameter int VECTOR_DIM = 49,
    parameter int ROW_LEN_W = $clog2(VECTOR_DIM + 1)
) (
    input  logic                         clk,
    input  logic                         rst_n,
    input  logic                         clear_i,
    input  logic                         req_valid_i,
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
    output logic                         out_pass_o [SA_DIM]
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

    logic                         scale_req_valid_q;
    logic                         scale_req_last_q;
    logic [ROW_LEN_W-1:0]         scale_req_col_q;
    logic signed [DATA_WIDTH-1:0] scale_req_row_max_q;
    logic signed [31:0]           scale_req_m_q;
    logic signed [7:0]            scale_req_shift_q;
    logic signed [DATA_WIDTH-1:0] scale_req_data_q [SA_DIM];
    logic                         scale_req_pass_q [SA_DIM];

    logic                         scale_ctx_valid_q;
    logic                         scale_ctx_last_q;
    logic [ROW_LEN_W-1:0]         scale_ctx_col_q;
    logic signed [31:0]           scale_ctx_m_q;
    logic signed [7:0]            scale_ctx_shift_q;
    logic signed [DIFF_WIDTH-1:0] scale_ctx_diff_q [SA_DIM];
    logic                         scale_ctx_pass_q [SA_DIM];

    logic                         scale_prod_valid_q;
    logic                         scale_prod_last_q;
    logic [ROW_LEN_W-1:0]         scale_prod_col_q;
    logic signed [PRODUCT_WIDTH-1:0] scale_product_q [SA_DIM];
    logic                         scale_prod_pass_q [SA_DIM];
    logic                         scale_prod_shift_right_q;
    logic                         scale_prod_shift_left_q;
    logic [SHIFT_LOW_BITS-1:0]    scale_prod_shift_low_q;
    logic [SHIFT_HIGH_BITS-1:0]   scale_prod_shift_high_q;
    logic                         scale_prod_right_drop_q;
    logic [PRODUCT_EXT_WIDTH-1:0] scale_prod_round_bias_q;
    logic [PRODUCT_EXT_WIDTH-1:0] scale_prod_left_threshold_q;

    logic                         scale_shift_valid_q;
    logic                         scale_shift_last_q;
    logic [ROW_LEN_W-1:0]         scale_shift_col_q;
    logic                         scale_shift_shift_right_q;
    logic                         scale_shift_shift_left_q;
    logic [SHIFT_HIGH_BITS-1:0]   scale_shift_shift_high_q;
    logic [PRODUCT_EXT_WIDTH-1:0] scale_shift_value_q [SA_DIM];
    logic                         scale_shift_pass_q [SA_DIM];

    logic                         scale_norm_valid_q;
    logic                         scale_norm_last_q;
    logic [ROW_LEN_W-1:0]         scale_norm_col_q;
    logic [DATA_WIDTH-1:0]        scale_norm_chunk_q [SA_DIM];
    logic                         scale_norm_pass_q [SA_DIM];
    logic                         clear_q; // 1-cycle delayed clear_i for per-lane data regs

    logic [DATA_WIDTH-1:0]        scale_out_chunk [SA_DIM];
    logic                         scale_ctx_shift_right;
    logic                         scale_ctx_shift_left;
    logic [SHIFT_AMT_WIDTH-1:0]   scale_ctx_shift_amt;
    logic [SHIFT_LOW_BITS-1:0]    scale_ctx_shift_low;
    logic [SHIFT_HIGH_BITS-1:0]   scale_ctx_shift_high;
    logic                         scale_ctx_right_drop;
    logic [PRODUCT_EXT_WIDTH-1:0] scale_ctx_round_bias;
    logic [PRODUCT_EXT_WIDTH-1:0] scale_ctx_left_threshold;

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

    assign scale_ctx_shift_right    = (scale_ctx_shift_q > 0);
    assign scale_ctx_shift_left     = (scale_ctx_shift_q < 0);
    assign scale_ctx_shift_amt      = bounded_shift_amt(scale_ctx_shift_q);
    assign scale_ctx_shift_low      = scale_ctx_shift_amt[SHIFT_LOW_BITS-1:0];
    assign scale_ctx_shift_high     = scale_ctx_shift_amt[SHIFT_AMT_WIDTH-1:SHIFT_LOW_BITS];
    assign scale_ctx_right_drop     = scale_ctx_shift_right && (scale_ctx_shift_amt >= SHIFT_AMT_WIDTH'(SHIFT_LIMIT));
    assign scale_ctx_round_bias     = round_bias_for_shift(scale_ctx_shift_right, scale_ctx_shift_amt);
    assign scale_ctx_left_threshold = left_threshold_for_shift(scale_ctx_shift_left, scale_ctx_shift_amt);

    assign out_valid_o = scale_norm_valid_q;
    assign out_last_o  = scale_norm_last_q;
    assign out_col_o   = scale_norm_col_q;

    always_comb begin
        for (int lane = 0; lane < SA_DIM; lane++) begin
            if (scale_shift_pass_q[lane])
                scale_out_chunk[lane] = scale_shift_high_to_lut_domain(
                    scale_shift_value_q[lane],
                    scale_shift_shift_right_q,
                    scale_shift_shift_left_q,
                    scale_shift_shift_high_q
                );
            else
                scale_out_chunk[lane] = '0;
        end
    end

    always_comb begin
        for (int lane = 0; lane < SA_DIM; lane++) begin
            out_chunk_o[lane] = scale_norm_chunk_q[lane];
            out_pass_o[lane] = scale_norm_pass_q[lane];
        end
    end

    // Delayed clear for large per-lane data registers (reduces fanout on clear_i)
    always_ff @(posedge clk)
        if (!rst_n) clear_q <= 1'b0;
        else        clear_q <= clear_i;

    //  Block 1: scalar control/valid registers (use clear_i immediately) 
    always_ff @(posedge clk) begin
        if (!rst_n || clear_i) begin
            scale_req_valid_q <= 1'b0;
            scale_req_last_q <= 1'b0;
            scale_req_col_q <= '0;
            scale_req_row_max_q <= '0;
            scale_req_m_q <= '0;
            scale_req_shift_q <= '0;
            scale_ctx_valid_q <= 1'b0;
            scale_ctx_last_q <= 1'b0;
            scale_ctx_col_q <= '0;
            scale_ctx_m_q <= '0;
            scale_ctx_shift_q <= '0;
            scale_prod_valid_q <= 1'b0;
            scale_prod_last_q <= 1'b0;
            scale_prod_col_q <= '0;
            scale_prod_shift_right_q <= 1'b0;
            scale_prod_shift_left_q <= 1'b0;
            scale_prod_shift_low_q <= '0;
            scale_prod_shift_high_q <= '0;
            scale_prod_right_drop_q <= 1'b0;
            scale_prod_round_bias_q <= '0;
            scale_prod_left_threshold_q <= '0;
            scale_shift_valid_q <= 1'b0;
            scale_shift_last_q <= 1'b0;
            scale_shift_col_q <= '0;
            scale_shift_shift_right_q <= 1'b0;
            scale_shift_shift_left_q <= 1'b0;
            scale_shift_shift_high_q <= '0;
            scale_norm_valid_q <= 1'b0;
            scale_norm_last_q <= 1'b0;
            scale_norm_col_q <= '0;
        end else begin
            scale_req_valid_q <= req_valid_i;
            scale_req_last_q <= last_col(req_col_i);
            scale_req_col_q <= req_col_i;
            scale_req_row_max_q <= req_row_max_i;
            scale_req_m_q <= input_scale_m_i;
            scale_req_shift_q <= input_scale_shift_i;

            scale_ctx_valid_q <= scale_req_valid_q;
            scale_ctx_last_q <= scale_req_last_q;
            scale_ctx_col_q <= scale_req_col_q;
            scale_ctx_m_q <= scale_req_m_q;
            scale_ctx_shift_q <= scale_req_shift_q;

            scale_prod_valid_q <= scale_ctx_valid_q;
            scale_prod_last_q <= scale_ctx_last_q;
            scale_prod_col_q <= scale_ctx_col_q;
            scale_prod_shift_right_q <= scale_ctx_shift_right;
            scale_prod_shift_left_q <= scale_ctx_shift_left;
            scale_prod_shift_low_q <= scale_ctx_shift_low;
            scale_prod_shift_high_q <= scale_ctx_shift_high;
            scale_prod_right_drop_q <= scale_ctx_right_drop;
            scale_prod_round_bias_q <= scale_ctx_round_bias;
            scale_prod_left_threshold_q <= scale_ctx_left_threshold;

            scale_shift_valid_q <= scale_prod_valid_q;
            scale_shift_last_q <= scale_prod_last_q;
            scale_shift_col_q <= scale_prod_col_q;
            scale_shift_shift_right_q <= scale_prod_shift_right_q;
            scale_shift_shift_left_q <= scale_prod_shift_left_q;
            scale_shift_shift_high_q <= scale_prod_shift_high_q;

            scale_norm_valid_q <= scale_shift_valid_q;
            scale_norm_last_q <= scale_shift_last_q;
            scale_norm_col_q <= scale_shift_col_q;
        end
    end

    //  Block 2: per-lane data registers (use clear_q, 1-cycle delayed) 
    always_ff @(posedge clk) begin
        if (!rst_n || clear_q) begin
            for (int lane = 0; lane < SA_DIM; lane++) begin
                scale_req_data_q[lane]    <= '0;
                scale_req_pass_q[lane]    <= 1'b0;
                scale_ctx_diff_q[lane]    <= '0;
                scale_ctx_pass_q[lane]    <= 1'b0;
                scale_product_q[lane]     <= '0;
                scale_prod_pass_q[lane]   <= 1'b0;
                scale_shift_value_q[lane] <= '0;
                scale_shift_pass_q[lane]  <= 1'b0;
                scale_norm_chunk_q[lane]  <= '0;
                scale_norm_pass_q[lane]   <= 1'b0;
            end
        end else begin
            for (int lane = 0; lane < SA_DIM; lane++) begin
                automatic int lane_idx;

                lane_idx = int'(req_col_i) + lane;
                if (req_valid_i && (lane_idx < VECTOR_DIM) && pass_row_i[lane_idx]) begin
                    scale_req_data_q[lane] <= masked_row_i[lane_idx];
                    scale_req_pass_q[lane] <= 1'b1;
                end else begin
                    scale_req_data_q[lane] <= '0;
                    scale_req_pass_q[lane] <= 1'b0;
                end
            end

            for (int lane = 0; lane < SA_DIM; lane++) begin
                automatic int signed abs_diff;

                if (scale_req_valid_q && scale_req_pass_q[lane]) begin
                    abs_diff = int'(scale_req_row_max_q) - int'(scale_req_data_q[lane]);
                    scale_ctx_diff_q[lane] <= DIFF_WIDTH'(abs_diff);
                    scale_ctx_pass_q[lane] <= 1'b1;
                end else begin
                    scale_ctx_diff_q[lane] <= '0;
                    scale_ctx_pass_q[lane] <= 1'b0;
                end
            end

            for (int lane = 0; lane < SA_DIM; lane++) begin
                scale_product_q[lane]   <= scale_ctx_diff_q[lane] * scale_ctx_m_q;
                scale_prod_pass_q[lane] <= scale_ctx_pass_q[lane];
            end

            for (int lane = 0; lane < SA_DIM; lane++) begin
                scale_shift_value_q[lane] <= scale_product_to_shift_stage(
                    scale_product_q[lane],
                    scale_prod_shift_right_q,
                    scale_prod_shift_left_q,
                    scale_prod_right_drop_q,
                    scale_prod_shift_low_q,
                    scale_prod_round_bias_q,
                    scale_prod_left_threshold_q
                );
                scale_shift_pass_q[lane] <= scale_prod_pass_q[lane];
            end

            for (int lane = 0; lane < SA_DIM; lane++) begin
                scale_norm_chunk_q[lane] <= scale_out_chunk[lane];
                scale_norm_pass_q[lane]  <= scale_shift_pass_q[lane];
            end
        end
    end

endmodule