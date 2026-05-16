// ============================================================================
// LayerNorm Module -- C2 datapath (locked design)
// ============================================================================
// Bit-exact partner to software_verifications/layernorm/ln_golden_gen.py
//   layer_norm_op_c2().
//
// Design points:
//   * Input/output zero-points (z_x, z_y) applied at FIFO read / output add
//   * I-BERT integer variance:  var = C * Σq² − (Σq)²
//   * 40-bit saturating variance, 16-bit Q0.16 isqrt via 560-entry log LUT
//   * Per-LN global γ shift n_gamma; signed Q1.7 INT8 M_gamma; INT16 b_int
//   * 2-cycle MATH_PIPE
//
// Streaming chunk I/O: CHUNK_SIZE INT8 elements per cycle.
// FSM: IDLE → LOAD_ACC → MATH_PIPE → STREAM_OUT → IDLE
// ============================================================================

module layer_norm #(
    parameter int DATA_W      = 8,
    parameter int CHUNK_SIZE  = 16,
    parameter int MAX_CHUNKS  = 96,
    parameter int CHUNK_CNT_W = $clog2(MAX_CHUNKS + 1)
)(
    input  logic                            clk,
    input  logic                            rst_n,

    // --- Normalization configuration (latch on first chunk) ---
    input  logic [CHUNK_CNT_W-1:0]          num_chunks,   // C / CHUNK_SIZE
    input  logic signed [7:0]               cfg_z_x,      // input  zero-point
    input  logic signed [7:0]               cfg_z_y,      // output zero-point
    input  logic        [4:0]               cfg_n_gamma,  // global γ shift

    // --- Streaming input ---
    input  logic                            chunk_valid,
    output logic                            ready,
    input  logic signed [DATA_W-1:0]        chunk_in [CHUNK_SIZE],

    // --- Output interface ---
    output logic                            valid_out,
    output logic signed [DATA_W-1:0]        data_out [CHUNK_SIZE],

    // --- Gamma/Beta parameter buffer interface ---
    output logic [CHUNK_CNT_W-1:0]          param_rd_addr,
    input  logic signed [DATA_W-1:0]        param_gamma [CHUNK_SIZE],  // M_gamma INT8
    input  logic signed [15:0]              param_beta  [CHUNK_SIZE]   // b_int   INT16
);

    localparam int SHIFT_LEN = $clog2(CHUNK_SIZE);

    // ====================================================================
    // FSM
    // ====================================================================
    typedef enum logic [1:0] {
        IDLE       = 2'b00,
        LOAD_ACC   = 2'b01,
        MATH_PIPE  = 2'b10,
        STREAM_OUT = 2'b11
    } state_t;

    state_t current_state, next_state;

    // ====================================================================
    // Latched configuration
    // ====================================================================
    logic [CHUNK_CNT_W-1:0]      max_chunks_reg;
    logic signed [7:0]           z_x_reg;
    logic signed [7:0]           z_y_reg;
    logic        [4:0]           n_gamma_reg;
    logic signed [12:0]          c_reg;          // C = num_chunks * CHUNK_SIZE (≤ 1536)

    // ====================================================================
    // Row FIFO: stores raw INT8 input (un-centered)
    // ====================================================================
    logic [CHUNK_SIZE*DATA_W-1:0] row_fifo [MAX_CHUNKS];
    logic [CHUNK_CNT_W-1:0]       wr_ptr;
    logic [CHUNK_CNT_W-1:0]       rd_ptr;

    logic signed [DATA_W-1:0] fifo_elem_raw [CHUNK_SIZE];
    logic signed [9:0]        qc           [CHUNK_SIZE];   // raw - z_x  (∈ [-255,254])
    always_comb begin
        for (int i = 0; i < CHUNK_SIZE; i++) begin
            fifo_elem_raw[i] = row_fifo[rd_ptr][i*DATA_W +: DATA_W];
            qc[i]            = $signed({{2{fifo_elem_raw[i][DATA_W-1]}}, fifo_elem_raw[i]})
                              - $signed({{2{z_x_reg[7]}}, z_x_reg});
        end
    end

    // ====================================================================
    // Accumulators (signed, sized for worst case C=1536, q∈[-255,254])
    //   |Σq|       ≤ 1536 * 255   ≈ 2^19   → 32-bit safe
    //   Σq²        ≤ 1536 * 65025 ≈ 2^27   → 32-bit safe
    //   C * Σq²    ≤ 1536 * 2^27  ≈ 2^37.5 → need 40-bit
    // ====================================================================
    logic signed [31:0]  acc_sum;
    logic signed [31:0]  acc_sum_sq;

    logic                math_cnt;   // 2-cycle pipeline (0,1)

    // Pipeline registers
    logic        [39:0]  reg_var;     // unsigned 40-bit
    logic        [15:0]  reg_isqrt;   // Q0.16
    logic signed [31:0]  reg_acc_sum;
    logic signed [12:0]  reg_C_lat;

    // ====================================================================
    // Input adder trees (LOAD_ACC) -- accumulate centered q = x - z_x
    // ====================================================================
    logic signed [13:0] in_chunk_sum;
    logic signed [21:0] in_chunk_sum_sq;
    always_comb begin
        in_chunk_sum    = '0;
        in_chunk_sum_sq = '0;
        for (int i = 0; i < CHUNK_SIZE; i++) begin
            automatic logic signed [9:0] qi =
                $signed({{2{chunk_in[i][DATA_W-1]}}, chunk_in[i]})
              - $signed({{2{cfg_z_x[7]}},          cfg_z_x});
                        in_chunk_sum    = in_chunk_sum    + {{(14-10){qi[9]}}, qi};
            in_chunk_sum_sq = in_chunk_sum_sq + 22'(qi * qi);
        end
    end

    // ====================================================================
    // Variance datapath (combinational on acc_sum / acc_sum_sq / c_reg)
    // ====================================================================
    logic signed [44:0] sum_sq_x_C;   // c_reg(13) * acc_sum_sq(32)
    logic signed [63:0] sum_squared;   // acc_sum * acc_sum
    logic signed [63:0] var_signed;
    logic        [39:0] var_clamped;

    always_comb begin
        sum_sq_x_C  = $signed(c_reg) * acc_sum_sq;
        sum_squared = acc_sum * acc_sum;
        var_signed  = $signed({{19{sum_sq_x_C[44]}}, sum_sq_x_C}) - sum_squared;
        if (var_signed < 0)
            var_clamped = 40'd0;
        else if (var_signed > $signed({1'b0, {40{1'b1}}}))
            var_clamped = {40{1'b1}};
        else
            var_clamped = var_signed[39:0];
    end

    // ====================================================================
    // Inverse square root LUT (combinational)
    // ====================================================================
    logic [15:0] isqrt_data;
    isqrt_log_lut u_isqrt_log_lut (
        .var_in (reg_var),
        .data   (isqrt_data)
    );

    // ====================================================================
    // Param buffer prefetch
    // ====================================================================
    always_comb begin
        if (current_state == MATH_PIPE)
            param_rd_addr = '0;
        else
            param_rd_addr = rd_ptr + CHUNK_CNT_W'(1);
    end

    // ====================================================================
    // Per-element output datapath
    //   dev    = C*qc[i] - acc_sum                       (signed, ~28b)
    //   prod   = dev * isqrt                             (signed, ~44b)
    //   prod_g = prod * M_gamma (signed INT8)            (signed, ~52b)
    //   total_s= 16 + n_gamma                            (5..36)
    //   shift  = (prod_g + (1 << (total_s-1))) >>> total_s
    //   y_int  = shift + b_int + z_y                     → clamp INT8
    // ====================================================================
    localparam int DEV_W    = 32;
    localparam int PROD_W   = 56;
    localparam int PRODG_W  = 64;

    logic signed [DATA_W-1:0] norm_out [CHUNK_SIZE];

    always_comb begin
        automatic logic [5:0] total_s = 6'd16 + 6'(n_gamma_reg);
        for (int i = 0; i < CHUNK_SIZE; i++) begin
            automatic logic signed [DEV_W-1:0]  dev    =
                $signed(reg_C_lat) * $signed(qc[i]) - reg_acc_sum;
            automatic logic signed [PROD_W-1:0] prod   =
                $signed({1'b0, reg_isqrt}) * dev;
            automatic logic signed [PRODG_W-1:0] prod_g =
                $signed(param_gamma[i]) * prod;
            automatic logic signed [PRODG_W-1:0] half =
                (PRODG_W'(1)) <<< (total_s - 1);
            automatic logic signed [PRODG_W-1:0] shifted =
                (prod_g + half) >>> total_s;
            automatic logic signed [31:0] y_int =
                shifted[31:0] + 32'(signed'(param_beta[i])) + 32'(signed'(z_y_reg));
            if (y_int >  32'sd127)  norm_out[i] =  8'sd127;
            else if (y_int < -32'sd128) norm_out[i] = -8'sd128;
            else norm_out[i] = y_int[DATA_W-1:0];
        end
    end

    // ====================================================================
    // FSM next state
    // ====================================================================
    always_comb begin
        next_state = current_state;
        case (current_state)
            IDLE:       if (chunk_valid)
                            next_state = (num_chunks == CHUNK_CNT_W'(1)) ? MATH_PIPE : LOAD_ACC;
            LOAD_ACC:   if (chunk_valid && (wr_ptr == max_chunks_reg - 1))
                            next_state = MATH_PIPE;
            MATH_PIPE:  if (math_cnt == 1'b1)
                            next_state = STREAM_OUT;
            STREAM_OUT: if (rd_ptr == max_chunks_reg - 1)
                            next_state = IDLE;
            default:    next_state = IDLE;
        endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) current_state <= IDLE;
        else        current_state <= next_state;
    end

    assign ready = (current_state == IDLE) || (current_state == LOAD_ACC);

    // ====================================================================
    // Sequential datapath
    // ====================================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_sum         <= '0;
            acc_sum_sq      <= '0;
            wr_ptr          <= '0;
            rd_ptr          <= '0;
            math_cnt        <= 1'b0;
            max_chunks_reg  <= CHUNK_CNT_W'(6);
            z_x_reg         <= 8'sd0;
            z_y_reg         <= 8'sd0;
            n_gamma_reg     <= 5'd7;
            c_reg           <= 13'sd96;
            reg_var         <= '0;
            reg_isqrt       <= '0;
            reg_acc_sum     <= '0;
            reg_C_lat       <= 13'sd96;
            valid_out       <= 1'b0;
            for (int i = 0; i < CHUNK_SIZE; i++) data_out[i] <= '0;
        end else begin
            valid_out <= 1'b0;

            case (current_state)
                IDLE: begin
                    if (chunk_valid) begin
                        max_chunks_reg <= num_chunks;
                        z_x_reg        <= cfg_z_x;
                        z_y_reg        <= cfg_z_y;
                        n_gamma_reg    <= cfg_n_gamma;
                        c_reg          <= 13'(num_chunks) <<< SHIFT_LEN;  // C = num_chunks * CHUNK_SIZE

                        for (int i = 0; i < CHUNK_SIZE; i++)
                            row_fifo[0][i*DATA_W +: DATA_W] <= chunk_in[i];

                        acc_sum    <= {{(32-14){in_chunk_sum[13]}}, in_chunk_sum};
                        acc_sum_sq <= 32'(in_chunk_sum_sq);
                        wr_ptr     <= CHUNK_CNT_W'(1);

                        math_cnt <= 1'b0;
                        rd_ptr   <= '0;
                    end
                end

                LOAD_ACC: begin
                    if (chunk_valid) begin
                        for (int i = 0; i < CHUNK_SIZE; i++)
                            row_fifo[wr_ptr][i*DATA_W +: DATA_W] <= chunk_in[i];

                        acc_sum    <= acc_sum    + {{(32-14){in_chunk_sum[13]}}, in_chunk_sum};
                        acc_sum_sq <= acc_sum_sq + 32'(in_chunk_sum_sq);

                        if (wr_ptr == max_chunks_reg - 1) begin
                            wr_ptr   <= '0;
                            math_cnt <= 1'b0;
                            rd_ptr   <= '0;
                        end else begin
                            wr_ptr <= wr_ptr + 1'b1;
                        end
                    end
                end

                MATH_PIPE: begin
                    math_cnt <= math_cnt + 1'b1;
                    if (math_cnt == 1'b0) begin
                        // cycle 0: latch variance + acc_sum + C
                        reg_var      <= var_clamped;
                        reg_acc_sum  <= acc_sum;
                        reg_C_lat    <= c_reg;
                    end else begin
                        // cycle 1: latch isqrt (combinational on reg_var)
                        reg_isqrt <= isqrt_data;
                        rd_ptr    <= '0;
                    end
                end

                STREAM_OUT: begin
                    for (int i = 0; i < CHUNK_SIZE; i++)
                        data_out[i] <= norm_out[i];
                    valid_out <= 1'b1;

                    if (rd_ptr == max_chunks_reg - 1)
                        rd_ptr <= '0;
                    else
                        rd_ptr <= rd_ptr + 1'b1;
                end
                default: ;
            endcase
        end
    end

endmodule
