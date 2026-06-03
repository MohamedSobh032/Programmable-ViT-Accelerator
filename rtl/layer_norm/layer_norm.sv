// =============================================================================
// layer_norm
// =============================================================================
// Integer-only LayerNorm INT8 quantized activations.
// Bit-exact partner to software_verifications/layernorm/ln_golden_gen.py
//   layer_norm_op_c2().
//
// Algorithm:
//   1. Accumulate centered sums:  Σq  = Σ(x_i − z_x),  Σq² = Σ(x_i − z_x)²
//   2. Integer variance (I-BERT):  var = C·Σq² − (Σq)²
//      (avoids floating-point mean; C = total number of elements = num_chunks×CHUNK_SIZE)
//   3. isqrt lookup:  isqrt_val = LUT(var)  [16-bit Q0.16 approximation]
//   4. Per-element output:
//        y_i = sat8( (M_gamma × (x_i − z_x) × isqrt_val >> n_gamma) + b_int + z_y )
//
// I/O streaming:
//   Input and output both use CHUNK_SIZE-wide beats (one SA_DIM-wide element
//   per cycle).  The module must buffer the entire input row to re-stream it
//   after computing the variance.  The row FIFO (max_chunks × CHUNK_SIZE INT8)
//   stores the centered input while the variance is being computed.
//
// FSM:
//   IDLE --> LOAD_ACC: consume input chunks, accumulate Σq / Σq², write row FIFO
//   LOAD_ACC --> LOAD_ACC_FLUSH: last chunk entered; one-cycle gap
//   LOAD_ACC_FLUSH --> MATH_PIPE: compute C·Σq² and (Σq)²
//   MATH_PIPE (2 cycles): cycle 0 computes C·Σq² and (Σq)²;
//                          cycle 1 forms var, issues LUT lookup
//   MATH_PIPE --> STREAM_OUT: emit scaled INT8 per chunk using row FIFO + γ/β
//   STREAM_OUT --> IDLE: last chunk emitted; ready for the next row
//
// Parameters:
//   cfg_z_x:   input  zero-point (applied before accumulation as centered offset)
//   cfg_z_y:   output zero-point (added to final y_i before saturation)
//   cfg_n_gamma: global right-shift for the (M_gamma × norm × isqrt) product
//
// Upstream: non_linear_block (fmib_data for LN input X; cfg_* from controller)
// Downstream: non_linear_block (valid_out / data_out written back to AB)
// =============================================================================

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
    localparam int REDUCE_TREE_SIZE = 1 << SHIFT_LEN;

    initial begin
        if ((CHUNK_SIZE <= 0) || ((CHUNK_SIZE & (CHUNK_SIZE - 1)) != 0))
            $error("layer_norm requires power-of-two CHUNK_SIZE for shift and reduction tree sizing");
    end

    // ====================================================================
    // FSM
    // ====================================================================
    typedef enum logic [2:0] {
        IDLE           = 3'b000,
        LOAD_ACC       = 3'b001,
        LOAD_ACC_FLUSH = 3'b010,
        MATH_PIPE      = 3'b011,
        STREAM_OUT     = 3'b100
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
    logic                         row_fifo_wr_en;
    logic [CHUNK_CNT_W-1:0]       row_fifo_wr_addr;
    logic [CHUNK_SIZE*DATA_W-1:0] row_fifo_wr_data;

    logic signed [DATA_W-1:0] fifo_elem_raw [CHUNK_SIZE];
    logic signed [9:0]        qc           [CHUNK_SIZE];   // raw - z_x  (∈ [-255,254])
    always_comb begin
        for (int i = 0; i < CHUNK_SIZE; i++) begin
            fifo_elem_raw[i] = row_fifo[rd_ptr][i*DATA_W +: DATA_W];
            qc[i]            = $signed({{2{fifo_elem_raw[i][DATA_W-1]}}, fifo_elem_raw[i]})
                              - $signed({{2{z_x_reg[7]}}, z_x_reg});
        end
    end

    always_comb begin
        row_fifo_wr_en   = chunk_valid && ((current_state == IDLE) || (current_state == LOAD_ACC));
        row_fifo_wr_addr = (current_state == IDLE) ? '0 : wr_ptr;
        row_fifo_wr_data = '0;
        for (int i = 0; i < CHUNK_SIZE; i++)
            row_fifo_wr_data[i*DATA_W +: DATA_W] = chunk_in[i];
    end

    always_ff @(posedge clk) begin
        if (row_fifo_wr_en)
            row_fifo[row_fifo_wr_addr] <= row_fifo_wr_data;
    end

    // ====================================================================
    // Accumulators (signed, sized for worst case C=1536, q∈[-255,254])
    //   |Σq|       ≤ 1536 * 255   ≈ 2^19   --> 32-bit safe
    //   Σq²        ≤ 1536 * 65025 ≈ 2^27   --> 32-bit safe
    //   C * Σq²    ≤ 1536 * 2^27  ≈ 2^37.5 --> need 40-bit
    // ====================================================================
    logic signed [31:0]  acc_sum;
    logic signed [31:0]  acc_sum_sq;

    logic [1:0]          math_cnt;   // 3-cycle pipeline (0,1,2)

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
    logic signed [13:0] in_sum_tree    [0:SHIFT_LEN][0:REDUCE_TREE_SIZE-1];
    logic        [21:0] in_sum_sq_tree [0:SHIFT_LEN][0:REDUCE_TREE_SIZE-1];

    // Stage 1 pipeline registers
    logic signed [9:0]  qi_q          [CHUNK_SIZE];
    logic        [19:0] qi_sq_q       [CHUNK_SIZE];
    logic               chunk_valid_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            chunk_valid_q <= 1'b0;
        end else begin
            chunk_valid_q <= chunk_valid;
        end
    end

    always_ff @(posedge clk) begin
        if (chunk_valid) begin
            for (int i = 0; i < CHUNK_SIZE; i++) begin
                automatic logic signed [9:0] qi =
                    $signed({{2{chunk_in[i][DATA_W-1]}}, chunk_in[i]})
                  - $signed({{2{cfg_z_x[7]}},          cfg_z_x});
                qi_q[i]    <= qi;
                qi_sq_q[i] <= qi * qi;
            end
        end
    end

    // Stage 2 adder trees
    always_comb begin
        for (int level = 0; level <= SHIFT_LEN; level++) begin
            for (int i = 0; i < REDUCE_TREE_SIZE; i++) begin
                in_sum_tree[level][i]    = '0;
                in_sum_sq_tree[level][i] = '0;
            end
        end

        for (int i = 0; i < REDUCE_TREE_SIZE; i++) begin
            if (i < CHUNK_SIZE) begin
                in_sum_tree[0][i]    = 14'(qi_q[i]);
                in_sum_sq_tree[0][i] = 22'(qi_sq_q[i]);
            end
        end

        for (int level = 0; level < SHIFT_LEN; level++) begin
            for (int i = 0; i < (REDUCE_TREE_SIZE >> (level + 1)); i++) begin
                in_sum_tree[level + 1][i]    = in_sum_tree[level][2*i] + in_sum_tree[level][2*i + 1];
                in_sum_sq_tree[level + 1][i] = in_sum_sq_tree[level][2*i] + in_sum_sq_tree[level][2*i + 1];
            end
        end

        in_chunk_sum    = in_sum_tree[SHIFT_LEN][0];
        in_chunk_sum_sq = in_sum_sq_tree[SHIFT_LEN][0];
    end

    // ====================================================================
    // Variance datapath (combinational on acc_sum / acc_sum_sq / c_reg)
    // ====================================================================
    logic signed [44:0] reg_sum_sq_x_C;
    logic signed [63:0] reg_sum_squared;

    always_ff @(posedge clk) begin
        if (current_state == MATH_PIPE && math_cnt == 2'd0) begin
            reg_sum_sq_x_C  <= $signed(c_reg) * acc_sum_sq;
            reg_sum_squared <= acc_sum * acc_sum;
        end
    end

    logic signed [63:0] var_signed;
    logic        [39:0] var_clamped;

    always_comb begin
        var_signed  = $signed({{19{reg_sum_sq_x_C[44]}}, reg_sum_sq_x_C}) - reg_sum_squared;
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
        .clk    (clk),
        .rst_n  (rst_n),
        .var_in (var_clamped),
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
    //   y_int  = shift + b_int + z_y                     --> clamp INT8
    // ====================================================================
    localparam int DEV_W    = 32;
    localparam int PROD_W   = 56;
    localparam int PRODG_W  = 64;

    logic signed [DEV_W-1:0]  pipe1_dev   [CHUNK_SIZE];
    logic signed [DATA_W-1:0] pipe1_gamma [CHUNK_SIZE];
    logic signed [15:0]       pipe1_beta  [CHUNK_SIZE];
    logic                     pipe1_valid;
    (* keep = "true" *) logic pipe1_valid_dsp; // replica placed near DSP cluster

    logic signed [PROD_W-1:0] pipe2_prod  [CHUNK_SIZE];
    logic signed [DATA_W-1:0] pipe2_gamma [CHUNK_SIZE];
    logic signed [15:0]       pipe2_beta  [CHUNK_SIZE];
    logic                     pipe2_valid;

    logic signed [PRODG_W-1:0] pipe3_prod_g [CHUNK_SIZE];
    logic signed [15:0]        pipe3_beta   [CHUNK_SIZE];
    logic                      pipe3_valid;

    logic signed [31:0]        pipe4_shifted [CHUNK_SIZE];
    logic                      pipe4_round   [CHUNK_SIZE];
    logic signed [15:0]        pipe4_beta    [CHUNK_SIZE];
    logic signed [DATA_W-1:0]  pipe4_z_y;
    logic                      pipe4_valid;

    logic signed [DATA_W-1:0] norm_out [CHUNK_SIZE];

    always_comb begin
        for (int i = 0; i < CHUNK_SIZE; i++) begin
            automatic logic signed [31:0] y_int =
                pipe4_shifted[i] + 32'(pipe4_round[i])
              + 32'(signed'(pipe4_beta[i])) + 32'(signed'(pipe4_z_y));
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
                            next_state = (num_chunks == CHUNK_CNT_W'(1)) ? LOAD_ACC_FLUSH : LOAD_ACC;
            LOAD_ACC:   if (chunk_valid && (wr_ptr == max_chunks_reg - 1))
                            next_state = LOAD_ACC_FLUSH;
            LOAD_ACC_FLUSH: next_state = MATH_PIPE;
            MATH_PIPE:  if (math_cnt == 2'd2)
                            next_state = STREAM_OUT;
            STREAM_OUT: if (rd_ptr == max_chunks_reg - 1)
                            next_state = IDLE;
            default:    next_state = IDLE;
        endcase
    end

    always_ff @(posedge clk) begin
        if (!rst_n) current_state <= IDLE;
        else        current_state <= next_state;
    end

    assign ready = (current_state == IDLE) || (current_state == LOAD_ACC);

    // ====================================================================
    // Sequential datapath
    // ====================================================================
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            acc_sum         <= '0;
            acc_sum_sq      <= '0;
            wr_ptr          <= '0;
            rd_ptr          <= '0;
            math_cnt        <= '0;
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
            pipe1_valid     <= 1'b0;
            pipe1_valid_dsp <= 1'b0;
            pipe2_valid     <= 1'b0;
            pipe3_valid <= 1'b0;
            pipe4_valid <= 1'b0;
        end else begin
            // Pipeline shift registers (unconditional operation)
            pipe1_valid     <= (current_state == STREAM_OUT);
            pipe1_valid_dsp <= (current_state == STREAM_OUT); // replica for DSP CE
            pipe2_valid <= pipe1_valid;
            pipe3_valid <= pipe2_valid;
            pipe4_valid <= pipe3_valid;
            valid_out   <= pipe4_valid;



            case (current_state)
                IDLE: begin
                    if (chunk_valid) begin
                        max_chunks_reg <= num_chunks;
                        z_x_reg        <= cfg_z_x;
                        z_y_reg        <= cfg_z_y;
                        n_gamma_reg    <= cfg_n_gamma;
                        c_reg          <= 13'(num_chunks) <<< SHIFT_LEN;  // C = num_chunks * CHUNK_SIZE

                        acc_sum    <= '0;
                        acc_sum_sq <= '0;
                        wr_ptr     <= CHUNK_CNT_W'(1);

                        math_cnt <= '0;
                        rd_ptr   <= '0;
                    end
                end

                LOAD_ACC: begin
                    if (chunk_valid) begin
                        if (wr_ptr == max_chunks_reg - 1) begin
                            wr_ptr   <= '0;
                        end else begin
                            wr_ptr <= wr_ptr + CHUNK_CNT_W'(1);
                        end
                    end
                    
                    if (chunk_valid_q) begin
                        acc_sum    <= acc_sum    + 32'(in_chunk_sum);
                        acc_sum_sq <= acc_sum_sq + 32'(in_chunk_sum_sq);
                    end
                end

                LOAD_ACC_FLUSH: begin
                    if (chunk_valid_q) begin
                        acc_sum    <= acc_sum    + 32'(in_chunk_sum);
                        acc_sum_sq <= acc_sum_sq + 32'(in_chunk_sum_sq);
                    end
                    math_cnt <= '0;
                    rd_ptr   <= '0;
                end

                MATH_PIPE: begin
                    math_cnt <= math_cnt + 2'd1;
                    if (math_cnt == 2'd0) begin
                        // cycle 0: multipliers register intermediate products (in the other always_ff)
                        reg_acc_sum  <= acc_sum;
                        reg_C_lat    <= c_reg;
                    end else if (math_cnt == 2'd1) begin
                        // cycle 1: latch variance
                        reg_var      <= var_clamped;
                    end else if (math_cnt == 2'd2) begin
                        // cycle 2: latch isqrt after LUT exponent retiming
                        reg_isqrt <= isqrt_data;
                        rd_ptr    <= '0;
                    end
                end

                STREAM_OUT: begin
                    if (rd_ptr == max_chunks_reg - 1)
                        rd_ptr <= '0;
                    else
                        rd_ptr <= rd_ptr + 1'b1;
                end
                default: ;
            endcase
        end
    end

    always_ff @(posedge clk) begin
        if (current_state == STREAM_OUT) begin
            for (int i = 0; i < CHUNK_SIZE; i++) begin
                pipe1_dev[i]   <= $signed(reg_C_lat) * $signed(qc[i]) - reg_acc_sum;
                pipe1_gamma[i] <= param_gamma[i];
                pipe1_beta[i]  <= param_beta[i];
            end
        end

        if (pipe1_valid_dsp) begin
            for (int i = 0; i < CHUNK_SIZE; i++) begin
                pipe2_prod[i]  <= $signed({1'b0, reg_isqrt}) * pipe1_dev[i];
                pipe2_gamma[i] <= pipe1_gamma[i];
                pipe2_beta[i]  <= pipe1_beta[i];
            end
        end

        if (pipe2_valid) begin
            for (int i = 0; i < CHUNK_SIZE; i++) begin
                pipe3_prod_g[i] <= $signed(pipe2_gamma[i]) * pipe2_prod[i];
                pipe3_beta[i]   <= pipe2_beta[i];
            end
        end

        if (pipe3_valid) begin
            automatic logic [5:0] total_s = 6'd16 + 6'(n_gamma_reg);
            pipe4_z_y <= z_y_reg;
            for (int i = 0; i < CHUNK_SIZE; i++) begin
                automatic logic signed [PRODG_W-1:0] shifted = pipe3_prod_g[i] >>> total_s;
                pipe4_shifted[i] <= shifted[31:0];
                pipe4_round[i]   <= pipe3_prod_g[i][total_s - 1];
                pipe4_beta[i]    <= pipe3_beta[i];
            end
        end

        if (pipe4_valid) begin
            for (int i = 0; i < CHUNK_SIZE; i++) begin
                data_out[i] <= norm_out[i];
            end
        end
    end

endmodule