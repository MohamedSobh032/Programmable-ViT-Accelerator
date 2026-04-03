// ============================================================================
// LayerNorm Module
// ============================================================================
// Runtime-configurable for all Swin-T stages via swin_stage[1:0]:
//   00 = C=96,  01 = C=192,  10 = C=384,  11 = C=768
//
// Streaming chunk I/O: 16 INT8 elements per cycle.
// Internal FIFO stores the row for second-pass normalization.
// Gamma/beta read from internal BRAM (ln_param_store).
//
// FSM: IDLE → LOAD_ACC → MATH_PIPE → STREAM_OUT → IDLE
// ============================================================================

module layer_norm #(
    parameter int DATA_W     = 8,
    parameter int CHUNK_SIZE = 16,
    parameter int MAX_CHUNKS = 96,     // 1536 / 16
    parameter int PARAM_DEPTH = 1024
)(
    input  logic                            clk,
    input  logic                            rst_n,

    // --- Stage configuration (latch on first chunk) ---
    input  logic [2:0]                      swin_stage,       // 000=C96 001=C192 010=C384 011=C768 100=C1536
    input  logic [9:0]                      param_base_addr,  // base address in param BRAM

    // --- Streaming input (valid/ready handshake) ---
    input  logic                            chunk_valid,
    output logic                            ready,
    input  logic signed [DATA_W-1:0]        chunk_in [CHUNK_SIZE],

    // --- Output interface ---
    output logic                            valid_out,
    output logic signed [DATA_W-1:0]        data_out [CHUNK_SIZE],

    // --- Parameter BRAM config port (directly from top-level) ---
    input  logic                            cfg_wen,
    input  logic [9:0]                      cfg_addr,
    input  logic signed [DATA_W-1:0]        cfg_gamma [CHUNK_SIZE],
    input  logic signed [DATA_W-1:0]        cfg_beta  [CHUNK_SIZE]
);

    // =====================================================================
    // Local parameters
    // =====================================================================
    localparam int CHUNK_CNT_W = $clog2(MAX_CHUNKS + 1);  // 6 bits

    // =====================================================================
    // FSM
    // =====================================================================
    typedef enum logic [1:0] {
        IDLE       = 2'b00,
        LOAD_ACC   = 2'b01,     // merged load + accumulate
        MATH_PIPE  = 2'b10,
        STREAM_OUT = 2'b11
    } state_t;

    state_t current_state, next_state;

    // =====================================================================
    // Stage-dependent constants (set on IDLE → LOAD_ACC transition)
    // =====================================================================
    logic [CHUNK_CNT_W-1:0]  max_chunks_reg;   // 6, 12, 24, or 48
    logic [9:0]               recip_c_reg;       // 683, 341, 171, or 85
    logic [9:0]               base_addr_reg;     // param BRAM base

    logic [CHUNK_CNT_W-1:0]  max_chunks_next;
    logic [9:0]               recip_c_next;

    always_comb begin
        case (swin_stage)
            3'd0: begin max_chunks_next = 7'd6;  recip_c_next = 10'd683; end  // C=96
            3'd1: begin max_chunks_next = 7'd12; recip_c_next = 10'd341; end  // C=192
            3'd2: begin max_chunks_next = 7'd24; recip_c_next = 10'd171; end  // C=384
            3'd3: begin max_chunks_next = 7'd48; recip_c_next = 10'd85;  end  // C=768
            3'd4: begin max_chunks_next = 7'd96; recip_c_next = 10'd42;  end  // C=1536 (patch merge)
            default: begin max_chunks_next = 7'd6; recip_c_next = 10'd683; end
        endcase
    end

    // =====================================================================
    // Row FIFO: 48 entries × 128 bits (packed 16 × INT8)
    // =====================================================================
    logic [CHUNK_SIZE*DATA_W-1:0] row_fifo [MAX_CHUNKS];
    logic [CHUNK_CNT_W-1:0]       wr_ptr;
    logic [CHUNK_CNT_W-1:0]       rd_ptr;

    // Unpack FIFO read data for normalization
    logic signed [DATA_W-1:0] fifo_elem [CHUNK_SIZE];
    always_comb begin
        for (int i = 0; i < CHUNK_SIZE; i++)
            fifo_elem[i] = row_fifo[rd_ptr][i*DATA_W +: DATA_W];
    end

    // =====================================================================
    // Accumulators
    // =====================================================================
    logic signed [19:0]  acc_sum;
    logic signed [31:0]  acc_sum_sq;

    logic [1:0]          math_cnt;

    // Pipeline registers
    logic signed [31:0]  reg_mean_q8;
    logic signed [31:0]  reg_e_xsq;
    logic signed [31:0]  reg_mean_sq;
    logic signed [31:0]  reg_var;
    logic        [15:0]  reg_isqrt;

    // =====================================================================
    // Adder trees on input chunks (used during LOAD_ACC)
    // =====================================================================
    logic signed [19:0] in_chunk_sum;
    logic signed [31:0] in_chunk_sum_sq;

    always_comb begin
        in_chunk_sum = '0;
        for (int i = 0; i < CHUNK_SIZE; i++)
            in_chunk_sum = in_chunk_sum + 20'(signed'(chunk_in[i]));
    end

    always_comb begin
        in_chunk_sum_sq = '0;
        for (int i = 0; i < CHUNK_SIZE; i++)
            in_chunk_sum_sq = in_chunk_sum_sq
                + 32'(signed'(chunk_in[i])) * 32'(signed'(chunk_in[i]));
    end

    // =====================================================================
    // Inverse square root LUT
    // =====================================================================
    localparam int VAR_SHIFT = 6;
    logic [7:0]  isqrt_addr;
    logic [15:0] isqrt_data;

    assign isqrt_addr = (reg_var[31])      ? 8'd0   :
                        (|reg_var[31:14])   ? 8'd255 :
                        reg_var[13:VAR_SHIFT];

    isqrt_lut u_isqrt_lut (
        .addr (isqrt_addr),
        .data (isqrt_data)
    );

    // =====================================================================
    // Gamma/Beta parameter store
    // =====================================================================
    logic [9:0]               param_rd_addr;
    logic signed [DATA_W-1:0] param_gamma [CHUNK_SIZE];
    logic signed [DATA_W-1:0] param_beta  [CHUNK_SIZE];

    ln_param_store #(
        .DEPTH     (PARAM_DEPTH),
        .DATA_W    (DATA_W),
        .CHUNK_SIZE(CHUNK_SIZE)
    ) u_param_store (
        .clk       (clk),
        .cfg_wen   (cfg_wen),
        .cfg_addr  (cfg_addr),
        .cfg_gamma (cfg_gamma),
        .cfg_beta  (cfg_beta),
        .rd_addr   (param_rd_addr),
        .rd_gamma  (param_gamma),
        .rd_beta   (param_beta)
    );

    // Pre-fetch: address set 1 cycle before data is needed
    // During MATH_PIPE cycle 3 → fetch chunk 0
    // During STREAM_OUT       → fetch chunk rd_ptr+1
    always_comb begin
        if (current_state == MATH_PIPE && math_cnt == 2'd3)
            param_rd_addr = base_addr_reg;                        // pre-fetch chunk 0
        else
            param_rd_addr = base_addr_reg + 10'(rd_ptr) + 10'd1;  // pre-fetch next
    end

    // =====================================================================
    // Normalization datapath (combinational, reads fifo_elem + param)
    // =====================================================================
    logic signed [DATA_W-1:0] norm_out [CHUNK_SIZE];

    always_comb begin
        for (int i = 0; i < CHUNK_SIZE; i++) begin
            automatic logic signed [31:0] dev_q8 =
                (32'(signed'(fifo_elem[i])) <<< 8) - reg_mean_q8;

            automatic logic signed [47:0] prod =
                48'(dev_q8) * 48'($signed({1'b0, reg_isqrt}));

            automatic logic signed [31:0] normed =
                32'((prod + 48'sd8388608) >>> 24);

            automatic logic signed [31:0] prod_g =
                normed * 32'(signed'(param_gamma[i]));

            automatic logic signed [31:0] biased =
                (prod_g + 32'(signed'(param_beta[i])) + 32'sd8) >>> 4;

            if (biased > 127)
                norm_out[i] = 8'sd127;
            else if (biased < -128)
                norm_out[i] = -8'sd128;
            else
                norm_out[i] = biased[DATA_W-1:0];
        end
    end

    // =====================================================================
    // FSM: combinational next-state
    // =====================================================================
    always_comb begin
        next_state = current_state;
        case (current_state)
            IDLE:       if (chunk_valid)
                            next_state = LOAD_ACC;
            LOAD_ACC:   if (chunk_valid && (wr_ptr == max_chunks_reg - 1))
                            next_state = MATH_PIPE;
            MATH_PIPE:  if (math_cnt == 2'd3)
                            next_state = STREAM_OUT;
            STREAM_OUT: if (rd_ptr == max_chunks_reg - 1)
                            next_state = IDLE;
            default:    next_state = IDLE;
        endcase
    end

    // =====================================================================
    // FSM: state register
    // =====================================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) current_state <= IDLE;
        else        current_state <= next_state;
    end

    // =====================================================================
    // Datapath: sequential logic
    // =====================================================================
    assign ready = (current_state == IDLE) || (current_state == LOAD_ACC);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_sum         <= '0;
            acc_sum_sq      <= '0;
            wr_ptr          <= '0;
            rd_ptr          <= '0;
            math_cnt        <= '0;
            max_chunks_reg  <= 6'd6;
            recip_c_reg     <= 10'd683;
            base_addr_reg   <= '0;
            reg_mean_q8     <= '0;
            reg_e_xsq       <= '0;
            reg_mean_sq     <= '0;
            reg_var          <= '0;
            reg_isqrt        <= '0;
            valid_out        <= 1'b0;
            for (int i = 0; i < CHUNK_SIZE; i++) data_out[i] <= '0;
        end else begin
            valid_out <= 1'b0;

            case (current_state)

                // ─────────────────────────────────────────────────
                // IDLE: latch config, accept first chunk
                // ─────────────────────────────────────────────────
                IDLE: begin
                    if (chunk_valid) begin
                        // Latch stage config
                        max_chunks_reg <= max_chunks_next;
                        recip_c_reg    <= recip_c_next;
                        base_addr_reg  <= param_base_addr;

                        // Store first chunk in FIFO
                        for (int i = 0; i < CHUNK_SIZE; i++)
                            row_fifo[0][i*DATA_W +: DATA_W] <= chunk_in[i];

                        // Accumulate first chunk
                        acc_sum    <= in_chunk_sum;
                        acc_sum_sq <= in_chunk_sum_sq;
                        wr_ptr     <= 6'd1;
                    end
                end

                // ─────────────────────────────────────────────────
                // LOAD_ACC: receive chunks + accumulate (merged)
                // ─────────────────────────────────────────────────
                LOAD_ACC: begin
                    if (chunk_valid) begin
                        // Store chunk in FIFO
                        for (int i = 0; i < CHUNK_SIZE; i++)
                            row_fifo[wr_ptr][i*DATA_W +: DATA_W] <= chunk_in[i];

                        // Accumulate
                        acc_sum    <= acc_sum    + in_chunk_sum;
                        acc_sum_sq <= acc_sum_sq + in_chunk_sum_sq;

                        // Advance pointer
                        if (wr_ptr == max_chunks_reg - 1) begin
                            wr_ptr   <= '0;
                            math_cnt <= '0;
                            rd_ptr   <= '0;
                        end else begin
                            wr_ptr <= wr_ptr + 1'b1;
                        end
                    end
                end

                // ─────────────────────────────────────────────────
                // MATH_PIPE: 4-cycle statistics pipeline
                // ─────────────────────────────────────────────────
                MATH_PIPE: begin
                    math_cnt <= math_cnt + 1'b1;
                    case (math_cnt)
                        2'd0: begin
                            // {1'b0, recip_c_reg} ensures unsigned→signed is positive
                            reg_mean_q8 <= (acc_sum * $signed({22'd0, recip_c_reg})) >>> 8;
                            reg_e_xsq   <= (acc_sum_sq * $signed({22'd0, recip_c_reg}) + 32768) >>> 16;
                        end
                        2'd1: begin
                            reg_mean_sq <= 32'((48'(reg_mean_q8) * 48'(reg_mean_q8)) >>> 16);
                        end
                        2'd2: begin
                            if (reg_e_xsq >= reg_mean_sq)
                                reg_var <= reg_e_xsq - reg_mean_sq;
                            else
                                reg_var <= '0;
                        end
                        2'd3: begin
                            reg_isqrt <= isqrt_data;
                            rd_ptr    <= '0;
                            // param_rd_addr is set combinationally to pre-fetch chunk 0
                        end
                    endcase
                end

                // ─────────────────────────────────────────────────
                // STREAM_OUT: normalize from FIFO + params, output
                // ─────────────────────────────────────────────────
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
