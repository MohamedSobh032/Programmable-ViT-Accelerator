// ============================================================================
// controller_core
// ----------------------------------------------------------------------------
// Swin Transformer V2 (Post-Norm) Finite-State Controller.
//
// Manages a single window-wise execution of the block:
//   IDLE -> QKV_Q -> QKV_K -> QKV_V -> S -> ATTN_SM -> V -> PROJ ->
//          NORM1 -> MLP_GEMM1 -> MLP_ACT -> MLP_GEMM2 -> NORM2 -> DONE
//
// All compute-mode controls (systolic-input mux, two-way-adder mode, OB skip,
// non-linear-block mode, AttnMask start_mat / config_valid, SA MNK dimensions)
// are PRODUCED here from the current phase. They are *not* taken as inputs
// from via_top. The only items via_top supplies are runtime *configuration*
// values that don't change per phase (LN reciprocal, GELU q-scale, requant
// shift, dimensions M / C / C_mlp, etc.).
//
// The AGU reads `phase_id` to drive every base-address output to the
// processing_core. Row/column inside SA / TWA paths are still issued by the
// systolic_array_driver inside processing_core; row/column for OB-read and
// AB-write (the NL pipe) are issued by agu_core.
// ============================================================================

module controller_core #(
    parameter int DIM_WIDTH      = 16,
    parameter int SA_DIM         = 16,
    parameter int LN_CHUNK_CNT_W = 8,
    parameter int SM_ROW_LEN_W   = 8
) (
    input  logic                          clk,
    input  logic                          rst_n,

    // ---- Run handshake ----
    input  logic                          start,
    output logic                          busy,
    output logic                          done,

    // ---- Runtime configuration (programmed from via_top) ----
    input  logic [DIM_WIDTH-1:0]          cfg_M,             // tokens / window  (= window_M^2)
    input  logic [DIM_WIDTH-1:0]          cfg_C,             // embedding dim
    input  logic [DIM_WIDTH-1:0]          cfg_C_mlp,         // MLP hidden dim
    input  logic                          cfg_use_relu,      // 1 = ReLU, 0 = GELU in MLP_ACT

    // Quantization / NL configuration (forwarded to processing_core)
    input  logic [7:0]                    cfg_requant_shift,
    input  logic [LN_CHUNK_CNT_W-1:0]     cfg_ln_num_chunks,
    input  logic [15:0]                   cfg_ln_recip_c,
    input  logic [9:0]                    cfg_ln_param_base,
    input  logic signed [15:0]            cfg_gelu_q_scale,
    input  logic [3:0]                    cfg_am_window_M,
    input  logic [3:0]                    cfg_am_shift_s,
    input  logic                          cfg_am_is_last_row_win,
    input  logic                          cfg_am_is_last_col_win,
    input  logic [SM_ROW_LEN_W-1:0]       cfg_sm_row_len,

    // ---- Status from processing_core ----
    input  logic                          sa_busy,
    input  logic                          sa_res_valid,
    input  logic                          sa_res_last,
    input  logic                          nl_busy,
    input  logic                          nl_out_valid,

    // ---- Status from AGU ----
    // Asserted (level) by the AGU once it has issued the last OB-read /
    // AB-write address for the current NL phase. Used together with !nl_busy
    // to decide that the NL pipe has fully drained.
    input  logic                          agu_nl_done,

    // ---- Phase id exposed to AGU ----
    output logic [3:0]                    phase_id,

    // ---- Outputs to processing_core ----
    output logic                          ctrl_sa_start,
    output logic [DIM_WIDTH-1:0]          ctrl_sa_m,
    output logic [DIM_WIDTH-1:0]          ctrl_sa_n,
    output logic [DIM_WIDTH-1:0]          ctrl_sa_k,
    output logic [1:0]                    ctrl_si_mode,
    output logic [1:0]                    ctrl_twa_mode,
    output logic                          ctrl_ob_skip_fmib,
    output logic [2:0]                    ctrl_nl_mode,
    output logic                          ctrl_nl_valid,
    output logic [7:0]                    ctrl_requant_shift,
    output logic [LN_CHUNK_CNT_W-1:0]     ctrl_ln_num_chunks,
    output logic [15:0]                   ctrl_ln_recip_c,
    output logic [9:0]                    ctrl_ln_param_base_addr,
    output logic signed [15:0]            ctrl_gelu_q_scale,
    output logic                          ctrl_am_config_valid,
    output logic [3:0]                    ctrl_am_window_M,
    output logic [3:0]                    ctrl_am_shift_s,
    output logic                          ctrl_am_start_mat,
    output logic                          ctrl_am_is_last_row_win,
    output logic                          ctrl_am_is_last_col_win,
    output logic [SM_ROW_LEN_W-1:0]       ctrl_sm_row_len
);

    // ------------------------------- phases ------------------------------- 
    localparam logic [3:0] P_IDLE      = 4'd0;
    localparam logic [3:0] P_QKV_Q     = 4'd1;
    localparam logic [3:0] P_QKV_K     = 4'd2;
    localparam logic [3:0] P_QKV_V     = 4'd3;
    localparam logic [3:0] P_S         = 4'd4;
    localparam logic [3:0] P_ATTN_SM   = 4'd5;
    localparam logic [3:0] P_V         = 4'd6;
    localparam logic [3:0] P_PROJ      = 4'd7;
    localparam logic [3:0] P_NORM1     = 4'd8;
    localparam logic [3:0] P_MLP_GEMM1 = 4'd9;
    localparam logic [3:0] P_MLP_ACT   = 4'd10;
    localparam logic [3:0] P_MLP_GEMM2 = 4'd11;
    localparam logic [3:0] P_NORM2     = 4'd12;
    localparam logic [3:0] P_DONE      = 4'd13;

    logic [3:0] state, next_state;
    assign phase_id = state;

    // ------------------------------- helpers -------------------------------
    function automatic logic is_sa_phase(input logic [3:0] s);
        is_sa_phase = (s==P_QKV_Q) || (s==P_QKV_K) || (s==P_QKV_V) || (s==P_S) || (s==P_V) || (s==P_PROJ) || (s==P_MLP_GEMM1) || (s==P_MLP_GEMM2);
    endfunction

    function automatic logic is_nl_phase(input logic [3:0] s);
        is_nl_phase = (s==P_ATTN_SM) || (s==P_NORM1) || (s==P_MLP_ACT) || (s==P_NORM2);
    endfunction

    // ------------------------------- phase-done trackers -------------------------------
    // SA done : sticky once sa_res_last seen, cleared on phase change
    logic sa_phase_done;
    logic phase_change;
    assign phase_change = (state != next_state);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)            sa_phase_done <= 1'b0;
        else if (phase_change) sa_phase_done <= 1'b0;
        else if (sa_res_last)  sa_phase_done <= 1'b1;
    end

    // NL done : the AGU is the authority on "all inputs for this NL phase
    // have been issued" (it walks the OB-read row/col counters and knows the
    // last beat). The NL pipe is then drained once nl_busy deasserts.
    // No multipliers / dividers needed in the controller.
    logic nl_phase_done;
    assign nl_phase_done = is_nl_phase(state) && agu_nl_done && !nl_busy;

    // ------------------------------- next-state -------------------------------
    always_comb begin
        next_state = state;
        unique case (state)
            P_IDLE      : if (start)                              next_state = P_QKV_Q;
            P_QKV_Q     : if (sa_phase_done && !sa_busy)          next_state = P_QKV_K;
            P_QKV_K     : if (sa_phase_done && !sa_busy)          next_state = P_QKV_V;
            P_QKV_V     : if (sa_phase_done && !sa_busy)          next_state = P_S;
            P_S         : if (sa_phase_done && !sa_busy)          next_state = P_ATTN_SM;
            P_ATTN_SM   : if (nl_phase_done && !nl_busy)          next_state = P_V;
            P_V         : if (sa_phase_done && !sa_busy)          next_state = P_PROJ;
            P_PROJ      : if (sa_phase_done && !sa_busy)          next_state = P_NORM1;
            P_NORM1     : if (nl_phase_done && !nl_busy)          next_state = P_MLP_GEMM1;
            P_MLP_GEMM1 : if (sa_phase_done && !sa_busy)          next_state = P_MLP_ACT;
            P_MLP_ACT   : if (nl_phase_done && !nl_busy)          next_state = P_MLP_GEMM2;
            P_MLP_GEMM2 : if (sa_phase_done && !sa_busy)          next_state = P_NORM2;
            P_NORM2     : if (nl_phase_done && !nl_busy)          next_state = P_DONE;
            P_DONE      :                                         next_state = P_IDLE;
            default     :                                         next_state = P_IDLE;
        endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) state <= P_IDLE;
        else        state <= next_state;
    end

    // ------------------------------- pulses on phase entry -------------------------------
    // ctrl_sa_start : 1-cycle pulse on entry to any SA phase
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) ctrl_sa_start <= 1'b0;
        else        ctrl_sa_start <= phase_change && is_sa_phase(next_state);
    end

    // AttnMask config_valid + start_mat : pulse on entry to ATTN_SM
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ctrl_am_config_valid <= 1'b0;
            ctrl_am_start_mat    <= 1'b0;
        end else begin
            ctrl_am_config_valid <= phase_change && (next_state == P_ATTN_SM);
            ctrl_am_start_mat    <= phase_change && (next_state == P_ATTN_SM);
        end
    end

    // ------------------------------- NL valid pacing -------------------------------
    // Drive nl_valid high while in an NL phase, throttled by nl_busy and by
    // the AGU-supplied done flag (no more inputs to issue once agu_nl_done).
    always_comb begin
        ctrl_nl_valid = is_nl_phase(state) && !nl_busy && !agu_nl_done;
    end

    // ------------------------------- per-phase SA dimensions -------------------------------
    always_comb begin
        // sensible defaults
        ctrl_sa_m = cfg_M;
        ctrl_sa_n = cfg_C;
        ctrl_sa_k = cfg_C;
        unique case (state)
            P_QKV_Q, P_QKV_K, P_QKV_V: begin
                ctrl_sa_m = cfg_M;
                ctrl_sa_n = cfg_C;
                ctrl_sa_k = cfg_C;
            end
            P_S         : begin   // (M x C) * (C x M)
                ctrl_sa_m = cfg_M;
                ctrl_sa_n = cfg_C;
                ctrl_sa_k = cfg_M;
            end
            P_V         : begin   // (M x M) * (M x C)
                ctrl_sa_m = cfg_M;
                ctrl_sa_n = cfg_M;
                ctrl_sa_k = cfg_C;
            end
            P_PROJ      : begin   // (M x C) * (C x C)
                ctrl_sa_m = cfg_M;
                ctrl_sa_n = cfg_C;
                ctrl_sa_k = cfg_C;
            end
            P_MLP_GEMM1 : begin   // (M x C) * (C x C_mlp)
                ctrl_sa_m = cfg_M;
                ctrl_sa_n = cfg_C;
                ctrl_sa_k = cfg_C_mlp;
            end
            P_MLP_GEMM2 : begin   // (M x C_mlp) * (C_mlp x C)
                ctrl_sa_m = cfg_M;
                ctrl_sa_n = cfg_C_mlp;
                ctrl_sa_k = cfg_C;
            end
            default: ;
        endcase
    end

    // ------------------------------- per-phase mode controls -------------------------------
    always_comb begin
        ctrl_si_mode      = 2'b00;
        ctrl_twa_mode     = 2'b00;
        ctrl_ob_skip_fmib = 1'b0;
        ctrl_nl_mode      = 3'd0;

        unique case (state)
            P_QKV_Q, P_QKV_K, P_QKV_V: begin
                ctrl_si_mode  = 2'b00;  // FMIB(X) * W
                ctrl_twa_mode = 2'b01;  // + bias
                ctrl_nl_mode  = 3'd0;   // requant -> AB
            end
            P_S: begin
                ctrl_si_mode  = 2'b10;  // act(Q) * act(K)
                ctrl_twa_mode = 2'b00;  // raw S to OB
                ctrl_nl_mode  = 3'd0;
            end
            P_ATTN_SM: begin
                ctrl_nl_mode  = 3'd4;   // SoftMax(+ AttnMask)
            end
            P_V: begin
                ctrl_si_mode  = 2'b10;  // act(scores) * act(V)
                ctrl_twa_mode = 2'b00;
                ctrl_nl_mode  = 3'd0;
            end
            P_PROJ: begin
                ctrl_si_mode  = 2'b01;  // act(Z) * W_O
                ctrl_twa_mode = 2'b10;  // + residual_1 (FMIB X)
                ctrl_nl_mode  = 3'd0;
            end
            P_NORM1: begin
                ctrl_nl_mode  = 3'd1;   // LayerNorm
            end
            P_MLP_GEMM1: begin
                ctrl_si_mode  = 2'b01;  // act(N1) * W1
                ctrl_twa_mode = 2'b01;  // + bias
                ctrl_nl_mode  = 3'd0;
            end
            P_MLP_ACT: begin
                ctrl_nl_mode  = cfg_use_relu ? 3'd2 : 3'd3;
            end
            P_MLP_GEMM2: begin
                ctrl_si_mode  = 2'b01;  // act(H) * W2
                ctrl_twa_mode = 2'b11;  // + bias + residual_2 (N1)
                ctrl_nl_mode  = 3'd0;
            end
            P_NORM2: begin
                ctrl_nl_mode  = 3'd1;
            end
            default: ;
        endcase
    end

    // ------------------------------- static config pass-through -------------------------------
    assign ctrl_requant_shift      = cfg_requant_shift;
    assign ctrl_ln_num_chunks      = cfg_ln_num_chunks;
    assign ctrl_ln_recip_c         = cfg_ln_recip_c;
    assign ctrl_ln_param_base_addr = cfg_ln_param_base;
    assign ctrl_gelu_q_scale       = cfg_gelu_q_scale;
    assign ctrl_am_window_M        = cfg_am_window_M;
    assign ctrl_am_shift_s         = cfg_am_shift_s;
    assign ctrl_am_is_last_row_win = cfg_am_is_last_row_win;
    assign ctrl_am_is_last_col_win = cfg_am_is_last_col_win;
    assign ctrl_sm_row_len         = cfg_sm_row_len;

    // ------------------------------- run handshake -------------------------------
    assign busy = (state != P_IDLE) && (state != P_DONE);
    assign done = (state == P_DONE);

endmodule
