module controller_core #(
    parameter int DIM_WIDTH      = 16,
    parameter int SA_DIM         = 16,
    parameter int LN_CHUNK_CNT_W = 8,
    parameter int SM_VECTOR_DIM  = 49,
    parameter int SM_ROW_LEN_W   = 8
) (
    input  logic                          clk,
    input  logic                          rst_n,

    // ---- Run handshake ----
    input  logic                          start,
    output logic                          busy,
    output logic                          done,

    // ---- Runtime configuration (programmed from via_top) ----
    input  logic [DIM_WIDTH-1:0]          cfg_M,             // tokens / window (= window_M^2)
    input  logic [DIM_WIDTH-1:0]          cfg_C,             // embedding dim
    input  logic [DIM_WIDTH-1:0]          cfg_C_mlp,         // MLP hidden dim
    input  logic [DIM_WIDTH-1:0]          cfg_num_heads,     // number of attention heads
    input  logic [DIM_WIDTH-1:0]          cfg_head_dim,      // per-head channel span
    input  logic                          cfg_use_relu,      // 1 = ReLU, 0 = GELU
    input  logic [LN_CHUNK_CNT_W-1:0]     cfg_ln_num_chunks, // chunks/row for LN

    // ---- Status from processing_core ----
    input  logic                          sa_busy,
    input  logic                          sa_res_valid,
    input  logic                          sa_res_last,
    input  logic                          nl_busy,
    input  logic                          nl_out_valid,

    // ---- Phase id exposed to AGU ----
    output logic [3:0]                    phase_id,
    output logic [DIM_WIDTH-1:0]          active_head_id,
    output logic [DIM_WIDTH-1:0]          active_head_col,
    output logic                          ctrl_norm_stage_is_mlp,

    // ---- NL row/col addresses to AGU ----
    // Input-side (drive OB-read row/col); Output-side (drive AB-write row/col).
    // All in element units (col is multiple of SA_DIM).
    output logic [DIM_WIDTH-1:0]          ctrl_nl_in_row,
    output logic [DIM_WIDTH-1:0]          ctrl_nl_in_col,
    output logic [DIM_WIDTH-1:0]          ctrl_nl_out_row,
    output logic [DIM_WIDTH-1:0]          ctrl_nl_out_col,

    // ---- Outputs to processing_core ----
    output logic                          ctrl_sa_start,
    output logic [DIM_WIDTH-1:0]          ctrl_sa_m,
    output logic [DIM_WIDTH-1:0]          ctrl_sa_n,
    output logic [DIM_WIDTH-1:0]          ctrl_sa_k,
    output logic [1:0]                    ctrl_si_mode,
    output logic [1:0]                    ctrl_twa_mode,
    output logic                          ctrl_ob_load_valid,
    output logic [2:0]                    ctrl_nl_mode,
    output logic                          ctrl_nl_valid,
    output logic                          ctrl_am_start_mat,

    // ---- Memory controller interface ----
    // Outputs: commands issued to mem_controller for FMIB / WT / BIAS / LN / final writeback DMA.
    output logic                          xfer_start,       // 1-cycle pulse to launch a transfer
    output logic [2:0]                    xfer_type,        // 000=FMIB, 001=WT, 010=BIAS, 011=LN, 100=AB->DRAM
    // Inputs: status fed back from mem_controller.
    input  logic                          xfer_done,        // transfer complete pulse
    input  logic                          xfer_busy,         // DMA engine occupied
    // ---- Memory FSM phase tracking (read by via_top for xfer_addr/xfer_len selection) ----
    output logic [3:0]                    mem_target_phase_out // latched phase that triggered current DMA load
);

    // SoftMax in-side fixed chunks/row (compile-time, since SM_VECTOR_DIM is a parameter).
    localparam int SM_IN_CHUNKS_INT = (SM_VECTOR_DIM + SA_DIM - 1) / SA_DIM;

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
    // Reused as the final OB->AB_OUT copy phase. The controller still drives
    // mem_target_phase=4'd12 for the second LN parameter DMA so the DRAM
    // address handler can keep its existing LN2 selector.
    localparam logic [3:0] P_NORM2     = 4'd12;
    localparam logic [3:0] P_DONE      = 4'd13;
    localparam logic [3:0] P_FMIB_LOAD = 4'd14;
    localparam logic [3:0] P_WRITEBACK = 4'd15;

    logic [3:0] state, next_state;
    assign phase_id = state;

    // ------------------------------- helpers -------------------------------
    function automatic logic is_sa_phase(input logic [3:0] s);
        is_sa_phase =  (s == P_QKV_Q)
                    || (s == P_QKV_K)
                    || (s == P_QKV_V)
                    || (s == P_S)
                    || (s == P_V)
                    || (s == P_PROJ)
                    || (s == P_MLP_GEMM1)
                    || (s == P_MLP_GEMM2);
    endfunction

    function automatic logic is_nl_phase(input logic [3:0] s);
        is_nl_phase =  (s == P_ATTN_SM)
                    || (s == P_NORM1)
                    || (s == P_MLP_ACT)
                    || (s == P_NORM2);
    endfunction

    function automatic logic is_sa_writeback_phase(input logic [3:0] s);
        is_sa_writeback_phase =  (s == P_QKV_Q)
                              || (s == P_QKV_K)
                              || (s == P_QKV_V)
                              || (s == P_V);
    endfunction

    function automatic logic uses_nl_counters(input logic [3:0] s);
        uses_nl_counters = is_nl_phase(s) || is_sa_writeback_phase(s);
    endfunction

    // Phases that require a WT (and optionally BIAS) DMA load before SA starts.
    // P_S and P_V multiply activation buffers directly — no weight buffer needed.
    function automatic logic needs_wt_load(input logic [3:0] s);
        needs_wt_load =  (s == P_QKV_Q)
                      || (s == P_QKV_K)
                      || (s == P_QKV_V)
                      || (s == P_PROJ)
                      || (s == P_MLP_GEMM1)
                      || (s == P_MLP_GEMM2);
    endfunction

    // Start-of-run FMIB preload. `start` only means configuration is ready;
    // the controller must DMA the input window before entering the first SA phase.
    function automatic logic needs_fmib_load(input logic [3:0] s);
        needs_fmib_load = (s == P_FMIB_LOAD);
    endfunction

    // End-of-run writeback of the final AB_OUT slot to DRAM.
    function automatic logic needs_writeback(input logic [3:0] s);
        needs_writeback = (s == P_WRITEBACK);
    endfunction

    // Subset of needs_wt_load phases that also carry a bias vector.
    // P_PROJ uses TWA residual_1 mode (no bias term).
    function automatic logic needs_bias_load(input logic [3:0] s);
        needs_bias_load =  (s == P_QKV_Q)
                        || (s == P_QKV_K)
                        || (s == P_QKV_V)
                        || (s == P_MLP_GEMM1)
                        || (s == P_MLP_GEMM2);
    endfunction

    // Phases that require a LayerNorm parameter DMA load before NL may start.
    function automatic logic needs_ln_load(input logic [3:0] s);
        needs_ln_load = (s == P_NORM1);
    endfunction

    function automatic logic is_ln_dma_phase(input logic [3:0] s);
        is_ln_dma_phase = (s == P_NORM1) || (s == P_NORM2);
    endfunction

    logic       mem_load_done;     // 1-cycle pulse: any DMA load finished
    logic       wt_load_done;      // 1-cycle pulse: WT (+ optional BIAS) load finished
    logic       ln_load_done;      // 1-cycle pulse: LN-param load finished
    logic       fmib_load_done;    // 1-cycle pulse: FMIB preload finished
    logic       writeback_done;    // 1-cycle pulse: final AB->DRAM writeback finished
    logic       ln_load_pending;

    logic [DIM_WIDTH-1:0] cfg_num_heads_eff;
    logic [DIM_WIDTH-1:0] cfg_head_dim_eff;
    logic                 last_head;
    logic                 norm_stage_is_mlp;
    logic                 pre_attn_ob_fill_active;
    logic [1:0]           pre_attn_ob_fill_settle_ctr;

    assign ctrl_norm_stage_is_mlp = norm_stage_is_mlp;

    assign cfg_num_heads_eff = (cfg_num_heads == '0) ? DIM_WIDTH'(1) : cfg_num_heads;
    assign cfg_head_dim_eff  = (cfg_head_dim  == '0) ? cfg_C         : cfg_head_dim;
    assign last_head         = ((active_head_id + DIM_WIDTH'(1)) >= cfg_num_heads_eff);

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

    // ------------------------------- NL counters -------------------------------
    // The controller is the source of truth for NL progress. Two counter
    // pairs (input-issue side, output-capture side) walk the (row, col) grid
    // for the active NL phase. They drive the OB-read / AB-write addresses
    // exposed to the AGU and produce nl_in_done / nl_out_done locally —
    // no `agu_nl_done` dependency.
    //
    // Implicit sub-phases (no explicit FSM state):
    //   ST_NL_ISSUE : !nl_in_done  (ctrl_nl_valid asserted while !nl_busy)
    //   ST_NL_DRAIN :  nl_in_done && !nl_out_done  (waiting for pipe to flush)
    //
    // Per-phase wrap rule (input side):
    //   P_NORM1, P_NORM2 : chunk-count compare against cfg_ln_num_chunks
    //   P_MLP_ACT        : element-count compare against cfg_C_mlp
    //   P_ATTN_SM        : element-count compare against SM_VECTOR_DIM
    // Per-phase output cadence:
    //   P_ATTN_SM        : ceil(SM_VECTOR_DIM/SA_DIM) beats per row
    //   all others       : 1 beat per input chunk (mirrors input wrap rule)
    logic [DIM_WIDTH-1:0]      nl_in_row,  nl_out_row;
    logic [DIM_WIDTH-1:0]      nl_in_col,  nl_out_col;
    logic [LN_CHUNK_CNT_W-1:0] nl_in_chunk_idx, nl_out_chunk_idx;
    logic                      nl_in_done, nl_out_done;

    // Combinational : "this beat is the last chunk of the current row"
    logic nl_in_row_wrap;
    logic nl_out_row_wrap;
    logic pre_attn_ob_fill_last;

    always_comb begin
        unique case (state)
            P_NORM1, P_NORM2 :
                nl_in_row_wrap = (nl_in_chunk_idx == (cfg_ln_num_chunks - 1));
            P_MLP_ACT :
                nl_in_row_wrap = ((nl_in_col + DIM_WIDTH'(SA_DIM)) >= cfg_C_mlp);
            P_ATTN_SM :
                nl_in_row_wrap = ((nl_in_col + DIM_WIDTH'(SA_DIM)) >= DIM_WIDTH'(SM_VECTOR_DIM));
            P_QKV_Q, P_QKV_K, P_QKV_V :
                nl_in_row_wrap = ((nl_in_col + DIM_WIDTH'(SA_DIM)) >= cfg_C);
            P_V :
                nl_in_row_wrap = ((nl_in_col + DIM_WIDTH'(SA_DIM)) >= cfg_head_dim_eff);
            default :
                nl_in_row_wrap = 1'b0;
        endcase

        unique case (state)
            P_ATTN_SM :
                nl_out_row_wrap = ((nl_out_col + DIM_WIDTH'(SA_DIM)) >= DIM_WIDTH'(SM_VECTOR_DIM));
            P_NORM1, P_NORM2 :
                nl_out_row_wrap = (nl_out_chunk_idx == (cfg_ln_num_chunks - 1));
            P_MLP_ACT :
                nl_out_row_wrap = ((nl_out_col + DIM_WIDTH'(SA_DIM)) >= cfg_C_mlp);
            P_QKV_Q, P_QKV_K, P_QKV_V :
                nl_out_row_wrap = ((nl_out_col + DIM_WIDTH'(SA_DIM)) >= cfg_C);
            P_V :
                nl_out_row_wrap = ((nl_out_col + DIM_WIDTH'(SA_DIM)) >= cfg_head_dim_eff);
            default :
                nl_out_row_wrap = 1'b0;
        endcase
    end

    // Beat enables : input issued = ctrl_nl_valid handshake; output captured
    // = nl_out_valid pulse from the NL block.
    logic nl_in_beat;
    logic nl_out_beat;
    assign pre_attn_ob_fill_last = pre_attn_ob_fill_active
                                && nl_in_row_wrap
                                && (nl_in_row == (cfg_M - 1));
    assign nl_in_beat  = ctrl_nl_valid || ctrl_ob_load_valid;
    assign nl_out_beat = nl_out_valid && uses_nl_counters(state);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            nl_in_row        <= '0;
            nl_in_col        <= '0;
            nl_in_chunk_idx  <= '0;
            nl_out_row       <= '0;
            nl_out_col       <= '0;
            nl_out_chunk_idx <= '0;
            nl_in_done       <= 1'b0;
            nl_out_done      <= 1'b0;
        end else if (phase_change || pre_attn_ob_fill_last) begin
            nl_in_row        <= '0;
            nl_in_col        <= '0;
            nl_in_chunk_idx  <= '0;
            nl_out_row       <= '0;
            nl_out_col       <= '0;
            nl_out_chunk_idx <= '0;
            nl_in_done       <= 1'b0;
            nl_out_done      <= 1'b0;
        end else begin
            // ---- Input side ----
            if (nl_in_beat && !nl_in_done) begin
                if (nl_in_row_wrap) begin
                    nl_in_col       <= '0;
                    nl_in_chunk_idx <= '0;
                    if (nl_in_row == (cfg_M - 1)) begin
                        nl_in_done <= 1'b1;
                    end else begin
                        nl_in_row <= nl_in_row + 1'b1;
                    end
                end else begin
                    nl_in_col       <= nl_in_col + DIM_WIDTH'(SA_DIM);
                    nl_in_chunk_idx <= nl_in_chunk_idx + 1'b1;
                end
            end

            // ---- Output side ----
            if (nl_out_beat && !nl_out_done) begin
                if (nl_out_row_wrap) begin
                    nl_out_col       <= '0;
                    nl_out_chunk_idx <= '0;
                    if (nl_out_row == (cfg_M - 1)) begin
                        nl_out_done <= 1'b1;
                    end else begin
                        nl_out_row <= nl_out_row + 1'b1;
                    end
                end else begin
                    nl_out_col       <= nl_out_col + DIM_WIDTH'(SA_DIM);
                    nl_out_chunk_idx <= nl_out_chunk_idx + 1'b1;
                end
            end
        end
    end

    // Expose row/col to AGU (drives OB-read in-side, AB-write out-side).
    assign ctrl_nl_in_row  = nl_in_row;
    assign ctrl_nl_in_col  = nl_in_col;
    assign ctrl_nl_out_row = nl_out_row;
    assign ctrl_nl_out_col = nl_out_col;

    // NL phase fully complete : all expected output beats captured AND the
    // NL block is no longer busy (drains stale work even after the last beat).
    logic nl_phase_done;
    logic sa_writeback_done;
    assign nl_phase_done      = is_nl_phase(state) && nl_out_done && !nl_busy;
    assign sa_writeback_done  = is_sa_writeback_phase(state) && nl_out_done && !nl_busy;

    // ------------------------------- next-state -------------------------------
    always_comb begin
        next_state = state;
        unique case (state)
            P_IDLE      : if (start)                                          next_state = P_FMIB_LOAD;
            P_FMIB_LOAD : if (fmib_load_done)                                 next_state = P_NORM1;
            P_QKV_Q     : if (sa_phase_done && !sa_busy && sa_writeback_done) next_state = P_QKV_K;
            P_QKV_K     : if (sa_phase_done && !sa_busy && sa_writeback_done) next_state = P_QKV_V;
            P_QKV_V     : if (sa_phase_done && !sa_busy && sa_writeback_done) next_state = P_S;
            P_S         : if (sa_phase_done && !sa_busy)                      next_state = P_ATTN_SM;
            P_ATTN_SM   : if (nl_phase_done && !nl_busy)                      next_state = P_V;
            P_V         : if (sa_phase_done && !sa_busy && sa_writeback_done) next_state = last_head ? P_PROJ : P_S;
            P_PROJ      : if (sa_phase_done && !sa_busy)                      next_state = P_NORM1;
            P_NORM1     : if (nl_phase_done && !nl_busy)                      next_state = norm_stage_is_mlp ? P_MLP_GEMM1 : P_QKV_Q;
            P_MLP_GEMM1 : if (sa_phase_done && !sa_busy)                      next_state = P_MLP_ACT;
            P_MLP_ACT   : if (nl_phase_done && !nl_busy)                      next_state = P_MLP_GEMM2;
            P_MLP_GEMM2 : if (sa_phase_done && !sa_busy)                      next_state = P_NORM2;
            P_NORM2     : if (nl_phase_done && !nl_busy)                      next_state = P_WRITEBACK;
            P_WRITEBACK : if (writeback_done)                                 next_state = P_DONE;
            P_DONE      :                                                     next_state = P_IDLE;
            default     :                                                     next_state = P_IDLE;
        endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) state <= P_IDLE;
        else        state <= next_state;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            active_head_id  <= '0;
            active_head_col <= '0;
        end else if (phase_change) begin
            if ((state == P_NORM1 && next_state == P_QKV_Q) ||
                (state == P_QKV_V && next_state == P_S)) begin
                active_head_id  <= '0;
                active_head_col <= '0;
            end else if (state == P_V && next_state == P_S) begin
                active_head_id  <= active_head_id + DIM_WIDTH'(1);
                active_head_col <= active_head_col + cfg_head_dim_eff;
            end else if (next_state == P_IDLE) begin
                active_head_id  <= '0;
                active_head_col <= '0;
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            norm_stage_is_mlp <= 1'b0;
        end else if (phase_change) begin
            if ((state == P_FMIB_LOAD && next_state == P_NORM1) || (next_state == P_IDLE)) begin
                norm_stage_is_mlp <= 1'b0;
            end else if ((state == P_PROJ) && (next_state == P_NORM1)) begin
                norm_stage_is_mlp <= 1'b1;
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pre_attn_ob_fill_active <= 1'b0;
        end else if ((state == P_FMIB_LOAD) && (next_state == P_NORM1)) begin
            pre_attn_ob_fill_active <= 1'b1;
        end else if (pre_attn_ob_fill_last || phase_change) begin
            pre_attn_ob_fill_active <= 1'b0;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pre_attn_ob_fill_settle_ctr <= '0;
        end else if (pre_attn_ob_fill_last) begin
            pre_attn_ob_fill_settle_ctr <= 2'd2;
        end else if (pre_attn_ob_fill_settle_ctr != 2'd0) begin
            pre_attn_ob_fill_settle_ctr <= pre_attn_ob_fill_settle_ctr - 2'd1;
        end
    end

    // ------------------------------- pulses on phase entry -------------------------------
    // ctrl_sa_start : 1-cycle pulse on entry to any SA phase.
    // For phases that need weight loading the pulse is deferred: the Memory FSM
    // (below) loads WT + BIAS first and drives wt_load_done when done.
    // Phases that read only activation buffers (P_S, P_V) fire immediately.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) ctrl_sa_start <= 1'b0;
        else        ctrl_sa_start <= (phase_change && is_sa_phase(next_state) && !needs_wt_load(next_state))
                                  || wt_load_done;
    end

    // AttnMask config_valid + start_mat : pulse on entry to ATTN_SM
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ctrl_am_start_mat    <= 1'b0;
        end else begin
            ctrl_am_start_mat    <= phase_change && (next_state == P_ATTN_SM);
        end
    end

    // ------------------------------- NL valid pacing -------------------------------
    // Drive nl_valid high while in an NL phase, throttled by nl_busy and by
    // the input-side completion flag (no more inputs to issue once nl_in_done).
    logic sa_writeback_active;
    assign sa_writeback_active = is_sa_writeback_phase(state) && sa_phase_done && !sa_busy;

    always_comb begin
        // The first pre-attention norm reuses P_NORM1 for an FMIB->OB prefill
        // sub-phase before the actual LN beats are issued.
        ctrl_ob_load_valid = pre_attn_ob_fill_active;

        // For the shared P_NORM1 execution phase, the LN block must not receive
        // data until the LN parameter buffer has been loaded from DRAM and the
        // pre-attention OB prefill has completed.
        ctrl_nl_valid = (is_nl_phase(state) || sa_writeback_active)
                     && !nl_busy && !nl_in_done
                     && !pre_attn_ob_fill_active
                     && (pre_attn_ob_fill_settle_ctr == 2'd0)
                     && !ln_load_pending;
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
            P_S         : begin   // (M x head_dim) * (head_dim x M)
                ctrl_sa_m = cfg_M;
                ctrl_sa_n = cfg_M;
                ctrl_sa_k = cfg_head_dim_eff;
            end
            P_V         : begin   // (M x M) * (M x head_dim)
                ctrl_sa_m = cfg_M;
                ctrl_sa_n = cfg_head_dim_eff;
                ctrl_sa_k = cfg_M;
            end
            P_PROJ      : begin   // (M x C) * (C x C)
                ctrl_sa_m = cfg_M;
                ctrl_sa_n = cfg_C;
                ctrl_sa_k = cfg_C;
            end
            P_MLP_GEMM1 : begin   // (M x C) * (C x C_mlp)
                ctrl_sa_m = cfg_M;
                ctrl_sa_n = cfg_C_mlp;
                ctrl_sa_k = cfg_C;
            end
            P_MLP_GEMM2 : begin   // (M x C_mlp) * (C_mlp x C)
                ctrl_sa_m = cfg_M;
                ctrl_sa_n = cfg_C;
                ctrl_sa_k = cfg_C_mlp;
            end
            default: ;
        endcase
    end

    // ------------------------------- per-phase mode controls -------------------------------
    always_comb begin
        ctrl_si_mode      = 2'b00;
        ctrl_twa_mode     = 2'b00;
        ctrl_nl_mode      = 3'd0;

        unique case (state)
            P_QKV_Q, P_QKV_K, P_QKV_V: begin
                ctrl_si_mode  = 2'b01;  // act(N1) * W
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
                ctrl_twa_mode = 2'b11;  // + bias + residual_2 (OB attention)
                ctrl_nl_mode  = 3'd0;
            end
            P_NORM2: begin
                ctrl_nl_mode  = 3'd0;   // final OB -> AB_OUT copy for writeback
            end
            default: ;
        endcase
    end

    // ------------------------------- Memory FSM -------------------------------
    // Dual-FSM design: this sub-FSM runs independently of the main FSM and
    // handles the DRAM→buffer DMA handshake with mem_controller.
    //
    // The main FSM transitions into a new weight-needing SA phase as normal,
    // but ctrl_sa_start is withheld until this FSM asserts mem_load_done.
    // While waiting the SA is idle (sa_phase_done=0), so the main FSM cannot
    // advance prematurely.
    //
    // Sequence per trigger:
    //   1. MEM_FMIB_ISSUE – pulse xfer_start for the input window  (xfer_type=000)
    //   2. MEM_FMIB_WAIT  – wait for xfer_done from mem_controller
    //   3. MEM_WT_ISSUE   – pulse xfer_start for the weight matrix (xfer_type=001)
    //   4. MEM_WT_WAIT    – wait for xfer_done from mem_controller
    //   5. MEM_BIAS_ISSUE – pulse xfer_start for the bias vector  (xfer_type=010)
    //                       (skipped for P_PROJ which has no bias)
    //   6. MEM_BIAS_WAIT  – wait for xfer_done
    //   7. MEM_LN_ISSUE   – pulse xfer_start for LN parameters    (xfer_type=011)
    //   8. MEM_LN_WAIT    – wait for xfer_done
    //   9. MEM_WB_ISSUE   – pulse xfer_start for final AB->DRAM   (xfer_type=100)
    //  10. MEM_WB_WAIT    – wait for xfer_done
    //  11. MEM_DONE       – assert mem_load_done for one cycle, return to IDLE
    //
    // Note: pipelining (pre-fetching the next phase's weights while the SA runs)
    // is intentionally NOT implemented here.  Add it as a future enhancement.

    localparam logic [3:0] MEM_IDLE       = 4'd0;
    localparam logic [3:0] MEM_FMIB_ISSUE = 4'd1;
    localparam logic [3:0] MEM_FMIB_WAIT  = 4'd2;
    localparam logic [3:0] MEM_WT_ISSUE   = 4'd3;
    localparam logic [3:0] MEM_WT_WAIT    = 4'd4;
    localparam logic [3:0] MEM_BIAS_ISSUE = 4'd5;
    localparam logic [3:0] MEM_BIAS_WAIT  = 4'd6;
    localparam logic [3:0] MEM_LN_ISSUE   = 4'd7;
    localparam logic [3:0] MEM_LN_WAIT    = 4'd8;
    localparam logic [3:0] MEM_WB_ISSUE   = 4'd9;
    localparam logic [3:0] MEM_WB_WAIT    = 4'd10;
    localparam logic [3:0] MEM_DONE       = 4'd11;

    logic [3:0] mem_state;
    logic [3:0] mem_target_phase;  // latched SA phase that triggered this load
    logic       mem_load_req;      // combinational trigger from main FSM

    // Fire whenever the main FSM is about to enter a phase that needs a DMA transfer
    // (FMIB preload, weights+biases, LN params, or final AB->DRAM writeback).
    assign mem_load_req  = phase_change
                        && (needs_fmib_load(next_state)
                         || needs_wt_load(next_state)
                         || needs_ln_load(next_state)
                         || needs_writeback(next_state));
    // High for exactly one cycle while the FSM is in MEM_DONE.
    assign mem_load_done = (mem_state == MEM_DONE);
    assign wt_load_done  = mem_load_done && needs_wt_load(mem_target_phase);
    assign ln_load_done  = mem_load_done && is_ln_dma_phase(mem_target_phase);
    assign fmib_load_done = mem_load_done && needs_fmib_load(mem_target_phase);
    assign writeback_done = mem_load_done && needs_writeback(mem_target_phase);
    assign mem_target_phase_out = mem_target_phase;

    // Latch the triggering phase so the DMA target stays stable throughout
    // the multi-cycle load sequence.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mem_target_phase <= P_IDLE;
        end else if (mem_load_req) begin
            if (needs_ln_load(next_state)) begin
                mem_target_phase <= (state == P_PROJ) ? P_NORM2 : P_NORM1;
            end else begin
                mem_target_phase <= next_state;
            end
        end
    end

    // ---- Per-trigger flags (combinational, based on mem_target_phase) ----
    // sel_has_bias : true for WT-load phases that also need a bias DMA transfer.
    // is_ln_load   : true when the trigger came from a LN phase (not a WT phase).
    logic sel_has_bias;

    always_comb begin
        sel_has_bias = needs_bias_load(mem_target_phase);
    end

    // ---- Memory FSM state register ----
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mem_state <= MEM_IDLE;
        end else begin
            unique case (mem_state)
                MEM_IDLE:
                    if (mem_load_req) begin
                        if (needs_fmib_load(next_state))      mem_state <= MEM_FMIB_ISSUE;
                        else if (needs_writeback(next_state)) mem_state <= MEM_WB_ISSUE;
                        else if (needs_ln_load(next_state))   mem_state <= MEM_LN_ISSUE;
                        else                                  mem_state <= MEM_WT_ISSUE;
                    end
                // ---- FMIB path ----
                MEM_FMIB_ISSUE:
                    if (!xfer_busy)    mem_state <= MEM_FMIB_WAIT;
                MEM_FMIB_WAIT:
                    if (xfer_done)     mem_state <= MEM_DONE;
                // ---- WT + optional BIAS path ----
                MEM_WT_ISSUE:
                    // Hold until DMA engine is free, then the xfer_start pulse fires.
                    if (!xfer_busy)    mem_state <= MEM_WT_WAIT;
                MEM_WT_WAIT:
                    if (xfer_done)     mem_state <= sel_has_bias ? MEM_BIAS_ISSUE : MEM_DONE;
                MEM_BIAS_ISSUE:
                    if (!xfer_busy)    mem_state <= MEM_BIAS_WAIT;
                MEM_BIAS_WAIT:
                    if (xfer_done)     mem_state <= MEM_DONE;
                // ---- LN params path ----
                MEM_LN_ISSUE:
                    if (!xfer_busy)    mem_state <= MEM_LN_WAIT;
                MEM_LN_WAIT:
                    if (xfer_done)     mem_state <= MEM_DONE;
                // ---- Final writeback path ----
                MEM_WB_ISSUE:
                    if (!xfer_busy)    mem_state <= MEM_WB_WAIT;
                MEM_WB_WAIT:
                    if (xfer_done)     mem_state <= MEM_DONE;
                // ---- Common done ----
                MEM_DONE:
                    if (mem_load_req) begin
                        if (needs_fmib_load(next_state))      mem_state <= MEM_FMIB_ISSUE;
                        else if (needs_writeback(next_state)) mem_state <= MEM_WB_ISSUE;
                        else if (needs_ln_load(next_state))   mem_state <= MEM_LN_ISSUE;
                        else                                  mem_state <= MEM_WT_ISSUE;
                    end else begin
                        mem_state <= MEM_IDLE;
                    end
                default:               mem_state <= MEM_IDLE;
            endcase
        end
    end

    // ---- Memory FSM combinational outputs to mem_controller ----
    always_comb begin
        xfer_start = 1'b0;
        xfer_type  = 3'b000;       // FMIB (safe default)
        unique case (mem_state)
            MEM_FMIB_ISSUE: begin
                xfer_start = !xfer_busy;
                xfer_type  = 3'b000;
            end
            MEM_WT_ISSUE: begin
                xfer_start = !xfer_busy;  // pulse exactly when engine becomes free
                xfer_type  = 3'b001;
            end
            MEM_BIAS_ISSUE: begin
                xfer_start = !xfer_busy;
                xfer_type  = 3'b010;
            end
            MEM_LN_ISSUE: begin
                xfer_start = !xfer_busy;
                xfer_type  = 3'b011;  // LN params
            end
            MEM_WB_ISSUE: begin
                xfer_start = !xfer_busy;
                xfer_type  = 3'b100;  // Final AB_OUT writeback
            end
            default: ;
        endcase
    end

    // ln_load_pending : set when entering a NORM phase (blocks ctrl_nl_valid),
    // cleared once the LN-param DMA finishes (LN params are in the buffer).
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)                                              ln_load_pending <= 1'b0;
        else if (phase_change && needs_ln_load(next_state))      ln_load_pending <= 1'b1;
        else if (ln_load_done)                                   ln_load_pending <= 1'b0;
    end

    // ------------------------------- run handshake -------------------------------
    assign busy = (state != P_IDLE) && (state != P_DONE);
    assign done = (state == P_DONE);

endmodule
