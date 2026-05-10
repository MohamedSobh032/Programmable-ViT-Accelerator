// Dedicated DMA sequencer for controller-managed transfers.
// Handles FMIB, WT, BIAS, LN-parameter, and final writeback load ordering.
module controller_dma_sequencer (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        phase_change,
    input  logic [3:0]  state,
    input  logic [3:0]  next_state,
    input  logic        norm_stage_is_mlp,
    input  logic        xfer_done,
    input  logic        xfer_busy,
    output logic        xfer_start,
    output logic [2:0]  xfer_type,
    output logic        wt_load_done,
    output logic        ln_load_done,
    output logic        fmib_load_done,
    output logic        writeback_done,
    output logic [3:0]  prefetched_wt_phase,
    output logic [3:0]  prefetched_ln_phase,
    output logic [3:0]  mem_state_dbg,
    output logic [3:0]  mem_target_phase_out
);

    import controller_core_pkg::*;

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

    logic [3:0] mem_state;
    logic [3:0] mem_next_state;
    logic [3:0] mem_target_phase;
    logic       phase_mem_req;
    logic       prefetch_mem_req;
    logic       mem_load_req;
    logic       mem_accept_req;
    logic [3:0] mem_request_phase;
    logic [3:0] prefetch_target_phase;
    logic [3:0] prefetch_effective_phase;
    logic [3:0] next_ln_target_phase;
    logic       prefetch_window_active;
    logic [3:0] prefetched_wt_phase_q;
    logic [3:0] prefetched_ln_phase_q;
    logic       next_phase_prefetched;
    logic       next_phase_load_completing;
    logic       next_phase_ln_prefetched;
    logic       next_phase_ln_completing;
    logic       prefetch_target_ready;
    logic       prefetch_target_inflight;
    logic       prefetch_target_completing;
    logic       sel_has_bias;
    logic       mem_xfer_done;
    logic       writeback_started_q;
    logic       writeback_done_q;
    logic       mem_state_is_idle;
    logic       mem_state_is_issue;
    logic       mem_state_is_wait;
    logic       mem_state_is_wt_wait;
    logic       mem_state_is_bias_wait;
    logic [3:0] mem_wait_state;
    logic [3:0] mem_resume_state;
    logic [2:0] mem_issue_xfer_type;

    function automatic logic [3:0] first_mem_state(input logic [3:0] requested_phase);
        if (needs_fmib_load(requested_phase)) begin
            first_mem_state = MEM_FMIB_ISSUE;
        end else if (needs_writeback(requested_phase)) begin
            first_mem_state = MEM_WB_ISSUE;
        end else if (needs_ln_load(requested_phase)) begin
            first_mem_state = MEM_LN_ISSUE;
        end else begin
            first_mem_state = MEM_WT_ISSUE;
        end
    endfunction

    function automatic logic [3:0] issue_wait_state(input logic [3:0] current_state);
        unique case (current_state)
            MEM_FMIB_ISSUE : issue_wait_state = MEM_FMIB_WAIT;
            MEM_WT_ISSUE   : issue_wait_state = MEM_WT_WAIT;
            MEM_BIAS_ISSUE : issue_wait_state = MEM_BIAS_WAIT;
            MEM_LN_ISSUE   : issue_wait_state = MEM_LN_WAIT;
            MEM_WB_ISSUE   : issue_wait_state = MEM_WB_WAIT;
            default        : issue_wait_state = MEM_IDLE;
        endcase
    endfunction

    function automatic logic [2:0] issue_xfer_type(input logic [3:0] current_state);
        unique case (current_state)
            MEM_WT_ISSUE   : issue_xfer_type = XFER_WT;
            MEM_BIAS_ISSUE : issue_xfer_type = XFER_BIAS;
            MEM_LN_ISSUE   : issue_xfer_type = XFER_LN_PARAMS;
            MEM_WB_ISSUE   : issue_xfer_type = XFER_WRITEBACK;
            default        : issue_xfer_type = XFER_FMIB;
        endcase
    endfunction

    always_comb begin
        prefetch_window_active = 1'b0;
        prefetch_target_phase  = P_IDLE;

        unique case (state)
            P_QKV_Q : begin
                prefetch_window_active = 1'b1;
                prefetch_target_phase  = P_QKV_K;
            end
            P_QKV_K : begin
                prefetch_window_active = 1'b1;
                prefetch_target_phase  = P_QKV_V;
            end
            P_QKV_V : begin
                prefetch_window_active = 1'b1;
                prefetch_target_phase  = P_PROJ;
            end
            P_NORM1 : begin
                prefetch_window_active = 1'b1;
                prefetch_target_phase  = norm_stage_is_mlp ? P_MLP_GEMM1 : P_QKV_Q;
            end
            P_S, P_V : begin
                prefetch_window_active = 1'b1;
                prefetch_target_phase  = P_PROJ;
            end
            P_PROJ : begin
                prefetch_window_active = 1'b1;
                prefetch_target_phase  = P_NORM1;
            end
            default : begin
            end
        endcase
    end

    assign mem_state_is_idle      = (mem_state == MEM_IDLE);
    assign mem_state_is_issue     = (mem_state == MEM_FMIB_ISSUE)
                                 || (mem_state == MEM_WT_ISSUE)
                                 || (mem_state == MEM_BIAS_ISSUE)
                                 || (mem_state == MEM_LN_ISSUE)
                                 || (mem_state == MEM_WB_ISSUE);
    assign mem_state_is_wait      = (mem_state == MEM_FMIB_WAIT)
                                 || (mem_state == MEM_WT_WAIT)
                                 || (mem_state == MEM_BIAS_WAIT)
                                 || (mem_state == MEM_LN_WAIT)
                                 || (mem_state == MEM_WB_WAIT);
    assign mem_state_is_wt_wait   = (mem_state == MEM_WT_WAIT);
    assign mem_state_is_bias_wait = (mem_state == MEM_BIAS_WAIT);
    assign mem_wait_state         = issue_wait_state(mem_state);
    assign mem_resume_state       = mem_load_req ? first_mem_state(mem_request_phase)
                                                 : MEM_IDLE;
    assign mem_issue_xfer_type    = issue_xfer_type(mem_state);
    assign mem_xfer_done          = mem_state_is_wait && xfer_done;
    assign prefetch_effective_phase = (prefetch_target_phase == P_NORM1 && state == P_PROJ)
                                    ? P_NORM2
                                    : prefetch_target_phase;
    assign next_ln_target_phase     = (next_state == P_NORM1 && state == P_PROJ)
                                    ? P_NORM2
                                    : P_NORM1;
    assign next_phase_prefetched      = (prefetched_wt_phase_q == next_state);
    assign next_phase_load_completing = wt_load_done && (mem_target_phase == next_state);
    assign next_phase_ln_prefetched   = (prefetched_ln_phase_q == next_ln_target_phase);
    assign next_phase_ln_completing   = ln_load_done && (mem_target_phase == next_ln_target_phase);
    assign phase_mem_req = phase_change
                        && (needs_fmib_load(next_state)
                         || (needs_wt_load(next_state) && !(next_phase_prefetched || next_phase_load_completing))
                         || (needs_ln_load(next_state) && !(next_phase_ln_prefetched || next_phase_ln_completing))
                         || (needs_writeback(next_state) && !writeback_started_q && !writeback_done_q));
    assign prefetch_target_ready = needs_ln_load(prefetch_target_phase)
                                 ? (prefetched_ln_phase_q == prefetch_effective_phase)
                                 : (prefetched_wt_phase_q == prefetch_target_phase);
    assign prefetch_target_inflight = (((needs_wt_load(prefetch_target_phase)
                                     && needs_wt_load(mem_target_phase)
                                     && (mem_target_phase == prefetch_target_phase))
                                  || (needs_ln_load(prefetch_target_phase)
                                     && is_ln_dma_phase(mem_target_phase)
                                     && (mem_target_phase == prefetch_effective_phase)))
                                 && !mem_state_is_idle
                                 && !mem_xfer_done);
    assign prefetch_target_completing = (needs_wt_load(prefetch_target_phase)
                                      && wt_load_done
                                      && (mem_target_phase == prefetch_target_phase))
                                     || (needs_ln_load(prefetch_target_phase)
                                      && ln_load_done
                                      && (mem_target_phase == prefetch_effective_phase));
    assign prefetch_mem_req = prefetch_window_active
                            && !phase_change
                            && !prefetch_target_ready
                            && !prefetch_target_inflight
                            && !prefetch_target_completing;
    assign mem_load_req = phase_mem_req || prefetch_mem_req;
    assign mem_accept_req = mem_load_req && (mem_state_is_idle || mem_xfer_done);
    assign mem_request_phase = phase_mem_req ? next_state
                             : prefetch_target_phase;
    // wt_load_done semantically means "all preload DMAs for the current phase are done".
    // For phases that need bias (Q/K/V/M1/M2) the sequence is WT_WAIT -> BIAS_ISSUE -> BIAS_WAIT,
    // so we delay the pulse until BIAS_WAIT completes. For phases that only need WT (P_PROJ),
    // we still pulse on WT_WAIT completion. Without this, in real-AXI conditions the SA pipeline
    // can race ahead of the bias DMA and read X out of the bias BRAM during bias-add.
    assign wt_load_done = ((mem_state_is_wt_wait && !sel_has_bias)
                        ||  mem_state_is_bias_wait)
                        && xfer_done && needs_wt_load(mem_target_phase);
    assign ln_load_done         = mem_xfer_done && is_ln_dma_phase(mem_target_phase);
    assign fmib_load_done       = mem_xfer_done && needs_fmib_load(mem_target_phase);
    assign writeback_done       = (mem_xfer_done && needs_writeback(mem_target_phase))
                               || (writeback_done_q && (state == P_WRITEBACK));
    assign mem_state_dbg        = mem_state;
    assign mem_target_phase_out = mem_target_phase;
    assign prefetched_wt_phase  = prefetched_wt_phase_q;
    assign prefetched_ln_phase  = prefetched_ln_phase_q;
    assign sel_has_bias         = needs_bias_load(mem_target_phase);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mem_target_phase <= P_IDLE;
        end else if (mem_accept_req) begin
            if (needs_ln_load(mem_request_phase)) begin
                // Reuse P_NORM2 to preserve the existing LN2 address select.
                mem_target_phase <= (state == P_PROJ) ? P_NORM2 : P_NORM1;
            end else begin
                mem_target_phase <= mem_request_phase;
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            prefetched_wt_phase_q <= P_IDLE;
        end else begin
            if ((state == prefetched_wt_phase_q) || (next_state == P_IDLE)) begin
                prefetched_wt_phase_q <= P_IDLE;
            end

            if (wt_load_done && (state != mem_target_phase)) begin
                prefetched_wt_phase_q <= mem_target_phase;
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            prefetched_ln_phase_q <= P_IDLE;
        end else begin
            if ((phase_change && needs_ln_load(next_state)) || (next_state == P_IDLE)) begin
                prefetched_ln_phase_q <= P_IDLE;
            end

            if (ln_load_done && !is_ln_dma_phase(state)) begin
                prefetched_ln_phase_q <= mem_target_phase;
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            writeback_started_q          <= 1'b0;
            writeback_done_q             <= 1'b0;
        end else begin
            if (next_state == P_IDLE) begin
                writeback_started_q          <= 1'b0;
                writeback_done_q             <= 1'b0;
            end else begin
                if (mem_accept_req && (mem_request_phase == P_WRITEBACK)) begin
                    writeback_started_q          <= 1'b1;
                end

                if (mem_xfer_done && needs_writeback(mem_target_phase)) begin
                    writeback_done_q <= 1'b1;
                end
            end
        end
    end

    always_comb begin
        mem_next_state = mem_state;

        if (mem_state_is_idle) begin
            if (mem_load_req) begin
                mem_next_state = first_mem_state(mem_request_phase);
            end
        end else if (mem_state_is_issue) begin
            if (!xfer_busy) begin
                mem_next_state = mem_wait_state;
            end
        end else if (mem_state_is_wait) begin
            if (xfer_done) begin
                if (mem_state_is_wt_wait && sel_has_bias) begin
                    mem_next_state = MEM_BIAS_ISSUE;
                end else begin
                    mem_next_state = mem_resume_state;
                end
            end
        end else begin
            mem_next_state = MEM_IDLE;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mem_state <= MEM_IDLE;
        end else begin
            mem_state <= mem_next_state;
        end
    end

    always_comb begin
        xfer_start = mem_state_is_issue && !xfer_busy;
        xfer_type  = mem_issue_xfer_type;
    end

endmodule