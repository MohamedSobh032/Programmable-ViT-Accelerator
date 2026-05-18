// Dedicated DMA sequencer for controller-managed transfers.
// Handles FMIB, WT, BIAS, LN-parameter, and final writeback load ordering.
module controller_dma_sequencer #(
    parameter int DIM_WIDTH = 16,
    parameter int SA_DIM    = 16
) (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        phase_change,
    input  logic [3:0]  state,
    input  logic [3:0]  next_state,
    input  logic [DIM_WIDTH-1:0] cfg_M,
    input  logic [DIM_WIDTH-1:0] cfg_C,
    input  logic [DIM_WIDTH-1:0] cfg_C_mlp,
    input  logic [DIM_WIDTH-1:0] cfg_head_dim,
    input  logic        cfg_new_block,
    input  logic        wt_read_slot,
    input  logic        wt_read_active,
    input  logic [DIM_WIDTH-1:0] requant_req_row_base,
    input  logic        requant_read_slot,
    input  logic        requant_read_active,
    input  logic        xfer_done,
    input  logic        xfer_busy,
    output logic        xfer_start,
    output logic [2:0]  xfer_type,
    output logic        wt_load_done,
    output logic        bias_load_done,
    output logic        ln_load_done,
    output logic        requant_load_done,
    output logic        fmib_load_done,
    output logic        writeback_done,
    output logic [3:0]  prefetched_ln_phase,
    output logic [1:0]  wt_slot_valid,
    output logic [DIM_WIDTH-1:0] wt_slot0_col,
    output logic [DIM_WIDTH-1:0] wt_slot1_col,
    output logic        wt_wr_slot,
    output logic [1:0]  requant_slot_valid,
    output logic [3:0]  requant_slot0_phase,
    output logic [3:0]  requant_slot1_phase,
    output logic [DIM_WIDTH-1:0] requant_slot0_row_base,
    output logic [DIM_WIDTH-1:0] requant_slot1_row_base,
    output logic        requant_wr_slot,
    output logic [DIM_WIDTH-1:0] mem_wt_tile_col,
    output logic [DIM_WIDTH-1:0] mem_requant_row_base,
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
    localparam logic [3:0] MEM_RQ_ISSUE   = 4'd11;
    localparam logic [3:0] MEM_RQ_WAIT    = 4'd12;
    localparam logic [3:0] MEM_GELU_ISSUE = 4'd13;
    localparam logic [3:0] MEM_GELU_WAIT  = 4'd14;

    logic [3:0] mem_state;
    logic [3:0] mem_next_state;
    logic [3:0] mem_target_phase;
    logic       prefetch_mem_req;
    logic       mem_load_req;
    logic       mem_accept_req;
    logic [3:0] mem_request_phase;
    logic [3:0] mem_request_state;
    logic [3:0] prefetch_target_phase;
    logic [3:0] prefetch_effective_phase;
    logic [3:0] next_ln_target_phase;
    logic       prefetch_window_active;
    logic [3:0] prefetched_ln_phase_q;
    logic       next_phase_ln_prefetched;
    logic       next_phase_ln_completing;
    logic       prefetch_target_ready;
    logic       prefetch_target_inflight;
    logic       prefetch_target_completing;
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
    logic       phase_fmib_req;
    logic       phase_gelu_req;
    logic       phase_ln_req;
    logic       phase_writeback_req;
    logic       phase_fmib_pending_q;
    logic       phase_fmib_pending;
    logic       phase_gelu_pending_q;
    logic       phase_gelu_pending;
    logic       phase_bias_pending_q;
    logic       phase_bias_pending;
    logic       phase_requant_pending_q;
    logic       phase_requant_pending;
    logic       wt_tile_mem_req;
    logic       wt_request_slot;
    logic       wt_request_slot_free;
    logic       wt_target_is_first_tile;
    logic       wt_target_needs_bias;
    logic       wt_tile_xfer_done;
    logic       wt_phase_ready_done;
    logic [DIM_WIDTH-1:0] wt_next_tile_col;
    logic [DIM_WIDTH-1:0] mem_target_wt_tile_col;
    logic                 mem_target_wt_slot;
    logic [1:0]           wt_slot_valid_q;
    logic [DIM_WIDTH-1:0] wt_slot0_col_q;
    logic [DIM_WIDTH-1:0] wt_slot1_col_q;
    logic [1:0]           requant_slot_valid_q;
    logic [3:0]           requant_slot0_phase_q;
    logic [3:0]           requant_slot1_phase_q;
    logic [DIM_WIDTH-1:0] requant_slot0_row_base_q;
    logic [DIM_WIDTH-1:0] requant_slot1_row_base_q;
    logic                 mem_target_requant_slot;
    logic [DIM_WIDTH-1:0] mem_target_requant_row_base;
    logic                 next_phase_requant_available;
    logic [DIM_WIDTH-1:0] requant_request_row_base;
    logic                 requant_request_slot;
    logic                 requant_request_slot_free;
    logic                 requant_req_slot0_hit;
    logic                 requant_req_slot1_hit;
    logic                 requant_req_hit;
    logic                 requant_req_in_range;
    logic                 requant_window_mem_req;
    logic [3:0]           fmib_request_phase;
    logic                 gelu_load_done;

    localparam int WT_TILE_SHIFT = $clog2(SA_DIM);

    function automatic logic [DIM_WIDTH-1:0] wt_n_out(input logic [3:0] requested_phase);
        unique case (requested_phase)
            P_MLP_GEMM1: wt_n_out = cfg_C_mlp;
            default    : wt_n_out = cfg_C;
        endcase
    endfunction

    function automatic logic wt_slot_for_col(input logic [DIM_WIDTH-1:0] tile_col);
        wt_slot_for_col = tile_col[WT_TILE_SHIFT];
    endfunction

    function automatic logic [DIM_WIDTH-1:0] requant_rows_out(input logic [3:0] requested_phase);
        unique case (requested_phase)
            P_S        : requant_rows_out = (cfg_M + DIM_WIDTH'(SA_DIM) - DIM_WIDTH'(1)) / DIM_WIDTH'(SA_DIM);
            P_V        : requant_rows_out = (cfg_head_dim + DIM_WIDTH'(SA_DIM) - DIM_WIDTH'(1)) / DIM_WIDTH'(SA_DIM);
            P_MLP_GEMM1: requant_rows_out = (cfg_C_mlp + DIM_WIDTH'(SA_DIM) - DIM_WIDTH'(1)) / DIM_WIDTH'(SA_DIM);
            default    : requant_rows_out = (cfg_C + DIM_WIDTH'(SA_DIM) - DIM_WIDTH'(1)) / DIM_WIDTH'(SA_DIM);
        endcase
    endfunction

    function automatic logic requant_slot_for_row_base(input logic [DIM_WIDTH-1:0] row_base);
        requant_slot_for_row_base = ((int'(row_base) / SA_DIM) % 2) != 0;
    endfunction

    function automatic logic [3:0] issue_wait_state(input logic [3:0] current_state);
        unique case (current_state)
            MEM_FMIB_ISSUE : issue_wait_state = MEM_FMIB_WAIT;
            MEM_WT_ISSUE   : issue_wait_state = MEM_WT_WAIT;
            MEM_BIAS_ISSUE : issue_wait_state = MEM_BIAS_WAIT;
            MEM_LN_ISSUE   : issue_wait_state = MEM_LN_WAIT;
            MEM_WB_ISSUE   : issue_wait_state = MEM_WB_WAIT;
            MEM_RQ_ISSUE   : issue_wait_state = MEM_RQ_WAIT;
            MEM_GELU_ISSUE : issue_wait_state = MEM_GELU_WAIT;
            default        : issue_wait_state = MEM_IDLE;
        endcase
    endfunction

    function automatic logic [2:0] issue_xfer_type(input logic [3:0] current_state);
        unique case (current_state)
            MEM_WT_ISSUE   : issue_xfer_type = XFER_WT;
            MEM_BIAS_ISSUE : issue_xfer_type = XFER_BIAS;
            MEM_LN_ISSUE   : issue_xfer_type = XFER_LN_PARAMS;
            MEM_WB_ISSUE   : issue_xfer_type = XFER_WRITEBACK;
            MEM_RQ_ISSUE   : issue_xfer_type = XFER_REQUANT;
            MEM_GELU_ISSUE : issue_xfer_type = XFER_GELU;
            default        : issue_xfer_type = XFER_FMIB;
        endcase
    endfunction

    always_comb begin
        prefetch_window_active = (state == P_PROJ);
        prefetch_target_phase  = P_NORM1;
    end

    assign mem_state_is_idle = (mem_state == MEM_IDLE);
    assign mem_state_is_issue = (mem_state == MEM_FMIB_ISSUE)
                              || (mem_state == MEM_WT_ISSUE)
                              || (mem_state == MEM_BIAS_ISSUE)
                              || (mem_state == MEM_LN_ISSUE)
                              || (mem_state == MEM_WB_ISSUE)
                              || (mem_state == MEM_RQ_ISSUE)
                              || (mem_state == MEM_GELU_ISSUE);
    assign mem_state_is_wait = (mem_state == MEM_FMIB_WAIT)
                             || (mem_state == MEM_WT_WAIT)
                             || (mem_state == MEM_BIAS_WAIT)
                             || (mem_state == MEM_LN_WAIT)
                             || (mem_state == MEM_WB_WAIT)
                             || (mem_state == MEM_RQ_WAIT)
                             || (mem_state == MEM_GELU_WAIT);
    assign mem_state_is_wt_wait   = (mem_state == MEM_WT_WAIT);
    assign mem_state_is_bias_wait = (mem_state == MEM_BIAS_WAIT);
    assign mem_wait_state         = issue_wait_state(mem_state);
    assign mem_resume_state       = mem_load_req ? mem_request_state : MEM_IDLE;
    assign mem_issue_xfer_type    = issue_xfer_type(mem_state);
    assign mem_xfer_done          = mem_state_is_wait && xfer_done;
    assign gelu_load_done         = (mem_state == MEM_GELU_WAIT) && xfer_done;
    assign prefetch_effective_phase = (prefetch_target_phase == P_NORM1 && state == P_PROJ) ? P_NORM2 : prefetch_target_phase;
    assign next_ln_target_phase     = (next_state == P_NORM1 && state == P_PROJ) ? P_NORM2 : P_NORM1;
    assign next_phase_ln_prefetched   = (prefetched_ln_phase_q == next_ln_target_phase);
    assign next_phase_ln_completing   = ln_load_done && (mem_target_phase == next_ln_target_phase);
    assign next_phase_requant_available = (requant_slot_valid_q[0] && (requant_slot0_phase_q == next_state)
                                        && (requant_slot0_row_base_q == '0))
                                        || (requant_slot_valid_q[1] && (requant_slot1_phase_q == next_state)
                                        && (requant_slot1_row_base_q == '0));
    assign phase_fmib_pending  = phase_fmib_pending_q && !((mem_state == MEM_FMIB_WAIT) && xfer_done);
    assign phase_gelu_pending  = phase_gelu_pending_q && !gelu_load_done;
    assign fmib_request_phase  = needs_fmib_load(state) ? state : next_state;
    assign phase_fmib_req      = (phase_change && needs_fmib_load(next_state) && !cfg_new_block)
                              || phase_fmib_pending;
    assign phase_gelu_req      = (phase_change && needs_fmib_load(next_state) && cfg_new_block)
                              || phase_gelu_pending;
    assign phase_ln_req        = phase_change && needs_ln_load(next_state) && !(next_phase_ln_prefetched || next_phase_ln_completing);
    assign phase_writeback_req = phase_change && needs_writeback(next_state) && !writeback_started_q && !writeback_done_q;
    assign phase_bias_pending  = phase_bias_pending_q && !(mem_state_is_bias_wait && xfer_done && !needs_wt_load(mem_target_phase));
    assign phase_requant_pending = phase_requant_pending_q
                                 && !((mem_state == MEM_RQ_WAIT) && xfer_done && (mem_target_requant_row_base == '0));
    assign prefetch_target_ready = needs_ln_load(prefetch_target_phase) && (prefetched_ln_phase_q == prefetch_effective_phase);
    assign prefetch_target_inflight = needs_ln_load(prefetch_target_phase)
                                    && is_ln_dma_phase(mem_target_phase)
                                    && (mem_target_phase == prefetch_effective_phase)
                                    && !mem_state_is_idle
                                    && !mem_xfer_done;
    assign prefetch_target_completing = needs_ln_load(prefetch_target_phase)
                                      && ln_load_done
                                      && (mem_target_phase == prefetch_effective_phase);
    assign prefetch_mem_req = prefetch_window_active
                            && !phase_change
                            && needs_ln_load(prefetch_target_phase)
                            && !prefetch_target_ready
                            && !prefetch_target_inflight
                            && !prefetch_target_completing;
    assign wt_request_slot      = wt_slot_for_col(wt_next_tile_col);
    assign wt_request_slot_free = !wt_read_active || (wt_read_slot != wt_request_slot);
    assign wt_tile_mem_req      = needs_wt_load(state)
                                && !phase_change
                                && (wt_next_tile_col < wt_n_out(state))
                                && wt_request_slot_free;
    assign requant_request_row_base = phase_requant_pending ? '0 : requant_req_row_base;
    assign requant_request_slot = requant_slot_for_row_base(requant_request_row_base);
    assign requant_request_slot_free = !requant_read_active || (requant_read_slot != requant_request_slot);
    assign requant_req_slot0_hit = requant_slot_valid_q[0]
                                && (requant_slot0_phase_q == state)
                                && (requant_slot0_row_base_q == requant_req_row_base);
    assign requant_req_slot1_hit = requant_slot_valid_q[1]
                                && (requant_slot1_phase_q == state)
                                && (requant_slot1_row_base_q == requant_req_row_base);
    assign requant_req_hit = requant_req_slot0_hit || requant_req_slot1_hit;
    assign requant_req_in_range = (requant_req_row_base < requant_rows_out(state));
    assign requant_window_mem_req = needs_requant_load(state)
                                 && !phase_change
                                 && requant_read_active
                                 && requant_req_in_range
                                 && !requant_req_hit
                                 && requant_request_slot_free;
    always_comb begin
        mem_request_state = MEM_IDLE;
        mem_request_phase = state;

        if (phase_gelu_req) begin
            mem_request_state = MEM_GELU_ISSUE;
            mem_request_phase = fmib_request_phase;
        end else if (phase_fmib_req) begin
            mem_request_state = MEM_FMIB_ISSUE;
            mem_request_phase = fmib_request_phase;
        end else if (phase_writeback_req) begin
            mem_request_state = MEM_WB_ISSUE;
            mem_request_phase = next_state;
        end else if (phase_ln_req) begin
            mem_request_state = MEM_LN_ISSUE;
            mem_request_phase = next_state;
        end else if (phase_requant_pending) begin
            mem_request_state = MEM_RQ_ISSUE;
            mem_request_phase = state;
        end else if (requant_window_mem_req) begin
            mem_request_state = MEM_RQ_ISSUE;
            mem_request_phase = state;
        end else if (wt_tile_mem_req) begin
            mem_request_state = MEM_WT_ISSUE;
            mem_request_phase = state;
        end else if (phase_bias_pending) begin
            mem_request_state = MEM_BIAS_ISSUE;
            mem_request_phase = state;
        end else if (prefetch_mem_req) begin
            mem_request_state = MEM_LN_ISSUE;
            mem_request_phase = prefetch_target_phase;
        end
    end
    assign mem_load_req = (mem_request_state != MEM_IDLE);
    assign mem_accept_req = mem_load_req && (mem_state_is_idle || (mem_xfer_done && !(mem_state_is_wt_wait && wt_target_needs_bias)));
    assign wt_target_is_first_tile = (mem_target_wt_tile_col == '0);
    assign wt_target_needs_bias = needs_bias_load(mem_target_phase) && wt_target_is_first_tile;
    assign wt_tile_xfer_done    = mem_state_is_wt_wait && xfer_done && needs_wt_load(mem_target_phase);
    assign wt_phase_ready_done  = wt_target_is_first_tile && ((mem_state_is_wt_wait && !wt_target_needs_bias) ||  mem_state_is_bias_wait)
                                && xfer_done
                                && needs_wt_load(mem_target_phase);
    assign wt_load_done = wt_phase_ready_done;
    assign bias_load_done       = mem_state_is_bias_wait && xfer_done
                                && needs_bias_load(mem_target_phase)
                                && !needs_wt_load(mem_target_phase);
    assign ln_load_done         = mem_xfer_done && is_ln_dma_phase(mem_target_phase);
    assign requant_load_done    = (mem_state == MEM_RQ_WAIT) && xfer_done && needs_requant_load(mem_target_phase);
    assign fmib_load_done       = (mem_state == MEM_FMIB_WAIT) && xfer_done;
    assign writeback_done       = (mem_xfer_done && needs_writeback(mem_target_phase))
                                || (writeback_done_q && (state == P_WRITEBACK));
    assign mem_state_dbg        = mem_state;
    assign mem_target_phase_out = mem_target_phase;
    assign prefetched_ln_phase  = prefetched_ln_phase_q;
    assign wt_slot_valid        = wt_slot_valid_q;
    assign wt_slot0_col         = wt_slot0_col_q;
    assign wt_slot1_col         = wt_slot1_col_q;
    assign wt_wr_slot           = mem_target_wt_slot;
    assign requant_slot_valid   = requant_slot_valid_q;
    assign requant_slot0_phase  = requant_slot0_phase_q;
    assign requant_slot1_phase  = requant_slot1_phase_q;
    assign requant_slot0_row_base = requant_slot0_row_base_q;
    assign requant_slot1_row_base = requant_slot1_row_base_q;
    assign requant_wr_slot      = mem_target_requant_slot;
    assign mem_wt_tile_col      = mem_target_wt_tile_col;
    assign mem_requant_row_base = mem_target_requant_row_base;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mem_target_phase <= P_IDLE;
        end else if (mem_accept_req) begin
            if (mem_request_state == MEM_LN_ISSUE) begin
                // Reuse P_NORM2 to preserve the existing LN2 address select.
                mem_target_phase <= (state == P_PROJ) ? P_NORM2 : P_NORM1;
            end else begin
                mem_target_phase <= mem_request_phase;
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mem_target_wt_tile_col <= '0;
            mem_target_wt_slot     <= 1'b0;
            mem_target_requant_slot <= 1'b0;
            mem_target_requant_row_base <= '0;
            wt_next_tile_col       <= '0;
        end else begin
            if (phase_change) begin
                wt_next_tile_col <= '0;
            end

            if (mem_accept_req && (mem_request_state == MEM_WT_ISSUE)) begin
                mem_target_wt_tile_col <= wt_next_tile_col;
                mem_target_wt_slot     <= wt_request_slot;
                wt_next_tile_col       <= wt_next_tile_col + DIM_WIDTH'(SA_DIM);
            end else if (mem_accept_req && (mem_request_state != MEM_WT_ISSUE)) begin
                mem_target_wt_tile_col <= '0;
                mem_target_wt_slot     <= 1'b0;
            end

            if (mem_accept_req && (mem_request_state == MEM_RQ_ISSUE)) begin
                mem_target_requant_slot     <= requant_request_slot;
                mem_target_requant_row_base <= requant_request_row_base;
            end else if (mem_accept_req && (mem_request_state != MEM_RQ_ISSUE)) begin
                mem_target_requant_slot     <= 1'b0;
                mem_target_requant_row_base <= '0;
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wt_slot_valid_q <= '0;
            wt_slot0_col_q  <= '0;
            wt_slot1_col_q  <= '0;
        end else begin
            if (phase_change && (needs_wt_load(next_state) || (next_state == P_IDLE))) begin
                wt_slot_valid_q <= '0;
                wt_slot0_col_q  <= '0;
                wt_slot1_col_q  <= '0;
            end

            if (mem_accept_req && (mem_request_state == MEM_WT_ISSUE)) begin
                wt_slot_valid_q[wt_request_slot] <= 1'b0;
            end

            if (wt_tile_xfer_done) begin
                wt_slot_valid_q[mem_target_wt_slot] <= 1'b1;
                if (mem_target_wt_slot) begin
                    wt_slot1_col_q <= mem_target_wt_tile_col;
                end else begin
                    wt_slot0_col_q <= mem_target_wt_tile_col;
                end
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            requant_slot_valid_q  <= '0;
            requant_slot0_phase_q <= P_IDLE;
            requant_slot1_phase_q <= P_IDLE;
            requant_slot0_row_base_q <= '0;
            requant_slot1_row_base_q <= '0;
        end else begin
            if (next_state == P_IDLE) begin
                requant_slot_valid_q  <= '0;
                requant_slot0_phase_q <= P_IDLE;
                requant_slot1_phase_q <= P_IDLE;
                requant_slot0_row_base_q <= '0;
                requant_slot1_row_base_q <= '0;
            end

            if (mem_accept_req && (mem_request_state == MEM_RQ_ISSUE)) begin
                requant_slot_valid_q[requant_request_slot] <= 1'b0;
            end

            if (requant_load_done) begin
                requant_slot_valid_q[mem_target_requant_slot] <= 1'b1;
                if (mem_target_requant_slot) begin
                    requant_slot1_phase_q <= mem_target_phase;
                    requant_slot1_row_base_q <= mem_target_requant_row_base;
                end else begin
                    requant_slot0_phase_q <= mem_target_phase;
                    requant_slot0_row_base_q <= mem_target_requant_row_base;
                end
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
            phase_fmib_pending_q <= 1'b0;
            phase_gelu_pending_q <= 1'b0;
        end else begin
            if (next_state == P_IDLE) begin
                phase_fmib_pending_q <= 1'b0;
                phase_gelu_pending_q <= 1'b0;
            end else begin
                if (phase_change) begin
                    phase_fmib_pending_q <= needs_fmib_load(next_state);
                    phase_gelu_pending_q <= needs_fmib_load(next_state) && cfg_new_block;
                end

                if (gelu_load_done) begin
                    phase_gelu_pending_q <= 1'b0;
                end

                if (fmib_load_done) begin
                    phase_fmib_pending_q <= 1'b0;
                end
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            phase_bias_pending_q    <= 1'b0;
            phase_requant_pending_q <= 1'b0;
        end else begin
            if (next_state == P_IDLE) begin
                phase_bias_pending_q    <= 1'b0;
                phase_requant_pending_q <= 1'b0;
            end else begin
                if (phase_change) begin
                    phase_bias_pending_q <= needs_bias_load(next_state) && !needs_wt_load(next_state);
                    phase_requant_pending_q <= needs_requant_load(next_state) && !next_phase_requant_available;
                end

                if (bias_load_done && !needs_wt_load(mem_target_phase)) begin
                    phase_bias_pending_q <= 1'b0;
                end

                if (requant_load_done && (mem_target_requant_row_base == '0)) begin
                    phase_requant_pending_q <= 1'b0;
                end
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
                mem_next_state = mem_request_state;
            end
        end else if (mem_state_is_issue) begin
            if (!xfer_busy) begin
                mem_next_state = mem_wait_state;
            end
        end else if (mem_state_is_wait) begin
            if (xfer_done) begin
                if (mem_state_is_wt_wait && wt_target_needs_bias) begin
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