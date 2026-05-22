module controller_dma_sequencer #(
    parameter int DIM_WIDTH = 16,
    parameter int SA_DIM    = 16
) (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        phase_change,
    input  logic        soft_reset,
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
    localparam int WT_TILE_SHIFT = $clog2(SA_DIM);

    typedef enum logic [2:0] {
        REQ_NONE = 3'd0,
        REQ_FMIB = 3'd1,
        REQ_WT   = 3'd2,
        REQ_BIAS = 3'd3,
        REQ_LN   = 3'd4,
        REQ_WB   = 3'd5,
        REQ_RQ   = 3'd6,
        REQ_GELU = 3'd7
    } dma_req_kind_t;

    typedef struct packed {
        logic [DIM_WIDTH-1:0] wt_tile_col;
        logic [DIM_WIDTH-1:0] requant_row_base;
        logic [3:0]           phase;
        dma_req_kind_t        kind;
        logic                 valid;
        logic                 wt_slot;
        logic                 requant_slot;
        logic                 wt_needs_bias_chain;
    } dma_request_t;

    logic [3:0] mem_state;
    logic [3:0] mem_next_state;
    dma_request_t request_sel;
    dma_request_t active_req_q;

    logic       prefetch_window_active;
    logic [3:0] prefetched_ln_phase_q;
    logic       next_phase_ln_prefetched;
    logic       next_phase_ln_completing;
    logic       prefetch_target_ready;
    logic       prefetch_target_inflight;
    logic       prefetch_target_completing;
    logic       prefetch_mem_req;
    logic       mem_xfer_done;
    logic       wt_bias_chain_wait;
    logic       writeback_started_q;
    logic       writeback_done_q;
    logic       mem_state_is_idle;
    logic       mem_state_is_issue;
    logic       mem_state_is_wait;
    logic       state_needs_fmib_load;
    logic       state_needs_wt_load;
    logic       state_needs_bias_load;
    logic       state_needs_requant_load;
    logic       state_is_ln_dma_phase;
    logic       next_needs_fmib_load;
    logic       next_needs_wt_load;
    logic       next_needs_bias_load;
    logic       next_needs_ln_load;
    logic       next_needs_requant_load;
    logic       next_needs_writeback;
    logic       active_needs_wt_load;
    logic       active_needs_bias_load;
    logic       active_needs_requant_load;
    logic       active_needs_writeback;
    logic       active_is_ln_dma_phase;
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
    logic       wt_tile_xfer_done;
    logic       wt_phase_ready_done;
    logic [DIM_WIDTH-1:0] wt_next_tile_col;
    logic [1:0]           wt_slot_valid_q;
    logic [DIM_WIDTH-1:0] wt_slot0_col_q;
    logic [DIM_WIDTH-1:0] wt_slot1_col_q;
    logic [1:0]           requant_slot_valid_q;
    logic [3:0]           requant_slot0_phase_q;
    logic [3:0]           requant_slot1_phase_q;
    logic [DIM_WIDTH-1:0] requant_slot0_row_base_q;
    logic [DIM_WIDTH-1:0] requant_slot1_row_base_q;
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
    logic [3:0]           next_ln_dma_phase;
    logic [3:0]           prefetch_ln_dma_phase;
    logic                 gelu_load_done;
    logic                 request_accept;
    logic [3:0]           request_issue_state;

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

    function automatic logic [3:0] translate_ln_phase(
        input logic [3:0] origin_phase,
        input logic [3:0] requested_phase
    );
        if (requested_phase == P_NORM1) begin
            translate_ln_phase = (origin_phase == P_PROJ) ? P_NORM2 : P_NORM1;
        end else begin
            translate_ln_phase = requested_phase;
        end
    endfunction

    function automatic logic [3:0] issue_state_for_kind(input dma_req_kind_t kind);
        unique case (kind)
            REQ_FMIB : issue_state_for_kind = MEM_FMIB_ISSUE;
            REQ_WT   : issue_state_for_kind = MEM_WT_ISSUE;
            REQ_BIAS : issue_state_for_kind = MEM_BIAS_ISSUE;
            REQ_LN   : issue_state_for_kind = MEM_LN_ISSUE;
            REQ_WB   : issue_state_for_kind = MEM_WB_ISSUE;
            REQ_RQ   : issue_state_for_kind = MEM_RQ_ISSUE;
            REQ_GELU : issue_state_for_kind = MEM_GELU_ISSUE;
            default  : issue_state_for_kind = MEM_IDLE;
        endcase
    endfunction

    function automatic logic [3:0] wait_state_for_issue(input logic [3:0] current_state);
        unique case (current_state)
            MEM_FMIB_ISSUE : wait_state_for_issue = MEM_FMIB_WAIT;
            MEM_WT_ISSUE   : wait_state_for_issue = MEM_WT_WAIT;
            MEM_BIAS_ISSUE : wait_state_for_issue = MEM_BIAS_WAIT;
            MEM_LN_ISSUE   : wait_state_for_issue = MEM_LN_WAIT;
            MEM_WB_ISSUE   : wait_state_for_issue = MEM_WB_WAIT;
            MEM_RQ_ISSUE   : wait_state_for_issue = MEM_RQ_WAIT;
            MEM_GELU_ISSUE : wait_state_for_issue = MEM_GELU_WAIT;
            default        : wait_state_for_issue = MEM_IDLE;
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

    assign prefetch_window_active = (state == P_PROJ);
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
    assign state_needs_fmib_load    = needs_fmib_load(state);
    assign state_needs_wt_load      = needs_wt_load(state);
    assign state_needs_bias_load    = needs_bias_load(state);
    assign state_needs_requant_load = needs_requant_load(state);
    assign state_is_ln_dma_phase    = is_ln_dma_phase(state);
    assign next_needs_fmib_load     = needs_fmib_load(next_state);
    assign next_needs_wt_load       = needs_wt_load(next_state);
    assign next_needs_bias_load     = needs_bias_load(next_state);
    assign next_needs_ln_load       = needs_ln_load(next_state);
    assign next_needs_requant_load  = needs_requant_load(next_state);
    assign next_needs_writeback     = needs_writeback(next_state);
    assign active_needs_wt_load     = needs_wt_load(active_req_q.phase);
    assign active_needs_bias_load   = needs_bias_load(active_req_q.phase);
    assign active_needs_requant_load = needs_requant_load(active_req_q.phase);
    assign active_needs_writeback   = needs_writeback(active_req_q.phase);
    assign active_is_ln_dma_phase   = is_ln_dma_phase(active_req_q.phase);
    assign mem_xfer_done            = mem_state_is_wait && xfer_done;
    assign wt_bias_chain_wait       = (mem_state == MEM_WT_WAIT) && active_req_q.wt_needs_bias_chain;
    assign gelu_load_done           = (mem_state == MEM_GELU_WAIT) && xfer_done;
    assign fmib_request_phase       = state_needs_fmib_load ? state : next_state;
    assign next_ln_dma_phase        = translate_ln_phase(state, next_state);
    assign prefetch_ln_dma_phase    = translate_ln_phase(state, P_NORM1);
    assign next_phase_ln_prefetched = (prefetched_ln_phase_q == next_ln_dma_phase);
    assign next_phase_ln_completing = ln_load_done && (active_req_q.phase == next_ln_dma_phase);
    assign next_phase_requant_available = (requant_slot_valid_q[0] && (requant_slot0_phase_q == next_state)
                                        && (requant_slot0_row_base_q == '0))
                                        || (requant_slot_valid_q[1] && (requant_slot1_phase_q == next_state)
                                        && (requant_slot1_row_base_q == '0));
    assign wt_target_is_first_tile = (active_req_q.wt_tile_col == '0);
    assign wt_tile_xfer_done       = (mem_state == MEM_WT_WAIT) && xfer_done && active_needs_wt_load;
    assign wt_phase_ready_done     = wt_target_is_first_tile
                                  && (((mem_state == MEM_WT_WAIT) && !active_req_q.wt_needs_bias_chain)
                                  || (mem_state == MEM_BIAS_WAIT))
                                  && xfer_done
                                  && active_needs_wt_load;
    assign wt_load_done            = wt_phase_ready_done;
    assign bias_load_done          = (mem_state == MEM_BIAS_WAIT) && xfer_done
                                  && active_needs_bias_load
                                  && !active_needs_wt_load;
    assign ln_load_done            = mem_xfer_done && active_is_ln_dma_phase;
    assign requant_load_done       = (mem_state == MEM_RQ_WAIT) && xfer_done && active_needs_requant_load;
    assign fmib_load_done          = (mem_state == MEM_FMIB_WAIT) && xfer_done;
    assign writeback_done          = (mem_xfer_done && active_needs_writeback)
                                  || (writeback_done_q && (state == P_WRITEBACK));
    assign phase_fmib_pending      = phase_fmib_pending_q && !fmib_load_done;
    assign phase_gelu_pending      = phase_gelu_pending_q && !gelu_load_done;
    assign phase_bias_pending      = phase_bias_pending_q && !bias_load_done;
    assign phase_requant_pending   = phase_requant_pending_q
                                  && !(requant_load_done && (active_req_q.requant_row_base == '0));
    assign phase_fmib_req          = (phase_change && next_needs_fmib_load && !cfg_new_block)
                                  || phase_fmib_pending;
    assign phase_gelu_req          = (phase_change && next_needs_fmib_load && cfg_new_block)
                                  || phase_gelu_pending;
    assign phase_ln_req            = phase_change
                                  && next_needs_ln_load
                                  && !(next_phase_ln_prefetched || next_phase_ln_completing);
    assign phase_writeback_req     = phase_change
                                  && next_needs_writeback
                                  && !writeback_started_q
                                  && !writeback_done_q;
    assign prefetch_target_ready      = (prefetched_ln_phase_q == prefetch_ln_dma_phase);
    assign prefetch_target_inflight   = active_is_ln_dma_phase
                                     && (active_req_q.phase == prefetch_ln_dma_phase)
                                     && !mem_state_is_idle
                                     && !mem_xfer_done;
    assign prefetch_target_completing = ln_load_done && (active_req_q.phase == prefetch_ln_dma_phase);
    assign prefetch_mem_req           = prefetch_window_active
                                     && !phase_change
                                     && !prefetch_target_ready
                                     && !prefetch_target_inflight
                                     && !prefetch_target_completing;
    assign wt_request_slot            = wt_slot_for_col(wt_next_tile_col);
    assign wt_request_slot_free       = !wt_read_active || (wt_read_slot != wt_request_slot);
    assign wt_tile_mem_req            = state_needs_wt_load
                                     && !phase_change
                                     && (wt_next_tile_col < wt_n_out(state))
                                     && wt_request_slot_free;
    assign requant_request_row_base   = phase_requant_pending ? '0 : requant_req_row_base;
    assign requant_request_slot       = requant_slot_for_row_base(requant_request_row_base);
    assign requant_request_slot_free  = !requant_read_active || (requant_read_slot != requant_request_slot);
    assign requant_req_slot0_hit      = requant_slot_valid_q[0]
                                     && (requant_slot0_phase_q == state)
                                     && (requant_slot0_row_base_q == requant_req_row_base);
    assign requant_req_slot1_hit      = requant_slot_valid_q[1]
                                     && (requant_slot1_phase_q == state)
                                     && (requant_slot1_row_base_q == requant_req_row_base);
    assign requant_req_hit            = requant_req_slot0_hit || requant_req_slot1_hit;
    assign requant_req_in_range       = (requant_req_row_base < requant_rows_out(state));
    assign requant_window_mem_req     = state_needs_requant_load
                                     && !phase_change
                                     && requant_read_active
                                     && requant_req_in_range
                                     && !requant_req_hit
                                     && requant_request_slot_free;

    always_comb begin
        request_sel = '0;

        if (phase_gelu_req) begin
            request_sel.valid = 1'b1;
            request_sel.kind  = REQ_GELU;
            request_sel.phase = fmib_request_phase;
        end else if (phase_fmib_req) begin
            request_sel.valid = 1'b1;
            request_sel.kind  = REQ_FMIB;
            request_sel.phase = fmib_request_phase;
        end else if (phase_writeback_req) begin
            request_sel.valid = 1'b1;
            request_sel.kind  = REQ_WB;
            request_sel.phase = next_state;
        end else if (phase_ln_req) begin
            request_sel.valid = 1'b1;
            request_sel.kind  = REQ_LN;
            request_sel.phase = next_ln_dma_phase;
        end else if (phase_requant_pending) begin
            request_sel.valid            = 1'b1;
            request_sel.kind             = REQ_RQ;
            request_sel.phase            = state;
            request_sel.requant_row_base = '0;
            request_sel.requant_slot     = 1'b0;
        end else if (requant_window_mem_req) begin
            request_sel.valid            = 1'b1;
            request_sel.kind             = REQ_RQ;
            request_sel.phase            = state;
            request_sel.requant_row_base = requant_request_row_base;
            request_sel.requant_slot     = requant_request_slot;
        end else if (wt_tile_mem_req) begin
            request_sel.valid               = 1'b1;
            request_sel.kind                = REQ_WT;
            request_sel.phase               = state;
            request_sel.wt_tile_col         = wt_next_tile_col;
            request_sel.wt_slot             = wt_request_slot;
            request_sel.wt_needs_bias_chain = state_needs_bias_load && (wt_next_tile_col == '0);
        end else if (phase_bias_pending) begin
            request_sel.valid = 1'b1;
            request_sel.kind  = REQ_BIAS;
            request_sel.phase = state;
        end else if (prefetch_mem_req) begin
            request_sel.valid = 1'b1;
            request_sel.kind  = REQ_LN;
            request_sel.phase = prefetch_ln_dma_phase;
        end
    end

    assign request_issue_state  = issue_state_for_kind(request_sel.kind);
    assign request_accept       = request_sel.valid
                               && (mem_state_is_idle || (mem_xfer_done && !wt_bias_chain_wait));
    assign mem_state_dbg        = mem_state;
    assign mem_target_phase_out = active_req_q.phase;
    assign prefetched_ln_phase  = prefetched_ln_phase_q;
    assign wt_slot_valid        = wt_slot_valid_q;
    assign wt_slot0_col         = wt_slot0_col_q;
    assign wt_slot1_col         = wt_slot1_col_q;
    assign wt_wr_slot           = active_req_q.wt_slot;
    assign requant_slot_valid   = requant_slot_valid_q;
    assign requant_slot0_phase  = requant_slot0_phase_q;
    assign requant_slot1_phase  = requant_slot1_phase_q;
    assign requant_slot0_row_base = requant_slot0_row_base_q;
    assign requant_slot1_row_base = requant_slot1_row_base_q;
    assign requant_wr_slot      = active_req_q.requant_slot;
    assign mem_wt_tile_col      = active_req_q.wt_tile_col;
    assign mem_requant_row_base = active_req_q.requant_row_base;

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            active_req_q <= '0;
        end else if (request_accept) begin
            active_req_q <= request_sel;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            wt_next_tile_col <= '0;
        end else begin
            if (phase_change) begin
                wt_next_tile_col <= '0;
            end

            if (request_accept && (request_sel.kind == REQ_WT)) begin
                wt_next_tile_col <= wt_next_tile_col + DIM_WIDTH'(SA_DIM);
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            wt_slot_valid_q <= '0;
            wt_slot0_col_q  <= '0;
            wt_slot1_col_q  <= '0;
        end else begin
            if (phase_change && (next_needs_wt_load || (next_state == P_IDLE))) begin
                wt_slot_valid_q <= '0;
                wt_slot0_col_q  <= '0;
                wt_slot1_col_q  <= '0;
            end

            if (request_accept && (request_sel.kind == REQ_WT)) begin
                wt_slot_valid_q[request_sel.wt_slot] <= 1'b0;
            end

            if (wt_tile_xfer_done) begin
                wt_slot_valid_q[active_req_q.wt_slot] <= 1'b1;
                if (active_req_q.wt_slot) begin
                    wt_slot1_col_q <= active_req_q.wt_tile_col;
                end else begin
                    wt_slot0_col_q <= active_req_q.wt_tile_col;
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            requant_slot_valid_q     <= '0;
            requant_slot0_phase_q    <= P_IDLE;
            requant_slot1_phase_q    <= P_IDLE;
            requant_slot0_row_base_q <= '0;
            requant_slot1_row_base_q <= '0;
        end else begin
            if (next_state == P_IDLE) begin
                requant_slot_valid_q     <= '0;
                requant_slot0_phase_q    <= P_IDLE;
                requant_slot1_phase_q    <= P_IDLE;
                requant_slot0_row_base_q <= '0;
                requant_slot1_row_base_q <= '0;
            end

            if (request_accept && (request_sel.kind == REQ_RQ)) begin
                requant_slot_valid_q[request_sel.requant_slot] <= 1'b0;
            end

            if (requant_load_done) begin
                requant_slot_valid_q[active_req_q.requant_slot] <= 1'b1;
                if (active_req_q.requant_slot) begin
                    requant_slot1_phase_q    <= active_req_q.phase;
                    requant_slot1_row_base_q <= active_req_q.requant_row_base;
                end else begin
                    requant_slot0_phase_q    <= active_req_q.phase;
                    requant_slot0_row_base_q <= active_req_q.requant_row_base;
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            prefetched_ln_phase_q <= P_IDLE;
        end else begin
            if ((phase_change && needs_ln_load(next_state)) || (next_state == P_IDLE)) begin
                prefetched_ln_phase_q <= P_IDLE;
            end

            if (ln_load_done && !state_is_ln_dma_phase) begin
                prefetched_ln_phase_q <= active_req_q.phase;
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            phase_fmib_pending_q <= 1'b0;
            phase_gelu_pending_q <= 1'b0;
        end else begin
            if (next_state == P_IDLE) begin
                phase_fmib_pending_q <= 1'b0;
                phase_gelu_pending_q <= 1'b0;
            end else begin
                if (phase_change) begin
                    phase_fmib_pending_q <= next_needs_fmib_load;
                    phase_gelu_pending_q <= next_needs_fmib_load && cfg_new_block;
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

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            phase_bias_pending_q    <= 1'b0;
            phase_requant_pending_q <= 1'b0;
        end else begin
            if (next_state == P_IDLE) begin
                phase_bias_pending_q    <= 1'b0;
                phase_requant_pending_q <= 1'b0;
            end else begin
                if (phase_change) begin
                    phase_bias_pending_q    <= next_needs_bias_load && !next_needs_wt_load;
                    phase_requant_pending_q <= next_needs_requant_load && !next_phase_requant_available;
                end

                if (bias_load_done) begin
                    phase_bias_pending_q <= 1'b0;
                end

                if (requant_load_done && (active_req_q.requant_row_base == '0)) begin
                    phase_requant_pending_q <= 1'b0;
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
                writeback_started_q <= 1'b0;
            writeback_done_q    <= 1'b0;
        end else begin
            if (next_state == P_IDLE) begin
                writeback_started_q <= 1'b0;
                writeback_done_q    <= 1'b0;
            end else begin
                if (request_accept && (request_sel.kind == REQ_WB)) begin
                    writeback_started_q <= 1'b1;
                end

                if (mem_xfer_done && needs_writeback(active_req_q.phase)) begin
                    writeback_done_q <= 1'b1;
                end
            end
        end
    end

    always_comb begin
        mem_next_state = mem_state;

        if (mem_state_is_idle) begin
            if (request_sel.valid) begin
                mem_next_state = request_issue_state;
            end
        end else if (mem_state_is_issue) begin
            if (!xfer_busy) begin
                mem_next_state = wait_state_for_issue(mem_state);
            end
        end else if (mem_state_is_wait) begin
            if (xfer_done) begin
                if (wt_bias_chain_wait) begin
                    mem_next_state = MEM_BIAS_ISSUE;
                end else if (request_sel.valid) begin
                    mem_next_state = request_issue_state;
                end else begin
                    mem_next_state = MEM_IDLE;
                end
            end
        end else begin
            mem_next_state = MEM_IDLE;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            mem_state <= MEM_IDLE;
        end else begin
            mem_state <= mem_next_state;
        end
    end

    always_comb begin
        xfer_start = mem_state_is_issue && !xfer_busy;
        xfer_type  = issue_xfer_type(mem_state);
    end

endmodule
