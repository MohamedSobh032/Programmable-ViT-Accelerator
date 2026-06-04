// =============================================================================
// controller_dma_sequencer
// =============================================================================
// Multi-phase DMA scheduler.  Monitors the phase state machine and issues
// DMA commands to mem_controller in a sequenced order, including prefetching
// the next phase's resources while the current phase executes.
//
// Internal FSM states (MEM_*):
//   MEM_IDLE       --> decide which transfer to issue next
//   MEM_FMIB_ISSUE --> start FMIB (activation) load, then MEM_FMIB_WAIT
//   MEM_FMIB_WAIT  --> wait for FMIB load to complete
//   MEM_WT_ISSUE/WAIT   --> weight PIPO slot load
//   MEM_BIAS_ISSUE/WAIT --> bias load
//   MEM_LN_ISSUE/WAIT   --> LayerNorm parameter load
//   MEM_WB_ISSUE/WAIT   --> AB write-back to DRAM (P_WRITEBACK)
//   MEM_RQ_ISSUE/WAIT   --> requant parameter PIPO slot load
//   MEM_GELU_ISSUE/WAIT --> GELU LUT load
//
// Weight PIPO management:
//   Two WT slots (slot0/slot1) double-buffer the weight tiles.
//   wt_slot_valid[0:1] track which slots contain valid data.
//   wt_wr_slot selects which slot the next DMA write targets.
//   When a new WT phase starts, if the required tile column matches a
//   pre-fetched slot, no new DMA is needed; otherwise the MEM FSM issues one.
//
// Requant PIPO management:
//   Two requant slots double-buffer packed (multiplier/shift/zp/dyadic) rows.
//   requant_slot_valid, _phase, _row_base track slot occupancy.
//   Each SA tile column triggers a DMA fetch for the matching requant row.
//
// DMA done signals (wt_load_done, bias_load_done, ln_load_done,
// requant_load_done, fmib_load_done, writeback_done) are one-cycle pulses
// consumed by controller_phase_context to gate SA start and NL enable.
//
// Upstream: controller_phase_fsm (state, next_state, phase_change)
// Downstream: mem_controller (xfer_start, xfer_type), processing_core (wt/requant slots)
// =============================================================================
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
    dma_request_t request_sel;
    dma_request_t active_req;

    logic       prefetch_mem_req;
    logic       mem_xfer_done;
    logic       wt_bias_chain_wait;
    logic       mem_state_is_idle;
    logic       state_needs_wt_load;
    logic       state_needs_bias_load;
    logic       state_needs_requant_load;
    logic       next_needs_fmib_load;
    logic       next_needs_wt_load;
    logic       next_needs_bias_load;
    logic       next_needs_ln_load;
    logic       next_needs_requant_load;
    logic       next_needs_writeback;
    logic       active_needs_wt_load;
    logic       active_needs_bias_load;
    logic       active_needs_requant_load;
    logic       active_is_ln_dma_phase;
    logic       phase_fmib_req;
    logic       phase_gelu_req;
    logic       phase_ln_req;
    logic       phase_writeback_req;
    logic       phase_bias_pending;
    logic       phase_requant_pending;
    logic       wt_tile_mem_req;
    logic       wt_request_slot;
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
    logic                 requant_window_mem_req;
    logic [3:0]           fmib_request_phase;
    logic [3:0]           next_ln_dma_phase;
    logic [3:0]           prefetch_ln_dma_phase;
    logic                 gelu_load_done;
    logic                 request_accept;
    logic                 request_sel_valid;
    logic [2:0]           request_sel_kind;
    logic [3:0]           request_sel_phase;
    logic [DIM_WIDTH-1:0] request_sel_wt_tile_col;
    logic [DIM_WIDTH-1:0] request_sel_requant_row_base;
    logic                 request_sel_wt_slot;
    logic                 request_sel_requant_slot;
    logic                 request_sel_wt_needs_bias_chain;
    logic                 active_req_valid;
    logic [2:0]           active_req_kind;
    logic [3:0]           active_req_phase;
    logic [DIM_WIDTH-1:0] active_req_wt_tile_col;
    logic [DIM_WIDTH-1:0] active_req_requant_row_base;
    logic                 active_req_wt_slot;
    logic                 active_req_requant_slot;
    logic                 active_req_wt_needs_bias_chain;

    function automatic dma_request_t pack_dma_request(
        input logic                 valid,
        input logic [2:0]           kind,
        input logic [3:0]           phase,
        input logic [DIM_WIDTH-1:0] wt_tile_col,
        input logic [DIM_WIDTH-1:0] requant_row_base,
        input logic                 wt_slot,
        input logic                 requant_slot,
        input logic                 wt_needs_bias_chain
    );
        dma_request_t packed_request;

        packed_request                     = '0;
        packed_request.valid               = valid;
        packed_request.kind                = dma_req_kind_t'(kind);
        packed_request.phase               = phase;
        packed_request.wt_tile_col         = wt_tile_col;
        packed_request.requant_row_base    = requant_row_base;
        packed_request.wt_slot             = wt_slot;
        packed_request.requant_slot        = requant_slot;
        packed_request.wt_needs_bias_chain = wt_needs_bias_chain;
        pack_dma_request                   = packed_request;
    endfunction

    // Check what loading we currently need & if done.
    // If done is simply are we in this state & xfer_done is raised.
    assign mem_state_is_idle         = (mem_state == MEM_IDLE);
    assign state_needs_wt_load       = needs_wt_load(state);
    assign state_needs_bias_load     = needs_bias_load(state);
    assign state_needs_requant_load  = needs_requant_load(state);
    assign next_needs_fmib_load      = needs_fmib_load(next_state);
    assign next_needs_wt_load        = needs_wt_load(next_state);
    assign next_needs_bias_load      = needs_bias_load(next_state);
    assign next_needs_ln_load        = needs_ln_load(next_state);
    assign next_needs_requant_load   = needs_requant_load(next_state);
    assign next_needs_writeback      = needs_writeback(next_state);
    assign active_needs_wt_load      = needs_wt_load(active_req.phase);
    assign active_needs_bias_load    = needs_bias_load(active_req.phase);
    assign active_needs_requant_load = needs_requant_load(active_req.phase);
    assign active_is_ln_dma_phase    = is_ln_dma_phase(active_req.phase);
    assign gelu_load_done            = (mem_state == MEM_GELU_WAIT) && xfer_done;
    assign wt_target_is_first_tile   = (active_req.wt_tile_col == '0);
    assign wt_tile_xfer_done         = (mem_state == MEM_WT_WAIT) && xfer_done && active_needs_wt_load;
    assign wt_phase_ready_done       = wt_target_is_first_tile && (((mem_state == MEM_WT_WAIT) && !active_req.wt_needs_bias_chain)
                                     || (mem_state == MEM_BIAS_WAIT)) && xfer_done && active_needs_wt_load;
    assign wt_load_done              = wt_phase_ready_done;
    assign bias_load_done            = (mem_state == MEM_BIAS_WAIT) && xfer_done && active_needs_bias_load && !active_needs_wt_load;
    assign ln_load_done              = mem_xfer_done && active_is_ln_dma_phase;
    assign requant_load_done         = (mem_state == MEM_RQ_WAIT) && xfer_done && active_needs_requant_load;
    assign fmib_load_done            = (mem_state == MEM_FMIB_WAIT) && xfer_done;

    // Phase-local request bookkeeping decides what must still be fetched for
    // the active runtime state before the arbiter picks one concrete DMA.
    controller_dma_phase_requests #(
        .DIM_WIDTH (DIM_WIDTH)
    ) u_phase_requests (
        .clk                         (clk),
        .rst_n                       (rst_n),
        .soft_reset                  (soft_reset),
        .phase_change                (phase_change),
        .state                       (state),
        .next_state                  (next_state),
        .cfg_new_block               (cfg_new_block),
        .next_needs_fmib_load        (next_needs_fmib_load),
        .next_needs_wt_load          (next_needs_wt_load),
        .next_needs_bias_load        (next_needs_bias_load),
        .next_needs_ln_load          (next_needs_ln_load),
        .next_needs_requant_load     (next_needs_requant_load),
        .next_needs_writeback        (next_needs_writeback),
        .next_phase_requant_available(next_phase_requant_available),
        .request_accept              (request_accept),
        .request_kind                (request_sel_kind),
        .mem_state_is_idle           (mem_state_is_idle),
        .mem_xfer_done               (mem_xfer_done),
        .fmib_load_done              (fmib_load_done),
        .gelu_load_done              (gelu_load_done),
        .bias_load_done              (bias_load_done),
        .ln_load_done                (ln_load_done),
        .requant_load_done           (requant_load_done),
        .active_phase                (active_req.phase),
        .active_requant_row_base     (active_req.requant_row_base),
        .prefetched_ln_phase         (prefetched_ln_phase),
        .fmib_request_phase          (fmib_request_phase),
        .next_ln_dma_phase           (next_ln_dma_phase),
        .prefetch_ln_dma_phase       (prefetch_ln_dma_phase),
        .phase_fmib_req              (phase_fmib_req),
        .phase_gelu_req              (phase_gelu_req),
        .phase_ln_req                (phase_ln_req),
        .phase_writeback_req         (phase_writeback_req),
        .phase_bias_pending          (phase_bias_pending),
        .phase_requant_pending       (phase_requant_pending),
        .prefetch_mem_req            (prefetch_mem_req),
        .writeback_done              (writeback_done)
    );

    // Weight and requant prefetchers keep their own rolling windows so the
    // arbiter only sees ready-to-issue requests.
    controller_dma_weight_prefetch #(
        .DIM_WIDTH (DIM_WIDTH),
        .SA_DIM    (SA_DIM)
    ) u_weight_prefetch (
        .clk                    (clk),
        .rst_n                  (rst_n),
        .soft_reset             (soft_reset),
        .phase_change           (phase_change),
        .state                  (state),
        .next_state             (next_state),
        .cfg_C                  (cfg_C),
        .cfg_C_mlp              (cfg_C_mlp),
        .state_needs_wt_load    (state_needs_wt_load),
        .next_needs_wt_load     (next_needs_wt_load),
        .wt_read_slot           (wt_read_slot),
        .wt_read_active         (wt_read_active),
        .request_accept         (request_accept),
        .request_kind           (request_sel_kind),
        .request_wt_slot        (request_sel.wt_slot),
        .wt_tile_xfer_done      (wt_tile_xfer_done),
        .active_wt_slot         (active_req.wt_slot),
        .active_wt_tile_col     (active_req.wt_tile_col),
        .wt_tile_mem_req        (wt_tile_mem_req),
        .wt_next_tile_col       (wt_next_tile_col),
        .wt_request_slot        (wt_request_slot),
        .wt_slot_valid          (wt_slot_valid_q),
        .wt_slot0_col           (wt_slot0_col_q),
        .wt_slot1_col           (wt_slot1_col_q)
    );

    controller_dma_requant_prefetch #(
        .DIM_WIDTH (DIM_WIDTH),
        .SA_DIM    (SA_DIM)
    ) u_requant_prefetch (
        .clk                         (clk),
        .rst_n                       (rst_n),
        .soft_reset                  (soft_reset),
        .phase_change                (phase_change),
        .state                       (state),
        .next_state                  (next_state),
        .cfg_M                       (cfg_M),
        .cfg_C                       (cfg_C),
        .cfg_C_mlp                   (cfg_C_mlp),
        .cfg_head_dim                (cfg_head_dim),
        .state_needs_requant_load    (state_needs_requant_load),
        .phase_requant_pending       (phase_requant_pending),
        .requant_req_row_base        (requant_req_row_base),
        .requant_read_slot           (requant_read_slot),
        .requant_read_active         (requant_read_active),
        .request_accept              (request_accept),
        .request_kind                (request_sel_kind),
        .request_requant_slot        (request_sel.requant_slot),
        .requant_load_done           (requant_load_done),
        .active_requant_slot         (active_req.requant_slot),
        .active_phase                (active_req.phase),
        .active_requant_row_base     (active_req.requant_row_base),
        .next_phase_requant_available(next_phase_requant_available),
        .requant_request_row_base    (requant_request_row_base),
        .requant_request_slot        (requant_request_slot),
        .requant_window_mem_req      (requant_window_mem_req),
        .requant_slot_valid          (requant_slot_valid_q),
        .requant_slot0_phase         (requant_slot0_phase_q),
        .requant_slot1_phase         (requant_slot1_phase_q),
        .requant_slot0_row_base      (requant_slot0_row_base_q),
        .requant_slot1_row_base      (requant_slot1_row_base_q)
    );

    // Central arbitration makes priority explicit instead of scattering request
    // order across multiple `if` chains in the top-level sequencer body.
    controller_dma_request_arbiter #(
        .DIM_WIDTH (DIM_WIDTH)
    ) u_request_arbiter (
        .phase_gelu_req                 (phase_gelu_req),
        .phase_fmib_req                 (phase_fmib_req),
        .phase_writeback_req            (phase_writeback_req),
        .phase_ln_req                   (phase_ln_req),
        .phase_requant_pending          (phase_requant_pending),
        .requant_window_mem_req         (requant_window_mem_req),
        .wt_tile_mem_req                (wt_tile_mem_req),
        .phase_bias_pending             (phase_bias_pending),
        .prefetch_mem_req               (prefetch_mem_req),
        .fmib_request_phase             (fmib_request_phase),
        .next_state                     (next_state),
        .next_ln_dma_phase              (next_ln_dma_phase),
        .state                          (state),
        .requant_request_row_base       (requant_request_row_base),
        .requant_request_slot           (requant_request_slot),
        .wt_next_tile_col               (wt_next_tile_col),
        .wt_request_slot                (wt_request_slot),
        .state_needs_bias_load          (state_needs_bias_load),
        .prefetch_ln_dma_phase          (prefetch_ln_dma_phase),
        .request_valid                  (request_sel_valid),
        .request_kind                   (request_sel_kind),
        .request_phase                  (request_sel_phase),
        .request_wt_tile_col            (request_sel_wt_tile_col),
        .request_requant_row_base       (request_sel_requant_row_base),
        .request_wt_slot                (request_sel_wt_slot),
        .request_requant_slot           (request_sel_requant_slot),
        .request_wt_needs_bias_chain    (request_sel_wt_needs_bias_chain)
    );

    // easier handling bas m4 aktr
    always_comb begin
        request_sel = pack_dma_request(request_sel_valid, request_sel_kind, request_sel_phase,
                                       request_sel_wt_tile_col, request_sel_requant_row_base,
                                       request_sel_wt_slot, request_sel_requant_slot, request_sel_wt_needs_bias_chain);
    end

    assign mem_state_dbg        = mem_state;
    assign mem_target_phase_out = active_req.phase;
    assign wt_slot_valid        = wt_slot_valid_q;
    assign wt_slot0_col         = wt_slot0_col_q;
    assign wt_slot1_col         = wt_slot1_col_q;
    assign wt_wr_slot           = active_req.wt_slot;
    assign requant_slot_valid   = requant_slot_valid_q;
    assign requant_slot0_phase  = requant_slot0_phase_q;
    assign requant_slot1_phase  = requant_slot1_phase_q;
    assign requant_slot0_row_base = requant_slot0_row_base_q;
    assign requant_slot1_row_base = requant_slot1_row_base_q;
    assign requant_wr_slot      = active_req.requant_slot;
    assign mem_wt_tile_col      = active_req.wt_tile_col;
    assign mem_requant_row_base = active_req.requant_row_base;

    always_comb begin
        active_req = pack_dma_request(active_req_valid, active_req_kind, active_req_phase, active_req_wt_tile_col,
                                      active_req_requant_row_base, active_req_wt_slot,
                                      active_req_requant_slot, active_req_wt_needs_bias_chain);
    end

    controller_dma_xfer_fsm #(
        .DIM_WIDTH (DIM_WIDTH)
    ) u_xfer_fsm (
        .clk                           (clk),
        .rst_n                         (rst_n),
        .soft_reset                    (soft_reset),
        .xfer_done                     (xfer_done),
        .xfer_busy                     (xfer_busy),
        .request_valid                 (request_sel.valid),
        .request_kind                  (request_sel_kind),
        .request_phase                 (request_sel.phase),
        .request_wt_tile_col           (request_sel.wt_tile_col),
        .request_requant_row_base      (request_sel.requant_row_base),
        .request_wt_slot               (request_sel.wt_slot),
        .request_requant_slot          (request_sel.requant_slot),
        .request_wt_needs_bias_chain   (request_sel.wt_needs_bias_chain),
        .request_accept                (request_accept),
        .mem_state                     (mem_state),
        .mem_xfer_done                 (mem_xfer_done),
        .wt_bias_chain_wait            (wt_bias_chain_wait),
        .active_valid                  (active_req_valid),
        .active_kind                   (active_req_kind),
        .active_phase                  (active_req_phase),
        .active_wt_tile_col            (active_req_wt_tile_col),
        .active_requant_row_base       (active_req_requant_row_base),
        .active_wt_slot                (active_req_wt_slot),
        .active_requant_slot           (active_req_requant_slot),
        .active_wt_needs_bias_chain    (active_req_wt_needs_bias_chain),
        .xfer_start                    (xfer_start),
        .xfer_type                     (xfer_type)
    );

endmodule

module controller_dma_xfer_fsm #(
    parameter int DIM_WIDTH = 16
) (
    input  logic                      clk,
    input  logic                      rst_n,
    input  logic                      soft_reset,
    input  logic                      xfer_done,
    input  logic                      xfer_busy,
    input  logic                      request_valid,
    input  logic [2:0]                request_kind,
    input  logic [3:0]                request_phase,
    input  logic [DIM_WIDTH-1:0]      request_wt_tile_col,
    input  logic [DIM_WIDTH-1:0]      request_requant_row_base,
    input  logic                      request_wt_slot,
    input  logic                      request_requant_slot,
    input  logic                      request_wt_needs_bias_chain,
    output logic                      request_accept,
    output logic [3:0]                mem_state,
    output logic                      mem_xfer_done,
    output logic                      wt_bias_chain_wait,
    output logic                      active_valid,
    output logic [2:0]                active_kind,
    output logic [3:0]                active_phase,
    output logic [DIM_WIDTH-1:0]      active_wt_tile_col,
    output logic [DIM_WIDTH-1:0]      active_requant_row_base,
    output logic                      active_wt_slot,
    output logic                      active_requant_slot,
    output logic                      active_wt_needs_bias_chain,
    output logic                      xfer_start,
    output logic [2:0]                xfer_type
);

    import controller_core_pkg::*;

    localparam logic [2:0] REQ_FMIB = 3'd1;
    localparam logic [2:0] REQ_WT   = 3'd2;
    localparam logic [2:0] REQ_BIAS = 3'd3;
    localparam logic [2:0] REQ_LN   = 3'd4;
    localparam logic [2:0] REQ_WB   = 3'd5;
    localparam logic [2:0] REQ_RQ   = 3'd6;
    localparam logic [2:0] REQ_GELU = 3'd7;

    typedef enum logic [3:0] {
        MEM_IDLE       = 4'd0,
        MEM_FMIB_ISSUE = 4'd1,
        MEM_FMIB_WAIT  = 4'd2,
        MEM_WT_ISSUE   = 4'd3,
        MEM_WT_WAIT    = 4'd4,
        MEM_BIAS_ISSUE = 4'd5,
        MEM_BIAS_WAIT  = 4'd6,
        MEM_LN_ISSUE   = 4'd7,
        MEM_LN_WAIT    = 4'd8,
        MEM_WB_ISSUE   = 4'd9,
        MEM_WB_WAIT    = 4'd10,
        MEM_RQ_ISSUE   = 4'd11,
        MEM_RQ_WAIT    = 4'd12,
        MEM_GELU_ISSUE = 4'd13,
        MEM_GELU_WAIT  = 4'd14
    } dma_mem_state_t;

    dma_mem_state_t mem_state_q;
    dma_mem_state_t mem_next_state;
    logic       mem_state_is_idle;
    logic       mem_state_is_issue;
    logic       mem_state_is_wait;
    logic       issue_armed_q;
    dma_mem_state_t request_issue_state;

    function automatic dma_mem_state_t issue_state_for_kind(input logic [2:0] kind);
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

    function automatic dma_mem_state_t wait_state_for_issue(input dma_mem_state_t current_state);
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

    function automatic logic is_issue_state(input dma_mem_state_t current_state);
        is_issue_state =  (current_state == MEM_FMIB_ISSUE)
                       || (current_state == MEM_WT_ISSUE)
                       || (current_state == MEM_BIAS_ISSUE)
                       || (current_state == MEM_LN_ISSUE)
                       || (current_state == MEM_WB_ISSUE)
                       || (current_state == MEM_RQ_ISSUE)
                       || (current_state == MEM_GELU_ISSUE);
    endfunction

    function automatic logic is_wait_state(input dma_mem_state_t current_state);
        is_wait_state =  (current_state == MEM_FMIB_WAIT)
                      || (current_state == MEM_WT_WAIT)
                      || (current_state == MEM_BIAS_WAIT)
                      || (current_state == MEM_LN_WAIT)
                      || (current_state == MEM_WB_WAIT)
                      || (current_state == MEM_RQ_WAIT)
                      || (current_state == MEM_GELU_WAIT);
    endfunction

    function automatic logic [2:0] issue_xfer_type(input dma_mem_state_t current_state);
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

    // memory state tracks the lifecycle of a single DMA request from acceptance to completion
    assign mem_state          = mem_state_q;
    assign mem_state_is_idle  = (mem_state_q == MEM_IDLE);
    assign mem_state_is_issue = is_issue_state(mem_state_q);
    assign mem_state_is_wait  = is_wait_state(mem_state_q);
    assign mem_xfer_done      = mem_state_is_wait && xfer_done;
    assign wt_bias_chain_wait = (mem_state_q == MEM_WT_WAIT) && active_wt_needs_bias_chain;
    assign request_issue_state = issue_state_for_kind(request_kind);

    // A completion edge can accept the next request immediately as long as the
    // WT->BIAS chain is not consuming that same cycle internally.
    assign request_accept = request_valid && (mem_state_is_idle || (mem_xfer_done && !wt_bias_chain_wait));

    always_comb begin
        mem_next_state = mem_state_q;

        // If idle, can only transition on a new request. If issuing, must wait
        if (mem_state_is_idle) begin
            if (request_valid) begin
                mem_next_state = request_issue_state;
            end
        end else if (mem_state_is_issue) begin
            if (issue_armed_q && !xfer_busy) begin
                mem_next_state = wait_state_for_issue(mem_state_q);
            end
        end else if (mem_state_is_wait) begin
            if (xfer_done) begin
                if (wt_bias_chain_wait) begin
                    mem_next_state = MEM_BIAS_ISSUE;
                end else if (request_valid) begin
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
            mem_state_q <= MEM_IDLE;
        end else begin
            mem_state_q <= mem_next_state;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            issue_armed_q <= 1'b0;
        end else if (!mem_state_is_issue) begin
            issue_armed_q <= 1'b0;
        end else if (issue_armed_q && !xfer_busy) begin
            issue_armed_q <= 1'b0;
        end else begin
            issue_armed_q <= 1'b1;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            active_valid                 <= 1'b0;
            active_kind                  <= '0;
            active_phase                 <= '0;
            active_wt_tile_col           <= '0;
            active_requant_row_base      <= '0;
            active_wt_slot               <= 1'b0;
            active_requant_slot          <= 1'b0;
            active_wt_needs_bias_chain   <= 1'b0;
        end else if (request_accept) begin
            active_valid                 <= request_valid;
            active_kind                  <= request_kind;
            active_phase                 <= request_phase;
            active_wt_tile_col           <= request_wt_tile_col;
            active_requant_row_base      <= request_requant_row_base;
            active_wt_slot               <= request_wt_slot;
            active_requant_slot          <= request_requant_slot;
            active_wt_needs_bias_chain   <= request_wt_needs_bias_chain;
        end
    end

    always_comb begin
        xfer_start = mem_state_is_issue && issue_armed_q && !xfer_busy;
        xfer_type  = issue_xfer_type(mem_state_q);
    end

endmodule

module controller_dma_phase_requests #(
    parameter int DIM_WIDTH = 16
) (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        soft_reset,
    input  logic        phase_change,
    input  logic [3:0]  state,
    input  logic [3:0]  next_state,
    input  logic        cfg_new_block,
    input  logic        next_needs_fmib_load,
    input  logic        next_needs_wt_load,
    input  logic        next_needs_bias_load,
    input  logic        next_needs_ln_load,
    input  logic        next_needs_requant_load,
    input  logic        next_needs_writeback,
    input  logic        next_phase_requant_available,
    input  logic        request_accept,
    input  logic [2:0]  request_kind,
    input  logic        mem_state_is_idle,
    input  logic        mem_xfer_done,
    input  logic        fmib_load_done,
    input  logic        gelu_load_done,
    input  logic        bias_load_done,
    input  logic        ln_load_done,
    input  logic        requant_load_done,
    input  logic [3:0]  active_phase,
    input  logic [DIM_WIDTH-1:0] active_requant_row_base,
    output logic [3:0]  prefetched_ln_phase,
    output logic [3:0]  fmib_request_phase,
    output logic [3:0]  next_ln_dma_phase,
    output logic [3:0]  prefetch_ln_dma_phase,
    output logic        phase_fmib_req,
    output logic        phase_gelu_req,
    output logic        phase_ln_req,
    output logic        phase_writeback_req,
    output logic        phase_bias_pending,
    output logic        phase_requant_pending,
    output logic        prefetch_mem_req,
    output logic        writeback_done
);

    import controller_core_pkg::*;

    localparam logic [2:0] REQ_WB = 3'd5;

    logic phase_fmib_pending_q;
    logic phase_gelu_pending_q;
    logic phase_bias_pending_q;
    logic phase_requant_pending_q;
    logic phase_fmib_pending;
    logic phase_gelu_pending;
    logic prefetch_window_active;
    logic next_phase_ln_prefetched;
    logic next_phase_ln_completing;
    logic prefetch_target_ready;
    logic prefetch_target_inflight;
    logic prefetch_target_completing;
    logic state_is_ln_dma_phase;
    logic writeback_started_q;
    logic writeback_done_q;

    assign prefetch_window_active     = (state == P_PROJ);              // state must be Projection of the attention evaluation
    assign state_is_ln_dma_phase      = is_ln_dma_phase(state);         // layer norm params fetching 
    assign fmib_request_phase         = needs_fmib_load(state) ? state : next_state;    // FMIB phase is true if its FMIB_LOAD the first stage, if it is not then it is't the next state (state != P_FMIB_LOAD)
    assign next_ln_dma_phase          = resolve_ln_dma_phase(state, next_state);        // state = P_PROJ, next = NORM1 then it returns NORM2, else the current phase
    assign prefetch_ln_dma_phase      = resolve_ln_dma_phase(state, P_NORM1);           // always return norm2
    assign next_phase_ln_prefetched   = (prefetched_ln_phase == next_ln_dma_phase);
    assign next_phase_ln_completing   = ln_load_done && (active_phase == next_ln_dma_phase);
    assign phase_fmib_pending         = phase_fmib_pending_q && !fmib_load_done;
    assign phase_gelu_pending         = phase_gelu_pending_q && !gelu_load_done;
    assign phase_bias_pending         = phase_bias_pending_q && !bias_load_done;
    assign phase_requant_pending      = phase_requant_pending_q && !(requant_load_done && (active_requant_row_base == '0));
    assign phase_fmib_req             = (phase_change && next_needs_fmib_load && !cfg_new_block) || phase_fmib_pending;
    assign phase_gelu_req             = (phase_change && next_needs_fmib_load && cfg_new_block) || phase_gelu_pending;
    assign phase_ln_req               = phase_change && next_needs_ln_load && !(next_phase_ln_prefetched || next_phase_ln_completing);
    assign phase_writeback_req        = phase_change && next_needs_writeback && !writeback_started_q && !writeback_done_q;
    assign prefetch_target_ready      = (prefetched_ln_phase == prefetch_ln_dma_phase);
    assign prefetch_target_inflight   = is_ln_dma_phase(active_phase) && (active_phase == prefetch_ln_dma_phase) && !mem_state_is_idle && !mem_xfer_done;
    assign prefetch_target_completing = ln_load_done && (active_phase == prefetch_ln_dma_phase);
    assign prefetch_mem_req           = prefetch_window_active && !phase_change && !prefetch_target_ready && !prefetch_target_inflight && !prefetch_target_completing;
    assign writeback_done             = (mem_xfer_done && needs_writeback(active_phase)) || (writeback_done_q && (state == P_WRITEBACK));

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            prefetched_ln_phase <= P_IDLE;
        end else begin
            if ((phase_change && next_needs_ln_load) || (next_state == P_IDLE)) begin
                prefetched_ln_phase <= P_IDLE;
            end

            if (ln_load_done && !state_is_ln_dma_phase) begin
                prefetched_ln_phase <= active_phase;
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

                if (requant_load_done && (active_requant_row_base == '0)) begin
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
                if (request_accept && (request_kind == REQ_WB)) begin
                    writeback_started_q <= 1'b1;
                end

                if (mem_xfer_done && needs_writeback(active_phase)) begin
                    writeback_done_q <= 1'b1;
                end
            end
        end
    end

endmodule

module controller_dma_weight_prefetch #(
    parameter int DIM_WIDTH = 16,
    parameter int SA_DIM    = 16
) (
    input  logic                      clk,
    input  logic                      rst_n,
    input  logic                      soft_reset,
    input  logic                      phase_change,
    input  logic [3:0]                state,
    input  logic [3:0]                next_state,
    input  logic [DIM_WIDTH-1:0]      cfg_C,
    input  logic [DIM_WIDTH-1:0]      cfg_C_mlp,
    input  logic                      state_needs_wt_load,
    input  logic                      next_needs_wt_load,
    input  logic                      wt_read_slot,
    input  logic                      wt_read_active,
    input  logic                      request_accept,
    input  logic [2:0]                request_kind,
    input  logic                      request_wt_slot,
    input  logic                      wt_tile_xfer_done,
    input  logic                      active_wt_slot,
    input  logic [DIM_WIDTH-1:0]      active_wt_tile_col,
    output logic                      wt_tile_mem_req,
    output logic [DIM_WIDTH-1:0]      wt_next_tile_col,
    output logic                      wt_request_slot,
    output logic [1:0]                wt_slot_valid,
    output logic [DIM_WIDTH-1:0]      wt_slot0_col,
    output logic [DIM_WIDTH-1:0]      wt_slot1_col
);

    import controller_core_pkg::*;

    localparam int WT_TILE_SHIFT = $clog2(SA_DIM);
    localparam logic [2:0] REQ_WT = 3'd2;

    logic wt_request_slot_free;
    logic wt_advance_tile_col;
    logic [DIM_WIDTH-1:0] wt_next_tile_col_d;

    function automatic logic [DIM_WIDTH-1:0] wt_n_out(input logic [3:0] requested_phase);
        unique case (requested_phase)
            P_MLP_GEMM1: wt_n_out = cfg_C_mlp;
            default    : wt_n_out = cfg_C;
        endcase
    endfunction

    function automatic logic wt_slot_for_col(input logic [DIM_WIDTH-1:0] tile_col);
        wt_slot_for_col = tile_col[WT_TILE_SHIFT];
    endfunction

    assign wt_request_slot      = wt_slot_for_col(wt_next_tile_col);
    assign wt_request_slot_free = !wt_read_active || (wt_read_slot != wt_request_slot);
    assign wt_tile_mem_req      = state_needs_wt_load && !phase_change && (wt_next_tile_col < wt_n_out(state)) && wt_request_slot_free;
    assign wt_advance_tile_col  = request_accept && (request_kind == REQ_WT);

    always_comb begin
        wt_next_tile_col_d = wt_next_tile_col;

        if (phase_change)
            wt_next_tile_col_d = '0;

        if (wt_advance_tile_col)
            wt_next_tile_col_d = wt_next_tile_col + DIM_WIDTH'(SA_DIM);
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            wt_next_tile_col <= '0;
        end else begin
            wt_next_tile_col <= wt_next_tile_col_d;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            wt_slot_valid <= '0;
            wt_slot0_col  <= '0;
            wt_slot1_col  <= '0;
        end else begin
            if (phase_change && (next_needs_wt_load || (next_state == P_IDLE))) begin
                wt_slot_valid <= '0;
                wt_slot0_col  <= '0;
                wt_slot1_col  <= '0;
            end

            if (request_accept && (request_kind == REQ_WT)) begin
                wt_slot_valid[request_wt_slot] <= 1'b0;
            end

            if (wt_tile_xfer_done) begin
                wt_slot_valid[active_wt_slot] <= 1'b1;
                if (active_wt_slot) begin
                    wt_slot1_col <= active_wt_tile_col;
                end else begin
                    wt_slot0_col <= active_wt_tile_col;
                end
            end
        end
    end

endmodule

module controller_dma_requant_prefetch #(
    parameter int DIM_WIDTH = 16,
    parameter int SA_DIM    = 16
) (
    input  logic                      clk,
    input  logic                      rst_n,
    input  logic                      soft_reset,
    input  logic                      phase_change,
    input  logic [3:0]                state,
    input  logic [3:0]                next_state,
    input  logic [DIM_WIDTH-1:0]      cfg_M,
    input  logic [DIM_WIDTH-1:0]      cfg_C,
    input  logic [DIM_WIDTH-1:0]      cfg_C_mlp,
    input  logic [DIM_WIDTH-1:0]      cfg_head_dim,
    input  logic                      state_needs_requant_load,
    input  logic                      phase_requant_pending,
    input  logic [DIM_WIDTH-1:0]      requant_req_row_base,
    input  logic                      requant_read_slot,
    input  logic                      requant_read_active,
    input  logic                      request_accept,
    input  logic [2:0]                request_kind,
    input  logic                      request_requant_slot,
    input  logic                      requant_load_done,
    input  logic                      active_requant_slot,
    input  logic [3:0]                active_phase,
    input  logic [DIM_WIDTH-1:0]      active_requant_row_base,
    output logic                      next_phase_requant_available,
    output logic [DIM_WIDTH-1:0]      requant_request_row_base,
    output logic                      requant_request_slot,
    output logic                      requant_window_mem_req,
    output logic [1:0]                requant_slot_valid,
    output logic [3:0]                requant_slot0_phase,
    output logic [3:0]                requant_slot1_phase,
    output logic [DIM_WIDTH-1:0]      requant_slot0_row_base,
    output logic [DIM_WIDTH-1:0]      requant_slot1_row_base
);

    import controller_core_pkg::*;

    localparam logic [2:0] REQ_RQ = 3'd6;

    logic requant_request_slot_free;
    logic requant_req_slot0_hit;
    logic requant_req_slot1_hit;
    logic requant_req_hit;
    logic requant_req_in_range;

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

    assign next_phase_requant_available = (requant_slot_valid[0] && (requant_slot0_phase == next_state) && (requant_slot0_row_base == '0))
                                        || (requant_slot_valid[1] && (requant_slot1_phase == next_state) && (requant_slot1_row_base == '0));
    assign requant_request_row_base  = phase_requant_pending ? '0 : requant_req_row_base;
    assign requant_request_slot      = requant_slot_for_row_base(requant_request_row_base);
    assign requant_request_slot_free = !requant_read_active || (requant_read_slot != requant_request_slot);
    assign requant_req_slot0_hit     = requant_slot_valid[0] && (requant_slot0_phase == state) && (requant_slot0_row_base == requant_req_row_base);
    assign requant_req_slot1_hit     = requant_slot_valid[1] && (requant_slot1_phase == state) && (requant_slot1_row_base == requant_req_row_base);
    assign requant_req_hit           = requant_req_slot0_hit || requant_req_slot1_hit;
    assign requant_req_in_range      = (requant_req_row_base < requant_rows_out(state));
    assign requant_window_mem_req    = state_needs_requant_load && !phase_change && requant_read_active && requant_req_in_range
                                     && !requant_req_hit && requant_request_slot_free;

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            requant_slot_valid     <= '0;
            requant_slot0_phase    <= P_IDLE;
            requant_slot1_phase    <= P_IDLE;
            requant_slot0_row_base <= '0;
            requant_slot1_row_base <= '0;
        end else begin
            if (next_state == P_IDLE) begin
                requant_slot_valid     <= '0;
                requant_slot0_phase    <= P_IDLE;
                requant_slot1_phase    <= P_IDLE;
                requant_slot0_row_base <= '0;
                requant_slot1_row_base <= '0;
            end

            if (request_accept && (request_kind == REQ_RQ)) begin
                requant_slot_valid[request_requant_slot] <= 1'b0;
            end

            if (requant_load_done) begin
                requant_slot_valid[active_requant_slot] <= 1'b1;
                if (active_requant_slot) begin
                    requant_slot1_phase    <= active_phase;
                    requant_slot1_row_base <= active_requant_row_base;
                end else begin
                    requant_slot0_phase    <= active_phase;
                    requant_slot0_row_base <= active_requant_row_base;
                end
            end
        end
    end

endmodule

module controller_dma_request_arbiter #(
    parameter int DIM_WIDTH = 16
) (
    input  logic                      phase_gelu_req,
    input  logic                      phase_fmib_req,
    input  logic                      phase_writeback_req,
    input  logic                      phase_ln_req,
    input  logic                      phase_requant_pending,
    input  logic                      requant_window_mem_req,
    input  logic                      wt_tile_mem_req,
    input  logic                      phase_bias_pending,
    input  logic                      prefetch_mem_req,
    input  logic [3:0]                fmib_request_phase,
    input  logic [3:0]                next_state,
    input  logic [3:0]                next_ln_dma_phase,
    input  logic [3:0]                state,
    input  logic [DIM_WIDTH-1:0]      requant_request_row_base,
    input  logic                      requant_request_slot,
    input  logic [DIM_WIDTH-1:0]      wt_next_tile_col,
    input  logic                      wt_request_slot,
    input  logic                      state_needs_bias_load,
    input  logic [3:0]                prefetch_ln_dma_phase,
    output logic                      request_valid,
    output logic [2:0]                request_kind,
    output logic [3:0]                request_phase,
    output logic [DIM_WIDTH-1:0]      request_wt_tile_col,
    output logic [DIM_WIDTH-1:0]      request_requant_row_base,
    output logic                      request_wt_slot,
    output logic                      request_requant_slot,
    output logic                      request_wt_needs_bias_chain
);

    import controller_core_pkg::*;

    localparam logic [2:0] REQ_NONE = 3'd0;
    localparam logic [2:0] REQ_FMIB = 3'd1;
    localparam logic [2:0] REQ_WT   = 3'd2;
    localparam logic [2:0] REQ_BIAS = 3'd3;
    localparam logic [2:0] REQ_LN   = 3'd4;
    localparam logic [2:0] REQ_WB   = 3'd5;
    localparam logic [2:0] REQ_RQ   = 3'd6;
    localparam logic [2:0] REQ_GELU = 3'd7;

    always_comb begin
        // Arbitration order is architectural: phase-level setup requests win,
        // then phase-critical window refills, then speculative prefetch.
        request_valid                = 1'b0;
        request_kind                 = REQ_NONE;
        request_phase                = P_IDLE;
        request_wt_tile_col          = '0;
        request_requant_row_base     = '0;
        request_wt_slot              = 1'b0;
        request_requant_slot         = 1'b0;
        request_wt_needs_bias_chain  = 1'b0;

        if (phase_gelu_req) begin
            request_valid = 1'b1;
            request_kind  = REQ_GELU;
            request_phase = fmib_request_phase;
        end else if (phase_fmib_req) begin
            request_valid = 1'b1;
            request_kind  = REQ_FMIB;
            request_phase = fmib_request_phase;
        end else if (phase_writeback_req) begin
            request_valid = 1'b1;
            request_kind  = REQ_WB;
            request_phase = next_state;
        end else if (phase_ln_req) begin
            request_valid = 1'b1;
            request_kind  = REQ_LN;
            request_phase = next_ln_dma_phase;
        end else if (phase_requant_pending) begin
            request_valid            = 1'b1;
            request_kind             = REQ_RQ;
            request_phase            = state;
            request_requant_row_base = '0;
            request_requant_slot     = 1'b0;
        end else if (requant_window_mem_req) begin
            request_valid            = 1'b1;
            request_kind             = REQ_RQ;
            request_phase            = state;
            request_requant_row_base = requant_request_row_base;
            request_requant_slot     = requant_request_slot;
        end else if (wt_tile_mem_req) begin
            request_valid               = 1'b1;
            request_kind                = REQ_WT;
            request_phase               = state;
            request_wt_tile_col         = wt_next_tile_col;
            request_wt_slot             = wt_request_slot;
            request_wt_needs_bias_chain = state_needs_bias_load && (wt_next_tile_col == '0);
        end else if (phase_bias_pending) begin
            request_valid = 1'b1;
            request_kind  = REQ_BIAS;
            request_phase = state;
        end else if (prefetch_mem_req) begin
            request_valid = 1'b1;
            request_kind  = REQ_LN;
            request_phase = prefetch_ln_dma_phase;
        end
    end

endmodule
