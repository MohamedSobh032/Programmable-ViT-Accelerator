// =============================================================================
// controller_phase_context
// =============================================================================
// Sequential phase bookkeeping module.  Generates the latency-critical SA
// start pulse and manages head tracking, norm-stage routing, and the
// readiness checks for all preloaded resources (WT/bias/LN/requant).
//
// Key responsibilities:
//   SA start pulse (ctrl_sa_start):
//     Pulses on the clock edge when the controller enters an SA phase AND
//     all required preloads (WT, bias, requant) are already done.
//     Separate readiness checks distinguish: entering from WT load vs idle,
//     entering from a prior phase where the load overlapped.
//
//   Head iteration (active_head_id, active_head_col):
//     On each P_V --> P_S backward edge, increments the head counter by 1.
//     active_head_col = active_head_id × cfg_head_dim_eff.
//     Resets to 0 on phase_change into P_QKV_Q.
//
//   Norm-stage routing (norm_stage_is_mlp):
//     Tracks whether the current P_NORM1 entry came from P_PROJ (--> MLP path)
//     or from P_QKV_V (--> attention path). Used by phase_fsm to fork after NORM1.
//
//   LN load gating (ln_load_pending):
//     Asserted after the LN DMA starts; cleared when ln_load_done is received
//     for the correct phase. Prevents ctrl_nl_valid from firing prematurely.
//
//   SA softmax/attention mat start (ctrl_am_start_mat):
//     One-cycle pulse to softmax_chunked_engine when P_S begins and the
//     softmax window is not yet busy.
//
// Upstream: controller_phase_fsm (state, next_state, phase_change),
//           controller_dma_sequencer (done signals per resource)
// Downstream: controller_phase_fsm (sa_phase_done), processing_core (ctrl_sa_start)
// =============================================================================
// Sequential phase bookkeeping for the controller.
// Tracks SA completion, head iteration, norm-stage selection, LN gating, and
// the latency-sensitive entry pulses consumed by the datapath.
module controller_phase_context #(
    parameter int DIM_WIDTH = 16
) (
    input  logic                      clk,
    input  logic                      rst_n,
    input  logic                      soft_reset,
    input  controller_core_pkg::phase_id_t state,
    input  controller_core_pkg::phase_id_t next_state,
    input  logic                      phase_change,
    input  logic                      sa_res_last,
    input  logic                      wt_load_done,
    input  logic [3:0]                wt_load_done_phase,
    input  logic                      bias_load_done,
    input  logic [3:0]                bias_load_done_phase,
    input  logic                      ln_load_done,
    input  logic [3:0]                ln_load_done_phase,
    input  logic                      requant_load_done,
    input  logic [3:0]                requant_load_done_phase,
    input  logic [DIM_WIDTH-1:0]      requant_load_done_row_base,
    input  logic [1:0]                requant_slot_valid,
    input  logic [3:0]                requant_slot0_phase,
    input  logic [3:0]                requant_slot1_phase,
    input  logic [DIM_WIDTH-1:0]      requant_slot0_row_base,
    input  logic [DIM_WIDTH-1:0]      requant_slot1_row_base,
    input  logic [3:0]                prefetched_ln_phase,
    input  logic [DIM_WIDTH-1:0]      cfg_head_dim_eff,
    output logic                      sa_phase_done,
    output logic [DIM_WIDTH-1:0]      active_head_id,
    output logic [DIM_WIDTH-1:0]      active_head_col,
    output logic                      norm_stage_is_mlp,
    output logic                      ln_load_pending,
    output logic                      ctrl_sa_start,
    output logic                      ctrl_am_start_mat
);

    import controller_core_pkg::*;

    logic entering_loaded_wt_phase;
    logic entering_loaded_bias_phase;
    logic current_wt_load_done;
    logic current_bias_load_done;
    phase_id_t entering_ln_phase;
    logic entering_loaded_ln_phase;
    logic entering_sa_phase;
    logic entering_wt_phase;
    logic entering_bias_only_phase;
    logic entering_ln_load_phase;
    logic entering_norm1_from_fmib;
    logic entering_norm1_from_proj;
    logic leaving_to_idle;
    logic reset_head_tracking;
    logic advance_head_tracking;
    logic current_requant_load_done;
    logic next_is_sa_phase;
    logic next_needs_wt_load;
    logic next_needs_bias_load;
    logic next_needs_ln_load;
    logic next_needs_requant_load;
    logic state_needs_wt_load;
    logic state_needs_bias_load;
    logic state_needs_requant_load;
    logic next_phase_requant_ready;
    logic current_phase_requant_ready;
    logic next_phase_wt_ready;
    logic next_phase_bias_ready;
    logic current_phase_wt_ready;
    logic current_phase_bias_ready;
    logic next_phase_launch_ready;
    logic current_phase_ready_after_wt;
    logic current_phase_ready_after_bias;
    logic current_phase_ready_after_requant;

    // Classify the upcoming phase once so the launch contract reads as named
    // scheduler predicates instead of a flat wall of special cases.
    assign next_is_sa_phase            = is_sa_phase(next_state);           // Requires matmul
    assign next_needs_wt_load          = needs_wt_load(next_state);     // Requires weight preloads to start SA
    assign next_needs_bias_load        = needs_bias_load(next_state);   // Requires bias preloads to start SA
    assign next_needs_ln_load          = needs_ln_load(next_state);     // Requires LN preloads
    assign next_needs_requant_load     = needs_requant_load(next_state);    // requires requant
    assign state_needs_wt_load         = needs_wt_load(state);  // this state needs weight loads
    assign state_needs_bias_load       = needs_bias_load(state);        // thisu state needs bias loads
    assign state_needs_requant_load    = needs_requant_load(state);     // this state needs requant loads
    // only if there is a fsm switch
    assign entering_sa_phase           = phase_change && next_is_sa_phase;
    assign entering_wt_phase           = phase_change && next_needs_wt_load;
    assign entering_bias_only_phase    = phase_change && next_needs_bias_load && !next_needs_wt_load;
    assign entering_ln_load_phase      = phase_change && next_needs_ln_load;
    assign entering_norm1_from_fmib    = phase_change && (next_state == P_NORM1) && (state == P_FMIB_LOAD);
    assign entering_norm1_from_proj    = phase_change && (next_state == P_NORM1) && (state == P_PROJ);
    assign leaving_to_idle             = phase_change && (next_state == P_IDLE);
    assign reset_head_tracking         = phase_change && (((state == P_NORM1) && (next_state == P_QKV_Q)) || ((state == P_QKV_V) && (next_state == P_S)) || (next_state == P_IDLE));
    assign advance_head_tracking       = phase_change && (state == P_V) && (next_state == P_S);

    // weights/bias/ln/requant loaded and we are entering the phase
    assign entering_loaded_wt_phase    = entering_wt_phase && wt_load_done && (wt_load_done_phase == next_state);
    assign entering_loaded_bias_phase  = entering_bias_only_phase && bias_load_done && (bias_load_done_phase == next_state);
    assign current_wt_load_done        = wt_load_done && state_needs_wt_load;
    assign current_bias_load_done      = bias_load_done && state_needs_bias_load && !state_needs_wt_load;
    assign entering_ln_phase           = resolve_ln_dma_phase(state, next_state);
    assign entering_loaded_ln_phase    = entering_ln_load_phase && ((prefetched_ln_phase == entering_ln_phase)
                                       || (ln_load_done && (ln_load_done_phase == entering_ln_phase)));
    assign next_phase_requant_ready    = !next_needs_requant_load || (requant_slot_valid[0] && (requant_slot0_phase == next_state)
                                       && (requant_slot0_row_base == '0)) || (requant_slot_valid[1] && (requant_slot1_phase == next_state)
                                       && (requant_slot1_row_base == '0)) || (requant_load_done && (requant_load_done_phase == next_state)
                                       && (requant_load_done_row_base == '0));
    assign current_requant_load_done   = requant_load_done && state_needs_requant_load && (requant_load_done_row_base == '0);
    assign current_phase_requant_ready = !state_needs_requant_load || (requant_slot_valid[0] && (requant_slot0_phase == state)
                                       && (requant_slot0_row_base == '0)) || (requant_slot_valid[1] && (requant_slot1_phase == state)
                                       && (requant_slot1_row_base == '0)) || current_requant_load_done;
    assign next_phase_wt_ready         = !next_needs_wt_load || entering_loaded_wt_phase;
    assign next_phase_bias_ready       = (!next_needs_bias_load || next_needs_wt_load) || entering_loaded_bias_phase;
    assign current_phase_wt_ready      = !state_needs_wt_load || current_wt_load_done;
    assign current_phase_bias_ready    = (!state_needs_bias_load || state_needs_wt_load) || current_bias_load_done;

    // SA start is intentionally a pure readiness pulse. The array must launch
    // in the same cycle that the final prerequisite DMA beat becomes visible.
    assign next_phase_launch_ready           = entering_sa_phase && next_phase_wt_ready && next_phase_bias_ready && next_phase_requant_ready;
    assign current_phase_ready_after_wt      = current_wt_load_done && current_phase_bias_ready && current_phase_requant_ready;
    assign current_phase_ready_after_bias    = current_bias_load_done && current_phase_wt_ready && current_phase_requant_ready;
    assign current_phase_ready_after_requant = current_requant_load_done && current_phase_wt_ready && current_phase_bias_ready;
    assign ctrl_sa_start                     = next_phase_launch_ready || current_phase_ready_after_wt || current_phase_ready_after_bias || current_phase_ready_after_requant;

    // Softmax consumes its configuration at phase entry, before any score beat
    // can arrive, so keep this as a single-cycle phase-entry pulse.
    assign ctrl_am_start_mat = phase_change && (next_state == P_S);

    // `sa_phase_done` remembers that the current SA phase has emitted its last
    // result beat; the phase FSM then combines it with downstream drain status.
    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            sa_phase_done <= 1'b0;
        end else if (phase_change) begin
            sa_phase_done <= 1'b0;
        end else if (sa_res_last) begin
            sa_phase_done <= 1'b1;
        end
    end

    // Attention reuses the same Q/K/V/S/V schedule for each head, so the head
    // cursor resets at the start of the loop and advances only on V->S wraps.
    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            active_head_id  <= '0;
            active_head_col <= '0;
        end else if (reset_head_tracking) begin
            active_head_id  <= '0;
            active_head_col <= '0;
        end else if (advance_head_tracking) begin
            active_head_id  <= active_head_id + DIM_WIDTH'(1);
            active_head_col <= active_head_col + cfg_head_dim_eff;
        end
    end

    // `norm_stage_is_mlp` distinguishes the pre-attention LN from the
    // post-PROJ LN without adding a separate top-level phase state.
    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            norm_stage_is_mlp <= 1'b0;
        end else if (entering_norm1_from_fmib || leaving_to_idle) begin
            norm_stage_is_mlp <= 1'b0;
        end else if (entering_norm1_from_proj) begin
            norm_stage_is_mlp <= 1'b1;
        end
    end

    // LN issue gating stays sticky from phase entry until the matching load is
    // already resident or completes for the requested LN context.
    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            ln_load_pending <= 1'b0;
        end else if (entering_ln_load_phase) begin
            ln_load_pending <= !entering_loaded_ln_phase;
        end else if (ln_load_done) begin
            ln_load_pending <= 1'b0;
        end
    end

endmodule
