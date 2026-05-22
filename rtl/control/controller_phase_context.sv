// Sequential phase bookkeeping for the controller.
// Tracks SA completion, head iteration, norm-stage selection, LN gating, and entry pulses.
module controller_phase_context #(
    parameter int DIM_WIDTH = 16
) (
    input  logic                      clk,
    input  logic                      rst_n,
    input  logic                      soft_reset,
    input  logic [3:0]                state,
    input  logic [3:0]                next_state,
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
    input  logic                      pre_attn_ob_fill_last,
    output logic                      sa_phase_done,
    output logic [DIM_WIDTH-1:0]      active_head_id,
    output logic [DIM_WIDTH-1:0]      active_head_col,
    output logic                      norm_stage_is_mlp,
    output logic                      pre_attn_ob_fill_active,
    output logic [1:0]                pre_attn_ob_fill_settle_ctr,
    output logic                      ln_load_pending,
    output logic                      ctrl_sa_start,
    output logic                      ctrl_am_start_mat
);

    import controller_core_pkg::*;

    logic entering_loaded_wt_phase;
    logic entering_loaded_bias_phase;
    logic current_wt_load_done;
    logic current_bias_load_done;
    logic [3:0] entering_ln_phase;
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

    assign next_is_sa_phase         = is_sa_phase(next_state);
    assign next_needs_wt_load       = needs_wt_load(next_state);
    assign next_needs_bias_load     = needs_bias_load(next_state);
    assign next_needs_ln_load       = needs_ln_load(next_state);
    assign next_needs_requant_load  = needs_requant_load(next_state);
    assign state_needs_wt_load      = needs_wt_load(state);
    assign state_needs_bias_load    = needs_bias_load(state);
    assign state_needs_requant_load = needs_requant_load(state);
    assign entering_sa_phase        = phase_change && next_is_sa_phase;
    assign entering_wt_phase        = phase_change && next_needs_wt_load;
    assign entering_bias_only_phase = phase_change && next_needs_bias_load && !next_needs_wt_load;
    assign entering_ln_load_phase   = phase_change && next_needs_ln_load;
    assign entering_norm1_from_fmib = phase_change && (state == P_FMIB_LOAD) && (next_state == P_NORM1);
    assign entering_norm1_from_proj = phase_change && (state == P_PROJ) && (next_state == P_NORM1);
    assign leaving_to_idle          = phase_change && (next_state == P_IDLE);
    assign reset_head_tracking      = phase_change
                                    && (((state == P_NORM1) && (next_state == P_QKV_Q))
                                    || ((state == P_QKV_V) && (next_state == P_S))
                                    || (next_state == P_IDLE));
    assign advance_head_tracking    = phase_change && (state == P_V) && (next_state == P_S);
    assign entering_loaded_wt_phase = entering_wt_phase
                                    && wt_load_done
                                    && (wt_load_done_phase == next_state);
    assign entering_loaded_bias_phase = entering_bias_only_phase
                                      && bias_load_done
                                      && (bias_load_done_phase == next_state);
    assign current_wt_load_done     = wt_load_done && state_needs_wt_load;
    assign current_bias_load_done   = bias_load_done && state_needs_bias_load && !state_needs_wt_load;
    assign entering_ln_phase        = entering_norm1_from_proj ? P_NORM2 : P_NORM1;
    assign entering_loaded_ln_phase = entering_ln_load_phase
                                    && ((prefetched_ln_phase == entering_ln_phase)
                                    || (ln_load_done && (ln_load_done_phase == entering_ln_phase)));
    assign next_phase_requant_ready = !next_needs_requant_load
                                    || (requant_slot_valid[0] && (requant_slot0_phase == next_state)
                                    && (requant_slot0_row_base == '0))
                                    || (requant_slot_valid[1] && (requant_slot1_phase == next_state)
                                    && (requant_slot1_row_base == '0))
                                    || (requant_load_done && (requant_load_done_phase == next_state)
                                    && (requant_load_done_row_base == '0));
    assign current_requant_load_done = requant_load_done && state_needs_requant_load
                                     && (requant_load_done_row_base == '0);
    assign current_phase_requant_ready = !state_needs_requant_load
                                      || (requant_slot_valid[0] && (requant_slot0_phase == state)
                                      && (requant_slot0_row_base == '0))
                                      || (requant_slot_valid[1] && (requant_slot1_phase == state)
                                      && (requant_slot1_row_base == '0))
                                      || current_requant_load_done;
    assign next_phase_wt_ready   = !next_needs_wt_load || entering_loaded_wt_phase;
    assign next_phase_bias_ready = (!next_needs_bias_load || next_needs_wt_load) || entering_loaded_bias_phase;
    assign current_phase_wt_ready   = !state_needs_wt_load || current_wt_load_done;
    assign current_phase_bias_ready = (!state_needs_bias_load || state_needs_wt_load) || current_bias_load_done;
    assign next_phase_launch_ready  = entering_sa_phase
                                    && next_phase_wt_ready
                                    && next_phase_bias_ready
                                    && next_phase_requant_ready;
    assign current_phase_ready_after_wt      = current_wt_load_done && current_phase_bias_ready && current_phase_requant_ready;
    assign current_phase_ready_after_bias    = current_bias_load_done && current_phase_wt_ready && current_phase_requant_ready;
    assign current_phase_ready_after_requant = current_requant_load_done && current_phase_wt_ready && current_phase_bias_ready;
    assign ctrl_sa_start            = next_phase_launch_ready
                                    || current_phase_ready_after_wt
                                    || current_phase_ready_after_bias
                                    || current_phase_ready_after_requant;
    assign ctrl_am_start_mat        = phase_change && (next_state == P_S);

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            sa_phase_done <= 1'b0;
        end else if (phase_change) begin
            sa_phase_done <= 1'b0;
        end else if (sa_res_last) begin
            sa_phase_done <= 1'b1;
        end
    end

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

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            norm_stage_is_mlp <= 1'b0;
        end else if (entering_norm1_from_fmib || leaving_to_idle) begin
            norm_stage_is_mlp <= 1'b0;
        end else if (entering_norm1_from_proj) begin
            norm_stage_is_mlp <= 1'b1;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            pre_attn_ob_fill_active <= 1'b0;
        end else if (entering_norm1_from_fmib) begin
            pre_attn_ob_fill_active <= 1'b1;
        end else if (pre_attn_ob_fill_last || phase_change) begin
            pre_attn_ob_fill_active <= 1'b0;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            pre_attn_ob_fill_settle_ctr <= '0;
        end else if (pre_attn_ob_fill_last) begin
            pre_attn_ob_fill_settle_ctr <= 2'd2;
        end else if (pre_attn_ob_fill_settle_ctr != 2'd0) begin
            pre_attn_ob_fill_settle_ctr <= pre_attn_ob_fill_settle_ctr - 2'd1;
        end
    end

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