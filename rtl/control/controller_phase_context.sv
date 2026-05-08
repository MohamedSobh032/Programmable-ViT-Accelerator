// Sequential phase bookkeeping for the controller.
// Tracks SA completion, head iteration, norm-stage selection, LN gating, and entry pulses.
module controller_phase_context #(
    parameter int DIM_WIDTH = 16
) (
    input  logic                      clk,
    input  logic                      rst_n,
    input  logic [3:0]                state,
    input  logic [3:0]                next_state,
    input  logic                      phase_change,
    input  logic                      sa_res_last,
    input  logic                      wt_load_done,
    input  logic [3:0]                wt_load_done_phase,
    input  logic                      prefetched_wt_ready,
    input  logic [3:0]                prefetched_wt_phase,
    input  logic                      ln_load_done,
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
    logic current_wt_load_done;

    assign entering_loaded_wt_phase = phase_change
                                    && needs_wt_load(next_state)
                                    && ((prefetched_wt_ready && (prefetched_wt_phase == next_state))
                                     || (wt_load_done && (wt_load_done_phase == next_state)));
    assign current_wt_load_done    = wt_load_done && needs_wt_load(state);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sa_phase_done <= 1'b0;
        end else if (phase_change) begin
            sa_phase_done <= 1'b0;
        end else if (sa_res_last) begin
            sa_phase_done <= 1'b1;
        end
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
            end else if (state == P_PROJ && next_state == P_NORM1) begin
                norm_stage_is_mlp <= 1'b1;
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pre_attn_ob_fill_active <= 1'b0;
        end else if (state == P_FMIB_LOAD && next_state == P_NORM1) begin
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

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ctrl_sa_start <= 1'b0;
        end else begin
            ctrl_sa_start <= (phase_change && is_sa_phase(next_state)
                           && (!needs_wt_load(next_state) || entering_loaded_wt_phase))
                          || current_wt_load_done;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ctrl_am_start_mat <= 1'b0;
        end else begin
            ctrl_am_start_mat <= phase_change && (next_state == P_ATTN_SM);
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ln_load_pending <= 1'b0;
        end else if (phase_change && needs_ln_load(next_state)) begin
            ln_load_pending <= 1'b1;
        end else if (ln_load_done) begin
            ln_load_pending <= 1'b0;
        end
    end

endmodule