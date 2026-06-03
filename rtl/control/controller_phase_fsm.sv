// =============================================================================
// controller_phase_fsm
// =============================================================================
// Phase state machine for a complete Swin Transformer block execution.
// Owns the state register and next-state combinational logic.
//
// Phase sequence:
//   P_IDLE --> P_FMIB_LOAD --> P_NORM1 --> P_QKV_Q --> P_QKV_K --> P_QKV_V
//         --> [P_S --> P_V] × num_heads --> P_PROJ --> P_NORM1 (NORM2)
//         --> P_MLP_GEMM1 --> P_MLP_GEMM2 --> P_WRITEBACK --> P_DONE --> P_IDLE
//
// Advancement conditions per phase:
//   SA phases      : sa_phase_done && !sa_busy
//   SA+WB phases   : sa_phase_advance && sa_writeback_done
//   NL phases      : nl_phase_done && !nl_busy
//   P_FMIB_LOAD    : fmib_load_done (DMA complete)
//   P_WRITEBACK    : writeback_done
//   P_V loop exit  : last_head (all heads processed)
//
// phase_change is a 1-cycle combinational pulse whenever state transitions.
// nl_tracker_phase_clear resets NL row/col counters on phase exit for
// phases whose NL beat sequence must restart on the next entry.
//
// Upstream: controller_core (aggregates sub-module done signals)
// Downstream: controller_phase_context (state, phase_change), nl_tracker (phase_clear)
// =============================================================================
// Main Swin-controller phase machine.
// Owns state progression plus the top-level busy/done run handshake.
module controller_phase_fsm (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        soft_reset,
    input  logic        start,
    input  logic        sa_busy,
    input  logic        nl_busy,
    input  logic        fmib_load_done,
    input  logic        sa_phase_done,
    input  logic        sa_writeback_done,
    input  logic        nl_phase_done,
    input  logic        last_head,
    input  logic        norm_stage_is_mlp,
    input  logic        writeback_done,
    output controller_core_pkg::phase_id_t state,
    output controller_core_pkg::phase_id_t next_state,
    output logic        phase_change,
    output logic        nl_tracker_phase_clear,
    output logic        busy,
    output logic        done
);

    import controller_core_pkg::*;

    logic sa_phase_advance;
    logic sa_wb_phase_advance;
    logic nl_phase_advance;

    // Keep advancement terms combinational so phase exit, tracker clear, and
    // downstream launch pulses all line up with the same completion cycle.
    assign sa_phase_advance    = sa_phase_done && !sa_busy;
    assign sa_wb_phase_advance = sa_phase_advance && sa_writeback_done;
    assign nl_phase_advance    = nl_phase_done && !nl_busy;

    always_comb begin
        next_state = state;

        unique case (state)
            P_IDLE      : if (start)                next_state = P_FMIB_LOAD;
            P_FMIB_LOAD : if (fmib_load_done)       next_state = P_NORM1;
            P_QKV_Q     : if (sa_wb_phase_advance)  next_state = P_QKV_K;
            P_QKV_K     : if (sa_wb_phase_advance)  next_state = P_QKV_V;
            P_QKV_V     : if (sa_wb_phase_advance)  next_state = P_S;
            P_S         : if (sa_wb_phase_advance)  next_state = P_V;
            P_V         : if (sa_wb_phase_advance)  next_state = last_head ? P_PROJ : P_S;
            P_PROJ      : if (sa_phase_advance)     next_state = P_NORM1;
            P_NORM1     : if (nl_phase_advance)     next_state = norm_stage_is_mlp ? P_MLP_GEMM1 : P_QKV_Q;
            P_MLP_GEMM1 : if (sa_wb_phase_advance)  next_state = P_MLP_GEMM2;
            P_MLP_GEMM2 : if (sa_wb_phase_advance)  next_state = P_WRITEBACK;
            P_WRITEBACK : if (writeback_done)       next_state = P_DONE;
            P_DONE      :                           next_state = P_IDLE;
            default     :                           next_state = P_IDLE;
        endcase
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            state <= P_IDLE;
        end else begin
            state <= next_state;
        end
    end

    assign phase_change = (state != next_state);
    assign nl_tracker_phase_clear = phase_change && clears_nl_tracker_on_exit(state);
    assign busy         = (state != P_IDLE) && (state != P_DONE);
    assign done         = (state == P_DONE);

endmodule