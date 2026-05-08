// Main Swin-controller phase machine.
// Owns state progression plus the top-level busy/done run handshake.
module controller_phase_fsm (
    input  logic        clk,
    input  logic        rst_n,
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
    output logic [3:0]  state,
    output logic [3:0]  next_state,
    output logic        phase_change,
    output logic        busy,
    output logic        done
);

    import controller_core_pkg::*;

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
            P_MLP_GEMM1 : if (sa_phase_done && !sa_busy && sa_writeback_done) next_state = P_MLP_GEMM2;
            P_MLP_ACT   : if (nl_phase_done && !nl_busy)                      next_state = P_MLP_GEMM2;
            P_MLP_GEMM2 : if (sa_phase_done && !sa_busy && sa_writeback_done) next_state = P_WRITEBACK;
            P_NORM2     : if (nl_phase_done && !nl_busy)                      next_state = P_WRITEBACK;
            P_WRITEBACK : if (writeback_done)                                 next_state = P_DONE;
            P_DONE      :                                                     next_state = P_IDLE;
            default     :                                                     next_state = P_IDLE;
        endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= P_IDLE;
        end else begin
            state <= next_state;
        end
    end

    assign phase_change = (state != next_state);
    assign busy         = (state != P_IDLE) && (state != P_DONE);
    assign done         = (state == P_DONE);

endmodule