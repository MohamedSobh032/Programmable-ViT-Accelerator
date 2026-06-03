// =============================================================================
// controller_phase_decode
// =============================================================================
// Purely combinational per-phase decode of all datapath control signals.
// Given the current phase_id_t state, the CRF dimensions, and handshake
// status from SA/NL, produces the complete set of SA parameters and NL
// mode/valid controls for processing_core.
//
// Key per-phase overrides from the default GEMM baseline:
//   P_QKV_{Q,K,V}: si_mode=2'b01 (AB_B×WT), bias add, write OB
//   P_S:           si_mode=2'b10 (AB_A×AB_B), n=M, k=head_dim, a_unsigned
//   P_V:           si_mode=2'b10, a_unsigned, read softmax A, write OB, H-layout
//   P_PROJ:        si_mode=2'b01, bias add, write FMIB (residual path)
//   P_NORM1:       NL-only phase - NL valid gated by LN load readiness
//   P_MLP_GEMM1/2: GELU/ReLU epilogue, residual mux, H-layout AB
//   P_WRITEBACK:   no SA (output_enable=0)
//
// ctrl_nl_valid is asserted when both NL is not busy and the SA pipeline has
// produced output (sa_res_valid, sa_res_last) or the LN load is not pending.
//
// Upstream: controller_phase_fsm (state), CRF (cfg_*), SA/NL status signals
// Downstream: processing_core (all ctrl_* signals)
// =============================================================================
// Combinational decode for the active controller phase.
// Produces SA dimensions, compute modes, and NL pacing controls.
module controller_phase_decode #(
    parameter int DIM_WIDTH = 16
) (
    input  controller_core_pkg::phase_id_t state,
    input  logic [DIM_WIDTH-1:0]      cfg_M,
    input  logic [DIM_WIDTH-1:0]      cfg_C,
    input  logic [DIM_WIDTH-1:0]      cfg_C_mlp,
    input  logic [DIM_WIDTH-1:0]      cfg_head_dim_eff,
    input  logic                      cfg_use_relu,
    input  logic                      sa_phase_done,
    input  logic                      sa_res_last,
    input  logic                      sa_res_valid,
    input  logic                      softmax_score_available,
    input  logic                      nl_busy,
    input  logic                      nl_in_done,
    input  logic                      ln_load_pending,
    output logic                      ctrl_nl_valid,
    output logic [DIM_WIDTH-1:0]      ctrl_sa_m,
    output logic [DIM_WIDTH-1:0]      ctrl_sa_n,
    output logic [DIM_WIDTH-1:0]      ctrl_sa_k,
    output logic [1:0]                ctrl_si_mode,
    output logic                      ctrl_twa_add_bias,
    output logic [2:0]                ctrl_nl_mode,
    output logic                      ctrl_pv_read_softmax_a,
    output logic                      ctrl_sa_output_enable,
    output logic                      ctrl_sa_a_unsigned,
    output logic                      ctrl_bias_row_from_sa,
    output logic                      ctrl_ab_wr_use_h_layout,
    output logic                      ctrl_ab_rd_a_use_h_layout,
    output logic                      ctrl_ab_rd_b_use_h_layout,
    output logic                      ctrl_epilogue_post_bias_add,
    output logic [1:0]                ctrl_epilogue_residual_sel,
    output logic                      ctrl_sa_out_write_ob,
    output logic                      ctrl_sa_out_write_fmib
);

    import controller_core_pkg::*;

    logic nl_from_sa_direct_phase;
    logic nl_from_sa_writeback_phase;
    logic nl_from_softmax_phase;

    always_comb begin
        // Defaults describe the common GEMM-style path. Each phase below only
        // overrides the controls that genuinely differ from that baseline.
        nl_from_sa_direct_phase    = 1'b0;
        nl_from_sa_writeback_phase = 1'b0;
        nl_from_softmax_phase      = 1'b0;

        ctrl_sa_m = cfg_M;
        ctrl_sa_n = cfg_C;
        ctrl_sa_k = cfg_C;
        ctrl_si_mode  = 2'b00;
        ctrl_twa_add_bias = 1'b0;
        ctrl_nl_mode  = 3'd0;
        ctrl_pv_read_softmax_a = 1'b0;
        ctrl_sa_output_enable = is_sa_phase(state);
        ctrl_sa_a_unsigned = 1'b0;
        ctrl_bias_row_from_sa = 1'b0;
        ctrl_ab_wr_use_h_layout = 1'b0;
        ctrl_ab_rd_a_use_h_layout = 1'b0;
        ctrl_ab_rd_b_use_h_layout = 1'b0;
        ctrl_epilogue_post_bias_add = 1'b0;
        ctrl_epilogue_residual_sel = 2'b00;
        ctrl_sa_out_write_ob = 1'b0;
        ctrl_sa_out_write_fmib = 1'b0;

        unique case (state)
            P_QKV_Q, P_QKV_K, P_QKV_V : begin
                nl_from_sa_direct_phase = 1'b1;
                ctrl_si_mode  = 2'b01;
                ctrl_twa_add_bias = 1'b1;
                ctrl_sa_out_write_ob = 1'b1;
            end
            P_S : begin
                nl_from_softmax_phase = 1'b1;
                ctrl_sa_n = cfg_M;
                ctrl_sa_k = cfg_head_dim_eff;
                ctrl_si_mode  = 2'b10;
                ctrl_nl_mode  = 3'd4;
                ctrl_bias_row_from_sa = 1'b1;
                ctrl_epilogue_post_bias_add = 1'b1;
                ctrl_sa_out_write_ob = 1'b1;
            end
            P_V : begin
                nl_from_sa_writeback_phase = 1'b1;
                ctrl_sa_n = cfg_head_dim_eff;
                ctrl_sa_k = cfg_M;
                ctrl_si_mode  = 2'b10;
                ctrl_pv_read_softmax_a = 1'b1;
                ctrl_sa_a_unsigned = 1'b1;
                ctrl_sa_out_write_ob = 1'b1;
            end
            P_PROJ : begin
                ctrl_si_mode  = 2'b01;
                ctrl_twa_add_bias = 1'b1;
                ctrl_epilogue_residual_sel = 2'b01;
                ctrl_sa_out_write_fmib = 1'b1;
            end
            P_NORM1 : begin
                ctrl_nl_mode  = 3'd1;
            end
            P_MLP_GEMM1 : begin
                nl_from_sa_direct_phase = 1'b1;
                ctrl_sa_n = cfg_C_mlp;
                ctrl_sa_k = cfg_C;
                ctrl_si_mode  = 2'b01;
                ctrl_twa_add_bias = 1'b1;
                ctrl_nl_mode  = cfg_use_relu ? 3'd2 : 3'd3;
                ctrl_ab_wr_use_h_layout = 1'b1;
            end
            P_MLP_GEMM2 : begin
                nl_from_sa_direct_phase = 1'b1;
                ctrl_sa_n = cfg_C;
                ctrl_sa_k = cfg_C_mlp;
                ctrl_si_mode  = 2'b01;
                ctrl_twa_add_bias = 1'b1;
                ctrl_ab_rd_a_use_h_layout = 1'b1;
                ctrl_ab_rd_b_use_h_layout = 1'b1;
                ctrl_epilogue_residual_sel = 2'b10;
                ctrl_sa_out_write_ob = 1'b1;
            end
            default : begin
            end
        endcase
    end

    // NL issue is allowed only when the current phase has made source data
    // architecturally visible and the downstream LN/softmax machinery is ready.
    assign nl_input_source_active = (nl_from_softmax_phase && softmax_score_available)
                                  || (nl_from_sa_direct_phase && sa_res_valid)
                                  || (nl_from_sa_writeback_phase && (sa_phase_done || sa_res_last))
                                  || is_nl_phase(state);
    assign ctrl_nl_valid          = nl_input_source_active && !nl_in_done && !ln_load_pending && !nl_busy;

endmodule
