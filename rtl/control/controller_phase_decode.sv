// Combinational decode for the active controller phase.
// Produces SA dimensions, compute modes, and NL pacing controls.
module controller_phase_decode #(
    parameter int DIM_WIDTH = 16
) (
    input  logic [3:0]                state,
    input  logic [DIM_WIDTH-1:0]      cfg_M,
    input  logic [DIM_WIDTH-1:0]      cfg_C,
    input  logic [DIM_WIDTH-1:0]      cfg_C_mlp,
    input  logic [DIM_WIDTH-1:0]      cfg_head_dim_eff,
    input  logic                      cfg_use_relu,
    input  logic                      sa_phase_done,
    input  logic                      sa_res_last,
    input  logic                      sa_busy,
    input  logic                      sa_res_valid,
    input  logic                      nl_busy,
    input  logic                      sm_buf_full,
    input  logic                      nl_in_done,
    input  logic                      pre_attn_ob_fill_active,
    input  logic [1:0]                pre_attn_ob_fill_settle_ctr,
    input  logic                      ln_load_pending,
    output logic                      ctrl_ob_load_valid,
    output logic                      ctrl_nl_valid,
    output logic [DIM_WIDTH-1:0]      ctrl_sa_m,
    output logic [DIM_WIDTH-1:0]      ctrl_sa_n,
    output logic [DIM_WIDTH-1:0]      ctrl_sa_k,
    output logic [1:0]                ctrl_si_mode,
    output logic [1:0]                ctrl_twa_mode,
    output logic [2:0]                ctrl_nl_mode
);

    import controller_core_pkg::*;

    logic sa_direct_active;
        logic sa_post_writeback_active;
    logic s_softmax_direct_active;

    assign sa_direct_active         = is_sa_direct_nl_phase(state);
        assign sa_post_writeback_active = (state == P_V) && sm_buf_full && (sa_phase_done || sa_res_last);
    assign s_softmax_direct_active  = (state == P_S) && sa_res_valid;

    always_comb begin
                ctrl_ob_load_valid = pre_attn_ob_fill_active;
                                ctrl_nl_valid      = (s_softmax_direct_active
                                                                                                         || (((sa_direct_active && sa_res_valid)
                                                                                                             || sa_post_writeback_active
                                                                                                             || is_nl_phase(state))
                                                                                                            && !nl_in_done))
                                                                                                        && !nl_busy
                                                                                                        && !pre_attn_ob_fill_active
                                                                                                        && (pre_attn_ob_fill_settle_ctr == 2'd0)
                                                                                                        && !ln_load_pending;
    end

    always_comb begin
        ctrl_sa_m = cfg_M;
        ctrl_sa_n = cfg_C;
        ctrl_sa_k = cfg_C;

        unique case (state)
            P_S : begin
                ctrl_sa_n = cfg_M;
                ctrl_sa_k = cfg_head_dim_eff;
            end
            P_V : begin
                ctrl_sa_n = cfg_head_dim_eff;
                ctrl_sa_k = cfg_M;
            end
            P_MLP_GEMM1 : begin
                ctrl_sa_n = cfg_C_mlp;
                ctrl_sa_k = cfg_C;
            end
            P_MLP_GEMM2 : begin
                ctrl_sa_n = cfg_C;
                ctrl_sa_k = cfg_C_mlp;
            end
            default : begin
            end
        endcase
    end

    always_comb begin
        ctrl_si_mode  = 2'b00;
        ctrl_twa_mode = 2'b00;
        ctrl_nl_mode  = 3'd0;

        unique case (state)
            P_QKV_Q, P_QKV_K, P_QKV_V : begin
                ctrl_si_mode  = 2'b01;
                ctrl_twa_mode = 2'b01;
            end
            P_S : begin
                ctrl_si_mode  = 2'b10;
                ctrl_nl_mode  = 3'd4;
            end
            P_ATTN_SM : begin
                ctrl_nl_mode  = 3'd4;
            end
            P_V : begin
                ctrl_si_mode  = 2'b10;
                if (!sm_buf_full)
                    ctrl_nl_mode = 3'd4;
            end
            P_PROJ : begin
                ctrl_si_mode  = 2'b01;
                ctrl_twa_mode = 2'b10;
            end
            P_NORM1 : begin
                ctrl_nl_mode  = 3'd1;
            end
            P_MLP_GEMM1 : begin
                ctrl_si_mode  = 2'b01;
                ctrl_twa_mode = 2'b01;
                ctrl_nl_mode  = cfg_use_relu ? 3'd2 : 3'd3;
            end
            P_MLP_GEMM2 : begin
                ctrl_si_mode  = 2'b01;
                ctrl_twa_mode = 2'b11;
            end
            default : begin
            end
        endcase
    end

endmodule