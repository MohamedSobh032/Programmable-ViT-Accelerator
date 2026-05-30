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

    controller_phase_static_decode #(
        .DIM_WIDTH (DIM_WIDTH)
    ) u_static_decode (
        .state                         (state),
        .cfg_M                         (cfg_M),
        .cfg_C                         (cfg_C),
        .cfg_C_mlp                     (cfg_C_mlp),
        .cfg_head_dim_eff              (cfg_head_dim_eff),
        .cfg_use_relu                  (cfg_use_relu),
        .ctrl_sa_m                     (ctrl_sa_m),
        .ctrl_sa_n                     (ctrl_sa_n),
        .ctrl_sa_k                     (ctrl_sa_k),
        .ctrl_si_mode                  (ctrl_si_mode),
        .ctrl_twa_add_bias             (ctrl_twa_add_bias),
        .ctrl_nl_mode                  (ctrl_nl_mode),
        .ctrl_pv_read_softmax_a        (ctrl_pv_read_softmax_a),
        .ctrl_sa_output_enable         (ctrl_sa_output_enable),
        .ctrl_sa_a_unsigned            (ctrl_sa_a_unsigned),
        .ctrl_bias_row_from_sa         (ctrl_bias_row_from_sa),
        .ctrl_ab_wr_use_h_layout       (ctrl_ab_wr_use_h_layout),
        .ctrl_ab_rd_a_use_h_layout     (ctrl_ab_rd_a_use_h_layout),
        .ctrl_ab_rd_b_use_h_layout     (ctrl_ab_rd_b_use_h_layout),
        .ctrl_epilogue_post_bias_add   (ctrl_epilogue_post_bias_add),
        .ctrl_epilogue_residual_sel    (ctrl_epilogue_residual_sel),
        .ctrl_sa_out_write_ob          (ctrl_sa_out_write_ob),
        .ctrl_sa_out_write_fmib        (ctrl_sa_out_write_fmib),
        .nl_from_sa_direct_phase       (nl_from_sa_direct_phase),
        .nl_from_sa_writeback_phase    (nl_from_sa_writeback_phase),
        .nl_from_softmax_phase         (nl_from_softmax_phase)
    );

    controller_nl_issue_gate u_nl_issue_gate (
        .state                         (state),
        .nl_from_sa_direct_phase       (nl_from_sa_direct_phase),
        .nl_from_sa_writeback_phase    (nl_from_sa_writeback_phase),
        .nl_from_softmax_phase         (nl_from_softmax_phase),
        .sa_phase_done                 (sa_phase_done),
        .sa_res_last                   (sa_res_last),
        .sa_res_valid                  (sa_res_valid),
        .softmax_score_available       (softmax_score_available),
        .nl_busy                       (nl_busy),
        .nl_in_done                    (nl_in_done),
        .ln_load_pending               (ln_load_pending),
        .ctrl_nl_valid                 (ctrl_nl_valid)
    );

endmodule

module controller_phase_static_decode #(
    parameter int DIM_WIDTH = 16
) (
    input  logic [3:0]                state,
    input  logic [DIM_WIDTH-1:0]      cfg_M,
    input  logic [DIM_WIDTH-1:0]      cfg_C,
    input  logic [DIM_WIDTH-1:0]      cfg_C_mlp,
    input  logic [DIM_WIDTH-1:0]      cfg_head_dim_eff,
    input  logic                      cfg_use_relu,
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
    output logic                      ctrl_sa_out_write_fmib,
    output logic                      nl_from_sa_direct_phase,
    output logic                      nl_from_sa_writeback_phase,
    output logic                      nl_from_softmax_phase
);

    import controller_core_pkg::*;

    always_comb begin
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

endmodule

module controller_nl_issue_gate (
    input  logic [3:0] state,
    input  logic       nl_from_sa_direct_phase,
    input  logic       nl_from_sa_writeback_phase,
    input  logic       nl_from_softmax_phase,
    input  logic       sa_phase_done,
    input  logic       sa_res_last,
    input  logic       sa_res_valid,
    input  logic       softmax_score_available,
    input  logic       nl_busy,
    input  logic       nl_in_done,
    input  logic       ln_load_pending,
    output logic       ctrl_nl_valid
);

    import controller_core_pkg::*;

    logic nl_input_source_active;
    logic nl_input_path_ready;

    assign nl_input_source_active = (nl_from_softmax_phase && softmax_score_available)
                                  || (nl_from_sa_direct_phase && sa_res_valid)
                                  || (nl_from_sa_writeback_phase && (sa_phase_done || sa_res_last))
                                  || is_nl_phase(state);
    assign nl_input_path_ready    = !ln_load_pending;

    always_comb begin
        ctrl_nl_valid = nl_input_source_active && !nl_in_done && nl_input_path_ready && !nl_busy;
    end

endmodule