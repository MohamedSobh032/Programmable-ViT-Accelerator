module agu_core #(
    parameter int FMIB_ADDR_W,
    parameter int WT_ADDR_W,
    parameter int BIAS_ADDR_W,
    parameter int OB_ADDR_W,
    parameter int AB_ADDR_W,

    parameter int DIM_WIDTH      = 16,
    parameter int SA_DIM         = 16,

    // ---- Memory map ---- //
    // Feature Map Input Buffer : holds the original input X
    parameter int FMIB_X_BASE    = 0,

    // Weights Buffer banks (only one weight matrix resides in the buffer at a time)
    parameter int WT_Q_BASE      = 0,
    parameter int WT_K_BASE      = 0,
    parameter int WT_V_BASE      = 0,
    parameter int WT_O_BASE      = 0,
    parameter int WT_M1_BASE     = 0,
    parameter int WT_M2_BASE     = 0,

    // Bias Buffer banks
    parameter int BIAS_Q_BASE    = 0,
    parameter int BIAS_K_BASE    = 1,
    parameter int BIAS_V_BASE    = 2,
    parameter int BIAS_M1_BASE   = 3,
    parameter int BIAS_M2_BASE   = 7,

    // Output Buffer slots
    parameter int OB_BASE        = 0,
    parameter int OB_ATTN_BASE   = 0,

    // Activation Buffer slots
    parameter int AB_Q_BASE      = 0,
    parameter int AB_K_BASE      = 49,
    parameter int AB_V_BASE      = 98,
    parameter int AB_S_BASE      = 147,    // softmax scores
    parameter int AB_Z_BASE      = 196,    // attention V output
    parameter int AB_N1_BASE     = 245,    // post-norm 1
    parameter int AB_H_BASE      = 294,    // MLP hidden
    parameter int AB_OUT_BASE    = 678     // post-norm 2 (final block output)
) (
    input  logic                       clk,
    input  logic                       rst_n,

    // Phase id (mirrors controller_core encoding)
    input  logic [3:0]                 phase_id,
    input  logic [3:0]                 mem_target_phase,
    input  logic [DIM_WIDTH-1:0]       active_head_col,
    input  logic                       norm_stage_is_mlp,

    // NL row/col addresses sourced from controller_core. Element units;
    // column counters are multiples of SA_DIM. The AGU is a pure
    // base-address ROM and forwards these straight through to OB-read /
    // AB-write outputs.
    input  logic [DIM_WIDTH-1:0]       nl_in_row,
    input  logic [DIM_WIDTH-1:0]       nl_in_col,
    input  logic [DIM_WIDTH-1:0]       nl_out_row,
    input  logic [DIM_WIDTH-1:0]       nl_out_col,

    // Configuration : matrix dimensions for the current execution
    input  logic [DIM_WIDTH-1:0]       cfg_M,
    input  logic [DIM_WIDTH-1:0]       cfg_C,
    input  logic [DIM_WIDTH-1:0]       cfg_C_mlp,

    // ---- Outputs to processing_core ---- //
    output logic [FMIB_ADDR_W-1:0]     agu_rd_fmib_base,
    output logic [FMIB_ADDR_W-1:0]     agu_rd_fmib_resid_base,
    output logic                       agu_rd_fmib_mode,
    output logic                       agu_rd_fmib_resid_mode,
    output logic [WT_ADDR_W-1:0]       agu_rd_wt_base,
    output logic                       agu_rd_wt_mode,
    output logic [BIAS_ADDR_W-1:0]     agu_rd_bias_base,
    output logic [BIAS_ADDR_W-1:0]     agu_rd_bias_row_addr,
    output logic                       agu_rd_bias_mode,

    output logic [OB_ADDR_W-1:0]       agu_wr_ob_base,
    output logic [OB_ADDR_W-1:0]       agu_rd_ob_base_addr,
    output logic [OB_ADDR_W-1:0]       agu_rd_ob_base_addr_b,
    output logic [OB_ADDR_W-1:0]       agu_rd_ob_row_addr,
    output logic [OB_ADDR_W-1:0]       agu_rd_ob_col_addr,
    output logic                       agu_rd_ob_mode,

    output logic [AB_ADDR_W-1:0]       agu_wr_ab_base,
    output logic [AB_ADDR_W-1:0]       agu_wr_ab_row,
    output logic [AB_ADDR_W-1:0]       agu_wr_ab_col,

    output logic [AB_ADDR_W-1:0]       agu_rd_ab_base_a,
    output logic [AB_ADDR_W-1:0]       agu_rd_ab_base_b,
    output logic [AB_ADDR_W-1:0]       agu_rd_ab_a_col_offset,
    output logic [AB_ADDR_W-1:0]       agu_rd_ab_b_col_offset,
    output logic                       agu_rd_ab_b_transpose,
    output logic                       agu_rd_ab_mode_a,
    output logic                       agu_rd_ab_mode_b,

    // ---- Write base addresses (DMA destination) ----
    // Driven by phase_id so the DMA engine writes into the correct buffer slot.
    output logic [WT_ADDR_W-1:0]       agu_wr_wt_base,
    output logic [BIAS_ADDR_W-1:0]     agu_wr_bias_base,
    // FMIB write base : always the single X slot.
    output logic [FMIB_ADDR_W-1:0]     agu_wr_fmib_base,
    // AB read base for host readback : always the final output slot.
    output logic [AB_ADDR_W-1:0]       agu_rd_ab_out_base
);

    // Phase encoding (must mirror controller_core exactly)
    localparam logic [3:0] P_IDLE      = 4'd0;
    localparam logic [3:0] P_QKV_Q     = 4'd1;
    localparam logic [3:0] P_QKV_K     = 4'd2;
    localparam logic [3:0] P_QKV_V     = 4'd3;
    localparam logic [3:0] P_S         = 4'd4;
    localparam logic [3:0] P_ATTN_SM   = 4'd5;
    localparam logic [3:0] P_V         = 4'd6;
    localparam logic [3:0] P_PROJ      = 4'd7;
    localparam logic [3:0] P_NORM1     = 4'd8;
    localparam logic [3:0] P_MLP_GEMM1 = 4'd9;
    localparam logic [3:0] P_MLP_ACT   = 4'd10;
    localparam logic [3:0] P_MLP_GEMM2 = 4'd11;
    localparam logic [3:0] P_NORM2     = 4'd12;
    localparam logic [3:0] P_DONE      = 4'd13;

    localparam logic MODE_ROW = 1'b0;
    localparam logic MODE_COL = 1'b1;

    // ------------------------------------------------------------------
    // Per-phase base-address ROMs
    // ------------------------------------------------------------------
    function automatic [WT_ADDR_W-1:0] wt_base_f(input logic [3:0] p);
        unique case (p)
            P_QKV_Q     : wt_base_f = WT_ADDR_W'(WT_Q_BASE);
            P_QKV_K     : wt_base_f = WT_ADDR_W'(WT_K_BASE);
            P_QKV_V     : wt_base_f = WT_ADDR_W'(WT_V_BASE);
            P_PROJ      : wt_base_f = WT_ADDR_W'(WT_O_BASE);
            P_MLP_GEMM1 : wt_base_f = WT_ADDR_W'(WT_M1_BASE);
            P_MLP_GEMM2 : wt_base_f = WT_ADDR_W'(WT_M2_BASE);
            default     : wt_base_f = '0;
        endcase
    endfunction

    function automatic [BIAS_ADDR_W-1:0] bias_base_f(input logic [3:0] p);
        unique case (p)
            P_QKV_Q     : bias_base_f = BIAS_ADDR_W'(BIAS_Q_BASE);
            P_QKV_K     : bias_base_f = BIAS_ADDR_W'(BIAS_K_BASE);
            P_QKV_V     : bias_base_f = BIAS_ADDR_W'(BIAS_V_BASE);
            P_MLP_GEMM1 : bias_base_f = BIAS_ADDR_W'(BIAS_M1_BASE);
            P_MLP_GEMM2 : bias_base_f = BIAS_ADDR_W'(BIAS_M2_BASE);
            default     : bias_base_f = '0;
        endcase
    endfunction

    function automatic [AB_ADDR_W-1:0] ab_dest_base_f(input logic [3:0] p);
        unique case (p)
            P_QKV_Q   : ab_dest_base_f = AB_ADDR_W'(AB_Q_BASE);
            P_QKV_K   : ab_dest_base_f = AB_ADDR_W'(AB_K_BASE);
            P_QKV_V   : ab_dest_base_f = AB_ADDR_W'(AB_V_BASE);
            P_ATTN_SM : ab_dest_base_f = AB_ADDR_W'(AB_S_BASE);
            P_V       : ab_dest_base_f = AB_ADDR_W'(AB_Z_BASE);
            P_NORM1   : ab_dest_base_f = AB_ADDR_W'(AB_N1_BASE);
            P_MLP_GEMM1 : ab_dest_base_f = AB_ADDR_W'(AB_H_BASE);
            P_MLP_ACT : ab_dest_base_f = AB_ADDR_W'(AB_H_BASE);
            P_MLP_GEMM2 : ab_dest_base_f = AB_ADDR_W'(AB_OUT_BASE);
            P_NORM2   : ab_dest_base_f = AB_ADDR_W'(AB_OUT_BASE);
            default   : ab_dest_base_f = '0;
        endcase
    endfunction

    function automatic [AB_ADDR_W-1:0] ab_src_a_base_f(input logic [3:0] p);
        unique case (p)
            P_QKV_Q, P_QKV_K, P_QKV_V,
            P_S         : ab_src_a_base_f = AB_ADDR_W'(AB_Q_BASE);
            P_V         : ab_src_a_base_f = AB_ADDR_W'(AB_S_BASE);
            P_PROJ      : ab_src_a_base_f = AB_ADDR_W'(AB_Z_BASE);
            P_MLP_GEMM1 : ab_src_a_base_f = AB_ADDR_W'(AB_N1_BASE);
            P_MLP_GEMM2 : ab_src_a_base_f = AB_ADDR_W'(AB_H_BASE);
            default     : ab_src_a_base_f = '0;
        endcase
    endfunction

    function automatic [AB_ADDR_W-1:0] ab_src_b_base_f(input logic [3:0] p);
        unique case (p)
            P_S         : ab_src_b_base_f = AB_ADDR_W'(AB_K_BASE);
            P_V         : ab_src_b_base_f = AB_ADDR_W'(AB_V_BASE);
            default     : ab_src_b_base_f = '0;
        endcase
    endfunction

    function automatic logic ab_src_b_mode_f(input logic [3:0] p);
        unique case (p)
            P_S     : ab_src_b_mode_f = MODE_COL; // K is stored as K; SA B needs K^T rows.
            default : ab_src_b_mode_f = MODE_ROW;
        endcase
    endfunction

    always_comb begin
        // FMIB read base : original X (used by the pre-attention OB prefill)
        // FMIB residual base : original X (used by TWA residual_1 in PROJ)
        agu_rd_fmib_base       = FMIB_ADDR_W'(FMIB_X_BASE);
        agu_rd_fmib_resid_base = FMIB_ADDR_W'(FMIB_X_BASE);
        agu_rd_fmib_mode       = MODE_ROW;
        agu_rd_fmib_resid_mode = MODE_ROW;

        agu_rd_wt_base          = wt_base_f(phase_id);
        agu_rd_wt_mode          = MODE_ROW;
        agu_rd_bias_base        = bias_base_f(phase_id);
        agu_rd_bias_row_addr    = '0;
        agu_rd_bias_mode        = MODE_ROW;

        // OB write/read : scratch slot at OB_BASE, retained attention slot at
        // OB_ATTN_BASE. Row/col on the read side come from controller_core's
        // input-side counter.
        agu_wr_ob_base       = OB_ADDR_W'(OB_BASE);
        agu_rd_ob_base_addr  = OB_ADDR_W'(OB_BASE);
        agu_rd_ob_base_addr_b = OB_ADDR_W'(OB_BASE);
        agu_rd_ob_row_addr   = OB_ADDR_W'(nl_in_row);
        agu_rd_ob_col_addr   = OB_ADDR_W'(nl_in_col);
        agu_rd_ob_mode       = MODE_ROW;

        // WT / BIAS write bases : mirror read bases so the DMA engine
        // writes the incoming matrix into the same slot the SA will read from.
        agu_wr_wt_base   = wt_base_f(mem_target_phase);
        agu_wr_bias_base = bias_base_f(mem_target_phase);
        // FMIB write base : X is always stored at the single FMIB_X_BASE slot.
        agu_wr_fmib_base = FMIB_ADDR_W'(FMIB_X_BASE);
        // AB host-readback base : final block output always lives at AB_OUT_BASE.
        agu_rd_ab_out_base = AB_ADDR_W'(AB_OUT_BASE);

        // AB write : destination base + controller's output-side row/col.
        agu_wr_ab_base = ab_dest_base_f(phase_id);
        agu_wr_ab_row  = AB_ADDR_W'(nl_out_row);
        agu_wr_ab_col  = AB_ADDR_W'(nl_out_col);

        // AB read ports A/B : SA-fed with narrow head/transpose modifiers.
        agu_rd_ab_base_a          = ab_src_a_base_f(phase_id);
        agu_rd_ab_base_b          = ab_src_b_base_f(phase_id);
        agu_rd_ab_a_col_offset    = '0;
        agu_rd_ab_b_col_offset    = '0;
        agu_rd_ab_b_transpose     = 1'b0;
        agu_rd_ab_mode_a          = MODE_COL;
        agu_rd_ab_mode_b          = ab_src_b_mode_f(phase_id);

        unique case (phase_id)
            P_QKV_Q, P_QKV_K, P_QKV_V: begin
                agu_rd_ab_base_a = AB_ADDR_W'(AB_N1_BASE);
            end
            P_S: begin
                agu_rd_ab_a_col_offset = AB_ADDR_W'(active_head_col);
                agu_rd_ab_b_col_offset = AB_ADDR_W'(active_head_col);
                agu_rd_ab_b_transpose  = 1'b1;
            end
            P_V: begin
                agu_rd_ab_b_col_offset = AB_ADDR_W'(active_head_col);
                agu_wr_ab_col          = AB_ADDR_W'(active_head_col + nl_out_col);
            end
            P_PROJ: begin
                agu_wr_ob_base = OB_ADDR_W'(OB_ATTN_BASE);
            end
            P_NORM1: begin
                if (norm_stage_is_mlp) begin
                    agu_rd_ob_base_addr = OB_ADDR_W'(OB_ATTN_BASE);
                end
            end
            P_MLP_GEMM2: begin
                agu_rd_ob_base_addr_b = OB_ADDR_W'(OB_ATTN_BASE);
            end
            default: ;
        endcase
    end

endmodule