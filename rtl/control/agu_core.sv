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

    // Weights Buffer PIPO slots
    parameter int WT_SLOT_DEPTH = 0,

    // Bias Buffer banks
    parameter int BIAS_Q_BASE    = 0,
    parameter int BIAS_K_BASE    = 6,
    parameter int BIAS_V_BASE    = 12,
    parameter int BIAS_PROJ_BASE = 18,
    parameter int BIAS_M1_BASE   = 24,
    parameter int BIAS_M2_BASE   = 48,
    parameter int BIAS_RPB_BASE  = 64,
    parameter int SM_VECTOR_DIM  = 49,

    // Output Buffer slots
    parameter int OB_BASE        = 0,
    parameter int OB_ATTN_BASE   = 0,

    // Activation Buffer slots
    parameter int AB_Q_BASE      = 0,
    parameter int AB_K_BASE      = 49,
    parameter int AB_V_BASE      = 98,
    parameter int AB_S_BASE      = 147,    // softmax scores
    parameter int AB_Z_BASE      = 196,    // attention V output
    parameter int AB_N1_BASE     = 245,    // pre-attention normalized activations
    parameter int AB_H_BASE      = 294,    // MLP hidden
    parameter int AB_OUT_BASE    = 678     // final block output
) (
    // Phase id (mirrors controller_core encoding)
    input  logic [3:0]                 phase_id,
    input  logic [3:0]                 mem_target_phase,
    input  logic                       wt_rd_slot,
    input  logic                       wt_wr_slot,
    input  logic [DIM_WIDTH-1:0]       active_head_col,
    input  logic [DIM_WIDTH-1:0]       active_head_id,
    input  logic                       norm_stage_is_mlp,

    // NL row/col addresses sourced from controller_core. Element units;
    // column counters are multiples of SA_DIM. The AGU is a pure
    // base-address ROM and forwards these straight through to OB-read /
    // AB-write outputs.
    input  logic [DIM_WIDTH-1:0]       nl_in_row,
    input  logic [DIM_WIDTH-1:0]       nl_in_col,
    input  logic [DIM_WIDTH-1:0]       nl_out_row,
    input  logic [DIM_WIDTH-1:0]       nl_out_col,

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

    import controller_core_pkg::*;

    localparam logic MODE_ROW = 1'b0;
    localparam logic MODE_COL = 1'b1;
    localparam int RPB_ROW_WORDS = (SM_VECTOR_DIM + SA_DIM - 1) / SA_DIM;
    localparam int RPB_HEAD_WORDS = SM_VECTOR_DIM * RPB_ROW_WORDS;

    always_comb begin
        // FMIB read base : original X (used by the pre-attention OB prefill)
        // FMIB residual base : original X (used by TWA residual_1 in PROJ)
        agu_rd_fmib_base       = FMIB_ADDR_W'(FMIB_X_BASE);
        agu_rd_fmib_resid_base = FMIB_ADDR_W'(FMIB_X_BASE);
        agu_rd_fmib_mode       = MODE_ROW;
        agu_rd_fmib_resid_mode = MODE_ROW;

        agu_rd_wt_base          = wt_rd_slot ? WT_ADDR_W'(WT_SLOT_DEPTH) : '0;
        agu_rd_wt_mode          = MODE_ROW;
        agu_rd_bias_base        = '0;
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
        agu_wr_wt_base   = wt_wr_slot ? WT_ADDR_W'(WT_SLOT_DEPTH) : '0;
        agu_wr_bias_base = '0;
        // FMIB write base : X is always stored at the single FMIB_X_BASE slot.
        agu_wr_fmib_base = FMIB_ADDR_W'(FMIB_X_BASE);
        // AB host-readback base : final block output always lives at AB_OUT_BASE.
        agu_rd_ab_out_base = AB_ADDR_W'(AB_OUT_BASE);

        // AB write : destination base + controller's output-side row/col.
        agu_wr_ab_base = '0;
        agu_wr_ab_row  = AB_ADDR_W'(nl_out_row);
        agu_wr_ab_col  = AB_ADDR_W'(nl_out_col);

        // AB read ports A/B : SA-fed with narrow head/transpose modifiers.
        agu_rd_ab_base_a          = '0;
        agu_rd_ab_base_b          = '0;
        agu_rd_ab_a_col_offset    = '0;
        agu_rd_ab_b_col_offset    = '0;
        agu_rd_ab_b_transpose     = 1'b0;
        agu_rd_ab_mode_a          = MODE_COL;
        agu_rd_ab_mode_b          = MODE_ROW;

        unique case (phase_id)
            P_QKV_Q : begin
                agu_rd_bias_base = BIAS_ADDR_W'(BIAS_Q_BASE);
                agu_wr_ab_base   = AB_ADDR_W'(AB_Q_BASE);
                agu_rd_ab_base_a = AB_ADDR_W'(AB_N1_BASE);
            end
            P_QKV_K : begin
                agu_rd_bias_base = BIAS_ADDR_W'(BIAS_K_BASE);
                agu_wr_ab_base   = AB_ADDR_W'(AB_K_BASE);
                agu_rd_ab_base_a = AB_ADDR_W'(AB_N1_BASE);
            end
            P_QKV_V : begin
                agu_rd_bias_base = BIAS_ADDR_W'(BIAS_V_BASE);
                agu_wr_ab_base   = AB_ADDR_W'(AB_V_BASE);
                agu_rd_ab_base_a = AB_ADDR_W'(AB_N1_BASE);
            end
            P_S : begin
                agu_rd_bias_base      = BIAS_ADDR_W'(BIAS_RPB_BASE + (int'(active_head_id) * RPB_HEAD_WORDS));
                agu_rd_bias_row_addr  = BIAS_ADDR_W'(nl_in_row);
                agu_wr_ab_base        = AB_ADDR_W'(AB_S_BASE);
                agu_rd_ab_base_a      = AB_ADDR_W'(AB_Q_BASE);
                agu_rd_ab_base_b      = AB_ADDR_W'(AB_K_BASE);
                agu_rd_ab_a_col_offset = AB_ADDR_W'(active_head_col);
                agu_rd_ab_b_col_offset = AB_ADDR_W'(active_head_col);
                agu_rd_ab_b_transpose  = 1'b1;
                agu_rd_ab_mode_b       = MODE_COL;
            end
            P_V : begin
                agu_wr_ab_base        = AB_ADDR_W'(AB_Z_BASE);
                agu_wr_ab_col         = AB_ADDR_W'(active_head_col + nl_out_col);
                agu_rd_ab_base_a      = AB_ADDR_W'(AB_S_BASE);
                agu_rd_ab_base_b      = AB_ADDR_W'(AB_V_BASE);
                agu_rd_ab_b_col_offset = AB_ADDR_W'(active_head_col);
            end
            P_PROJ : begin
                agu_wr_ob_base    = OB_ADDR_W'(OB_ATTN_BASE);
                agu_rd_bias_base  = BIAS_ADDR_W'(BIAS_PROJ_BASE);
                agu_rd_ab_base_a = AB_ADDR_W'(AB_Z_BASE);
            end
            P_NORM1 : begin
                agu_wr_ab_base = AB_ADDR_W'(AB_N1_BASE);
                if (norm_stage_is_mlp) begin
                    agu_rd_ob_base_addr = OB_ADDR_W'(OB_ATTN_BASE);
                end
            end
            P_MLP_GEMM1 : begin
                agu_rd_bias_base = BIAS_ADDR_W'(BIAS_M1_BASE);
                agu_wr_ab_base   = AB_ADDR_W'(AB_H_BASE);
                agu_rd_ab_base_a = AB_ADDR_W'(AB_N1_BASE);
            end
            P_MLP_GEMM2 : begin
                agu_rd_bias_base     = BIAS_ADDR_W'(BIAS_M2_BASE);
                agu_wr_ab_base       = AB_ADDR_W'(AB_OUT_BASE);
                agu_rd_ab_base_a     = AB_ADDR_W'(AB_H_BASE);
                agu_rd_ob_base_addr_b = OB_ADDR_W'(OB_ATTN_BASE);
            end
            default : begin
            end
        endcase

        unique case (mem_target_phase)
            P_S : begin
                agu_wr_bias_base = BIAS_ADDR_W'(BIAS_RPB_BASE + (int'(active_head_id) * RPB_HEAD_WORDS));
            end
            P_QKV_Q : begin
                agu_wr_bias_base = BIAS_ADDR_W'(BIAS_Q_BASE);
            end
            P_QKV_K : begin
                agu_wr_bias_base = BIAS_ADDR_W'(BIAS_K_BASE);
            end
            P_QKV_V : begin
                agu_wr_bias_base = BIAS_ADDR_W'(BIAS_V_BASE);
            end
            P_PROJ : begin
                agu_wr_bias_base = BIAS_ADDR_W'(BIAS_PROJ_BASE);
            end
            P_MLP_GEMM1 : begin
                agu_wr_bias_base = BIAS_ADDR_W'(BIAS_M1_BASE);
            end
            P_MLP_GEMM2 : begin
                agu_wr_bias_base = BIAS_ADDR_W'(BIAS_M2_BASE);
            end
            default : begin
            end
        endcase
    end

endmodule