// ============================================================================
// agu_core
// ----------------------------------------------------------------------------
// Phase-indexed Address Generation Unit for the Swin V2 processing_core.
//
// Receives the current phase id from controller_core and emits ALL of the
// `agu_*_base / row / col` addresses that processing_core consumes:
//   * SA-fed buffers (FMIB / WT / Bias / OB write / AB read A,B):
//       only the BASE is provided here; row / col come from the systolic
//       array driver inside processing_core.
//   * NL-fed buffers (OB read for NL pipe, AB write from NL):
//       BASE, ROW and COL are all provided here. Row/col are walked by an
//       internal counter that advances on `nl_out_valid`.
//   * AB read port C  (external readback): driven by the `ext_*` inputs
//       so the host / via_top can scan the activation buffer.
//
// Memory map slot bases are parameterizable so the same RTL works across
// configurations.  Defaults assume cfg_M = 49, cfg_C = 96, cfg_C_mlp = 384.
// ============================================================================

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

    // Weights Buffer banks
    parameter int WT_Q_BASE      = 0,
    parameter int WT_K_BASE      = 96,
    parameter int WT_V_BASE      = 192,
    parameter int WT_O_BASE      = 288,
    parameter int WT_M1_BASE     = 384,
    parameter int WT_M2_BASE    = 768,

    // Bias Buffer banks
    parameter int BIAS_Q_BASE    = 0,
    parameter int BIAS_K_BASE    = 1,
    parameter int BIAS_V_BASE    = 2,
    parameter int BIAS_M1_BASE   = 3,
    parameter int BIAS_M2_BASE   = 7,

    // Output Buffer (single SA-result scratchpad)
    parameter int OB_BASE        = 0,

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

    // NL pacing : advance the (row, col) counter once per produced beat
    input  logic                       nl_out_valid,

    // Configuration : matrix dimensions for the current execution
    input  logic [DIM_WIDTH-1:0]       cfg_M,
    input  logic [DIM_WIDTH-1:0]       cfg_C,
    input  logic [DIM_WIDTH-1:0]       cfg_C_mlp,

    // External AB read port C address (for host readback)
    input  logic [AB_ADDR_W-1:0]       ext_ab_rd_base,
    input  logic [AB_ADDR_W-1:0]       ext_ab_rd_row,
    input  logic [AB_ADDR_W-1:0]       ext_ab_rd_col,

    // ---- Outputs to processing_core ---- //
    output logic [FMIB_ADDR_W-1:0]     agu_rd_fmib_base,
    output logic [FMIB_ADDR_W-1:0]     agu_rd_fmib_resid_base,
    output logic [WT_ADDR_W-1:0]       agu_rd_wt_base,
    output logic [BIAS_ADDR_W-1:0]     agu_rd_bias_base,

    output logic [OB_ADDR_W-1:0]       agu_wr_ob_base,
    output logic [OB_ADDR_W-1:0]       agu_rd_ob_base_addr,
    output logic [OB_ADDR_W-1:0]       agu_rd_ob_row_addr,
    output logic [OB_ADDR_W-1:0]       agu_rd_ob_col_addr,

    output logic [AB_ADDR_W-1:0]       agu_wr_ab_base,
    output logic [AB_ADDR_W-1:0]       agu_wr_ab_row,
    output logic [AB_ADDR_W-1:0]       agu_wr_ab_col,

    output logic [AB_ADDR_W-1:0]       agu_rd_ab_base_a,
    output logic [AB_ADDR_W-1:0]       agu_rd_ab_base_b,
    output logic [AB_ADDR_W-1:0]       agu_rd_ab_base_c,
    output logic [AB_ADDR_W-1:0]       agu_rd_ab_row_c,
    output logic [AB_ADDR_W-1:0]       agu_rd_ab_col_c,

    // ---- Phase-completion flag for the controller ----
    // Asserted (level) once the AGU has issued the last OB-read / AB-write
    // address pair for the current NL phase. Held high until phase_id changes.
    output logic                       agu_nl_done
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

    // ------------------------------------------------------------------
    // NL row / col walker  (output stream of the NL block)
    // ------------------------------------------------------------------
    // Walk (row=0..M-1, col=0..ceil(N/SA_DIM)-1) in row-major order.
    // For ATTN_SM the softmax unit emits one full row per beat -> col stays 0.
    // ------------------------------------------------------------------
    logic [DIM_WIDTH-1:0] nl_row;
    logic [DIM_WIDTH-1:0] nl_col;       // element-units, multiples of SA_DIM
    logic [DIM_WIDTH-1:0] phase_n;
    logic                 phase_is_attn_sm;
    logic [3:0]           phase_id_q;

    always_comb begin
        unique case (phase_id)
            P_NORM1, P_NORM2     : phase_n = cfg_C;
            P_MLP_ACT            : phase_n = cfg_C_mlp;
            P_ATTN_SM            : phase_n = cfg_M;       // unused (single-beat per row)
            default              : phase_n = cfg_C;
        endcase
        phase_is_attn_sm = (phase_id == P_ATTN_SM);
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            nl_row     <= '0;
            nl_col     <= '0;
            phase_id_q <= P_IDLE;
        end else begin
            phase_id_q <= phase_id;
            if (phase_id != phase_id_q) begin
                nl_row <= '0;
                nl_col <= '0;
            end else if (nl_out_valid) begin
                if (phase_is_attn_sm) begin
                    // 1 beat per row
                    nl_col <= '0;
                    nl_row <= (nl_row + 1'b1 < cfg_M) ? (nl_row + 1'b1) : '0;
                end else begin
                    if (nl_col + DIM_WIDTH'(SA_DIM) >= phase_n) begin
                        nl_col <= '0;
                        nl_row <= (nl_row + 1'b1 < cfg_M) ? (nl_row + 1'b1) : '0;
                    end else begin
                        nl_col <= nl_col + DIM_WIDTH'(SA_DIM);
                    end
                end
            end
        end
    end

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
            P_MLP_ACT : ab_dest_base_f = AB_ADDR_W'(AB_H_BASE);
            P_NORM2   : ab_dest_base_f = AB_ADDR_W'(AB_OUT_BASE);
            default   : ab_dest_base_f = '0;
        endcase
    endfunction

    function automatic [AB_ADDR_W-1:0] ab_src_a_base_f(input logic [3:0] p);
        unique case (p)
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
            P_MLP_GEMM2 : ab_src_b_base_f = AB_ADDR_W'(AB_N1_BASE); // residual_2
            default     : ab_src_b_base_f = '0;
        endcase
    endfunction

    // ------------------------------------------------------------------
    // Address output assignments
    // ------------------------------------------------------------------
    // FMIB read base : original X (used by SA matrix-A in QKV phases)
    // FMIB residual base : original X (used by TWA residual_1 in PROJ)
    assign agu_rd_fmib_base       = FMIB_ADDR_W'(FMIB_X_BASE);
    assign agu_rd_fmib_resid_base = FMIB_ADDR_W'(FMIB_X_BASE);

    assign agu_rd_wt_base   = wt_base_f(phase_id);
    assign agu_rd_bias_base = bias_base_f(phase_id);

    // OB write/read : single scratchpad slot at OB_BASE
    assign agu_wr_ob_base       = OB_ADDR_W'(OB_BASE);
    assign agu_rd_ob_base_addr  = OB_ADDR_W'(OB_BASE);
    assign agu_rd_ob_row_addr   = OB_ADDR_W'(nl_row);
    assign agu_rd_ob_col_addr   = OB_ADDR_W'(nl_col);

    // AB write : destination base + walker row/col
    assign agu_wr_ab_base = ab_dest_base_f(phase_id);
    assign agu_wr_ab_row  = AB_ADDR_W'(nl_row);
    assign agu_wr_ab_col  = AB_ADDR_W'(nl_col);

    // AB read ports A/B : SA-fed (only base from AGU)
    assign agu_rd_ab_base_a = ab_src_a_base_f(phase_id);
    assign agu_rd_ab_base_b = ab_src_b_base_f(phase_id);

    // AB read port C : external readback
    assign agu_rd_ab_base_c = ext_ab_rd_base;
    assign agu_rd_ab_row_c  = ext_ab_rd_row;
    assign agu_rd_ab_col_c  = ext_ab_rd_col;

    // TODO: drive from internal OB-read row/col walker once the NL-phase
    // address sequencer is implemented. Tied low for now so the controller
    // simply falls back on its SA-side handshakes (NL phases will block on
    // this signal until the AGU asserts it).
    assign agu_nl_done = 1'b0;

endmodule
