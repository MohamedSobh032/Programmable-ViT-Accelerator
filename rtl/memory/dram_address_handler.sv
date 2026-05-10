module dram_address_handler #(
    parameter AXI_ADDR_W = 32,
    parameter BUF_ADDR_W = 16,
    parameter DIM_WIDTH = 16,
    parameter LN_CHUNK_CNT_W = 8,
    parameter SA_DIM = 16,
    parameter DATA_WIDTH = 8,
    parameter AXI_DATA_W = 128,
    // Number of INT8 elements packed in one AXI beat. For (AXI=128,DATA=8) → 16,
    // which happens to equal SA_DIM=16 on the ZCU104 build. On smaller PS-PL
    // ports (e.g. Zedboard's 64-bit S_AXI_HP) it is 8 and a single SA_DIM-wide
    // logical row spans BEATS_PER_ROW > 1 beats. Length formulas below MUST
    // divide by ELEMS_PER_BEAT, NOT by SA_DIM.
    parameter int ELEMS_PER_BEAT = AXI_DATA_W / DATA_WIDTH,
    // Beats required to deliver one SA_DIM-wide logical row.
    parameter int BEATS_PER_ROW  = (SA_DIM * DATA_WIDTH + AXI_DATA_W - 1) / AXI_DATA_W
)(
    // ==== Memory controller interface (controller-driven DMA) ====
    input logic  [2:0]                        xfer_type,
    output logic [AXI_ADDR_W-1:0]             xfer_addr,
    output logic [BUF_ADDR_W-1:0]             xfer_len,

    // ==== Configuration registers (supplied by system_top CRF) ====
    input  logic [DIM_WIDTH-1:0]              cfg_M,
    input  logic [DIM_WIDTH-1:0]              cfg_C,
    input  logic [DIM_WIDTH-1:0]              cfg_C_mlp,
    input  logic [LN_CHUNK_CNT_W-1:0]         cfg_ln_num_chunks,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_act,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_out,
    
    // ==== Per-phase DRAM bases (supplied by system_top CRF, words 25..37) ====
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_wt_q,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_wt_k,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_wt_v,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_wt_proj,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_wt_m1,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_wt_m2,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_bias_q,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_bias_k,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_bias_v,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_bias_m1,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_bias_m2,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_ln_norm1,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_ln_norm2,

    // ---- MEM-FSM phase tracking (routed from controller_core) ----
    input logic [3:0]                         mem_target_phase
);

    // ---- xfer_addr / xfer_len computation intermediate ----
    // via_xfer_len_wide holds the 32-bit beat count; xfer_len truncates to BUF_ADDR_W.
    //
    // Length formula:  beats = total_elements / ELEMS_PER_BEAT
    // where ELEMS_PER_BEAT = AXI_DATA_W / DATA_WIDTH (16 on ZCU104, 8 on Zedboard).
    //
    // The previous version of this module hard-coded `/ SA_DIM`, which is
    // numerically equal to `/ ELEMS_PER_BEAT` only when SA_DIM*DATA_WIDTH ==
    // AXI_DATA_W (true for the ZCU104 build, false for the 64-bit Zedboard
    // port). The corrected expression is portable across AXI widths.
    logic [31:0]                      via_xfer_len_wide;
    assign xfer_len = BUF_ADDR_W'(via_xfer_len_wide);

    // Phase encoding — must match controller_core localparams exactly.
    localparam logic [3:0] VT_P_IDLE       = 4'd0;
    localparam logic [3:0] VT_P_QKV_Q      = 4'd1;
    localparam logic [3:0] VT_P_QKV_K      = 4'd2;
    localparam logic [3:0] VT_P_QKV_V      = 4'd3;
    localparam logic [3:0] VT_P_S          = 4'd4;   // no DMA — uses existing FMIB/AB
    localparam logic [3:0] VT_P_ATTN_SM    = 4'd5;   // no DMA
    localparam logic [3:0] VT_P_V          = 4'd6;   // no DMA
    localparam logic [3:0] VT_P_PROJ       = 4'd7;
    localparam logic [3:0] VT_P_NORM1      = 4'd8;
    localparam logic [3:0] VT_P_MLP_GEMM1  = 4'd9;
    localparam logic [3:0] VT_P_MLP_ACT    = 4'd10;  // no DMA
    localparam logic [3:0] VT_P_MLP_GEMM2  = 4'd11;
    localparam logic [3:0] VT_P_NORM2      = 4'd12;
    localparam logic [3:0] VT_P_DONE       = 4'd13;  // no DMA
    localparam logic [3:0] VT_P_FMIB_LOAD  = 4'd14;
    localparam logic [3:0] VT_P_WRITEBACK  = 4'd15;

    // ------------------------------- DMA address / length selector -------------------------------
    // Drives xfer_addr and via_xfer_len_wide based on xfer_type and mem_target_phase.
    // These are valid whenever the MEM-FSM is in an *_ISSUE state (xfer_start is high).
    //
    // Each xfer_type case uses a single case(mem_target_phase) block that sets
    // both xfer_addr and via_xfer_len_wide together so omissions are immediately
    // visible during review.
    //
    // xfer_type encoding (matches controller_core):
    //   3'b000  FMIB     — activation window,       triggered on VT_P_FMIB_LOAD
    //   3'b001  WT       — weight matrix,            triggered on Q/K/V/PROJ/GEMM1/GEMM2
    //   3'b010  BIAS     — bias vector,              triggered on Q/K/V/GEMM1/GEMM2 (no PROJ bias)
    //   3'b011  LN       — LayerNorm gamma+beta,     triggered on NORM1/NORM2
    //   3'b100  WRITEBACK— AB_OUT → DRAM,            triggered on VT_P_WRITEBACK
    always_comb begin
        xfer_addr         = '0;
        via_xfer_len_wide = '0;

        case (xfer_type)

            // ---- FMIB: load input activation window from DRAM ---------------------------
            // Layout: M rows padded to SA_DIM boundary, C columns.
            // mem_target_phase = VT_P_FMIB_LOAD (phase-independent address).
            //
            // Total INT8 elements = ceil(M / SA_DIM) * SA_DIM * C.
            // Beats               = total_elements / ELEMS_PER_BEAT.
            3'b000: begin
                xfer_addr         = cfg_dram_act;
                via_xfer_len_wide = ((32'(cfg_M) + 32'(SA_DIM) - 1) / 32'(SA_DIM))
                                    * 32'(SA_DIM) * 32'(cfg_C)
                                    / 32'(ELEMS_PER_BEAT);
            end

            // ---- WT: load weight matrix for the upcoming SA phase ------------------------
            // Shape [C_in × C_out] stored row-major; total_elements / ELEMS_PER_BEAT = beats.
            3'b001: begin
                case (mem_target_phase)
                    VT_P_QKV_Q: begin
                        xfer_addr         = cfg_dram_wt_q;
                        via_xfer_len_wide = (32'(cfg_C) * 32'(cfg_C)) / 32'(ELEMS_PER_BEAT);
                    end
                    VT_P_QKV_K: begin
                        xfer_addr         = cfg_dram_wt_k;
                        via_xfer_len_wide = (32'(cfg_C) * 32'(cfg_C)) / 32'(ELEMS_PER_BEAT);
                    end
                    VT_P_QKV_V: begin
                        xfer_addr         = cfg_dram_wt_v;
                        via_xfer_len_wide = (32'(cfg_C) * 32'(cfg_C)) / 32'(ELEMS_PER_BEAT);
                    end
                    VT_P_PROJ: begin
                        xfer_addr         = cfg_dram_wt_proj;
                        via_xfer_len_wide = (32'(cfg_C) * 32'(cfg_C)) / 32'(ELEMS_PER_BEAT);
                    end
                    VT_P_MLP_GEMM1: begin
                        xfer_addr         = cfg_dram_wt_m1;
                        via_xfer_len_wide = (32'(cfg_C) * 32'(cfg_C_mlp)) / 32'(ELEMS_PER_BEAT);
                    end
                    VT_P_MLP_GEMM2: begin
                        xfer_addr         = cfg_dram_wt_m2;
                        via_xfer_len_wide = (32'(cfg_C_mlp) * 32'(cfg_C)) / 32'(ELEMS_PER_BEAT);
                    end
                    default: begin
                        xfer_addr         = '0;
                        via_xfer_len_wide = '0;
                    end
                endcase
            end

            // ---- BIAS: load bias vector for the upcoming SA phase ------------------------
            // Shape [C_out]; P_PROJ has no bias and never triggers this transfer.
            // Beats = C_out / ELEMS_PER_BEAT.
            3'b010: begin
                case (mem_target_phase)
                    VT_P_QKV_Q: begin
                        xfer_addr         = cfg_dram_bias_q;
                        via_xfer_len_wide = 32'(cfg_C) / 32'(ELEMS_PER_BEAT);
                    end
                    VT_P_QKV_K: begin
                        xfer_addr         = cfg_dram_bias_k;
                        via_xfer_len_wide = 32'(cfg_C) / 32'(ELEMS_PER_BEAT);
                    end
                    VT_P_QKV_V: begin
                        xfer_addr         = cfg_dram_bias_v;
                        via_xfer_len_wide = 32'(cfg_C) / 32'(ELEMS_PER_BEAT);
                    end
                    VT_P_MLP_GEMM1: begin
                        xfer_addr         = cfg_dram_bias_m1;
                        via_xfer_len_wide = 32'(cfg_C_mlp) / 32'(ELEMS_PER_BEAT);
                    end
                    VT_P_MLP_GEMM2: begin
                        xfer_addr         = cfg_dram_bias_m2;
                        via_xfer_len_wide = 32'(cfg_C) / 32'(ELEMS_PER_BEAT);
                    end
                    default: begin
                        xfer_addr         = '0;
                        via_xfer_len_wide = '0;
                    end
                endcase
            end

            // ---- LN: load LayerNorm gamma+beta params -----------------------------------
            // Per chunk we deliver (γ + β) = 2 * SA_DIM elements = 2 * SA_DIM*DATA_WIDTH bits.
            // Beats per chunk = (2 * SA_DIM * DATA_WIDTH) / AXI_DATA_W = 2 * BEATS_PER_ROW.
            // Total beats     = 2 * BEATS_PER_ROW * num_chunks.
            //
            // The previous version hard-coded `2 * num_chunks`, valid only when one
            // SA_DIM-wide chunk fits in a single AXI beat (AXI=128). On 64-bit ports
            // it under-counted by a factor of BEATS_PER_ROW.
            3'b011: begin
                case (mem_target_phase)
                    VT_P_NORM1: begin
                        xfer_addr         = cfg_dram_ln_norm1;
                        via_xfer_len_wide = 32'(cfg_ln_num_chunks) * 32'(2 * BEATS_PER_ROW);
                    end
                    VT_P_NORM2: begin
                        xfer_addr         = cfg_dram_ln_norm2;
                        via_xfer_len_wide = 32'(cfg_ln_num_chunks) * 32'(2 * BEATS_PER_ROW);
                    end
                    default: begin
                        xfer_addr         = '0;
                        via_xfer_len_wide = '0;
                    end
                endcase
            end

            // ---- WRITEBACK: stream AB_OUT to DRAM ---------------------------------------
            // Layout: M rows, C columns padded to SA_DIM boundary.
            // mem_target_phase = VT_P_WRITEBACK (phase-independent address).
            //
            // Total INT8 elements = M * ceil(C / SA_DIM) * SA_DIM.
            // Beats               = total_elements / ELEMS_PER_BEAT.
            3'b100: begin
                xfer_addr         = cfg_dram_out;
                via_xfer_len_wide = 32'(cfg_M)
                                  * ((32'(cfg_C) + 32'(SA_DIM) - 1) / 32'(SA_DIM))
                                  * 32'(SA_DIM)
                                  / 32'(ELEMS_PER_BEAT);
            end

            default: begin
                xfer_addr         = '0;
                via_xfer_len_wide = '0;
            end

        endcase
    end

endmodule