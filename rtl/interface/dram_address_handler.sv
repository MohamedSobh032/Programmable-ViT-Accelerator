// =============================================================================
// dram_address_handler
// =============================================================================
// Combinational DRAM address and beat-count generator.  For each DMA transfer
// type the controller_dma_sequencer requests, this module drives the correct
// (xfer_addr, xfer_len) pair into mem_controller.
//
// Address computation per xfer_type:
//   000 (FMIB / activations):  cfg_dram_act, len = M × C / ELEMS_PER_BEAT
//   001 (weights):             per-phase base (cfg_dram_wt_{q,k,...}) +
//                               tile column offset: wt_tile_byte_offset =
//                               mem_wt_tile_col × C × SA_DIM bytes
//   010 (bias):                per-phase base (cfg_dram_bias_{q,k,...}),
//                               len = SA_DIM / ELEMS_PER_BEAT
//   011 (LN params):           cfg_dram_ln_{norm1,norm2},
//                               len = ln_num_chunks × 2 × BEATS_PER_ROW
//   100 (AB write-back):       cfg_dram_out, len = M × C_out / ELEMS_PER_BEAT
//   101 (requant params):      cfg_dram_requant + requant_row_base offset
//   110 (GELU LUT):            cfg_dram_gelu_lut, len = LUT_SIZE / ELEMS_PER_BEAT
//
// Beat-count portability:
//   Length formulas divide by ELEMS_PER_BEAT = AXI_DATA_W / DATA_WIDTH.
//
// Upstream: controller_dma_sequencer (drives xfer_type, mem_wt_tile_col, etc.)
// Downstream: mem_controller (receives xfer_addr, xfer_len)
// =============================================================================
module dram_address_handler #(
    parameter AXI_ADDR_W = 32,
    parameter BUF_ADDR_W = 16,
    parameter DIM_WIDTH = 16,
    parameter LN_CHUNK_CNT_W = 8,
    parameter SA_DIM = 16,
    parameter DATA_WIDTH = 8,
    parameter BIAS_WIDTH = 32,
    parameter SM_VECTOR_DIM = 49,
    parameter AXI_DATA_W = 128,
    parameter int REQUANT_CHANNELS = 384,
    // Number of INT8 elements packed in one AXI beat. For (AXI=128,DATA=8) --> 16,
    // which happens to equal SA_DIM=16 on the ZCU104 build. On smaller PS-PL
    // ports (e.g. Zedboard's 64-bit S_AXI_HP) it is 8 and a single SA_DIM-wide
    // logical row spans BEATS_PER_ROW > 1 beats. Length formulas below MUST
    // divide by ELEMS_PER_BEAT, NOT by SA_DIM.
    parameter int ELEMS_PER_BEAT = AXI_DATA_W / DATA_WIDTH,
    parameter int BIAS_BEATS_PER_ROW = (SA_DIM * BIAS_WIDTH + AXI_DATA_W - 1) / AXI_DATA_W,
    // Beats required to deliver one SA_DIM-wide logical row.
    parameter int BEATS_PER_ROW  = (SA_DIM * DATA_WIDTH + AXI_DATA_W - 1) / AXI_DATA_W,
    parameter int REQUANT_ROW_W  = SA_DIM * (32 + 8 + DATA_WIDTH + 1),
    parameter int REQUANT_BEATS_PER_ROW = (REQUANT_ROW_W + AXI_DATA_W - 1) / AXI_DATA_W
)(
    input logic                               clk,
    input logic                               rst_n,
    input logic                               soft_reset,

    // ==== Memory controller interface (controller-driven DMA) ====
    input logic  [2:0]                        xfer_type,
    output logic [AXI_ADDR_W-1:0]             xfer_addr,
    output logic [BUF_ADDR_W-1:0]             xfer_len,

    // ==== Configuration registers (supplied by system_top CRF) ====
    input  logic [DIM_WIDTH-1:0]              cfg_M,
    input  logic [DIM_WIDTH-1:0]              cfg_C,
    input  logic [DIM_WIDTH-1:0]              cfg_C_mlp,
    input  logic [DIM_WIDTH-1:0]              cfg_head_dim,
    input  logic [LN_CHUNK_CNT_W-1:0]         cfg_ln_num_chunks,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_act,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_out,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_requant,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_gelu_lut,
    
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
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_bias_proj,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_bias_m1,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_bias_m2,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_bias_rpb,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_ln_norm1,
    input  logic [AXI_ADDR_W-1:0]             cfg_dram_ln_norm2,

    // ---- MEM-FSM phase tracking (routed from controller_core) ----
    input logic [3:0]                         mem_target_phase,
    input logic [DIM_WIDTH-1:0]               mem_wt_tile_col,
    input logic [DIM_WIDTH-1:0]               mem_requant_row_base,
    input logic [DIM_WIDTH-1:0]               active_head_id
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
    logic [31:0]                      wt_tile_byte_offset;
    logic [31:0]                      wt_c_tile_byte_offset;
    logic [31:0]                      wt_c_mlp_tile_byte_offset;
    (* dont_touch = "true" *) logic [31:0] wt_tile_idx_q;
    logic [31:0]                      rpb_head_byte_offset;
    logic [31:0]                      requant_phase_byte_offset;
    logic [31:0]                      requant_phase_rows;
    logic [31:0]                      requant_window_rows;
    logic [31:0]                      requant_row_byte_offset;
    logic [31:0]                      cfg_m_chunks;
    logic [31:0]                      cfg_c_chunks;
    logic [31:0]                      cfg_c_mlp_chunks;
    logic [31:0]                      cfg_head_dim_chunks;
    logic [31:0]                      cfg_m_padded_rows;
    logic [31:0]                      cfg_c_padded_cols;
    logic [31:0]                      cfg_m_chunks_d;
    logic [31:0]                      cfg_c_chunks_d;
    logic [31:0]                      cfg_c_mlp_chunks_d;
    logic [31:0]                      cfg_head_dim_chunks_d;
    logic [31:0]                      cfg_m_padded_rows_d;
    logic [31:0]                      cfg_c_padded_cols_d;
    logic [31:0]                      wt_c_len_beats_d;
    logic [31:0]                      wt_c_mlp_len_beats_d;
    logic [31:0]                      bias_c_len_beats_d;
    logic [31:0]                      bias_c_mlp_len_beats_d;
    logic [31:0]                      fmib_len_beats_d;
    logic [31:0]                      writeback_len_beats_d;
    logic [31:0]                      wt_c_len_beats;
    logic [31:0]                      wt_c_mlp_len_beats;
    logic [31:0]                      bias_c_len_beats;
    logic [31:0]                      bias_c_mlp_len_beats;
    logic [31:0]                      fmib_len_beats;
    logic [31:0]                      writeback_len_beats;
    logic [2:0]                       xfer_type_q;
    logic [3:0]                       mem_target_phase_q;
    logic [DIM_WIDTH-1:0]             mem_wt_tile_col_q;
    logic [DIM_WIDTH-1:0]             mem_requant_row_base_q;
    logic [DIM_WIDTH-1:0]             active_head_id_q;

    localparam int BYTES_PER_BEAT = AXI_DATA_W / 8;
    localparam bit SA_DIM_IS_POW2 = ((SA_DIM & (SA_DIM - 1)) == 0);
    localparam int SA_DIM_SHIFT = SA_DIM_IS_POW2 ? $clog2(SA_DIM) : 0;
    localparam int RPB_COL_TILES = (SM_VECTOR_DIM + SA_DIM - 1) / SA_DIM;
    localparam int RPB_HEAD_BYTES = SM_VECTOR_DIM * RPB_COL_TILES * SA_DIM * (BIAS_WIDTH / 8);
    localparam int RPB_LEN_BEATS = SM_VECTOR_DIM * RPB_COL_TILES * BIAS_BEATS_PER_ROW;
    localparam int REQUANT_PHASE_SPAN_BEATS = ((REQUANT_CHANNELS + SA_DIM - 1) / SA_DIM)
                                            * REQUANT_BEATS_PER_ROW;
    localparam int REQUANT_PHASE_SPAN_BYTES = REQUANT_PHASE_SPAN_BEATS * BYTES_PER_BEAT;
    localparam int REQUANT_ROW_BYTES = REQUANT_BEATS_PER_ROW * BYTES_PER_BEAT;
    localparam int LN_GBITS = SA_DIM * DATA_WIDTH;
    localparam int LN_BBITS = SA_DIM * 16;
    localparam int LN_GBEATS = (LN_GBITS + AXI_DATA_W - 1) / AXI_DATA_W;
    localparam int LN_BBEATS = (LN_BBITS + AXI_DATA_W - 1) / AXI_DATA_W;
    localparam int LN_BEATS_PER_CHUNK = LN_GBEATS + LN_BBEATS;
    localparam int GELU_LUT_INDEX_SHIFT = 2;
    localparam int GELU_LUT_DEPTH = 1 << (DATA_WIDTH - GELU_LUT_INDEX_SHIFT);
    localparam int GELU_LUT_BEATS = (GELU_LUT_DEPTH + ELEMS_PER_BEAT - 1) / ELEMS_PER_BEAT;

    function automatic logic [31:0] div_sa_dim(input logic [31:0] value);
        if (SA_DIM_IS_POW2)
            div_sa_dim = value >> SA_DIM_SHIFT;
        else
            div_sa_dim = value / 32'(SA_DIM);
    endfunction

    function automatic logic [31:0] ceil_div_sa_dim(input logic [31:0] value);
        ceil_div_sa_dim = div_sa_dim(value + 32'(SA_DIM - 1));
    endfunction

    assign xfer_len = BUF_ADDR_W'(via_xfer_len_wide);
    assign wt_c_tile_byte_offset = wt_tile_idx_q * 32'(cfg_C) * 32'(SA_DIM);
    assign wt_c_mlp_tile_byte_offset = wt_tile_idx_q * 32'(cfg_C_mlp) * 32'(SA_DIM);
    assign cfg_m_chunks_d = ceil_div_sa_dim(32'(cfg_M));
    assign cfg_c_chunks_d = ceil_div_sa_dim(32'(cfg_C));
    assign cfg_c_mlp_chunks_d = ceil_div_sa_dim(32'(cfg_C_mlp));
    assign cfg_head_dim_chunks_d = ceil_div_sa_dim(32'(cfg_head_dim));
    assign cfg_m_padded_rows_d = cfg_m_chunks_d * 32'(SA_DIM);
    assign cfg_c_padded_cols_d = cfg_c_chunks_d * 32'(SA_DIM);
    assign wt_c_len_beats_d = 32'(cfg_C) * 32'(SA_DIM) / 32'(ELEMS_PER_BEAT);
    assign wt_c_mlp_len_beats_d = 32'(cfg_C_mlp) * 32'(SA_DIM) / 32'(ELEMS_PER_BEAT);
    assign bias_c_len_beats_d = cfg_c_chunks_d * 32'(BIAS_BEATS_PER_ROW);
    assign bias_c_mlp_len_beats_d = cfg_c_mlp_chunks_d * 32'(BIAS_BEATS_PER_ROW);
    assign fmib_len_beats_d = cfg_m_padded_rows_d * 32'(cfg_C) / 32'(ELEMS_PER_BEAT);
    assign writeback_len_beats_d = 32'(cfg_M) * cfg_c_padded_cols_d / 32'(ELEMS_PER_BEAT);
    assign rpb_head_byte_offset = 32'(active_head_id_q) * 32'(RPB_HEAD_BYTES);
    assign requant_phase_byte_offset = 32'(mem_target_phase_q) * 32'(REQUANT_PHASE_SPAN_BYTES);

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            xfer_type_q              <= '0;
            mem_target_phase_q       <= '0;
            mem_wt_tile_col_q        <= '0;
            mem_requant_row_base_q   <= '0;
            active_head_id_q         <= '0;
            wt_tile_idx_q            <= '0;
        end else begin
            xfer_type_q              <= xfer_type;
            mem_target_phase_q       <= mem_target_phase;
            mem_wt_tile_col_q        <= mem_wt_tile_col;
            mem_requant_row_base_q   <= mem_requant_row_base;
            active_head_id_q         <= active_head_id;
            wt_tile_idx_q            <= div_sa_dim(32'(mem_wt_tile_col));
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            cfg_m_chunks          <= '0;
            cfg_c_chunks          <= '0;
            cfg_c_mlp_chunks      <= '0;
            cfg_head_dim_chunks   <= '0;
            cfg_m_padded_rows     <= '0;
            cfg_c_padded_cols     <= '0;
            wt_c_len_beats        <= '0;
            wt_c_mlp_len_beats    <= '0;
            bias_c_len_beats      <= '0;
            bias_c_mlp_len_beats  <= '0;
            fmib_len_beats        <= '0;
            writeback_len_beats   <= '0;
        end else begin
            cfg_m_chunks          <= cfg_m_chunks_d;
            cfg_c_chunks          <= cfg_c_chunks_d;
            cfg_c_mlp_chunks      <= cfg_c_mlp_chunks_d;
            cfg_head_dim_chunks   <= cfg_head_dim_chunks_d;
            cfg_m_padded_rows     <= cfg_m_padded_rows_d;
            cfg_c_padded_cols     <= cfg_c_padded_cols_d;
            wt_c_len_beats        <= wt_c_len_beats_d;
            wt_c_mlp_len_beats    <= wt_c_mlp_len_beats_d;
            bias_c_len_beats      <= bias_c_len_beats_d;
            bias_c_mlp_len_beats  <= bias_c_mlp_len_beats_d;
            fmib_len_beats        <= fmib_len_beats_d;
            writeback_len_beats   <= writeback_len_beats_d;
        end
    end

    // Phase encoding - must match controller_core localparams exactly.
    localparam logic [3:0] VT_P_IDLE       = 4'd0;
    localparam logic [3:0] VT_P_QKV_Q      = 4'd1;
    localparam logic [3:0] VT_P_QKV_K      = 4'd2;
    localparam logic [3:0] VT_P_QKV_V      = 4'd3;
    localparam logic [3:0] VT_P_S          = 4'd4;   // no DMA - uses existing FMIB/AB
    localparam logic [3:0] VT_P_ATTN_SM    = 4'd5;   // no DMA
    localparam logic [3:0] VT_P_V          = 4'd6;   // no DMA
    localparam logic [3:0] VT_P_PROJ       = 4'd7;
    localparam logic [3:0] VT_P_NORM1      = 4'd8;
    localparam logic [3:0] VT_P_MLP_GEMM1  = 4'd9;
    localparam logic [3:0] VT_P_MLP_GEMM2  = 4'd11;
    localparam logic [3:0] VT_P_NORM2      = 4'd12;
    localparam logic [3:0] VT_P_DONE       = 4'd13;  // no DMA
    localparam logic [3:0] VT_P_FMIB_LOAD  = 4'd14;
    localparam logic [3:0] VT_P_WRITEBACK  = 4'd15;

    always_comb begin
        unique case (mem_target_phase_q)
            VT_P_S: begin
                requant_phase_rows = cfg_m_chunks;
            end
            VT_P_V: begin
                requant_phase_rows = cfg_head_dim_chunks;
            end
            VT_P_MLP_GEMM1: begin
                requant_phase_rows = cfg_c_mlp_chunks;
            end
            default: begin
                requant_phase_rows = cfg_c_chunks;
            end
        endcase
    end

        assign requant_window_rows = (32'(mem_requant_row_base_q) >= requant_phase_rows)
                               ? 32'd0
                                                             : (((requant_phase_rows - 32'(mem_requant_row_base_q)) >= 32'(SA_DIM))
                                 ? 32'(SA_DIM)
                                                                 : (requant_phase_rows - 32'(mem_requant_row_base_q)));
        assign requant_row_byte_offset = 32'(mem_requant_row_base_q) * 32'(REQUANT_ROW_BYTES);

    // ------------------------------- DMA address / length selector -------------------------------
    // Drives xfer_addr and via_xfer_len_wide based on xfer_type and mem_target_phase.
    // These are valid whenever the MEM-FSM is in an *_ISSUE state (xfer_start is high).
    //
    // Each xfer_type case uses a single case(mem_target_phase) block that sets
    // both xfer_addr and via_xfer_len_wide together so omissions are immediately
    // visible during review.
    //
    // xfer_type encoding (matches controller_core):
    //   3'b000  FMIB     - activation window,       triggered on VT_P_FMIB_LOAD
    //   3'b001  WT       - weight matrix,            triggered on Q/K/V/PROJ/GEMM1/GEMM2
    //   3'b010  BIAS     - bias vector,              triggered on Q/K/V/GEMM1/GEMM2 (no PROJ bias)
    //   3'b011  LN       - LayerNorm gamma+beta,     triggered on NORM1/NORM2
    //   3'b100  WRITEBACK- AB_OUT --> DRAM,            triggered on VT_P_WRITEBACK
    //   3'b101  REQUANT  - packed per-row requant tables for SA phases
    //   3'b110  GELU     - packed 256xINT8 LUT,      triggered before FMIB when cfg_new_block=1
    always_comb begin
        xfer_addr         = '0;
        via_xfer_len_wide = '0;
        wt_tile_byte_offset = '0;

        case (xfer_type_q)

            // ---- FMIB: load input activation window from DRAM ---------------------------
            // Layout: M rows padded to SA_DIM boundary, C columns.
            // mem_target_phase = VT_P_FMIB_LOAD (phase-independent address).
            //
            // Total INT8 elements = ceil(M / SA_DIM) * SA_DIM * C.
            // Beats               = total_elements / ELEMS_PER_BEAT.
            3'b000: begin
                xfer_addr         = cfg_dram_act;
                via_xfer_len_wide = fmib_len_beats;
            end

            // ---- WT: load weight matrix for the upcoming SA phase ------------------------
            // Tile-major layout: for each output-column tile, K rows of one
            // SA_DIM-wide beat. Each WT transfer fetches one tile into a PIPO slot.
            3'b001: begin
                case (mem_target_phase_q)
                    VT_P_QKV_Q: begin
                        wt_tile_byte_offset = wt_c_tile_byte_offset;
                        xfer_addr         = cfg_dram_wt_q + AXI_ADDR_W'(wt_tile_byte_offset);
                        via_xfer_len_wide = wt_c_len_beats;
                    end
                    VT_P_QKV_K: begin
                        wt_tile_byte_offset = wt_c_tile_byte_offset;
                        xfer_addr         = cfg_dram_wt_k + AXI_ADDR_W'(wt_tile_byte_offset);
                        via_xfer_len_wide = wt_c_len_beats;
                    end
                    VT_P_QKV_V: begin
                        wt_tile_byte_offset = wt_c_tile_byte_offset;
                        xfer_addr         = cfg_dram_wt_v + AXI_ADDR_W'(wt_tile_byte_offset);
                        via_xfer_len_wide = wt_c_len_beats;
                    end
                    VT_P_PROJ: begin
                        wt_tile_byte_offset = wt_c_tile_byte_offset;
                        xfer_addr         = cfg_dram_wt_proj + AXI_ADDR_W'(wt_tile_byte_offset);
                        via_xfer_len_wide = wt_c_len_beats;
                    end
                    VT_P_MLP_GEMM1: begin
                        wt_tile_byte_offset = wt_c_tile_byte_offset;
                        xfer_addr         = cfg_dram_wt_m1 + AXI_ADDR_W'(wt_tile_byte_offset);
                        via_xfer_len_wide = wt_c_len_beats;
                    end
                    VT_P_MLP_GEMM2: begin
                        wt_tile_byte_offset = wt_c_mlp_tile_byte_offset;
                        xfer_addr         = cfg_dram_wt_m2 + AXI_ADDR_W'(wt_tile_byte_offset);
                        via_xfer_len_wide = wt_c_mlp_len_beats;
                    end
                    default: begin
                        xfer_addr         = '0;
                        via_xfer_len_wide = '0;
                    end
                endcase
            end

            // ---- BIAS: load int32 bias vector or P_S per-head RPB correction matrix ------
            3'b010: begin
                case (mem_target_phase_q)
                    VT_P_S: begin
                        xfer_addr         = cfg_dram_bias_rpb + AXI_ADDR_W'(rpb_head_byte_offset);
                        via_xfer_len_wide = 32'(RPB_LEN_BEATS);
                    end
                    VT_P_QKV_Q: begin
                        xfer_addr         = cfg_dram_bias_q;
                        via_xfer_len_wide = bias_c_len_beats;
                    end
                    VT_P_QKV_K: begin
                        xfer_addr         = cfg_dram_bias_k;
                        via_xfer_len_wide = bias_c_len_beats;
                    end
                    VT_P_QKV_V: begin
                        xfer_addr         = cfg_dram_bias_v;
                        via_xfer_len_wide = bias_c_len_beats;
                    end
                    VT_P_PROJ: begin
                        xfer_addr         = cfg_dram_bias_proj;
                        via_xfer_len_wide = bias_c_len_beats;
                    end
                    VT_P_MLP_GEMM1: begin
                        xfer_addr         = cfg_dram_bias_m1;
                        via_xfer_len_wide = bias_c_mlp_len_beats;
                    end
                    VT_P_MLP_GEMM2: begin
                        xfer_addr         = cfg_dram_bias_m2;
                        via_xfer_len_wide = bias_c_len_beats;
                    end
                    default: begin
                        xfer_addr         = '0;
                        via_xfer_len_wide = '0;
                    end
                endcase
            end

            // ---- LN: load LayerNorm gamma+beta params -----------------------------------
            // C2 layout: per chunk we deliver
            //   γ chunk = SA_DIM × INT8  = SA_DIM*8  bits  --> ceil(.../AXI_DATA_W) beats
            //   β chunk = SA_DIM × INT16 = SA_DIM*16 bits  --> ceil(.../AXI_DATA_W) beats
            // Per-chunk beats = γ_beats + β_beats; total = num_chunks × per-chunk.
            // For AXI=128: 1 + 2 = 3 beats / chunk. For AXI=64: 2 + 4 = 6.
            3'b011: begin
                case (mem_target_phase_q)
                    VT_P_NORM1: begin
                        xfer_addr         = cfg_dram_ln_norm1;
                        via_xfer_len_wide = 32'(cfg_ln_num_chunks) * 32'(LN_BEATS_PER_CHUNK);
                    end
                    VT_P_NORM2: begin
                        xfer_addr         = cfg_dram_ln_norm2;
                        via_xfer_len_wide = 32'(cfg_ln_num_chunks) * 32'(LN_BEATS_PER_CHUNK);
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
                via_xfer_len_wide = writeback_len_beats;
            end

            3'b101: begin
                xfer_addr         = cfg_dram_requant
                                  + AXI_ADDR_W'(requant_phase_byte_offset + requant_row_byte_offset);
                via_xfer_len_wide = requant_window_rows * 32'(REQUANT_BEATS_PER_ROW);
            end

            3'b110: begin
                xfer_addr         = cfg_dram_gelu_lut;
                via_xfer_len_wide = 32'(GELU_LUT_BEATS);
            end

            default: begin
                xfer_addr         = '0;
                via_xfer_len_wide = '0;
            end

        endcase
    end

endmodule