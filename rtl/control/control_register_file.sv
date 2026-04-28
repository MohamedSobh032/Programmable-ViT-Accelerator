// =============================================================================
// Module  : control_register_file
// =============================================================================
// Centralized register storage for all ViA² accelerator configuration.
//
// Written by axilite_regs via a simple write port (cfg_wr_en / addr / data).
// Read back by axilite_regs via a combinational read port (cfg_rd_addr →
// cfg_rd_data).
//
// Word indices 0 and 1 (CTRL / STATUS) are handled inside axilite_regs and
// never appear here.
//
// ── Register Map ───────────────────────────────────────────────────────────
//
//   Word  Offset  Name                   Width   Description
//   ----  ------  ---------------------  ------  ----------------------------
//     2   0x08    cfg_m_dim              16-bit  M dimension (Window^2)
//     3   0x0C    cfg_c_dim              16-bit  C dimension (Channels)
//     4   0x10    cfg_c_mlp_dim          16-bit  C MLP dimension
//     5   0x14    cfg_num_heads          16-bit  Number of attention heads
//     6   0x18    cfg_head_dim           16-bit  Dimension per head
//     7   0x1C    cfg_use_relu            1-bit  1=ReLU, 0=GELU
//     8   0x20    cfg_requant_shift       8-bit  Right-shift for requant
//     9   0x24    cfg_gelu_q_scale       16-bit  I-GELU q_scale constant
//   10-12         (reserved)
//    13   0x34    cfg_dram_addr_act      32-bit  DRAM base for activations
//    14   0x38    cfg_dram_addr_weight   32-bit  DRAM base for weights
//    15   0x3C    cfg_dram_addr_bias     32-bit  DRAM base for bias
//    16   0x40    cfg_dram_addr_out      32-bit  DRAM base for output
//    17   0x44    cfg_ln_num_chunks       7-bit  LayerNorm num_chunks
//    18   0x48    cfg_ln_recip_c         16-bit  LayerNorm reciprocal C
//    19   0x4C    cfg_ln_param_base      10-bit  LayerNorm param BRAM base
//    20   0x50    cfg_step_sel            4-bit  Pipeline step selector
//    21   0x54    cfg_xfer_len           16-bit  DMA transfer length (beats)
//    22   0x58    cfg_dma_ln_dest         1-bit  Route weight-DMA to LN buf
//    23   0x5C    cfg_am_is_last_row_win  1-bit  Bottom-edge window flag
//    24   0x60    cfg_am_is_last_col_win  1-bit  Right-edge window flag
//
// =============================================================================

module control_register_file #(
    parameter int DIM_WIDTH  = 16,
    parameter int CFG_ADDR_W = 8,
    parameter int CFG_DATA_W = 32
) (
    input  logic                        clk,
    input  logic                        rst_n,

    // ── Write port (from axilite_regs) ──────────────────────────────────────
    input  logic                        cfg_wr_en,
    input  logic [CFG_ADDR_W-1:0]       cfg_wr_addr,    // word index
    input  logic [CFG_DATA_W-1:0]       cfg_wr_data,

    // ── Read port (to axilite_regs, combinational) ──────────────────────────
    input  logic [CFG_ADDR_W-1:0]       cfg_rd_addr,    // word index
    output logic [CFG_DATA_W-1:0]       cfg_rd_data,

    // ── Configuration Outputs ───────────────────────────────────────────────
    // Layer dimensions
    output logic [DIM_WIDTH-1:0]        cfg_m_dim,
    output logic [DIM_WIDTH-1:0]        cfg_c_dim,
    output logic [DIM_WIDTH-1:0]        cfg_c_mlp_dim,
    output logic [DIM_WIDTH-1:0]        cfg_num_heads,
    output logic [DIM_WIDTH-1:0]        cfg_head_dim,

    // Activation / non-linear config
    output logic                        cfg_use_relu,
    output logic [7:0]                  cfg_requant_shift,
    output logic signed [DIM_WIDTH-1:0] cfg_gelu_q_scale,

    // DRAM addresses (32-bit byte addresses)
    output logic [31:0]                 cfg_dram_addr_act,
    output logic [31:0]                 cfg_dram_addr_weight,
    output logic [31:0]                 cfg_dram_addr_bias,
    output logic [31:0]                 cfg_dram_addr_out,

    // LayerNorm config
    output logic [6:0]                  cfg_ln_num_chunks,
    output logic [DIM_WIDTH-1:0]        cfg_ln_recip_c,
    output logic [9:0]                  cfg_ln_param_base,

    // Pipeline step & DMA
    output logic [3:0]                  cfg_step_sel,
    output logic [DIM_WIDTH-1:0]        cfg_xfer_len,
    output logic                        cfg_dma_ln_dest,

    // Attention mask
    output logic                        cfg_am_is_last_row_win,
    output logic                        cfg_am_is_last_col_win
);

    // =========================================================================
    // Word-index constants (match AXI-Lite register map)
    // =========================================================================
    localparam logic [5:0] W_M_DIM              = 6'd2;         // M dimension (Window^2)
    localparam logic [5:0] W_C_DIM              = 6'd3;         // C dimension (Channels)
    localparam logic [5:0] W_C_MLP_DIM          = 6'd4;         // C MLP dimension
    localparam logic [5:0] W_NUM_HEADS          = 6'd5;         // Number of attention heads
    localparam logic [5:0] W_HEAD_DIM           = 6'd6;         // Dimension per head
    localparam logic [5:0] W_USE_RELU           = 6'd7;         // 1=ReLU, 0=GELU
    localparam logic [5:0] W_REQUANT_SHIFT      = 6'd8;         // Right-shift for requant
    localparam logic [5:0] W_GELU_Q_SCALE       = 6'd9;         // I-GELU q_scale constant
    // 6'd10 -> 6'd12 might be used for future extensions
    localparam logic [5:0] W_DRAM_ACT           = 6'd13;        // DRAM base for activations
    localparam logic [5:0] W_DRAM_WEIGHT        = 6'd14;        // DRAM base for weights
    localparam logic [5:0] W_DRAM_BIAS          = 6'd15;        // DRAM base for bias
    localparam logic [5:0] W_DRAM_OUT           = 6'd16;        // DRAM base for output
    localparam logic [5:0] W_LN_NUM_CHUNKS      = 6'd17;        // LayerNorm num_chunks
    localparam logic [5:0] W_LN_RECIP_C         = 6'd18;        // LayerNorm reciprocal C
    localparam logic [5:0] W_LN_PARAM_BASE      = 6'd19;        // LayerNorm param BRAM base
    localparam logic [5:0] W_STEP_SEL           = 6'd20;        // Pipeline step selector
    localparam logic [5:0] W_XFER_LEN           = 6'd21;        // DMA transfer length (beats)
    localparam logic [5:0] W_DMA_LN_DEST        = 6'd22;        // Route weight-DMA to LN buf
    localparam logic [5:0] W_AM_IS_LAST_ROW_WIN = 6'd23;        // Bottom-edge window flag
    localparam logic [5:0] W_AM_IS_LAST_COL_WIN = 6'd24;        // Right-edge window flag

    // =========================================================================
    // Register write
    // =========================================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cfg_m_dim              <= '0;
            cfg_c_dim              <= '0;
            cfg_c_mlp_dim          <= '0;
            cfg_num_heads          <= '0;
            cfg_head_dim           <= '0;
            cfg_use_relu           <= 1'b0;
            cfg_requant_shift      <= '0;
            cfg_gelu_q_scale       <= '0;
            cfg_dram_addr_act      <= '0;
            cfg_dram_addr_weight   <= '0;
            cfg_dram_addr_bias     <= '0;
            cfg_dram_addr_out      <= '0;
            cfg_ln_num_chunks      <= '0;
            cfg_ln_recip_c         <= '0;
            cfg_ln_param_base      <= '0;
            cfg_step_sel           <= '0;
            cfg_xfer_len           <= '0;
            cfg_dma_ln_dest        <= 1'b0;
            cfg_am_is_last_row_win <= 1'b0;
            cfg_am_is_last_col_win <= 1'b0;
        end else if (cfg_wr_en) begin
            case (cfg_wr_addr)
                W_M_DIM:              cfg_m_dim              <= cfg_wr_data[DIM_WIDTH-1:0];
                W_C_DIM:              cfg_c_dim              <= cfg_wr_data[DIM_WIDTH-1:0];
                W_C_MLP_DIM:          cfg_c_mlp_dim          <= cfg_wr_data[DIM_WIDTH-1:0];
                W_NUM_HEADS:          cfg_num_heads          <= cfg_wr_data[DIM_WIDTH-1:0];
                W_HEAD_DIM:           cfg_head_dim           <= cfg_wr_data[DIM_WIDTH-1:0];
                W_USE_RELU:           cfg_use_relu           <= cfg_wr_data[0];
                W_REQUANT_SHIFT:      cfg_requant_shift      <= cfg_wr_data[7:0];
                W_GELU_Q_SCALE:       cfg_gelu_q_scale       <= cfg_wr_data[DIM_WIDTH-1:0];
                W_DRAM_ACT:           cfg_dram_addr_act      <= cfg_wr_data;
                W_DRAM_WEIGHT:        cfg_dram_addr_weight   <= cfg_wr_data;
                W_DRAM_BIAS:          cfg_dram_addr_bias     <= cfg_wr_data;
                W_DRAM_OUT:           cfg_dram_addr_out      <= cfg_wr_data;
                W_LN_NUM_CHUNKS:      cfg_ln_num_chunks      <= cfg_wr_data[6:0];
                W_LN_RECIP_C:         cfg_ln_recip_c         <= cfg_wr_data[DIM_WIDTH-1:0];
                W_LN_PARAM_BASE:      cfg_ln_param_base      <= cfg_wr_data[9:0];
                W_STEP_SEL:           cfg_step_sel           <= cfg_wr_data[3:0];
                W_XFER_LEN:           cfg_xfer_len           <= cfg_wr_data[DIM_WIDTH-1:0];
                W_DMA_LN_DEST:        cfg_dma_ln_dest        <= cfg_wr_data[0];
                W_AM_IS_LAST_ROW_WIN: cfg_am_is_last_row_win <= cfg_wr_data[0];
                W_AM_IS_LAST_COL_WIN: cfg_am_is_last_col_win <= cfg_wr_data[0];
                default: ;
            endcase
        end
    end

    // =========================================================================
    // Register read (combinational — zero-latency readback for axilite_regs)
    // =========================================================================
    always_comb begin
        case (cfg_rd_addr)
            W_M_DIM:              cfg_rd_data = {16'd0, cfg_m_dim};
            W_C_DIM:              cfg_rd_data = {16'd0, cfg_c_dim};
            W_C_MLP_DIM:          cfg_rd_data = {16'd0, cfg_c_mlp_dim};
            W_NUM_HEADS:          cfg_rd_data = {16'd0, cfg_num_heads};
            W_HEAD_DIM:           cfg_rd_data = {16'd0, cfg_head_dim};
            W_USE_RELU:           cfg_rd_data = {31'd0, cfg_use_relu};
            W_REQUANT_SHIFT:      cfg_rd_data = {24'd0, cfg_requant_shift};
            W_GELU_Q_SCALE:       cfg_rd_data = {16'd0, cfg_gelu_q_scale};
            W_DRAM_ACT:           cfg_rd_data = cfg_dram_addr_act;
            W_DRAM_WEIGHT:        cfg_rd_data = cfg_dram_addr_weight;
            W_DRAM_BIAS:          cfg_rd_data = cfg_dram_addr_bias;
            W_DRAM_OUT:           cfg_rd_data = cfg_dram_addr_out;
            W_LN_NUM_CHUNKS:      cfg_rd_data = {25'd0, cfg_ln_num_chunks};
            W_LN_RECIP_C:         cfg_rd_data = {16'd0, cfg_ln_recip_c};
            W_LN_PARAM_BASE:      cfg_rd_data = {22'd0, cfg_ln_param_base};
            W_STEP_SEL:           cfg_rd_data = {28'd0, cfg_step_sel};
            W_XFER_LEN:           cfg_rd_data = {16'd0, cfg_xfer_len};
            W_DMA_LN_DEST:        cfg_rd_data = {31'd0, cfg_dma_ln_dest};
            W_AM_IS_LAST_ROW_WIN: cfg_rd_data = {31'd0, cfg_am_is_last_row_win};
            W_AM_IS_LAST_COL_WIN: cfg_rd_data = {31'd0, cfg_am_is_last_col_win};
            default:              cfg_rd_data = 32'h00000000;
        endcase
    end

endmodule