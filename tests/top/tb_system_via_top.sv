// =============================================================================
// tb_system_via_top - single-window system integration bench
// -----------------------------------------------------------------------------
// This bench is meant to look like the board-level software flow, just without
// the board. It drops one Swin window into a tiny DRAM model, programs the CRF
// through AXI-Lite, lets the DMA path pull everything through via_top, and then
// checks the MWU writeback against the Python-generated golden window.
//
// The comments below are intentionally practical: most of the bugs this bench
// catches are layout/stride/order mistakes, so the notes call out the exact
// memory ordering assumptions instead of only naming the next block of code.
// =============================================================================
`timescale 1ns / 1ps

module tb_system_via_top;

    // =========================================================================
    // Compile-time geometry and bus sizing
    //
    // Keep these in sync with the maximum shape that system_top is compiled for.
    // The vector files can request a smaller C/Cmlp/head count at run time, but
    // the backing arrays and buffer depths still need room for the largest case.
    // =========================================================================
    localparam int DATA_WIDTH      = 8;
    localparam int ACC_WIDTH       = 32;
    localparam int DIM_WIDTH       = 16;
    localparam int SA_DIM          = 8;
    localparam int M_DIM           = 49;
    localparam int MAX_C_DIM       = 192;
    localparam int MAX_C_MLP_DIM   = 768;
    localparam int MAX_NUM_HEADS   = 6;
    localparam int MAX_HEAD_DIM    = 32;
    localparam int MAX_C_CHUNKS     = MAX_C_DIM / SA_DIM;
    localparam int MAX_C_MLP_CHUNKS = MAX_C_MLP_DIM / SA_DIM;
    localparam int M_TILES      = (M_DIM + SA_DIM - 1) / SA_DIM; // 4
    localparam int SM_VECTOR_DIM   = 49;
    localparam int RPB_ROW_STRIDE = ((SM_VECTOR_DIM + SA_DIM - 1) / SA_DIM) * SA_DIM;
    localparam int RPB_ROW_WORDS = RPB_ROW_STRIDE / SA_DIM;
    localparam int RPB_HEAD_WORDS = SM_VECTOR_DIM * RPB_ROW_WORDS;
    localparam int REQUANT_CHANNELS = 3072;
    localparam int PHASE_COUNT = 16;
    localparam int AXI_LITE_ADDR_W = 8;
    localparam int AXI_LITE_DATA_W = 32;
    localparam int AXI_DATA_W      = 64;
    localparam int AXI_ADDR_W      = 32;
    localparam int BUF_ADDR_W      = 12;
    localparam int REQUANT_ROW_W = SA_DIM * (32 + 8 + DATA_WIDTH + 1);
    localparam int REQUANT_PAD_W = ((REQUANT_ROW_W + AXI_DATA_W - 1) / AXI_DATA_W) * AXI_DATA_W;
    localparam int REQUANT_BEATS_PER_ROW = (REQUANT_ROW_W + AXI_DATA_W - 1) / AXI_DATA_W;
    localparam int REQUANT_PHASE_STRIDE_BEATS = ((REQUANT_CHANNELS + SA_DIM - 1) / SA_DIM) * REQUANT_BEATS_PER_ROW;

    // Local buffer layout seen by via_top.
    //
    // These strides are deliberately spelled out in the bench instead of hidden
    // in a package, because this is where we usually notice drift between the
    // hardware address generators and the software vector dumper.
    localparam int FMIB_ROW_STRIDE = MAX_C_DIM;
    localparam int WT_ROW_STRIDE   = SA_DIM;             // PIPO tile-local row stride
    localparam int BIAS_ROW_STRIDE = RPB_ROW_STRIDE;      // 64
    localparam int OB_ROW_STRIDE   = MAX_C_DIM;
    localparam int AB_ROW_STRIDE   = MAX_C_DIM;
    localparam int AB_H_ROW_STRIDE = MAX_C_MLP_DIM;

    localparam int FMIB_DEPTH = M_TILES * SA_DIM * MAX_C_CHUNKS;
    localparam int WT_DEPTH   = 2 * MAX_C_MLP_DIM;
    // BIAS buffer holds Q/K/V/PROJ/MLP biases plus per-head RPB matrices.
    localparam int BIAS_RPB_BASE = 128;
    localparam int BIAS_TOTAL_CHUNKS = BIAS_RPB_BASE + MAX_NUM_HEADS * RPB_HEAD_WORDS;
    localparam int BIAS_DEPTH = (MAX_C_MLP_CHUNKS > RPB_HEAD_WORDS) ? MAX_C_MLP_CHUNKS : RPB_HEAD_WORDS;
    localparam int OB_DEPTH   = M_DIM * MAX_C_CHUNKS;
    localparam int AB_C_SLOT_WORDS = M_DIM * MAX_C_CHUNKS;
    localparam int AB_H_SLOT_WORDS = M_DIM * MAX_C_MLP_CHUNKS;
    localparam int AB_SLOT_WORDS = AB_C_SLOT_WORDS;
    localparam int AB_DEPTH   = AB_H_SLOT_WORDS + AB_C_SLOT_WORDS;

    // Buffer base addresses inside the activation and bias memories.
    //
    // Several phases reuse the same physical activation slots. That reuse is
    // legal only because the controller phases are serialized, so the names here
    // document the logical phase owner more than a unique address region.
    localparam int BIAS_Q_BASE  = 0;
    localparam int BIAS_K_BASE  = MAX_C_CHUNKS;
    localparam int BIAS_V_BASE  = 2 * MAX_C_CHUNKS;
    localparam int BIAS_PROJ_BASE = 3 * MAX_C_CHUNKS;
    localparam int BIAS_M1_BASE = 4 * MAX_C_CHUNKS;
    localparam int BIAS_M2_BASE = 4 * MAX_C_CHUNKS + MAX_C_MLP_CHUNKS;

    localparam int AB_Q_BASE   = 0;
    localparam int AB_K_BASE   = 1 * AB_C_SLOT_WORDS;
    localparam int AB_V_BASE   = 2 * AB_C_SLOT_WORDS;
    localparam int AB_REUSE_BASE = AB_H_SLOT_WORDS;
    localparam int AB_S_BASE   = 3 * AB_C_SLOT_WORDS;
    localparam int AB_Z_BASE   = AB_REUSE_BASE;
    localparam int AB_N1_BASE  = AB_REUSE_BASE;
    localparam int AB_H_BASE   = AB_Q_BASE;
    localparam int AB_OUT_BASE = AB_REUSE_BASE;

    localparam int LN_MAX_CHUNKS   = 1536 / SA_DIM;
    localparam int LN_PARAM_DEPTH  = 1024;
    localparam int LN_CHUNK_CNT_W  = $clog2(LN_MAX_CHUNKS + 1);
    localparam int LN_PARAM_ADDR_W = $clog2(LN_MAX_CHUNKS);
    localparam int LN_PARAM_ROW_W  = SA_DIM * (DATA_WIDTH + 16); // 384b: 16 INT8 M_gamma + 16 INT16 b_int
    localparam int SM_ROW_LEN_W    = $clog2(SM_VECTOR_DIM + 1);

    // Derived AXI packing constants.
    //
    // Every helper below goes through these values before touching sim_dram. That
    // keeps the same bench usable when the platform changes AXI_DATA_W; otherwise
    // a "works on 64-bit AXI" packing mistake can hide for a long time.
    localparam int BYTES_PER_BEAT  = AXI_DATA_W / 8;                 // 8 (AXI=64) or 16 (AXI=128)
    localparam int ELEMS_PER_BEAT  = AXI_DATA_W / DATA_WIDTH;        // bytes/beat (DATA_WIDTH=8)
    localparam int BEATS_PER_ROW   = (SA_DIM * DATA_WIDTH + AXI_DATA_W - 1) / AXI_DATA_W; // 16-elem row span
    localparam int BIAS_WIDTH      = 32;
    localparam int ELEMS_PER_BIAS_BEAT = AXI_DATA_W / BIAS_WIDTH;
    localparam int BIAS_BEATS_PER_ROW = (SA_DIM * BIAS_WIDTH + AXI_DATA_W - 1) / AXI_DATA_W;
    localparam int DRAM_ADDR_SHIFT = $clog2(BYTES_PER_BEAT);         // byte-->word index shift

    localparam int MAX_BURST_LEN = 15;

    localparam int CLK_PERIOD      = 10;
    localparam int TIMEOUT_CYCLES  = 2_000_000;

    // AXI-Lite register byte addresses
    localparam int W_CTRL              = 'h00;
    localparam int W_STATUS            = 'h04;
    localparam int W_M_DIM             = 'h08;
    localparam int W_C_DIM             = 'h0C;
    localparam int W_C_MLP_DIM         = 'h10;
    localparam int W_NUM_HEADS         = 'h14;
    localparam int W_HEAD_DIM          = 'h18;
    localparam int W_USE_RELU          = 'h1C;
    localparam int W_DRAM_REQUANT      = 'h20;
    localparam int W_GELU_Q_SCALE      = 'h24;
    localparam int W_DRAM_ACT          = 'h34;
    localparam int W_DRAM_OUT          = 'h40;
    localparam int W_LN_NUM_CHUNKS     = 'h44;
    localparam int W_LN_CFG            = 'h48;  // word 18: packed C2 LN cfg {n_gamma[20:16], z_y[15:8], z_x[7:0]}
    localparam int W_AM_IS_LAST_ROW_WIN= 'h5C;
    localparam int W_AM_IS_LAST_COL_WIN= 'h60;
    localparam int W_DRAM_WT_Q         = 'h64;
    localparam int W_DRAM_WT_K         = 'h68;
    localparam int W_DRAM_WT_V         = 'h6C;
    localparam int W_DRAM_WT_PROJ      = 'h70;
    localparam int W_DRAM_WT_M1        = 'h74;
    localparam int W_DRAM_WT_M2        = 'h78;
    localparam int W_DRAM_BIAS_Q       = 'h7C;
    localparam int W_DRAM_BIAS_K       = 'h80;
    localparam int W_DRAM_BIAS_V       = 'h84;
    localparam int W_DRAM_BIAS_M1      = 'h88;
    localparam int W_DRAM_BIAS_M2      = 'h8C;
    localparam int W_DRAM_LN_NORM1     = 'h90;
    localparam int W_DRAM_LN_NORM2     = 'h94;
    localparam int W_USE_SHIFT_WIN     = 'h98;
    localparam int W_SOFTMAX_SCALE_M   = 'h9C;
    localparam int W_SOFTMAX_SCALE_SHIFT = 'hA0;
    localparam int W_NEW_BLOCK         = 'hA4;
    localparam int W_RESIDUAL_SEL      = 'hA8;
    localparam int W_RESIDUAL_A_MULT   = 'hAC;
    localparam int W_RESIDUAL_A_CFG    = 'hB0;
    localparam int W_RESIDUAL_B_MULT   = 'hB4;
    localparam int W_RESIDUAL_B_CFG    = 'hB8;
    localparam int W_RESIDUAL_OUT_CFG  = 'hBC;
    localparam int W_LN2_CFG           = 'hC0;
    localparam int W_DRAM_BIAS_PROJ    = 'hC4;
    localparam int W_DRAM_BIAS_RPB     = 'hC8;
    localparam int W_DRAM_GELU_LUT     = 'hCC;

    // DRAM base addresses.
    //
    // The gaps are intentionally generous. They make waveform debugging easier
    // and prevent a bad burst length from quietly overlapping a neighboring
    // payload before the final compare has a chance to complain.
    localparam logic [31:0] DRAM_WT_Q      = 32'h0001_0000;
    localparam logic [31:0] DRAM_WT_K      = 32'h0004_0000;
    localparam logic [31:0] DRAM_WT_V      = 32'h0007_0000;
    localparam logic [31:0] DRAM_WT_PROJ   = 32'h000A_0000;
    localparam logic [31:0] DRAM_WT_M1     = 32'h000D_0000;
    localparam logic [31:0] DRAM_WT_M2     = 32'h0010_0000;
    localparam logic [31:0] DRAM_BIAS_Q    = 32'h0013_0000;
    localparam logic [31:0] DRAM_BIAS_K    = 32'h0016_0000;
    localparam logic [31:0] DRAM_BIAS_V    = 32'h0019_0000;
    localparam logic [31:0] DRAM_BIAS_PROJ = 32'h001C_0000;
    localparam logic [31:0] DRAM_BIAS_M1   = 32'h001F_0000;
    localparam logic [31:0] DRAM_BIAS_M2   = 32'h0022_0000;
    localparam logic [31:0] DRAM_BIAS_RPB  = 32'h0025_0000;
    localparam logic [31:0] DRAM_LN_NORM1  = 32'h0028_0000;
    localparam logic [31:0] DRAM_LN_NORM2  = 32'h002B_0000;
    localparam logic [31:0] DRAM_REQUANT   = 32'h002E_0000;
    localparam logic [31:0] DRAM_GELU_LUT  = 32'h0033_0000;
    localparam logic [31:0] DRAM_ACT       = 32'h0034_0000;
    localparam logic [31:0] DRAM_OUT       = 32'h0038_0000;

    // Swin-T config
    localparam logic [15:0] T_M        = 16'd49;
    localparam logic [15:0] T_C        = 16'd96;
    localparam logic [15:0] T_C_MLP    = 16'd384;
    localparam logic [15:0] T_HEADS    = 16'd3;
    localparam logic [15:0] T_HEAD_DIM = 16'd32;
    localparam logic [6:0]  T_LN_CHUNKS= T_C / SA_DIM; // 12
    localparam logic [31:0] T_LN_CFG   = 32'h0000_0000; // C2 LN packed cfg (z_x=0, z_y=0, n_gamma=0)

    localparam string VEC_DIR_DEFAULT = "software_verifications/top/full_swin_vectors/s0_b0/w000";
    string vec_dir;
    string shared_vec_dir;

    // =========================================================================
    // Clock & reset
    // =========================================================================
    logic clk  = 1'b0;
    logic rst_n = 1'b0;
    always #(CLK_PERIOD/2) clk = ~clk;

    // =========================================================================
    // AXI-Lite master signals
    // =========================================================================
    logic [AXI_LITE_ADDR_W-1:0] s_axi_awaddr  = '0;
    logic                       s_axi_awvalid = 1'b0;
    logic                       s_axi_awready;
    logic [AXI_LITE_DATA_W-1:0] s_axi_wdata   = '0;
    logic [3:0]                 s_axi_wstrb   = 4'hF;
    logic                       s_axi_wvalid  = 1'b0;
    logic                       s_axi_wready;
    logic [1:0]                 s_axi_bresp;
    logic                       s_axi_bvalid;
    logic                       s_axi_bready  = 1'b1;
    logic [AXI_LITE_ADDR_W-1:0] s_axi_araddr  = '0;
    logic                       s_axi_arvalid = 1'b0;
    logic                       s_axi_arready;
    logic [AXI_LITE_DATA_W-1:0] s_axi_rdata;
    logic [1:0]                 s_axi_rresp;
    logic                       s_axi_rvalid;
    logic                       s_axi_rready  = 1'b1;

    // =========================================================================
    // AXI4 MRU read slave signals
    // =========================================================================
    logic [AXI_ADDR_W-1:0] m_axi_mru_araddr;
    logic [7:0]            m_axi_mru_arlen;
    logic [2:0]            m_axi_mru_arsize;
    logic [1:0]            m_axi_mru_arburst;
    logic                  m_axi_mru_arvalid;
    logic                  m_axi_mru_arready = 1'b1;
    logic [AXI_DATA_W-1:0] m_axi_mru_rdata;
    logic [1:0]            m_axi_mru_rresp   = 2'b00;
    logic                  m_axi_mru_rvalid  = 1'b0;
    logic                  m_axi_mru_rlast   = 1'b0;
    logic                  m_axi_mru_rready;

    // =========================================================================
    // AXI4 MWU write slave signals
    // =========================================================================
    logic [AXI_ADDR_W-1:0]   m_axi_mwu_awaddr;
    logic [7:0]              m_axi_mwu_awlen;
    logic [2:0]              m_axi_mwu_awsize;
    logic [1:0]              m_axi_mwu_awburst;
    logic                    m_axi_mwu_awvalid;
    logic                    m_axi_mwu_awready = 1'b1;
    logic [AXI_DATA_W-1:0]   m_axi_mwu_wdata;
    logic [AXI_DATA_W/8-1:0] m_axi_mwu_wstrb;
    logic                    m_axi_mwu_wvalid;
    logic                    m_axi_mwu_wlast;
    logic                    m_axi_mwu_wready  = 1'b1;
    logic [1:0]              m_axi_mwu_bresp   = 2'b00;
    logic                    m_axi_mwu_bvalid  = 1'b0;
    logic                    m_axi_mwu_bready;
    logic                    irq;

    // =========================================================================
    // Simulated DRAM.
    //
    // The MRU and MWU stubs below both talk to this array. Treat the index as an
    // AXI beat number, not a byte address; all byte-to-word conversion goes
    // through DRAM_ADDR_SHIFT so address math stays honest.
    // =========================================================================
    localparam int DRAM_BYTES = 4 * 1024 * 1024;
    localparam int DRAM_WORDS = DRAM_BYTES / BYTES_PER_BEAT;
    logic [AXI_DATA_W-1:0] sim_dram [0:DRAM_WORDS-1];

    // Writeback bookkeeping.
    //
    // The final data itself lands in sim_dram at DRAM_OUT. wb_beat_cnt just tells
    // the checker how far the MWU actually wrote.
    logic [7:0] writeback_mem [0:M_DIM*MAX_C_DIM-1];
    int         wb_beat_cnt;

    // Raw vector-file storage before it is repacked into AXI beat order.
    //
    // These arrays mirror the .mem files rather than the hardware memories. The
    // pack_* tasks are the translation layer between Python's flat dumps and the
    // buffer subsystem's tiled layout.
    logic [31:0] cfg_words [0:63];
    logic [7:0] mem_fmib_x [0:M_TILES*MAX_C_DIM*SA_DIM-1];
    logic [7:0] mem_w_q    [0:MAX_C_DIM*MAX_C_DIM-1];
    logic [7:0] mem_w_k    [0:MAX_C_DIM*MAX_C_DIM-1];
    logic [7:0] mem_w_v    [0:MAX_C_DIM*MAX_C_DIM-1];
    logic [7:0] mem_w_o    [0:MAX_C_DIM*MAX_C_DIM-1];
    logic [7:0] mem_w_m1   [0:MAX_C_DIM*MAX_C_MLP_DIM-1];
    logic [7:0] mem_w_m2   [0:MAX_C_MLP_DIM*MAX_C_DIM-1];
    logic [31:0] mem_b_q   [0:MAX_C_DIM-1];
    logic [31:0] mem_b_k   [0:MAX_C_DIM-1];
    logic [31:0] mem_b_v   [0:MAX_C_DIM-1];
    logic [31:0] mem_b_o   [0:MAX_C_DIM-1];
    logic [31:0] mem_b_m1  [0:MAX_C_MLP_DIM-1];
    logic [31:0] mem_b_m2  [0:MAX_C_DIM-1];
    logic [31:0] mem_b_rpb [0:MAX_NUM_HEADS*SM_VECTOR_DIM*RPB_ROW_STRIDE-1];
    localparam int GELU_LUT_INDEX_SHIFT = 2;
    localparam int GELU_LUT_DEPTH = 1 << (DATA_WIDTH - GELU_LUT_INDEX_SHIFT);
    logic [7:0] mem_gelu_lut [0:GELU_LUT_DEPTH-1];
    logic [31:0] mem_requant_multiplier [0:PHASE_COUNT*REQUANT_CHANNELS-1];
    logic [7:0] mem_requant_shift [0:PHASE_COUNT*REQUANT_CHANNELS-1];
    logic [7:0] mem_requant_zero_point [0:PHASE_COUNT*REQUANT_CHANNELS-1];
    logic [0:0] mem_requant_use_dyadic [0:PHASE_COUNT*REQUANT_CHANNELS-1];
    logic [0:0] mem_residual_enable [0:1];
    logic [31:0] mem_residual_a_multiplier [0:1];
    logic [7:0] mem_residual_a_shift [0:1];
    logic [7:0] mem_residual_a_zero_point [0:1];
    logic [31:0] mem_residual_b_multiplier [0:1];
    logic [7:0] mem_residual_b_shift [0:1];
    logic [7:0] mem_residual_b_zero_point [0:1];
    logic [7:0] mem_residual_out_zero_point [0:1];
    logic [LN_PARAM_ROW_W-1:0] mem_ln1 [0:MAX_C_CHUNKS-1];
    logic [LN_PARAM_ROW_W-1:0] mem_ln2 [0:MAX_C_CHUNKS-1];
    logic [7:0] mem_expect  [0:M_DIM*MAX_C_DIM-1];

    function automatic int vec_c_dim();
        vec_c_dim = int'(cfg_words[3]);
    endfunction

    function automatic int vec_c_mlp_dim();
        vec_c_mlp_dim = int'(cfg_words[4]);
    endfunction

    function automatic int vec_num_heads();
        vec_num_heads = int'(cfg_words[5]);
    endfunction

    function automatic int vec_head_dim();
        vec_head_dim = int'(cfg_words[6]);
    endfunction

    function automatic int vec_ln_num_chunks();
        vec_ln_num_chunks = int'(cfg_words[17]);
    endfunction

    function automatic int vec_c_chunks();
        vec_c_chunks = (vec_c_dim() + SA_DIM - 1) / SA_DIM;
    endfunction

    // =========================================================================
    // MRU AXI4 read slave.
    //
    // This is a deliberately small memory model: it accepts an address channel
    // beat, then returns one data beat per cycle while the DUT keeps rready high.
    // Good enough for throughput/layout checking, but still close enough to AXI
    // that broken burst lengths show up in the waveform.
    // =========================================================================
    logic        mru_burst_active = 1'b0;
    logic [31:0] mru_addr         = '0;
    logic [7:0]  mru_beats_left   = '0;

    always_ff @(posedge clk) begin
        m_axi_mru_rvalid <= 1'b0;
        m_axi_mru_rlast  <= 1'b0;
        if (!mru_burst_active) begin
            if (m_axi_mru_arvalid && m_axi_mru_arready) begin
                mru_burst_active <= 1'b1;
                mru_addr         <= m_axi_mru_araddr;
                mru_beats_left   <= m_axi_mru_arlen;
            end
        end else begin
            if (m_axi_mru_rready || !m_axi_mru_rvalid) begin
                m_axi_mru_rdata  <= sim_dram[(mru_addr >> DRAM_ADDR_SHIFT) & (DRAM_WORDS-1)];
                m_axi_mru_rvalid <= 1'b1;
                m_axi_mru_rresp  <= 2'b00;
                if (mru_beats_left == 0) begin
                    m_axi_mru_rlast  <= 1'b1;
                    mru_burst_active <= 1'b0;
                end else begin
                    mru_beats_left <= mru_beats_left - 1'b1;
                    mru_addr       <= mru_addr + BYTES_PER_BEAT;
                end
            end
        end
    end

    // =========================================================================
    // MWU AXI4 write slave.
    //
    // The write side is where the final output returns to "DRAM". We ignore
    // wstrb because the accelerator writes complete beats for this test; if that
    // ever changes, this is the first place to tighten the model.
    // =========================================================================
    logic        mwu_burst_active_w = 1'b0;
    logic [31:0] mwu_wr_addr        = '0;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            m_axi_mwu_bvalid  <= 1'b0;
            mwu_burst_active_w <= 1'b0;
            mwu_wr_addr        <= '0;
            wb_beat_cnt        <= 0;
        end else begin
            // Let the DUT retire the previous response before creating another.
            if (m_axi_mwu_bvalid && m_axi_mwu_bready)
                m_axi_mwu_bvalid <= 1'b0;

            // Latch the burst start address. The data channel advances it beat by
            // beat so the final sim_dram layout matches a normal AXI memory.
            if (m_axi_mwu_awvalid && m_axi_mwu_awready && !mwu_burst_active_w) begin
                mwu_burst_active_w <= 1'b1;
                mwu_wr_addr        <= m_axi_mwu_awaddr;
            end

            // Store each W beat immediately. The non-blocking write is why the
            // checker waits a few cycles before reading DRAM_OUT.
            if (m_axi_mwu_wvalid && m_axi_mwu_wready) begin
                sim_dram[(mwu_wr_addr >> DRAM_ADDR_SHIFT) & (DRAM_WORDS-1)] <= m_axi_mwu_wdata;
                mwu_wr_addr <= mwu_wr_addr + BYTES_PER_BEAT;
                wb_beat_cnt <= wb_beat_cnt + 1;

                if (m_axi_mwu_wlast) begin
                    mwu_burst_active_w <= 1'b0;
                    m_axi_mwu_bvalid   <= 1'b1;
                end
            end
        end
    end

    // =========================================================================
    // DUT
    // =========================================================================
    system_top #(
        .DATA_WIDTH      (DATA_WIDTH),
        .ACC_WIDTH       (ACC_WIDTH),
        .DIM_WIDTH       (DIM_WIDTH),
        .SA_DIM          (SA_DIM),
        .M_MAX           (M_DIM),
        .C_MAX           (MAX_C_DIM),
        .C_MLP_MAX       (MAX_C_MLP_DIM),
        .SM_VECTOR_DIM   (SM_VECTOR_DIM),
        .REQUANT_CHANNELS(REQUANT_CHANNELS),
        .AXI_LITE_ADDR_W (AXI_LITE_ADDR_W),
        .AXI_LITE_DATA_W (AXI_LITE_DATA_W),
        .AXI_DATA_W      (AXI_DATA_W),
        .AXI_ADDR_W      (AXI_ADDR_W),
        .BUF_ADDR_W      (BUF_ADDR_W),
        .MAX_BURST_LEN   (MAX_BURST_LEN)
    ) dut (
        .clk             (clk),
        .rst_n           (rst_n),
        .s_axi_awaddr    (s_axi_awaddr),
        .s_axi_awvalid   (s_axi_awvalid),
        .s_axi_awready   (s_axi_awready),
        .s_axi_wdata     (s_axi_wdata),
        .s_axi_wstrb     (s_axi_wstrb),
        .s_axi_wvalid    (s_axi_wvalid),
        .s_axi_wready    (s_axi_wready),
        .s_axi_bresp     (s_axi_bresp),
        .s_axi_bvalid    (s_axi_bvalid),
        .s_axi_bready    (s_axi_bready),
        .s_axi_araddr    (s_axi_araddr),
        .s_axi_arvalid   (s_axi_arvalid),
        .s_axi_arready   (s_axi_arready),
        .s_axi_rdata     (s_axi_rdata),
        .s_axi_rresp     (s_axi_rresp),
        .s_axi_rvalid    (s_axi_rvalid),
        .s_axi_rready    (s_axi_rready),
        .m_axi_mru_araddr  (m_axi_mru_araddr),
        .m_axi_mru_arlen   (m_axi_mru_arlen),
        .m_axi_mru_arsize  (m_axi_mru_arsize),
        .m_axi_mru_arburst (m_axi_mru_arburst),
        .m_axi_mru_arvalid (m_axi_mru_arvalid),
        .m_axi_mru_arready (m_axi_mru_arready),
        .m_axi_mru_rdata   (m_axi_mru_rdata),
        .m_axi_mru_rresp   (m_axi_mru_rresp),
        .m_axi_mru_rvalid  (m_axi_mru_rvalid),
        .m_axi_mru_rlast   (m_axi_mru_rlast),
        .m_axi_mru_rready  (m_axi_mru_rready),
        .m_axi_mwu_awaddr  (m_axi_mwu_awaddr),
        .m_axi_mwu_awlen   (m_axi_mwu_awlen),
        .m_axi_mwu_awsize  (m_axi_mwu_awsize),
        .m_axi_mwu_awburst (m_axi_mwu_awburst),
        .m_axi_mwu_awvalid (m_axi_mwu_awvalid),
        .m_axi_mwu_awready (m_axi_mwu_awready),
        .m_axi_mwu_wdata   (m_axi_mwu_wdata),
        .m_axi_mwu_wstrb   (m_axi_mwu_wstrb),
        .m_axi_mwu_wvalid  (m_axi_mwu_wvalid),
        .m_axi_mwu_wlast   (m_axi_mwu_wlast),
        .m_axi_mwu_wready  (m_axi_mwu_wready),
        .m_axi_mwu_bresp   (m_axi_mwu_bresp),
        .m_axi_mwu_bvalid  (m_axi_mwu_bvalid),
        .m_axi_mwu_bready  (m_axi_mwu_bready),
        .irq               (irq)
    );

    // =========================================================================
    // AXI-Lite write helper.
    //
    // The CRF programming sequence is long, so the handshake noise lives here.
    // Both address and data channels are issued together, then the task waits for
    // each side independently just like a simple software driver would.
    // =========================================================================
    task automatic axi_write(
        input logic [AXI_LITE_ADDR_W-1:0] addr,
        input logic [AXI_LITE_DATA_W-1:0] data
    );
        int b_wait_cycles;
        @(posedge clk);
        s_axi_awaddr  <= addr;
        s_axi_awvalid <= 1'b1;
        s_axi_wdata   <= data;
        s_axi_wstrb   <= 4'hF;
        s_axi_wvalid  <= 1'b1;
        fork
            begin
                int aw_wait_cycles;
                aw_wait_cycles = 0;
                while (!s_axi_awready && aw_wait_cycles < 256) begin
                    @(posedge clk);
                    aw_wait_cycles++;
                end
                if (!s_axi_awready)
                    $fatal(1, "[TB] AXI-Lite AW timeout addr=0x%0h", addr);
                @(posedge clk);
                s_axi_awvalid <= 1'b0;
            end
            begin
                int w_wait_cycles;
                w_wait_cycles = 0;
                while (!s_axi_wready && w_wait_cycles < 256) begin
                    @(posedge clk);
                    w_wait_cycles++;
                end
                if (!s_axi_wready)
                    $fatal(1, "[TB] AXI-Lite W timeout addr=0x%0h data=0x%0h", addr, data);
                @(posedge clk);
                s_axi_wvalid <= 1'b0;
            end
        join
        b_wait_cycles = 0;
        while (!s_axi_bvalid && b_wait_cycles < 256) begin
            @(posedge clk);
            b_wait_cycles++;
        end
        if (!s_axi_bvalid)
            $fatal(1, "[TB] AXI-Lite B timeout addr=0x%0h data=0x%0h", addr, data);
        @(posedge clk);
    endtask

    // =========================================================================
    // AXI-Lite read helper.
    //
    // Used mostly on timeout paths. Keeping it real AXI-Lite instead of peeking
    // into dut internals makes the failure print match what firmware could see.
    // =========================================================================
    task automatic axi_read(
        input  logic [AXI_LITE_ADDR_W-1:0] addr,
        output logic [AXI_LITE_DATA_W-1:0] rdata
    );
        int ar_wait_cycles;
        int r_wait_cycles;
        @(posedge clk);
        s_axi_araddr  <= addr;
        s_axi_arvalid <= 1'b1;
        ar_wait_cycles = 0;
        while (!s_axi_arready && ar_wait_cycles < 256) begin
            @(posedge clk);
            ar_wait_cycles++;
        end
        if (!s_axi_arready)
            $fatal(1, "[TB] AXI-Lite AR timeout addr=0x%0h", addr);
        @(posedge clk);
        s_axi_arvalid <= 1'b0;
        r_wait_cycles = 0;
        while (!s_axi_rvalid && r_wait_cycles < 256) begin
            @(posedge clk);
            r_wait_cycles++;
        end
        if (!s_axi_rvalid)
            $fatal(1, "[TB] AXI-Lite R timeout addr=0x%0h", addr);
        rdata = s_axi_rdata;
    endtask

    // =========================================================================
    // DRAM packing helpers.
    //
    // Most failures in this test are off-by-one tile or lane problems. The
    // helpers below keep each source-file convention next to the corresponding
    // AXI beat layout so a bad compare can be traced back by hand.
    // =========================================================================

    // Generic row-major byte packer. A caller gives us logical rows of SA_DIM
    // lanes, and we spill those lanes into however many AXI beats the platform
    // requires. Padding lanes are left at zero.
    task automatic pack_bytes_to_dram(
        input logic [31:0] base_addr,
        input int          num_bytes,
        input logic [7:0]  src []
    );
        int num_rows;
        int beat_idx;
        num_rows = (num_bytes + SA_DIM - 1) / SA_DIM;
        beat_idx = 0;
        for (int row = 0; row < num_rows; row++) begin
            for (int s = 0; s < BEATS_PER_ROW; s++) begin
                logic [AXI_DATA_W-1:0] word;
                word = '0;
                for (int e = 0; e < ELEMS_PER_BEAT; e++) begin
                    int lane;
                    int idx;
                    lane = s * ELEMS_PER_BEAT + e;
                    idx  = row * SA_DIM + lane;
                    if (lane < SA_DIM && idx < num_bytes)
                        word[e*8 +: 8] = src[idx];
                end
                sim_dram[((base_addr >> DRAM_ADDR_SHIFT) + beat_idx) & (DRAM_WORDS-1)] = word;
                beat_idx++;
            end
        end
    endtask

    // FMIB is the odd one: the input file is already dumped in the column-major
    // order expected by MODE_COL. Do not "simplify" this into row-major packing;
    // that would make the first Q GEMM consume the right bytes in the wrong
    // channel order.
    task automatic pack_fmib_to_dram();
        int c_dim;
        int beat_idx;
        c_dim = vec_c_dim();
        beat_idx = 0;
        for (int col = 0; col < c_dim; col++) begin
            for (int mt = 0; mt < M_TILES; mt++) begin
                for (int s = 0; s < BEATS_PER_ROW; s++) begin
                    logic [AXI_DATA_W-1:0] word;
                    word = '0;
                    for (int e = 0; e < ELEMS_PER_BEAT; e++) begin
                        int lane;
                        int src_idx;
                        lane = s * ELEMS_PER_BEAT + e;
                        if (lane < SA_DIM) begin
                            src_idx = (mt * c_dim + col) * SA_DIM + lane;
                            word[e*8 +: 8] = mem_fmib_x[src_idx];
                        end
                    end
                    sim_dram[((DRAM_ACT >> DRAM_ADDR_SHIFT) + beat_idx) & (DRAM_WORDS-1)] = word;
                    beat_idx++;
                end
            end
        end
        $display("[TB] Packed FMIB: %0d beats at 0x%08h", beat_idx, DRAM_ACT);
    endtask

    // Weight matrices are tiled over output columns. For each SA_DIM-wide column
    // chunk we stream all K rows, matching the preloader's tile-major view.
    task automatic pack_weight_to_dram(
        input logic [31:0] base_addr,
        input int rows, input int cols,
        input logic [7:0] src [],
        input string name
    );
        int beat_idx;
        int chunks;
        chunks = (cols + SA_DIM - 1) / SA_DIM;
        beat_idx = 0;
        for (int ch = 0; ch < chunks; ch++) begin
            for (int row = 0; row < rows; row++) begin
                for (int s = 0; s < BEATS_PER_ROW; s++) begin
                    logic [AXI_DATA_W-1:0] word;
                    word = '0;
                    for (int e = 0; e < ELEMS_PER_BEAT; e++) begin
                        int lane;
                        int c;
                        lane = s * ELEMS_PER_BEAT + e;
                        if (lane < SA_DIM) begin
                            c = ch * SA_DIM + lane;
                            if (c < cols)
                                word[e*8 +: 8] = src[row * cols + c];
                        end
                    end
                    sim_dram[((base_addr >> DRAM_ADDR_SHIFT) + beat_idx) & (DRAM_WORDS-1)] = word;
                    beat_idx++;
                end
            end
        end
        $display("[TB] Packed WT %-5s: %0d beats at 0x%08h", name, beat_idx, base_addr);
    endtask

    // Bias values are int32, so a "row" of SA_DIM bias lanes is wider than an
    // activation row. The loop shape mirrors pack_bytes_to_dram but uses
    // ELEMS_PER_BIAS_BEAT.
    task automatic pack_bias_to_dram(
        input logic [31:0] base_addr,
        input int length,
        input logic [31:0] src [],
        input string name
    );
        int num_rows;
        int beat_idx;
        num_rows = (length + SA_DIM - 1) / SA_DIM;
        beat_idx = 0;
        for (int row = 0; row < num_rows; row++) begin
            for (int s = 0; s < BIAS_BEATS_PER_ROW; s++) begin
                logic [AXI_DATA_W-1:0] word;
                word = '0;
                for (int e = 0; e < ELEMS_PER_BIAS_BEAT; e++) begin
                    int lane;
                    int idx;
                    lane = s * ELEMS_PER_BIAS_BEAT + e;
                    if (lane < SA_DIM) begin
                        idx = row * SA_DIM + lane;
                        if (idx < length)
                            word[e*BIAS_WIDTH +: BIAS_WIDTH] = src[idx];
                    end
                end
                sim_dram[((base_addr >> DRAM_ADDR_SHIFT) + beat_idx) & (DRAM_WORDS-1)] = word;
                beat_idx++;
            end
        end
        $display("[TB] Packed BIAS %-5s: %0d beats at 0x%08h", name, beat_idx, base_addr);
    endtask

    task automatic pack_rpb_to_dram(
        input logic [31:0] base_addr,
        input logic [31:0] src [],
        input string name
    );
        int beat_idx;
        beat_idx = 0;
        for (int head = 0; head < vec_num_heads(); head++) begin
            for (int row = 0; row < SM_VECTOR_DIM; row++) begin
                for (int chunk = 0; chunk < RPB_ROW_WORDS; chunk++) begin
                    for (int s = 0; s < BIAS_BEATS_PER_ROW; s++) begin
                        logic [AXI_DATA_W-1:0] word;
                        word = '0;
                        for (int e = 0; e < ELEMS_PER_BIAS_BEAT; e++) begin
                            int lane;
                            int col;
                            int idx;
                            lane = s * ELEMS_PER_BIAS_BEAT + e;
                            col = chunk * SA_DIM + lane;
                            idx = head * SM_VECTOR_DIM * RPB_ROW_STRIDE + row * RPB_ROW_STRIDE + col;
                            if (col < SM_VECTOR_DIM)
                                word[e*BIAS_WIDTH +: BIAS_WIDTH] = src[idx];
                        end
                        sim_dram[((base_addr >> DRAM_ADDR_SHIFT) + beat_idx) & (DRAM_WORDS-1)] = word;
                        beat_idx++;
                    end
                end
            end
        end
        $display("[TB] Packed BIAS %-5s: %0d beats at 0x%08h", name, beat_idx, base_addr);
    endtask

    // LayerNorm params are stored as one packed record per channel chunk:
    // gamma first, then beta. The DUT expects the split that way, so copy by bit
    // position rather than by byte array to avoid endian guessing.
    task automatic pack_ln_to_dram(
        input logic [31:0] base_addr,
        input int num_chunks,
        input logic [LN_PARAM_ROW_W-1:0] src [],
        input string name
    );
        localparam int GAMMA_BITS  = SA_DIM * DATA_WIDTH;          // 128
        localparam int BETA_BITS   = SA_DIM * 16;                  // 256
        localparam int BEATS_GAMMA = (GAMMA_BITS + AXI_DATA_W - 1) / AXI_DATA_W;
        localparam int BEATS_BETA  = (BETA_BITS  + AXI_DATA_W - 1) / AXI_DATA_W;
        int beat_idx;
        logic [AXI_DATA_W-1:0] word;
        beat_idx = 0;
        for (int ch = 0; ch < num_chunks; ch++) begin
            //  γ beats 
            for (int s = 0; s < BEATS_GAMMA; s++) begin
                word = '0;
                for (int b = 0; b < AXI_DATA_W; b++) begin
                    int bit_in_gamma = s*AXI_DATA_W + b;
                    if (bit_in_gamma < GAMMA_BITS)
                        word[b] = src[ch][bit_in_gamma];
                end
                sim_dram[((base_addr >> DRAM_ADDR_SHIFT) + beat_idx) & (DRAM_WORDS-1)] = word;
                beat_idx++;
            end
            //  β beats 
            for (int s = 0; s < BEATS_BETA; s++) begin
                word = '0;
                for (int b = 0; b < AXI_DATA_W; b++) begin
                    int bit_in_beta = s*AXI_DATA_W + b;
                    if (bit_in_beta < BETA_BITS)
                        word[b] = src[ch][GAMMA_BITS + bit_in_beta];
                end
                sim_dram[((base_addr >> DRAM_ADDR_SHIFT) + beat_idx) & (DRAM_WORDS-1)] = word;
                beat_idx++;
            end
        end
        $display("[TB] Packed LN %-5s: %0d beats at 0x%08h", name, beat_idx, base_addr);
    endtask

    function automatic int requant_phase_channels(input int phase);
        case (phase)
            4:  requant_phase_channels = M_DIM;
            6:  requant_phase_channels = vec_head_dim();
            9:  requant_phase_channels = vec_c_mlp_dim();
            default: requant_phase_channels = vec_c_dim();
        endcase
    endfunction

    task automatic pack_requant_to_dram(input logic [31:0] base_addr);
        for (int phase = 0; phase < PHASE_COUNT; phase++) begin
            int channels;
            int rows;
            int beat_idx;

            channels = requant_phase_channels(phase);
            rows = (channels + SA_DIM - 1) / SA_DIM;
            beat_idx = phase * REQUANT_PHASE_STRIDE_BEATS;

            for (int row = 0; row < rows; row++) begin
                logic [REQUANT_PAD_W-1:0] packed_row;

                packed_row = '0;
                for (int lane = 0; lane < SA_DIM; lane++) begin
                    int channel;
                    int idx;

                    channel = row * SA_DIM + lane;
                    idx = phase * REQUANT_CHANNELS
                        + ((channel < channels) ? channel : ((channels > 0) ? (channels - 1) : 0));

                    packed_row[lane*32 +: 32] = mem_requant_multiplier[idx];
                    packed_row[SA_DIM*32 + lane*8 +: 8] = mem_requant_shift[idx];
                    packed_row[SA_DIM*(32 + 8) + lane*DATA_WIDTH +: DATA_WIDTH] = mem_requant_zero_point[idx];
                    packed_row[SA_DIM*(32 + 8 + DATA_WIDTH) + lane] = mem_requant_use_dyadic[idx][0];
                end

                for (int beat = 0; beat < REQUANT_BEATS_PER_ROW; beat++) begin
                    sim_dram[((base_addr >> DRAM_ADDR_SHIFT) + beat_idx) & (DRAM_WORDS-1)] =
                        packed_row[beat*AXI_DATA_W +: AXI_DATA_W];
                    beat_idx++;
                end
            end

            $display("[TB] Packed REQUANT phase=%0d: %0d beats at 0x%08h",
                     phase, rows * REQUANT_BEATS_PER_ROW,
                     base_addr + (phase * REQUANT_PHASE_STRIDE_BEATS * BYTES_PER_BEAT));
        end
    endtask

    task automatic load_gelu_lut_to_dram(
        input string lut_path,
        input logic [31:0] base_addr
    );
        int fd;
        int beat_idx;

        fd = $fopen(lut_path, "r");
        if (fd == 0) begin
            $display("[TB] GELU LUT not found at %s", lut_path);
            return;
        end
        $fclose(fd);

        $readmemh(lut_path, mem_gelu_lut);
        beat_idx = 0;
        for (int idx = 0; idx < GELU_LUT_DEPTH; idx += ELEMS_PER_BEAT) begin
            logic [AXI_DATA_W-1:0] word;

            word = '0;
            for (int e = 0; e < ELEMS_PER_BEAT; e++) begin
            if ((idx + e) < GELU_LUT_DEPTH)
                    word[e*DATA_WIDTH +: DATA_WIDTH] = mem_gelu_lut[idx + e];
            end
            sim_dram[((base_addr >> DRAM_ADDR_SHIFT) + beat_idx) & (DRAM_WORDS-1)] = word;
            beat_idx++;
        end

        $display("[TB] Packed GELU LUT: %0d beats at 0x%08h from %s", beat_idx, base_addr, lut_path);
    endtask

    // =========================================================================
    // DMA and preload monitors.
    //
    // These counters are not part of the golden-output check. They catch the
    // "output happened by accident" class of bugs where a phase is skipped,
    // loaded from the wrong stream, or fires in the wrong order.
    // =========================================================================
    int xfer_start_count = 0;
    int xfer_count_fmib = 0, xfer_count_wt = 0, xfer_count_bias = 0;
    int xfer_count_ln = 0, xfer_count_wb = 0, xfer_count_gelu = 0;
    int first_xfer_type = -1;
    int fmib_wr_en_count = 0, wt_wr_en_count = 0;
    int bias_wr_en_count = 0, ln_wr_en_count = 0;

    always @(posedge clk) begin
        if (dut.u_interface_top.xfer_start) begin
            if (first_xfer_type < 0)
                first_xfer_type = dut.u_interface_top.xfer_type;
            xfer_start_count++;
            case (dut.u_interface_top.xfer_type)
                3'b000: xfer_count_fmib++;
                3'b001: xfer_count_wt++;
                3'b010: xfer_count_bias++;
                3'b011: xfer_count_ln++;
                3'b100: xfer_count_wb++;
                3'b110: xfer_count_gelu++;
            endcase
        end
    end

    int fmib_dbg = 0;
    always @(posedge clk) begin
        if (dut.fmib_wr_en && fmib_dbg < 4) begin
            $display("[DBG] FMIB wr #%0d: data[0]=%h data[1]=%h data[15]=%h",
                fmib_dbg, dut.fmib_wr_data[0], dut.fmib_wr_data[1], dut.fmib_wr_data[15]);
            fmib_dbg++;
        end
    end
    int wt_dbg = 0;
    always @(posedge clk) begin
        if (dut.wt_wr_en && wt_dbg < 4) begin
            $display("[DBG] WT wr #%0d: data[0]=%h data[15]=%h",
                wt_dbg, dut.wt_wr_data[0], dut.wt_wr_data[15]);
            wt_dbg++;
        end
    end

    // Per-phase debug taps.
    //
    // The first SA/NL/OB samples make X-propagation much faster to localize. They
    // are intentionally noisy when enabled, but limited to the first few events so
    // the main pass/fail log stays readable.
    int sa_res_dbg [0:13];
    int ob_rd_dbg [0:13];
    int nl_out_per_phase [0:13];
    int sa_feed_dbg [0:13];
    int nl_first_dbg [0:13];
    initial for (int i=0; i<14; i++) begin sa_res_dbg[i]=0; ob_rd_dbg[i]=0; nl_out_per_phase[i]=0; sa_feed_dbg[i]=0; nl_first_dbg[i]=0; end
    always @(posedge clk) begin
        automatic logic [3:0] cs = dut.u_via_top.u_controller.state;
        if (dut.u_via_top.u_processing_core.nl_out_valid) nl_out_per_phase[cs]++;
        // First NL write per phase: useful for checking the selected AB slot and
        // proving that the phase produced a real vector before later phases use it.
        if (dut.u_via_top.u_processing_core.nl_out_valid && nl_first_dbg[cs]==0) begin
            $display("[DBG] phase=%0d FIRST NL wr: base=%0d row=%0d col=%0d data[0]=%0d data[1]=%0d data[15]=%0d",
                cs,
                dut.u_via_top.agu_wr_ab_base,
                dut.u_via_top.agu_wr_ab_row,
                dut.u_via_top.agu_wr_ab_col,
                dut.u_via_top.u_processing_core.nl_out_data[0],
                dut.u_via_top.u_processing_core.nl_out_data[1],
                dut.u_via_top.u_processing_core.nl_out_data[15]);
            nl_first_dbg[cs]++;
        end
        if (cs == 4'd8 && dut.u_via_top.u_processing_core.nl_out_valid &&
            (nl_out_per_phase[cs] inside {1, 2, 3, 4, 5, 6})) begin
            $display("[DBG] phase=8 NL#%0d: row=%0d col=%0d data[0]=%0d data[1]=%0d data[15]=%0d",
                nl_out_per_phase[cs],
                dut.u_via_top.agu_wr_ab_row,
                dut.u_via_top.agu_wr_ab_col,
                dut.u_via_top.u_processing_core.nl_out_data[0],
                dut.u_via_top.u_processing_core.nl_out_data[1],
                dut.u_via_top.u_processing_core.nl_out_data[15]);
        end
        // Phase 6 is where attention output and V data meet; sample a few extra
        // writes here because a bad Z/V reuse bug tends to show up at this point.
        if (cs == 4'd6 && dut.u_via_top.u_processing_core.nl_out_valid &&
            (nl_out_per_phase[cs] inside {1, 5, 49, 50, 100, 200, 293}))
            $display("[DBG] phase=6 NL#%0d: row=%0d col=%0d data[0]=%0d data[1]=%0d data[15]=%0d",
                nl_out_per_phase[cs],
                dut.u_via_top.agu_wr_ab_row,
                dut.u_via_top.agu_wr_ab_col,
                dut.u_via_top.u_processing_core.nl_out_data[0],
                dut.u_via_top.u_processing_core.nl_out_data[1],
                dut.u_via_top.u_processing_core.nl_out_data[15]);
        // Phase 3 writes the V tensor that phase 6 later consumes.
        if (cs == 4'd3 && dut.u_via_top.u_processing_core.nl_out_valid &&
            (nl_out_per_phase[cs] inside {1, 5, 50, 100, 150, 200, 293}))
            $display("[DBG] phase=3 NL#%0d: row=%0d col=%0d data[0]=%0d data[1]=%0d data[15]=%0d",
                nl_out_per_phase[cs],
                dut.u_via_top.agu_wr_ab_row,
                dut.u_via_top.agu_wr_ab_col,
                dut.u_via_top.u_processing_core.nl_out_data[0],
                dut.u_via_top.u_processing_core.nl_out_data[1],
                dut.u_via_top.u_processing_core.nl_out_data[15]);
        // Bias writes are phase-dependent. Count them here so a preload timing
        // issue can be separated from a compute issue.
        if (dut.u_via_top.bias_wr_en) begin
            $display("[DBG] @%0t bias_wr: base=%0d row=%0d col=%0d data[0]=%0d data[15]=%0d (controller_state=%0d)",
                $time,
                dut.u_via_top.agu_wr_bias_base,
                dut.u_via_top.bias_wr_row_addr,
                dut.u_via_top.bias_wr_col_addr,
                dut.u_via_top.bias_wr_data[0],
                dut.u_via_top.bias_wr_data[15],
                cs);
        end
        // First SA feed per phase. For Q we dump several K chunks because token 0
        // is the easiest hand-check against the Python vector dump.
        if (cs == 4'd1 && sa_feed_dbg[cs] < 6) begin
            $display("[DBG] phase=1 SA FEED#%0d: rd_a_base=%0d row=%0d col=%0d a[0]=%0d a[1]=%0d a[15]=%0d | rd_b_base=%0d row=%0d col=%0d b[0]=%0d b[1]=%0d b[15]=%0d",
                sa_feed_dbg[cs] + 1,
                dut.u_via_top.agu_rd_ab_base_a,
                dut.u_via_top.u_processing_core.ab_rd_a_row_addr,
                dut.u_via_top.u_processing_core.ab_rd_a_col_addr,
                dut.u_via_top.u_processing_core.ab_rd_a_data[0],
                dut.u_via_top.u_processing_core.ab_rd_a_data[1],
                dut.u_via_top.u_processing_core.ab_rd_a_data[15],
                dut.u_via_top.agu_rd_ab_base_b,
                dut.u_via_top.u_processing_core.ab_rd_b_row_addr,
                dut.u_via_top.u_processing_core.ab_rd_b_col_addr,
                dut.u_via_top.u_processing_core.ab_rd_b_data[0],
                dut.u_via_top.u_processing_core.ab_rd_b_data[1],
                dut.u_via_top.u_processing_core.ab_rd_b_data[15]);
            $display("[DBG] phase=1 WT FEED#%0d: wt[0]=%0d wt[1]=%0d wt[15]=%0d",
                sa_feed_dbg[cs] + 1,
                dut.u_via_top.u_processing_core.wt_row_rd_data[0],
                dut.u_via_top.u_processing_core.wt_row_rd_data[1],
                dut.u_via_top.u_processing_core.wt_row_rd_data[15]);
            sa_feed_dbg[cs]++;
        end else if (sa_feed_dbg[cs]==0) begin
            $display("[DBG] phase=%0d SA FEED: rd_a_base=%0d row=%0d col=%0d a[0]=%0d a[15]=%0d | rd_b_base=%0d row=%0d col=%0d b[0]=%0d b[15]=%0d",
                cs,
                dut.u_via_top.agu_rd_ab_base_a,
                dut.u_via_top.u_processing_core.ab_rd_a_row_addr,
                dut.u_via_top.u_processing_core.ab_rd_a_col_addr,
                dut.u_via_top.u_processing_core.ab_rd_a_data[0],
                dut.u_via_top.u_processing_core.ab_rd_a_data[15],
                dut.u_via_top.agu_rd_ab_base_b,
                dut.u_via_top.u_processing_core.ab_rd_b_row_addr,
                dut.u_via_top.u_processing_core.ab_rd_b_col_addr,
                dut.u_via_top.u_processing_core.ab_rd_b_data[0],
                dut.u_via_top.u_processing_core.ab_rd_b_data[15]);
            $display("[DBG] phase=%0d WT FEED: wt[0]=%0d wt[1]=%0d wt[15]=%0d",
                cs,
                dut.u_via_top.u_processing_core.wt_row_rd_data[0],
                dut.u_via_top.u_processing_core.wt_row_rd_data[1],
                dut.u_via_top.u_processing_core.wt_row_rd_data[15]);
            sa_feed_dbg[cs]++;
        end
        
        if (dut.u_via_top.u_processing_core.sa_res_valid && sa_res_dbg[cs] < 1) begin
            $display("[DBG] phase=%0d bias addr: rd_base=%0d rd_row=%0d res_col=%0d wr_base=%0d wr_row=%0d wr_col=%0d wr_en=%0b",
                cs,
                dut.u_via_top.agu_rd_bias_base,
                dut.u_via_top.agu_rd_bias_row_addr,
                dut.u_via_top.u_processing_core.sa_res_col_addr,
                dut.u_via_top.agu_wr_bias_base,
                dut.u_via_top.bias_wr_row_addr,
                dut.u_via_top.bias_wr_col_addr,
                dut.u_via_top.bias_wr_en);
            sa_res_dbg[cs]++;
        end
        if (dut.u_via_top.u_processing_core.ctrl_nl_valid && ob_rd_dbg[cs] < 1) begin
            $display("[DBG] phase=%0d first NL src: ob_rd[0]=%0d [1]=%0d [15]=%0d",
                cs,
                dut.u_via_top.u_processing_core.ob_rd_data[0],
                dut.u_via_top.u_processing_core.ob_rd_data[1],
                dut.u_via_top.u_processing_core.ob_rd_data[15]);
            ob_rd_dbg[cs]++;
        end
    end

    always @(posedge clk) begin
        if (dut.fmib_wr_en)                                fmib_wr_en_count++;
        if (dut.wt_wr_en)                                  wt_wr_en_count++;
        if (dut.bias_wr_en)                                bias_wr_en_count++;
        if (dut.u_interface_top.u_buffer_subsystem.ln_param_wr_en)          ln_wr_en_count++;
    end

    // =========================================================================
    // Phase monitor.
    //
    // This prints only on state changes. It gives a quick progress breadcrumb in
    // long simulations without flooding every cycle.
    // =========================================================================
    string phase_names[14] = '{"IDLE","QKV_Q","QKV_K","QKV_V","S","ATTN_SM","V","PROJ",
                               "NORM1","MLP_GEMM1","MLP_ACT","MLP_GEMM2","NORM2","DONE"};
    logic monitor_enable = 1'b0;
    logic [3:0] last_phase_printed = 4'hF;

    always @(posedge clk) begin : phase_mon
        automatic logic [3:0] ph;
        if (monitor_enable) begin
            ph = dut.u_via_top.u_controller.state;
            if (^ph === 1'bx) ph = 4'd0;
            if (ph !== last_phase_printed) begin
                $display("[MON] @%0t Phase -> %s  mem_state=%0d",
                    $time, phase_names[ph],
                    dut.u_via_top.u_controller.mem_state);
                last_phase_printed = ph;
            end
        end
    end

    // Trace the first MWU write beats so the first failing output byte can be
    // matched against AB read coordinates in the same log.
    int mwu_dbg_cnt = 0;
    always @(posedge clk) begin
        if (m_axi_mwu_wvalid && m_axi_mwu_wready && mwu_dbg_cnt < 4) begin
            $display("[DBG] MWU beat %0d: wdata=%h  ab_rd_row=%0d ab_rd_col=%0d agu_base=%0d",
                mwu_dbg_cnt, m_axi_mwu_wdata,
                dut.ab_rd_row, dut.ab_rd_col,
                dut.u_via_top.agu_rd_ab_out_base);
            mwu_dbg_cnt++;
        end
    end

    // NORM2 writes the tensor that will be handed to writeback. These taps are a
    // last stop before the data leaves via_top, so they are handy when DRAM_OUT
    // has a mismatch but the earlier phase counters look sane.
    int nl_norm2_writes = 0;
    int nl_dump_cnt = 0;
    logic [3:0] prev_state = 4'd0;
    always @(posedge clk) begin
        automatic logic [3:0] cs;
        cs = dut.u_via_top.u_controller.state;
        if (cs == 4'd12 /* P_NORM2 */ && dut.u_via_top.u_processing_core.nl_out_valid) begin
            nl_norm2_writes++;
            if (nl_dump_cnt < 4) begin
                $display("[DBG] NL write #%0d @%0t: wr_base=%0d wr_row=%0d wr_col=%0d data[0]=%0d data[1]=%0d data[15]=%0d",
                    nl_dump_cnt, $time,
                    dut.u_via_top.agu_wr_ab_base,
                    dut.u_via_top.agu_wr_ab_row,
                    dut.u_via_top.agu_wr_ab_col,
                    dut.u_via_top.u_processing_core.nl_out_data[0],
                    dut.u_via_top.u_processing_core.nl_out_data[1],
                    dut.u_via_top.u_processing_core.nl_out_data[15]);
                $display("[DBG]   ob_rd_data[0]=%0d [1]=%0d [15]=%0d",
                    dut.u_via_top.u_processing_core.ob_rd_data[0],
                    dut.u_via_top.u_processing_core.ob_rd_data[1],
                    dut.u_via_top.u_processing_core.ob_rd_data[15]);
                $display("[DBG]   ln_gamma[0]=%0d ln_beta[0]=%0d (rd_addr=%0d)",
                    dut.u_via_top.u_processing_core.ln_param_gamma[0],
                    dut.u_via_top.u_processing_core.ln_param_beta[0],
                    dut.u_via_top.u_processing_core.ln_param_rd_addr);
                nl_dump_cnt++;
            end
        end
        // On NORM2 -> WRITEBACK transition, dump the output base from each bank
        if (prev_state == 4'd12 && cs != 4'd12) begin
            $display("[DBG] NORM2 done: nl_out_valid pulses=%0d", nl_norm2_writes);
            $display("[DBG] AB wr_ab_base during last NORM2 cycle was: %0d",
                dut.u_via_top.agu_wr_ab_base);
            $display("[DBG] mem[%0d]: b0=%h b1=%h b2=%h b3=%h b4=%h b5=%h b6=%h b7=%h",
                AB_OUT_BASE,
                dut.u_via_top.u_processing_core.u_act_buf.g_bank[0].mem[AB_OUT_BASE],
                dut.u_via_top.u_processing_core.u_act_buf.g_bank[1].mem[AB_OUT_BASE],
                dut.u_via_top.u_processing_core.u_act_buf.g_bank[2].mem[AB_OUT_BASE],
                dut.u_via_top.u_processing_core.u_act_buf.g_bank[3].mem[AB_OUT_BASE],
                dut.u_via_top.u_processing_core.u_act_buf.g_bank[4].mem[AB_OUT_BASE],
                dut.u_via_top.u_processing_core.u_act_buf.g_bank[5].mem[AB_OUT_BASE],
                dut.u_via_top.u_processing_core.u_act_buf.g_bank[6].mem[AB_OUT_BASE],
                dut.u_via_top.u_processing_core.u_act_buf.g_bank[7].mem[AB_OUT_BASE]);
        end
        prev_state <= cs;
    end

    // =========================================================================
    // Main stimulus
    // =========================================================================
    logic [AXI_LITE_DATA_W-1:0] rd_data;
    int timeout_cnt;
    int errors = 0;

    initial begin
        int shared_probe_fd;

        $display("[TB] tb_system_via_top: full-system integration test start");

        // Start from a known DRAM image. This avoids stale data making a missing
        // write look correct in a short run.
        for (int i = 0; i < DRAM_WORDS; i++)
            sim_dram[i] = '0;

        // -----------------------------------------------------------
        // Load vector files.
        //
        // Window-local files live under vec_dir. Shared weights/biases may live
        // one directory up, so probe w_q.mem before deciding which root to use.
        // -----------------------------------------------------------
        if (!$value$plusargs("VEC_DIR=%s", vec_dir))
            vec_dir = VEC_DIR_DEFAULT;

        shared_vec_dir = vec_dir;
        shared_probe_fd = $fopen({shared_vec_dir, "/w_q.mem"}, "r");
        if (shared_probe_fd == 0)
            shared_vec_dir = $sformatf("%s/..", vec_dir);
        else
            $fclose(shared_probe_fd);

        $display("[TB] Loading vectors window=%s shared=%s", vec_dir, shared_vec_dir);

        $readmemh({vec_dir, "/config_words.mem"}, cfg_words);
        $readmemh({vec_dir, "/fmib_x_col.mem"}, mem_fmib_x);
        $readmemh({shared_vec_dir, "/w_q.mem"},  mem_w_q);
        $readmemh({shared_vec_dir, "/w_k.mem"},  mem_w_k);
        $readmemh({shared_vec_dir, "/w_v.mem"},  mem_w_v);
        $readmemh({shared_vec_dir, "/w_o.mem"},  mem_w_o);
        $readmemh({shared_vec_dir, "/w_m1.mem"}, mem_w_m1);
        $readmemh({shared_vec_dir, "/w_m2.mem"}, mem_w_m2);
        $readmemh({shared_vec_dir, "/b_q.mem"},  mem_b_q);
        $readmemh({shared_vec_dir, "/b_k.mem"},  mem_b_k);
        $readmemh({shared_vec_dir, "/b_v.mem"},  mem_b_v);
        $readmemh({shared_vec_dir, "/b_o.mem"},  mem_b_o);
        $readmemh({shared_vec_dir, "/b_m1.mem"}, mem_b_m1);
        $readmemh({shared_vec_dir, "/b_m2.mem"}, mem_b_m2);
        $readmemh({shared_vec_dir, "/b_rpb.mem"}, mem_b_rpb);
        $readmemh({shared_vec_dir, "/requant_multiplier.mem"}, mem_requant_multiplier);
        $readmemh({shared_vec_dir, "/requant_shift.mem"}, mem_requant_shift);
        $readmemh({shared_vec_dir, "/requant_zero_point.mem"}, mem_requant_zero_point);
        $readmemh({shared_vec_dir, "/requant_use_dyadic.mem"}, mem_requant_use_dyadic);
        $readmemh({shared_vec_dir, "/residual_enable.mem"}, mem_residual_enable);
        $readmemh({shared_vec_dir, "/residual_a_multiplier.mem"}, mem_residual_a_multiplier);
        $readmemh({shared_vec_dir, "/residual_a_shift.mem"}, mem_residual_a_shift);
        $readmemh({shared_vec_dir, "/residual_a_zero_point.mem"}, mem_residual_a_zero_point);
        $readmemh({shared_vec_dir, "/residual_b_multiplier.mem"}, mem_residual_b_multiplier);
        $readmemh({shared_vec_dir, "/residual_b_shift.mem"}, mem_residual_b_shift);
        $readmemh({shared_vec_dir, "/residual_b_zero_point.mem"}, mem_residual_b_zero_point);
        $readmemh({shared_vec_dir, "/residual_out_zero_point.mem"}, mem_residual_out_zero_point);
        $readmemh({shared_vec_dir, "/ln1_params.mem"}, mem_ln1);
        $readmemh({shared_vec_dir, "/ln2_params.mem"}, mem_ln2);
        $readmemh({vec_dir, "/expected_final.mem"}, mem_expect);

        // -----------------------------------------------------------
        // Pack vectors into simulated DRAM.
        //
        // After this point the DUT should be able to run using only AXI reads,
        // exactly as it would when software has already staged the payloads.
        // -----------------------------------------------------------
        $display("[TB] Packing vectors into simulated DRAM...");
        pack_fmib_to_dram();

        pack_weight_to_dram(DRAM_WT_Q,    vec_c_dim(),     vec_c_dim(),     mem_w_q,  "Q");
        pack_weight_to_dram(DRAM_WT_K,    vec_c_dim(),     vec_c_dim(),     mem_w_k,  "K");
        pack_weight_to_dram(DRAM_WT_V,    vec_c_dim(),     vec_c_dim(),     mem_w_v,  "V");
        pack_weight_to_dram(DRAM_WT_PROJ, vec_c_dim(),     vec_c_dim(),     mem_w_o,  "PROJ");
        pack_weight_to_dram(DRAM_WT_M1,   vec_c_dim(),     vec_c_mlp_dim(), mem_w_m1, "MLP1");
        pack_weight_to_dram(DRAM_WT_M2,   vec_c_mlp_dim(), vec_c_dim(),     mem_w_m2, "MLP2");

        pack_bias_to_dram(DRAM_BIAS_Q,  vec_c_dim(),     mem_b_q,  "Q");
        pack_bias_to_dram(DRAM_BIAS_K,  vec_c_dim(),     mem_b_k,  "K");
        pack_bias_to_dram(DRAM_BIAS_V,  vec_c_dim(),     mem_b_v,  "V");
        pack_bias_to_dram(DRAM_BIAS_PROJ, vec_c_dim(),   mem_b_o,  "PROJ");
        pack_bias_to_dram(DRAM_BIAS_M1, vec_c_mlp_dim(), mem_b_m1, "MLP1");
        pack_bias_to_dram(DRAM_BIAS_M2, vec_c_dim(),     mem_b_m2, "MLP2");
        pack_rpb_to_dram(DRAM_BIAS_RPB, mem_b_rpb, "RPB");

        pack_ln_to_dram(DRAM_LN_NORM1, vec_ln_num_chunks(), mem_ln1, "NORM1");
        pack_ln_to_dram(DRAM_LN_NORM2, vec_ln_num_chunks(), mem_ln2, "NORM2");
        pack_requant_to_dram(DRAM_REQUANT);
        load_gelu_lut_to_dram({shared_vec_dir, "/gelu_lut.mem"}, DRAM_GELU_LUT);
        $display("[TB] DRAM population complete");

        // -----------------------------------------------------------
        // Reset after DRAM load. The memory model is outside reset, but the DUT
        // state machines and CRF start from a clean state.
        // -----------------------------------------------------------
        rst_n = 1'b0;
        repeat (8) @(posedge clk);
        rst_n = 1'b1;
        repeat (4) @(posedge clk);
        $display("[TB] Reset released");

        // -----------------------------------------------------------
        // Program the CRF through AXI-Lite. Keep the write order close to the
        // software driver so register-order bugs reproduce here.
        // -----------------------------------------------------------
        axi_write(AXI_LITE_ADDR_W'(W_M_DIM),       cfg_words[2]);
        axi_write(AXI_LITE_ADDR_W'(W_C_DIM),       cfg_words[3]);
        axi_write(AXI_LITE_ADDR_W'(W_C_MLP_DIM),   cfg_words[4]);
        axi_write(AXI_LITE_ADDR_W'(W_NUM_HEADS),   cfg_words[5]);
        axi_write(AXI_LITE_ADDR_W'(W_HEAD_DIM),    cfg_words[6]);
        axi_write(AXI_LITE_ADDR_W'(W_USE_RELU),        cfg_words[7]);
        axi_write(AXI_LITE_ADDR_W'(W_GELU_Q_SCALE),    cfg_words[9]);
        for (int slot = 0; slot < 2; slot++) begin
            axi_write(AXI_LITE_ADDR_W'(W_RESIDUAL_SEL), 32'(slot));
            axi_write(AXI_LITE_ADDR_W'(W_RESIDUAL_A_MULT), mem_residual_a_multiplier[slot]);
            axi_write(AXI_LITE_ADDR_W'(W_RESIDUAL_A_CFG),
                {16'd0, mem_residual_a_zero_point[slot], mem_residual_a_shift[slot]});
            axi_write(AXI_LITE_ADDR_W'(W_RESIDUAL_B_MULT), mem_residual_b_multiplier[slot]);
            axi_write(AXI_LITE_ADDR_W'(W_RESIDUAL_B_CFG),
                {16'd0, mem_residual_b_zero_point[slot], mem_residual_b_shift[slot]});
            axi_write(AXI_LITE_ADDR_W'(W_RESIDUAL_OUT_CFG),
                {mem_residual_enable[slot][0], 23'd0, mem_residual_out_zero_point[slot]});
        end
        axi_write(AXI_LITE_ADDR_W'(W_LN_NUM_CHUNKS), cfg_words[17]);
        axi_write(AXI_LITE_ADDR_W'(W_LN_CFG),        cfg_words[18]);
        axi_write(AXI_LITE_ADDR_W'(W_LN2_CFG),       cfg_words[48]);
        axi_write(AXI_LITE_ADDR_W'(W_AM_IS_LAST_ROW_WIN), cfg_words[23]);
        axi_write(AXI_LITE_ADDR_W'(W_AM_IS_LAST_COL_WIN), cfg_words[24]);
        axi_write(AXI_LITE_ADDR_W'(W_USE_SHIFT_WIN),      cfg_words[38]);
        axi_write(AXI_LITE_ADDR_W'(W_SOFTMAX_SCALE_M),    cfg_words[39]);
        axi_write(AXI_LITE_ADDR_W'(W_SOFTMAX_SCALE_SHIFT),cfg_words[40]);
        axi_write(AXI_LITE_ADDR_W'(W_NEW_BLOCK),          32'd1);
        // Enable IRQ before START; the next write below raises START as well.
        axi_write(AXI_LITE_ADDR_W'(W_CTRL), 32'h0000_0008);

        // Common DRAM bases used by several phases.
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_REQUANT), DRAM_REQUANT);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_GELU_LUT), DRAM_GELU_LUT);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_ACT),  DRAM_ACT);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_OUT),  DRAM_OUT);

        // Per-phase DRAM bases for weights, biases, RPB, and LN payloads.
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_WT_Q),    DRAM_WT_Q);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_WT_K),    DRAM_WT_K);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_WT_V),    DRAM_WT_V);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_WT_PROJ), DRAM_WT_PROJ);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_WT_M1),   DRAM_WT_M1);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_WT_M2),   DRAM_WT_M2);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_BIAS_Q),  DRAM_BIAS_Q);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_BIAS_K),  DRAM_BIAS_K);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_BIAS_V),  DRAM_BIAS_V);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_BIAS_PROJ), DRAM_BIAS_PROJ);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_BIAS_M1), DRAM_BIAS_M1);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_BIAS_M2), DRAM_BIAS_M2);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_BIAS_RPB), DRAM_BIAS_RPB);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_LN_NORM1),DRAM_LN_NORM1);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_LN_NORM2),DRAM_LN_NORM2);
        $display("[TB] CRF programmed");

        // -----------------------------------------------------------
        // Send START. From here on the controller owns the phase sequence.
        // -----------------------------------------------------------
        $display("[TB] Sending START");
        axi_write(AXI_LITE_ADDR_W'(W_CTRL), 32'h0000_0009); // START=1, IRQ_EN=1
        monitor_enable = 1'b1;

        // -----------------------------------------------------------
        // Wait for IRQ or timeout. On timeout, read STATUS through AXI-Lite and
        // also print the internal state as a debug shortcut.
        // -----------------------------------------------------------
        timeout_cnt = 0;
        while (!irq && timeout_cnt < TIMEOUT_CYCLES) begin
            @(posedge clk);
            timeout_cnt++;
        end

        if (irq) begin
            $display("[TB] IRQ asserted after %0d cycles", timeout_cnt);
        end else begin
            axi_read(AXI_LITE_ADDR_W'(W_STATUS), rd_data);
            $display("[TB] IRQ timeout - STATUS=0x%08h (busy=%0b done=%0b)",
                     rd_data, rd_data[0], rd_data[1]);
            $display("[TB] Last state: phase=%0d mem_state=%0d",
                     dut.u_via_top.u_controller.state,
                     dut.u_via_top.u_controller.mem_state);
        end

        // -----------------------------------------------------------
        // DMA transfer summary. These minimums are a cheap sanity check that the
        // controller actually visited the expected preload/writeback paths.
        // -----------------------------------------------------------
        $display("");
        $display("[TB] == DMA Transfer Summary ==");
        $display("[TB]   Total xfer_start : %0d", xfer_start_count);
        $display("[TB]   FMIB (000)       : %0d", xfer_count_fmib);
        $display("[TB]   WT   (001)       : %0d", xfer_count_wt);
        $display("[TB]   BIAS (010)       : %0d", xfer_count_bias);
        $display("[TB]   LN   (011)       : %0d", xfer_count_ln);
        $display("[TB]   WB   (100)       : %0d", xfer_count_wb);
        $display("[TB]   GELU (110)       : %0d", xfer_count_gelu);
        $display("[TB] == Preload WE Summary ==");
        $display("[TB]   FMIB wr_en       : %0d", fmib_wr_en_count);
        $display("[TB]   WT   wr_en       : %0d", wt_wr_en_count);
        $display("[TB]   BIAS wr_en       : %0d", bias_wr_en_count);
        $display("[TB]   LN   wr_en       : %0d", ln_wr_en_count);

        // Validate minimum transfer counts before looking at the output bytes.
        if (xfer_count_fmib < 1) begin errors++; $display("[TB] ERR: FMIB < 1"); end
        if (xfer_count_wt   < 6) begin errors++; $display("[TB] ERR: WT < 6"); end
        if (xfer_count_bias < 5) begin errors++; $display("[TB] ERR: BIAS < 5"); end
        if (xfer_count_ln   < 2) begin errors++; $display("[TB] ERR: LN < 2"); end
        if (xfer_count_wb   < 1) begin errors++; $display("[TB] ERR: WB < 1"); end
        if (xfer_count_gelu != 1) begin errors++; $display("[TB] ERR: expected exactly one GELU prefetch"); end
        if (first_xfer_type != 3'b110) begin errors++; $display("[TB] ERR: GELU prefetch did not occur before FMIB"); end

        // -----------------------------------------------------------
        // Verify writeback against expected_final.mem.
        //
        // The checker walks the beats the MWU actually wrote and compares only
        // the live M*C window. Padding lanes are ignored.
        // -----------------------------------------------------------
        $display("");
        $display("[TB] == Writeback Verification ==");
        $display("[TB] Writeback beats captured: %0d", wb_beat_cnt);

        // Wait a few cycles for non-blocking writes to land in sim_dram
        repeat (4) @(posedge clk);

        begin
            int err_cnt, chk_cnt, unk_cnt, val_cnt;
            err_cnt = 0; chk_cnt = 0; unk_cnt = 0; val_cnt = 0;
            for (int beat = 0; beat < wb_beat_cnt; beat++) begin
                logic [AXI_DATA_W-1:0] word;
                word = sim_dram[((DRAM_OUT >> DRAM_ADDR_SHIFT) + beat) & (DRAM_WORDS-1)];
                for (int b = 0; b < ELEMS_PER_BEAT; b++) begin
                    int flat_idx;
                    flat_idx = beat * ELEMS_PER_BEAT + b;
                    if (flat_idx < M_DIM * vec_c_dim()) begin
                        logic signed [7:0] got, exp;
                        got = $signed(word[b*8 +: 8]);
                        exp = $signed(mem_expect[flat_idx]);
                        chk_cnt++;
                        if ($isunknown(got) || got !== exp) begin
                            if ($isunknown(got)) unk_cnt++;
                            else val_cnt++;
                            if (err_cnt < 64)
                                $display("[TB] MISMATCH idx=%0d got=%0d exp=%0d",
                                         flat_idx, $signed(got), $signed(exp));
                            err_cnt++;
                        end
                    end
                end
            end
            $display("[TB] Readback: %0d/%0d mismatches (unknown=%0d value=%0d)",
                     err_cnt, chk_cnt, unk_cnt, val_cnt);
            errors += err_cnt;
        end
        $display("[DBG] nl_out_per_phase: QKVQ=%0d QKVK=%0d QKVV=%0d S=%0d ATTN=%0d V=%0d PROJ=%0d N1=%0d G1=%0d ACT=%0d G2=%0d N2=%0d",
            nl_out_per_phase[1], nl_out_per_phase[2], nl_out_per_phase[3],
            nl_out_per_phase[4], nl_out_per_phase[5], nl_out_per_phase[6],
            nl_out_per_phase[7], nl_out_per_phase[8], nl_out_per_phase[9],
            nl_out_per_phase[10], nl_out_per_phase[11], nl_out_per_phase[12]);

        // -----------------------------------------------------------
        // Final result. Fatal on failure so batch regressions stop at the first
        // broken window and keep the useful log nearby.
        // -----------------------------------------------------------
        if (errors == 0)
            $display("\n*** SYSTEM_VIA_TOP TEST PASSED ***\n");
        else begin
            $display("\n*** SYSTEM_VIA_TOP TEST FAILED *** (%0d errors)\n", errors);
            $fatal(1, "tb_system_via_top: FAIL");
        end

        $finish;
    end

    // =========================================================================
    // Coarse watchdog. The scoped waits above give better context, but this keeps
    // a wedged simulation from running forever if the main thread stalls early.
    // =========================================================================
    initial begin
        #(TIMEOUT_CYCLES * CLK_PERIOD * 2);
        $display("[TB] WATCHDOG TIMEOUT");
        $finish;
    end

endmodule
