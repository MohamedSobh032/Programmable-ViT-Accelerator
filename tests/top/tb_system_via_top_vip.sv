// =============================================================================
// tb_system_via_top_vip — Zynq-7 VIP full-system integration testbench
//                          (Zedboard / xc7z020 / 64-bit AXI)
// -----------------------------------------------------------------------------
// Mirror of tb_zynq_vip.sv but targeting the Zedboard BD wrapper
// (zedboard_via_bd_wrapper) which exposes 64-bit AXI HP slaves.
// Uses the Xilinx processing_system7 Verification IP (VIP) backdoor APIs:
//     pre_load / write_mem / read_mem / write_data / read_data / por_srstb_reset
// to populate DDR, program the CRF over M_AXI_GP0, and capture writeback.
// =============================================================================
`timescale 1ns / 1ps

module tb_system_via_top_vip;

    // =========================================================================
    // Parameters
    // =========================================================================
    localparam int DATA_WIDTH      = 8;
    localparam int ACC_WIDTH       = 32;
    localparam int DIM_WIDTH       = 16;
    localparam int SA_DIM          = 8;

    localparam int M_DIM           = 49;
    localparam int C_DIM           = 96;
    localparam int C_MLP_DIM       = 384;
    localparam int NUM_HEADS       = 3;
    localparam int HEAD_DIM        = 32;
    localparam int MAX_C_DIM       = 192;
    localparam int MAX_C_MLP_DIM   = 768;
    localparam int MAX_NUM_HEADS   = 6;
    localparam int C_CHUNKS        = C_DIM / SA_DIM;          // 12
    localparam int C_MLP_CHUNKS    = C_MLP_DIM / SA_DIM;      // 48
    localparam int MAX_C_CHUNKS     = MAX_C_DIM / SA_DIM;
    localparam int MAX_C_MLP_CHUNKS = MAX_C_MLP_DIM / SA_DIM;
    localparam int M_TILES         = (M_DIM + SA_DIM - 1) / SA_DIM; // 7
    localparam int SM_VECTOR_DIM   = 49;
    localparam int RPB_ROW_STRIDE  = ((SM_VECTOR_DIM + SA_DIM - 1) / SA_DIM) * SA_DIM;
    localparam int RPB_ROW_WORDS   = RPB_ROW_STRIDE / SA_DIM;
    localparam int RPB_HEAD_WORDS  = SM_VECTOR_DIM * RPB_ROW_WORDS;
    localparam int REQUANT_CHANNELS = 3072;
    localparam int PHASE_COUNT     = 16;

    localparam int LN_PARAM_ROW_W  = SA_DIM * (DATA_WIDTH + 16);

    localparam int AXI_LITE_ADDR_W = 8;
    localparam int AXI_LITE_DATA_W = 32;
    localparam int AXI_DATA_W      = 64;          // <<< Zedboard 64-bit HP
    localparam int BYTES_PER_BEAT  = AXI_DATA_W / 8;
    localparam int ELEMS_PER_BEAT  = AXI_DATA_W / DATA_WIDTH;        // bytes/beat (DATA_WIDTH=8)
    localparam int BEATS_PER_ROW   = (SA_DIM * DATA_WIDTH + AXI_DATA_W - 1) / AXI_DATA_W;
    localparam int BIAS_WIDTH      = 32;
    localparam int ELEMS_PER_BIAS_BEAT = AXI_DATA_W / BIAS_WIDTH;
    localparam int BIAS_BEATS_PER_ROW = (SA_DIM * BIAS_WIDTH + AXI_DATA_W - 1) / AXI_DATA_W;
    localparam int REQUANT_ROW_W   = SA_DIM * (32 + 8 + DATA_WIDTH + 1);
    localparam int REQUANT_PAD_W   = ((REQUANT_ROW_W + AXI_DATA_W - 1) / AXI_DATA_W) * AXI_DATA_W;
    localparam int REQUANT_BEATS_PER_ROW = (REQUANT_ROW_W + AXI_DATA_W - 1) / AXI_DATA_W;
    localparam int REQUANT_PHASE_STRIDE_BEATS = ((REQUANT_CHANNELS + SA_DIM - 1) / SA_DIM) * REQUANT_BEATS_PER_ROW;
    // Derived AXI packing constants — used everywhere DRAM/sim_dram is
    // touched so the TB transparently supports any AXI_DATA_W (e.g. 128
    // for ZCU104, 64 for Zedboard).
    localparam int DRAM_ADDR_SHIFT = $clog2(BYTES_PER_BEAT);         // byte→word index shift

    localparam int TIMEOUT_CYCLES  = 4_000_000;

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

    // -----------------------------------------------------------
    // Address map.
    //   Zynq-7000 GP0 region: 0x4000_0000-0x7FFF_FFFF
    //   Our control IP is at 0x43C0_0000 (per build_zedboard_system.tcl).
    //   PS7 VIP DDR model is mapped 0x0008_0000 - 0x7FFF_FFFF (low OCM
    //   occupies 0x0000_0000 - 0x0003_FFFF, with an invalid gap from
    //   0x0004_0000 to 0x0007_FFFF). We therefore put ALL DRAM regions
    //   well above 0x0010_0000 to land in the DDR memory model.
    // -----------------------------------------------------------
    localparam logic [31:0] CTRL_BASE      = 32'h43C0_0000;

    localparam logic [31:0] DRAM_ACT       = 32'h0010_0000;
    localparam logic [31:0] DRAM_OUT       = 32'h0020_0000;
    localparam logic [31:0] DRAM_WT_Q      = 32'h0030_0000;
    localparam logic [31:0] DRAM_WT_K      = 32'h0040_0000;
    localparam logic [31:0] DRAM_WT_V      = 32'h0050_0000;
    localparam logic [31:0] DRAM_WT_PROJ   = 32'h0060_0000;
    localparam logic [31:0] DRAM_WT_M1     = 32'h0070_0000;
    localparam logic [31:0] DRAM_WT_M2     = 32'h0090_0000;
    localparam logic [31:0] DRAM_BIAS_Q    = 32'h00B0_0000;
    localparam logic [31:0] DRAM_BIAS_K    = 32'h00B1_0000;
    localparam logic [31:0] DRAM_BIAS_V    = 32'h00B2_0000;
    localparam logic [31:0] DRAM_BIAS_PROJ = 32'h00B3_0000;
    localparam logic [31:0] DRAM_BIAS_M1   = 32'h00B4_0000;
    localparam logic [31:0] DRAM_BIAS_M2   = 32'h00B5_0000;
    localparam logic [31:0] DRAM_BIAS_RPB  = 32'h00B6_0000;
    localparam logic [31:0] DRAM_LN_NORM1  = 32'h00B7_0000;
    localparam logic [31:0] DRAM_LN_NORM2  = 32'h00B8_0000;
    localparam logic [31:0] DRAM_REQUANT   = 32'h00C0_0000;
    localparam logic [31:0] DRAM_GELU_LUT  = 32'h00C8_0000;

    // Swin-T config
    localparam logic [15:0] T_M        = 16'd49;
    localparam logic [15:0] T_C        = 16'd96;
    localparam logic [15:0] T_C_MLP    = 16'd384;
    localparam logic [15:0] T_HEADS    = 16'd3;
    localparam logic [15:0] T_HEAD_DIM = 16'd32;
    localparam logic [6:0]  T_LN_CHUNKS= T_C / SA_DIM;  // 12
    localparam logic [31:0] T_LN_CFG   = 32'h0000_0000; // C2 LN packed cfg (z_x=0, z_y=0, n_gamma=0)

    localparam string VEC_DIR_DEFAULT = "software_verifications/top/full_swin_vectors/s0_b0/w000";
    string vec_dir;
    string shared_vec_dir;

    // =========================================================================
    // VIP DUT Instantiation
    // =========================================================================
    logic clk;

    zedboard_via_bd_wrapper DUT ();
    assign clk = DUT.zedboard_via_bd_i.zynq_ps.FCLK_CLK0;

    // -------------------------------------------------------------------------
    // Writeback capture — 64-bit beats, 2 beats per SA-row (16 bytes)
    // -------------------------------------------------------------------------
    localparam int WB_MAX_ROWS  = (M_DIM * MAX_C_DIM + SA_DIM - 1) / SA_DIM;
    localparam int WB_MAX_BEATS = WB_MAX_ROWS * BEATS_PER_ROW;
    reg [AXI_DATA_W-1:0] wb_capture [0:WB_MAX_BEATS-1];
    int wb_beat_cnt = 0;
    always @(posedge clk) begin
        if (DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.m_axi_mwu_wvalid &&
            DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.m_axi_mwu_wready) begin
            if (wb_beat_cnt < WB_MAX_BEATS)
                wb_capture[wb_beat_cnt] = DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.m_axi_mwu_wdata;
            wb_beat_cnt++;
        end
    end

    // MRU monitor
    int mru_ar_cnt = 0, mru_r_cnt = 0;
    always @(posedge clk) begin
        if (DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.m_axi_mru_arvalid &&
            DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.m_axi_mru_arready) begin
            if (mru_ar_cnt < 8)
                $display("[TB][MRU AR #%0d @%0t] addr=0x%08h len=%0d size=%0d burst=%0d",
                    mru_ar_cnt, $time,
                    DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.m_axi_mru_araddr,
                    DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.m_axi_mru_arlen,
                    DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.m_axi_mru_arsize,
                    DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.m_axi_mru_arburst);
            mru_ar_cnt++;
        end
        if (DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.m_axi_mru_rvalid &&
            DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.m_axi_mru_rready) begin
            if (mru_r_cnt < 8)
                $display("[TB][MRU R  #%0d @%0t] data=%016h rlast=%0b rresp=%0b",
                    mru_r_cnt, $time,
                    DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.m_axi_mru_rdata,
                    DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.m_axi_mru_rlast,
                    DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.m_axi_mru_rresp);
            mru_r_cnt++;
        end
    end

    // =========================================================================
    // Source vector storage
    // =========================================================================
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
    logic [7:0] mem_gelu_lut [0:(1 << DATA_WIDTH)-1];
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
    logic [7:0] mem_expect [0:M_DIM*MAX_C_DIM-1];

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

    // =========================================================================
    // AXI-Lite write / read tasks (via VIP M_AXI_GP0)
    // =========================================================================
    task automatic axi_write(
        input logic [AXI_LITE_ADDR_W-1:0] addr,
        input logic [AXI_LITE_DATA_W-1:0] data
    );
        logic [1:0] resp;
        DUT.zedboard_via_bd_i.zynq_ps.inst.write_data(CTRL_BASE + addr, 4, data, resp);
    endtask

    task automatic axi_read(
        input  logic [AXI_LITE_ADDR_W-1:0] addr,
        output logic [AXI_LITE_DATA_W-1:0] rdata
    );
        logic [1:0] resp;
        DUT.zedboard_via_bd_i.zynq_ps.inst.read_data(CTRL_BASE + addr, 4, rdata, resp);
    endtask

    // =========================================================================
    // DRAM packing helpers — backdoor write_mem with 16-byte rows.
    // The DDR backdoor is fabric-AXI-width independent: write 16 bytes to a
    // 16-byte-aligned address; the design's MRU will fetch them as 2x 64-bit
    // beats over the HP bus.
    // =========================================================================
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
                    DUT.zedboard_via_bd_i.zynq_ps.inst.write_mem(word,
                        DRAM_ACT + beat_idx * BYTES_PER_BEAT, BYTES_PER_BEAT);
                    if (beat_idx < 4)
                        $display("[TB][PACK] FMIB beat=%0d col=%0d mt=%0d addr=0x%08h word=%016h",
                            beat_idx, col, mt,
                            DRAM_ACT + beat_idx * BYTES_PER_BEAT, word);
                    beat_idx++;
                end
            end
        end
        $display("[TB] Packed FMIB: %0d beats at 0x%08h", beat_idx, DRAM_ACT);
    endtask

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
                    DUT.zedboard_via_bd_i.zynq_ps.inst.write_mem(word,
                        base_addr + beat_idx * BYTES_PER_BEAT, BYTES_PER_BEAT);
                    beat_idx++;
                end
            end
        end
        $display("[TB] Packed WT %-5s: %0d beats at 0x%08h", name, beat_idx, base_addr);
    endtask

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
                DUT.zedboard_via_bd_i.zynq_ps.inst.write_mem(word,
                    base_addr + beat_idx * BYTES_PER_BEAT, BYTES_PER_BEAT);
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
                        DUT.zedboard_via_bd_i.zynq_ps.inst.write_mem(word,
                            base_addr + beat_idx * BYTES_PER_BEAT, BYTES_PER_BEAT);
                        beat_idx++;
                    end
                end
            end
        end
        $display("[TB] Packed BIAS %-5s: %0d beats at 0x%08h", name, beat_idx, base_addr);
    endtask

    // Pack LN params: per-chunk gamma (SA_DIM*DATA_WIDTH bits) + beta
    // (SA_DIM*16 bits), each split into AXI_DATA_W slices. Mirrors the
    // standalone tb_system_via_top.sv packing exactly.
    task automatic pack_ln_to_dram(
        input logic [31:0] base_addr,
        input int num_chunks,
        input logic [LN_PARAM_ROW_W-1:0] src [],
        input string name
    );
        localparam int GAMMA_BITS  = SA_DIM * DATA_WIDTH;
        localparam int BETA_BITS   = SA_DIM * 16;
        localparam int BEATS_GAMMA = (GAMMA_BITS + AXI_DATA_W - 1) / AXI_DATA_W;
        localparam int BEATS_BETA  = (BETA_BITS  + AXI_DATA_W - 1) / AXI_DATA_W;
        int beat_idx;
        logic [AXI_DATA_W-1:0] word;
        beat_idx = 0;
        for (int ch = 0; ch < num_chunks; ch++) begin
            for (int s = 0; s < BEATS_GAMMA; s++) begin
                word = '0;
                for (int b = 0; b < AXI_DATA_W; b++) begin
                    int bit_in_gamma;
                    bit_in_gamma = s*AXI_DATA_W + b;
                    if (bit_in_gamma < GAMMA_BITS)
                        word[b] = src[ch][bit_in_gamma];
                end
                DUT.zedboard_via_bd_i.zynq_ps.inst.write_mem(word,
                    base_addr + beat_idx * BYTES_PER_BEAT, BYTES_PER_BEAT);
                beat_idx++;
            end
            for (int s = 0; s < BEATS_BETA; s++) begin
                word = '0;
                for (int b = 0; b < AXI_DATA_W; b++) begin
                    int bit_in_beta;
                    bit_in_beta = s*AXI_DATA_W + b;
                    if (bit_in_beta < BETA_BITS)
                        word[b] = src[ch][GAMMA_BITS + bit_in_beta];
                end
                DUT.zedboard_via_bd_i.zynq_ps.inst.write_mem(word,
                    base_addr + beat_idx * BYTES_PER_BEAT, BYTES_PER_BEAT);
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
                    DUT.zedboard_via_bd_i.zynq_ps.inst.write_mem(
                        packed_row[beat*AXI_DATA_W +: AXI_DATA_W],
                        base_addr + beat_idx * BYTES_PER_BEAT, BYTES_PER_BEAT);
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
        for (int idx = 0; idx < (1 << DATA_WIDTH); idx += ELEMS_PER_BEAT) begin
            logic [AXI_DATA_W-1:0] word;

            word = '0;
            for (int e = 0; e < ELEMS_PER_BEAT; e++) begin
                if ((idx + e) < (1 << DATA_WIDTH))
                    word[e*DATA_WIDTH +: DATA_WIDTH] = mem_gelu_lut[idx + e];
            end
            DUT.zedboard_via_bd_i.zynq_ps.inst.write_mem(word,
                base_addr + beat_idx * BYTES_PER_BEAT, BYTES_PER_BEAT);
            beat_idx++;
        end

        $display("[TB] Packed GELU LUT: %0d beats at 0x%08h from %s", beat_idx, base_addr, lut_path);
    endtask

    // =========================================================================
    // DMA & preload monitors (lightweight)
    // =========================================================================
    int xfer_start_count = 0;
    int xfer_count_fmib = 0, xfer_count_wt = 0, xfer_count_bias = 0;
    int xfer_count_ln = 0, xfer_count_wb = 0, xfer_count_requant = 0, xfer_count_gelu = 0;
    int first_xfer_type = -1;
    int fmib_wr_en_count = 0, wt_wr_en_count = 0;
    int bias_wr_en_count = 0, ln_wr_en_count = 0;
    int requant_wr_en_count = 0, gelu_wr_en_count = 0;
    int requant_miss_count = 0;

    always @(posedge clk) begin
        if (DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.via_xfer_start) begin
            if (first_xfer_type < 0)
                first_xfer_type = DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.via_xfer_type;
            xfer_start_count++;
            case (DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.via_xfer_type)
                3'b000: xfer_count_fmib++;
                3'b001: xfer_count_wt++;
                3'b010: xfer_count_bias++;
                3'b011: xfer_count_ln++;
                3'b100: xfer_count_wb++;
                3'b101: xfer_count_requant++;
                3'b110: xfer_count_gelu++;
            endcase
        end
        if (DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.fmib_wr_en) fmib_wr_en_count++;
        if (DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.wt_wr_en)   wt_wr_en_count++;
        if (DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.bias_wr_en) bias_wr_en_count++;
        if (DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.u_interface_top.u_buffer_subsystem.ln_param_wr_en) ln_wr_en_count++;
        if (DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.u_interface_top.u_buffer_subsystem.requant_param_wr_en) requant_wr_en_count++;
        if (DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.u_interface_top.u_buffer_subsystem.gelu_lut_wr_en) gelu_wr_en_count++;
        if (DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.u_via_top.u_processing_core.sa_res_valid_raw &&
            (DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.u_via_top.u_processing_core.ctrl_phase_id != 4'd0) &&
            !(DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.u_via_top.u_processing_core.requant_rd_slot0_hit ||
              DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.u_via_top.u_processing_core.requant_rd_slot1_hit)) begin
            requant_miss_count++;
        end
    end

    // Phase monitor
    string phase_names[14] = '{"IDLE","QKV_Q","QKV_K","QKV_V","S","ATTN_SM","V","PROJ",
                               "NORM1","MLP_GEMM1","MLP_ACT","MLP_GEMM2","NORM2","DONE"};
    logic monitor_enable = 1'b0;
    logic [3:0] last_phase_printed = 4'hF;
    always @(posedge clk) begin : phase_mon
        automatic logic [3:0] ph;
        if (monitor_enable) begin
            ph = DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.u_via_top.u_controller.state;
            if (^ph === 1'bx) ph = 4'd0;
            if (ph !== last_phase_printed) begin
                $display("[MON] @%0t Phase -> %s  mem_state=%0d",
                    $time, phase_names[ph],
                    DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.u_via_top.u_controller.mem_state);
                last_phase_printed = ph;
            end
        end
    end

    // First few MWU beats (timestamped)
    int mwu_dbg_cnt = 0;
    int mwu_aw_cnt = 0;
    always @(posedge clk) begin
        if (DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.m_axi_mwu_awvalid &&
            DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.m_axi_mwu_awready &&
            mwu_aw_cnt < 4) begin
            $display("[DBG] MWU AW#%0d @%0t addr=0x%08h len=%0d",
                mwu_aw_cnt, $time,
                DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.m_axi_mwu_awaddr,
                DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.m_axi_mwu_awlen);
            mwu_aw_cnt++;
        end
        if (DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.m_axi_mwu_wvalid &&
            DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.m_axi_mwu_wready &&
            mwu_dbg_cnt < 8) begin
            $display("[DBG] MWU W#%0d @%0t wdata=%016h wlast=%0b wstrb=%02h",
                mwu_dbg_cnt, $time,
                DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.m_axi_mwu_wdata,
                DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.m_axi_mwu_wlast,
                DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.m_axi_mwu_wstrb);
            mwu_dbg_cnt++;
        end
    end

    // Reset / handshake observability
    initial begin
        // Wait for first rise of peripheral_aresetn
        @(posedge DUT.zedboard_via_bd_i.rst_zynq_ps_100M_peripheral_aresetn);
        $display("[DBG] peripheral_aresetn rose @%0t  FCLK_RESET0_N=%b",
            $time, DUT.zedboard_via_bd_i.zynq_ps.FCLK_RESET0_N);
    end

    // Per-phase nl_out_valid counter (lightweight monitor for diagnostics)
    int nl_count_per_phase [16];
    logic [3:0] prev_phase_dbg = 4'hF;
    always @(posedge clk) begin
        automatic logic [3:0] cs;
        cs = DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.u_via_top.u_controller.state;
        if (^cs !== 1'bx) begin
            if (DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.u_via_top.u_processing_core.nl_out_valid)
                nl_count_per_phase[cs]++;
            if (cs != prev_phase_dbg) begin
                $display("[DBG] PHASE %0d -> %0d  (nl_count_prev_phase=%0d) @%0t",
                    prev_phase_dbg, cs, (prev_phase_dbg < 16) ? nl_count_per_phase[prev_phase_dbg] : 0, $time);
                prev_phase_dbg = cs;
            end
        end
    end

    // Probe MRU R count and MWU AW count totals at end
    final begin
        $display("[DBG] FINAL counts: mru_ar=%0d mru_r=%0d mwu_aw=%0d mwu_w=%0d",
            mru_ar_cnt, mru_r_cnt, mwu_aw_cnt, wb_beat_cnt);
    end

    // =========================================================================
    // Main stimulus
    // =========================================================================
    logic [AXI_LITE_DATA_W-1:0] rd_data;
    int timeout_cnt;
    int errors = 0;

    initial begin
        int shared_probe_fd;

        $display("[TB] tb_system_via_top_vip: Zedboard VIP integration test start");
        $display("[TB] AXI_DATA_W=%0d  BEATS_PER_ROW=%0d", AXI_DATA_W, BEATS_PER_ROW);
        DUT.zedboard_via_bd_i.zynq_ps.inst.set_slave_profile("S_AXI_HP0", 2'd0);
        DUT.zedboard_via_bd_i.zynq_ps.inst.set_slave_profile("S_AXI_HP1", 2'd0);

        // -----------------------------------------------------------
        // Step 1: Load vector files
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
        // Step 2: Reset via VIP soft reset.  PS7 VIP doesn't expose
        // por_srstb_reset (the API is commented out in apis.v), so we
        // use fpga_soft_reset which controls fabric_rst_n[31:0] driving
        // FCLK_RESETx_n and the AXI port resets.  IMPORTANT: in this
        // PS7 VIP, fclk_reset_n = !fabric_rst_n, so bit-mask 0xFFFF_FFFF
        // ASSERTS reset and bit-mask 0 RELEASES it (inverted vs naive
        // expectation).  We pulse asserted -> released here.
        // This does NOT wipe the VIP DDR memory model, so write_mem can
        // run before OR after this step.
        // -----------------------------------------------------------
        $assertoff;
        // -----------------------------------------------------------
        // CRITICAL: PS_PORB and PS_SRSTB are unconnected at the BD
        // level (zedboard_via_bd doesn't drive them).  In the PS7 VIP,
        // the HP slave AXI reset (s_axi_hp0_rstn) is generated from
        //    posedge s_axi_hp0_clk or negedge (PS_PORB & PS_SRSTB)
        // and the slave's internal FSMs use this reset.  Without a
        // negedge of (PS_PORB & PS_SRSTB), those FSM state regs stay
        // at X and the slave never responds to AR (RVALID never fires)
        // — fpga_soft_reset() only touches fabric_rst_n which drives
        // unconnected fpga_hp_sN_reset_n outputs and does NOT reset
        // the AXI HP slave logic.  So we drive PS_PORB / PS_SRSTB
        // low->high here BEFORE doing the soft reset.
        // -----------------------------------------------------------
        $display("[TB] @%0t Asserting PS_PORB / PS_SRSTB low...", $time);
        force DUT.zedboard_via_bd_i.zynq_ps.PS_PORB  = 1'b0;
        force DUT.zedboard_via_bd_i.zynq_ps.PS_SRSTB = 1'b0;
        force DUT.zedboard_via_bd_i.zynq_ps.inst.PS_PORB  = 1'b0;
        force DUT.zedboard_via_bd_i.zynq_ps.inst.PS_SRSTB = 1'b0;
        #200;
        $display("[TB] @%0t Releasing PS_PORB / PS_SRSTB high...", $time);
        force DUT.zedboard_via_bd_i.zynq_ps.PS_PORB  = 1'b1;
        force DUT.zedboard_via_bd_i.zynq_ps.PS_SRSTB = 1'b1;
        force DUT.zedboard_via_bd_i.zynq_ps.inst.PS_PORB  = 1'b1;
        force DUT.zedboard_via_bd_i.zynq_ps.inst.PS_SRSTB = 1'b1;
        #200;
        $display("[TB] @%0t Issuing soft reset to PS7 VIP (assert)...", $time);
        DUT.zedboard_via_bd_i.zynq_ps.inst.fpga_soft_reset(32'hFFFF_FFFF);
        #200;
        $display("[TB] @%0t Releasing soft reset...", $time);
        DUT.zedboard_via_bd_i.zynq_ps.inst.fpga_soft_reset(32'h0000_0000);
        $display("[TB] @%0t Waiting for reset stabilization...", $time);
        #50_000;
        repeat(100) @(posedge clk);

        // -----------------------------------------------------------
        // Step 3: Pack vectors into VIP DDR (AFTER POR so they survive)
        // -----------------------------------------------------------
        $display("[TB] @%0t Packing vectors into PS7 VIP DRAM...", $time);
        pack_fmib_to_dram();

        pack_weight_to_dram(DRAM_WT_Q,    vec_c_dim(),     vec_c_dim(),     mem_w_q,  "Q");
        pack_weight_to_dram(DRAM_WT_K,    vec_c_dim(),     vec_c_dim(),     mem_w_k,  "K");
        pack_weight_to_dram(DRAM_WT_V,    vec_c_dim(),     vec_c_dim(),     mem_w_v,  "V");
        pack_weight_to_dram(DRAM_WT_PROJ, vec_c_dim(),     vec_c_dim(),     mem_w_o,  "PROJ");
        pack_weight_to_dram(DRAM_WT_M1,   vec_c_dim(),     vec_c_mlp_dim(), mem_w_m1, "MLP1");
        pack_weight_to_dram(DRAM_WT_M2,   vec_c_mlp_dim(), vec_c_dim(),     mem_w_m2, "MLP2");

        pack_bias_to_dram(DRAM_BIAS_Q,    vec_c_dim(),     mem_b_q,  "Q");
        pack_bias_to_dram(DRAM_BIAS_K,    vec_c_dim(),     mem_b_k,  "K");
        pack_bias_to_dram(DRAM_BIAS_V,    vec_c_dim(),     mem_b_v,  "V");
        pack_bias_to_dram(DRAM_BIAS_PROJ, vec_c_dim(),     mem_b_o,  "PROJ");
        pack_bias_to_dram(DRAM_BIAS_M1,   vec_c_mlp_dim(), mem_b_m1, "MLP1");
        pack_bias_to_dram(DRAM_BIAS_M2,   vec_c_dim(),     mem_b_m2, "MLP2");
        pack_rpb_to_dram(DRAM_BIAS_RPB, mem_b_rpb, "RPB");

        pack_ln_to_dram(DRAM_LN_NORM1, vec_ln_num_chunks(), mem_ln1, "NORM1");
        pack_ln_to_dram(DRAM_LN_NORM2, vec_ln_num_chunks(), mem_ln2, "NORM2");
        pack_requant_to_dram(DRAM_REQUANT);
        load_gelu_lut_to_dram({shared_vec_dir, "/gelu_lut.mem"}, DRAM_GELU_LUT);
        $display("[TB] @%0t DRAM population complete", $time);

        // -----------------------------------------------------------
        // Step 3.5: DDR backdoor sanity readback
        // -----------------------------------------------------------
        begin
            logic [127:0] readback;
            int x_bits;
            x_bits = 0;
            $display("[TB] DDR backdoor sanity check at FMIB base 0x%08h", DRAM_ACT);
            for (int beat = 0; beat < 4; beat++) begin
                DUT.zedboard_via_bd_i.zynq_ps.inst.read_mem(((DRAM_ACT >> 4) + beat) * 16, 16, readback);
                $display("[TB]   row[%0d] = %032h", beat, readback);
                for (int bi = 0; bi < 128; bi++)
                    if (readback[bi] === 1'bx) x_bits++;
            end
            if (x_bits == 0)
                $display("[TB] DDR backdoor OK — VIP DDR populated, no X bits");
            else
                $display("[TB] DDR backdoor WARN — %0d X bits in first 4 rows", x_bits);
        end

        // -----------------------------------------------------------
        // Step 4: Program CRF via AXI-Lite over M_AXI_GP0
        // -----------------------------------------------------------
        $display("[TB] @%0t Programming CRF over M_AXI_GP0 @ 0x%08h", $time, CTRL_BASE);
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
        axi_write(AXI_LITE_ADDR_W'(W_CTRL), 32'h0000_0008); // IRQ_EN

        axi_write(AXI_LITE_ADDR_W'(W_DRAM_REQUANT), DRAM_REQUANT);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_GELU_LUT), DRAM_GELU_LUT);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_ACT),  DRAM_ACT);
        axi_write(AXI_LITE_ADDR_W'(W_DRAM_OUT),  DRAM_OUT);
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

        // CRF dump
        repeat (4) @(posedge clk);
        $display("[TB][CRF] cfg_m_dim=%0d cfg_c_dim=%0d cfg_c_mlp=%0d heads=%0d head_dim=%0d ln_chunks=%0d",
            DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.u_crf.cfg_m_dim,
            DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.u_crf.cfg_c_dim,
            DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.u_crf.cfg_c_mlp_dim,
            DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.u_crf.cfg_num_heads,
            DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.u_crf.cfg_head_dim,
            DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.u_crf.cfg_ln_num_chunks);
        $display("[TB][CRF] act=0x%08h out=0x%08h ln1=0x%08h",
            DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.u_crf.cfg_dram_addr_act,
            DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.u_crf.cfg_dram_addr_out,
            DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.u_crf.cfg_dram_ln_norm1);

        // -----------------------------------------------------------
        // Step 5: START
        // -----------------------------------------------------------
        $display("[TB] Sending START");
        axi_write(AXI_LITE_ADDR_W'(W_CTRL), 32'h0000_0009); // START=1, IRQ_EN=1
        monitor_enable = 1'b1;

        // -----------------------------------------------------------
        // Step 6: Wait for IRQ or timeout
        // -----------------------------------------------------------
        timeout_cnt = 0;
        while (!DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.irq && timeout_cnt < TIMEOUT_CYCLES) begin
            @(posedge clk);
            timeout_cnt++;
        end
        if (DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.irq)
            $display("[TB] IRQ asserted after %0d cycles", timeout_cnt);
        else begin
            axi_read(AXI_LITE_ADDR_W'(W_STATUS), rd_data);
            $display("[TB] IRQ TIMEOUT — STATUS=0x%08h busy=%0b done=%0b phase=%0d mem_state=%0d",
                rd_data, rd_data[0], rd_data[1],
                DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.u_via_top.u_controller.state,
                DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top.u_via_top.u_controller.mem_state);
        end

        // -----------------------------------------------------------
        // Step 7: DMA summary
        // -----------------------------------------------------------
        $display("");
        $display("[TB] == DMA Transfer Summary ==");
        $display("[TB]   Total xfer_start : %0d", xfer_start_count);
        $display("[TB]   FMIB / WT / BIAS / LN / WB / REQ / GELU : %0d / %0d / %0d / %0d / %0d / %0d / %0d",
            xfer_count_fmib, xfer_count_wt, xfer_count_bias, xfer_count_ln, xfer_count_wb, xfer_count_requant, xfer_count_gelu);
        $display("[TB]   wr_en cnts FMIB/WT/BIAS/LN/REQ/GELU: %0d / %0d / %0d / %0d / %0d / %0d",
            fmib_wr_en_count, wt_wr_en_count, bias_wr_en_count, ln_wr_en_count, requant_wr_en_count, gelu_wr_en_count);
        $display("[TB]   Requant slot misses while SA results valid: %0d", requant_miss_count);

        if (xfer_count_fmib < 1) begin errors++; $display("[TB] ERR: FMIB < 1"); end
        if (xfer_count_wt   < 6) begin errors++; $display("[TB] ERR: WT < 6"); end
        if (xfer_count_bias < 5) begin errors++; $display("[TB] ERR: BIAS < 5"); end
        if (xfer_count_ln   < 2) begin errors++; $display("[TB] ERR: LN < 2"); end
        if (xfer_count_wb   < 1) begin errors++; $display("[TB] ERR: WB < 1"); end
        if (xfer_count_gelu != 1) begin errors++; $display("[TB] ERR: expected exactly one GELU prefetch"); end
        if (first_xfer_type != 3'b110) begin errors++; $display("[TB] ERR: GELU prefetch did not occur before FMIB"); end
        if (requant_miss_count != 0) begin
            errors++;
            $display("[TB] ERR: requant parameters were missing for %0d SA result cycles", requant_miss_count);
        end

        // -----------------------------------------------------------
        // Step 8: Verify writeback against expected_final.mem
        // 64-bit beats: every BEATS_PER_ROW (=2) consecutive beats form
        // one 16-byte logical SA-row.
        // -----------------------------------------------------------
        $display("");
        $display("[TB] == Writeback Verification ==");
        $display("[TB] Writeback beats captured: %0d  (rows=%0d)",
            wb_beat_cnt, wb_beat_cnt / BEATS_PER_ROW);

        repeat (4) @(posedge clk);

        begin
            int err_cnt, chk_cnt, unk_cnt, val_cnt;
            int total_rows;
            int flat_idx;
            logic [127:0] full_row;
            reg signed [7:0] got, exp;
            err_cnt = 0; chk_cnt = 0; unk_cnt = 0; val_cnt = 0;
            total_rows = wb_beat_cnt / BEATS_PER_ROW;

            $display("[TB] First 4 writeback rows (got vs expected):");
            for (int row = 0; row < 4 && row < total_rows; row++) begin
                string got_s, exp_s;
                full_row = '0;
                for (int sub = 0; sub < BEATS_PER_ROW; sub++)
                    full_row[sub*AXI_DATA_W +: AXI_DATA_W] = wb_capture[row*BEATS_PER_ROW + sub];
                got_s = ""; exp_s = "";
                for (int b = 0; b < SA_DIM; b++) begin
                    got_s = $sformatf("%s %02h", got_s, full_row[b*8 +: 8]);
                    if (row * SA_DIM + b < M_DIM * vec_c_dim())
                        exp_s = $sformatf("%s %02h", exp_s, mem_expect[row * SA_DIM + b]);
                end
                $display("[TB] row %0d got:%s", row, got_s);
                $display("[TB] row %0d exp:%s", row, exp_s);
            end

            for (int row = 0; row < total_rows; row++) begin
                full_row = '0;
                for (int sub = 0; sub < BEATS_PER_ROW; sub++)
                    full_row[sub*AXI_DATA_W +: AXI_DATA_W] = wb_capture[row*BEATS_PER_ROW + sub];
                for (int b = 0; b < SA_DIM; b++) begin
                    flat_idx = row * SA_DIM + b;
                    if (flat_idx < M_DIM * vec_c_dim()) begin
                        got = $signed(full_row[b*8 +: 8]);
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

        // -----------------------------------------------------------
        // Step 9: Final result
        // -----------------------------------------------------------
        if (errors == 0)
            $display("\n*** SYSTEM_VIA_TOP_VIP TEST PASSED ***\n");
        else begin
            $display("\n*** SYSTEM_VIA_TOP_VIP TEST FAILED *** (%0d errors)\n", errors);
            $fatal(1, "tb_system_via_top_vip: FAIL");
        end
        $finish;
    end

    // Hard timeout safety
    initial begin
        #(TIMEOUT_CYCLES * 10ns + 200_000ns);
        $display("[TB] HARD TIMEOUT — simulation exceeded budget");
        $fatal(1, "tb_system_via_top_vip: hard timeout");
    end

endmodule
