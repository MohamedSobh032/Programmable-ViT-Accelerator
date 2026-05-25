// =============================================================================
// tb_system_via_top_postsynth — Post-Synthesis Functional Simulation TB
//                               (Zedboard / xc7z020 / 64-bit AXI)
// -----------------------------------------------------------------------------
// This testbench is a variant of tb_system_via_top_vip.sv intended *only* for
// post-synthesis (or post-implementation) functional simulation of the Zedboard
// BD project. Synthesis fully flattens the user RTL inside
// `zedboard_via_bd_system_top_0_0_system_top_bd_wrapper_zedboard` (the BD
// IP wrapper), so any hierarchical probe into `u_system_top`, `u_via_top`,
// `u_controller`, `u_buffer_subsystem`, `u_crf`, internal `xfer_*`, `*_wr_en`,
// `state`, `mem_state`, etc. cannot resolve post-synth.
//
// What survives in the post-synth netlist (`tb_system_via_top_vip_func_synth.v`,
// or the post-impl equivalent):
//   * The BD wrapper instance: `DUT.zedboard_via_bd_i`
//   * BD-level wires for every AXI channel:
//       `zedboard_via_bd_i.system_top_0_m_axi_mwu_{WVALID,WREADY,WDATA,WLAST,
//        WSTRB,AWVALID,AWREADY,AWADDR,AWLEN,...}`
//       `zedboard_via_bd_i.system_top_0_m_axi_mru_{ARVALID,ARREADY,ARADDR,
//        ARLEN,ARSIZE,ARBURST,RVALID,RREADY,RDATA,RLAST,RRESP}`
//   * The PS7 IP wrapper at `zedboard_via_bd_i.zynq_ps`. Its `inst` (and the
//     PS7 VIP backdoor APIs `write_mem`, `read_mem`, `write_data`,
//     `read_data`, `fpga_soft_reset`) are preserved because processing_system7
//     is a hard IP with no synthesizable netlist — Vivado keeps the VIP/TLM
//     sim model in both behavioural and post-synth functional sim flows.
//   * Top-level clock / reset wires: `zynq_ps_FCLK_CLK0`,
//     `zynq_ps_FCLK_RESET0_N`, `rst_zynq_ps_100M_peripheral_aresetn`.
//
// What is intentionally removed from this TB versus the behavioural variant:
//   * All internal RTL phase/state monitors (state, mem_state, xfer_start,
//     xfer_type, fmib_wr_en, wt_wr_en, bias_wr_en, ln_param_wr_en,
//     nl_out_valid, CRF dump, DMA xfer counters).
//   * The DMA-summary error gates (those depended on the removed counters).
//
// Pass/fail is determined by the *same* boundary signal as before: every
// MWU W-beat is captured into `wb_capture[]` and compared to
// `expected_final.mem` after IRQ assertion. This is identical to the
// behavioural TB's final check.
// =============================================================================
`timescale 1ns / 1ps

module tb_system_via_top_postsynth;

    // =========================================================================
    // Parameters (mirror tb_system_via_top_vip)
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
    localparam int AXI_DATA_W      = 64;
    localparam int BYTES_PER_BEAT  = AXI_DATA_W / 8;
    localparam int ELEMS_PER_BEAT  = AXI_DATA_W / DATA_WIDTH;
    localparam int BEATS_PER_ROW   = (SA_DIM * DATA_WIDTH + AXI_DATA_W - 1) / AXI_DATA_W;
    localparam int BIAS_WIDTH      = 32;
    localparam int ELEMS_PER_BIAS_BEAT = AXI_DATA_W / BIAS_WIDTH;
    localparam int BIAS_BEATS_PER_ROW = (SA_DIM * BIAS_WIDTH + AXI_DATA_W - 1) / AXI_DATA_W;
    localparam int REQUANT_ROW_W   = SA_DIM * (32 + 8 + DATA_WIDTH + 1);
    localparam int REQUANT_PAD_W   = ((REQUANT_ROW_W + AXI_DATA_W - 1) / AXI_DATA_W) * AXI_DATA_W;
    localparam int REQUANT_BEATS_PER_ROW = (REQUANT_ROW_W + AXI_DATA_W - 1) / AXI_DATA_W;
    localparam int REQUANT_PHASE_STRIDE_BEATS = ((REQUANT_CHANNELS + SA_DIM - 1) / SA_DIM) * REQUANT_BEATS_PER_ROW;
    localparam int DRAM_ADDR_SHIFT = $clog2(BYTES_PER_BEAT);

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
    localparam int W_LN_CFG            = 'h48;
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

    // Address map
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
    localparam logic [6:0]  T_LN_CHUNKS= T_C / SA_DIM;
    localparam logic [31:0] T_LN_CFG   = 32'h0000_0000;

    localparam string VEC_DIR_DEFAULT = "software_verifications/top/full_swin_vectors/s0_b0/w000";
    string vec_dir;
    string shared_vec_dir;

    // =========================================================================
    // DUT instantiation (BD wrapper from synthesized netlist)
    // =========================================================================
    logic clk;
    zedboard_via_bd_wrapper DUT ();

    // FCLK_CLK0 is preserved as a BD-level wire post-synth.
    assign clk = DUT.zedboard_via_bd_i.zynq_ps_FCLK_CLK0;

    // =========================================================================
    // Writeback capture — boundary signal, present in the netlist.
    // =========================================================================
    localparam int WB_MAX_ROWS  = (M_DIM * MAX_C_DIM + SA_DIM - 1) / SA_DIM;
    localparam int WB_MAX_BEATS = WB_MAX_ROWS * BEATS_PER_ROW;
    reg [AXI_DATA_W-1:0] wb_capture [0:WB_MAX_BEATS-1];
    int wb_beat_cnt = 0;
    always @(posedge clk) begin
        if (DUT.zedboard_via_bd_i.system_top_0_m_axi_mwu_WVALID &&
            DUT.zedboard_via_bd_i.system_top_0_m_axi_mwu_WREADY) begin
            if (wb_beat_cnt < WB_MAX_BEATS)
                wb_capture[wb_beat_cnt] = DUT.zedboard_via_bd_i.system_top_0_m_axi_mwu_WDATA;
            wb_beat_cnt++;
        end
    end

    // -------------------------------------------------------------------------
    // MRU/MWU boundary monitor (lightweight, useful for triage)
    // -------------------------------------------------------------------------
    `define PS_SYS_PATH DUT.zedboard_via_bd_i.system_top_0.inst.u_system_top
    `define PS_VIA_PATH `PS_SYS_PATH.u_via_top

    logic [63:0] dbg_ab_rd_word;
`ifdef PS_DEEP_PROBES
    assign dbg_ab_rd_word = {
        `PS_SYS_PATH.\ab_rd_data[7]_779 ,
        `PS_SYS_PATH.\ab_rd_data[6]_775 ,
        `PS_SYS_PATH.\ab_rd_data[5]_781 ,
        `PS_SYS_PATH.\ab_rd_data[4]_777 ,
        `PS_SYS_PATH.\ab_rd_data[3]_780 ,
        `PS_SYS_PATH.\ab_rd_data[2]_776 ,
        `PS_SYS_PATH.\ab_rd_data[1]_782 ,
        `PS_SYS_PATH.\ab_rd_data[0]_778
    };
`else
    assign dbg_ab_rd_word = 64'h0;
`endif

    int mru_ar_cnt = 0, mru_r_cnt = 0;
    int mwu_aw_cnt = 0, mwu_w_dbg_cnt = 0;
    localparam int AB_OUT_BASE_WORD = 7056;
    localparam int AB_ROW_WORDS     = C_MLP_CHUNKS;
    int          dbg_wb_exp_row;
    int          dbg_wb_exp_chunk;
    int          dbg_wb_exp_word_addr;
    logic [13:0] dbg_ab_pa0_addr;
    logic [13:0] dbg_ab_pb0_addr;
    logic [13:0] dbg_ab_pa7_addr;
    logic [13:0] dbg_ab_pb7_addr;

    always @(posedge clk) begin
        if (DUT.zedboard_via_bd_i.system_top_0_m_axi_mru_ARVALID &&
            DUT.zedboard_via_bd_i.system_top_0_m_axi_mru_ARREADY) begin
            if (mru_ar_cnt < 8)
                $display("[TB][MRU AR #%0d @%0t] addr=0x%08h len=%0d size=%0d burst=%0d",
                    mru_ar_cnt, $time,
                    DUT.zedboard_via_bd_i.system_top_0_m_axi_mru_ARADDR,
                    DUT.zedboard_via_bd_i.system_top_0_m_axi_mru_ARLEN,
                    DUT.zedboard_via_bd_i.system_top_0_m_axi_mru_ARSIZE,
                    DUT.zedboard_via_bd_i.system_top_0_m_axi_mru_ARBURST);
            mru_ar_cnt++;
        end
        if (DUT.zedboard_via_bd_i.system_top_0_m_axi_mru_RVALID &&
            DUT.zedboard_via_bd_i.system_top_0_m_axi_mru_RREADY) begin
            if (mru_r_cnt < 8)
                $display("[TB][MRU R  #%0d @%0t] data=%016h rlast=%0b rresp=%0b",
                    mru_r_cnt, $time,
                    DUT.zedboard_via_bd_i.system_top_0_m_axi_mru_RDATA,
                    DUT.zedboard_via_bd_i.system_top_0_m_axi_mru_RLAST,
                    DUT.zedboard_via_bd_i.system_top_0_m_axi_mru_RRESP);
            mru_r_cnt++;
        end
        if (DUT.zedboard_via_bd_i.system_top_0_m_axi_mwu_AWVALID &&
            DUT.zedboard_via_bd_i.system_top_0_m_axi_mwu_AWREADY &&
            mwu_aw_cnt < 4) begin
            $display("[DBG] MWU AW#%0d @%0t addr=0x%08h len=%0d",
                mwu_aw_cnt, $time,
                DUT.zedboard_via_bd_i.system_top_0_m_axi_mwu_AWADDR,
                DUT.zedboard_via_bd_i.system_top_0_m_axi_mwu_AWLEN);
            mwu_aw_cnt++;
        end
        if (DUT.zedboard_via_bd_i.system_top_0_m_axi_mwu_WVALID &&
            DUT.zedboard_via_bd_i.system_top_0_m_axi_mwu_WREADY &&
            mwu_w_dbg_cnt < 8) begin
            dbg_wb_exp_row       = mwu_w_dbg_cnt / C_CHUNKS;
            dbg_wb_exp_chunk     = mwu_w_dbg_cnt % C_CHUNKS;
            dbg_wb_exp_word_addr = AB_OUT_BASE_WORD + (dbg_wb_exp_row * AB_ROW_WORDS) + dbg_wb_exp_chunk;
            $display("[DBG] MWU W#%0d @%0t wdata=%016h wlast=%0b wstrb=%02h exp_ab_word=%0d exp_row=%0d exp_chunk=%0d mwu_cmd=%0d ab_row=%0d ab_col=%0d ab_data=%016h b0_pa=%0d b0_pb=%0d b7_pa=%0d b7_pb=%0d",
                mwu_w_dbg_cnt, $time,
                DUT.zedboard_via_bd_i.system_top_0_m_axi_mwu_WDATA,
                DUT.zedboard_via_bd_i.system_top_0_m_axi_mwu_WLAST,
                DUT.zedboard_via_bd_i.system_top_0_m_axi_mwu_WSTRB,
                dbg_wb_exp_word_addr,
                dbg_wb_exp_row,
                dbg_wb_exp_chunk,
                `PS_SYS_PATH.mwu_cmd,
                `PS_SYS_PATH.ab_rd_row,
                `PS_SYS_PATH.ab_rd_col,
                dbg_ab_rd_word,
                dbg_ab_pa0_addr,
                dbg_ab_pb0_addr,
                dbg_ab_pa7_addr,
                dbg_ab_pb7_addr);
            mwu_w_dbg_cnt++;
        end
    end

    final begin
        $display("[DBG] FINAL counts: mru_ar=%0d mru_r=%0d mwu_aw=%0d mwu_w=%0d",
            mru_ar_cnt, mru_r_cnt, mwu_aw_cnt, wb_beat_cnt);
    end

    // -------------------------------------------------------------------------
    // Synthesized-internal monitor.
    //
    // The post-synth netlist still preserves the module instances below even
    // though many signal names are flattened. These probes stay inside the TB:
    // they do not change the synthesized design or the board bitstream.
    // -------------------------------------------------------------------------
    `define PS_PC_PATH  `PS_VIA_PATH.u_processing_core
    `define PS_NLB_PATH `PS_PC_PATH.u_nl_block
    `define PS_ACT_PATH `PS_PC_PATH.u_act_buf

`ifdef PS_DEEP_PROBES
    logic [63:0] dbg_nlb_word;
    logic [63:0] dbg_ab_wr_word;
    logic        dbg_nlb_word_x;
    logic        dbg_ab_wr_word_x;
    logic        dbg_ab_we0;
    logic        dbg_ab_we7;
    int          dbg_sm_wr_cnt = 0;
    int          dbg_sm_nonzero_cnt = 0;
    int          dbg_sm_x_cnt = 0;
    int          dbg_ab_wr_cnt = 0;
    int          dbg_ab_nonzero_cnt = 0;
    int          dbg_ab_x_cnt = 0;
    localparam int DBG_AB_LAST_N = 32;
    time         dbg_ab_last_time [0:DBG_AB_LAST_N-1];
    logic [3:0]  dbg_ab_last_mode [0:DBG_AB_LAST_N-1];
    logic [63:0] dbg_ab_last_word [0:DBG_AB_LAST_N-1];
    logic        dbg_ab_last_x    [0:DBG_AB_LAST_N-1];
    logic [13:0] dbg_ab_last_pa0  [0:DBG_AB_LAST_N-1];
    logic [13:0] dbg_ab_last_pb0  [0:DBG_AB_LAST_N-1];
    logic [13:0] dbg_ab_last_pa7  [0:DBG_AB_LAST_N-1];
    logic [13:0] dbg_ab_last_pb7  [0:DBG_AB_LAST_N-1];
    logic        dbg_ab_last_we0  [0:DBG_AB_LAST_N-1];
    logic        dbg_ab_last_we7  [0:DBG_AB_LAST_N-1];
    int          dbg_ab_last_slot;
    int          dbg_ab_last_n;
    int          dbg_ab_last_idx;

    assign dbg_nlb_word = {
        `PS_NLB_PATH.\g_bank[7].bank_wr_data ,
        `PS_NLB_PATH.\g_bank[6].bank_wr_data ,
        `PS_NLB_PATH.\g_bank[5].bank_wr_data ,
        `PS_NLB_PATH.\g_bank[4].bank_wr_data ,
        `PS_NLB_PATH.\g_bank[3].bank_wr_data ,
        `PS_NLB_PATH.\g_bank[2].bank_wr_data ,
        `PS_NLB_PATH.\g_bank[1].bank_wr_data ,
        `PS_NLB_PATH.\g_bank[0].bank_wr_data
    };

    assign dbg_ab_wr_word = {
        `PS_ACT_PATH.\g_bank[7].bank_wr_data ,
        `PS_ACT_PATH.\g_bank[6].bank_wr_data ,
        `PS_ACT_PATH.\g_bank[5].bank_wr_data ,
        `PS_ACT_PATH.\g_bank[4].bank_wr_data ,
        `PS_ACT_PATH.\g_bank[3].bank_wr_data ,
        `PS_ACT_PATH.\g_bank[2].bank_wr_data ,
        `PS_ACT_PATH.\g_bank[1].bank_wr_data ,
        `PS_ACT_PATH.\g_bank[0].bank_wr_data
    };

    assign dbg_nlb_word_x   = (^dbg_nlb_word   === 1'bx);
    assign dbg_ab_wr_word_x = (^dbg_ab_wr_word === 1'bx);

    assign dbg_ab_pa0_addr = `PS_ACT_PATH.u_bram_dp.ADDRARDADDR;
    assign dbg_ab_pb0_addr = `PS_ACT_PATH.u_bram_dp.\g_bank[0].mem_reg_0_0 ;
    assign dbg_ab_pa7_addr = `PS_ACT_PATH.u_bram_dp.\g_bank[7].mem_reg_3_0 ;
    assign dbg_ab_pb7_addr = `PS_ACT_PATH.u_bram_dp.\g_bank[7].mem_reg_0_0 ;
    assign dbg_ab_we0      = `PS_ACT_PATH.u_bram_dp.\g_bank[0].mem_reg_3_0 ;
    assign dbg_ab_we7      = `PS_ACT_PATH.u_bram_dp.\g_bank[7].mem_reg_0_1 ;

    always @(posedge clk) begin
        if (`PS_PC_PATH.sm_score_wr_en) begin
            if (dbg_nlb_word_x) begin
                dbg_sm_x_cnt++;
            end else if (dbg_nlb_word != 64'h0) begin
                dbg_sm_nonzero_cnt++;
            end

            if (dbg_sm_wr_cnt < 24 ||
                (dbg_nlb_word_x && dbg_sm_x_cnt <= 8) ||
                (!dbg_nlb_word_x && dbg_nlb_word != 64'h0 && dbg_sm_nonzero_cnt <= 24)) begin
                $display("[DBG][SM WR  #%0d @%0t] mode=%0d word=%016h x=%0b",
                    dbg_sm_wr_cnt, $time,
                    `PS_PC_PATH.ctrl_nl_mode_q,
                    dbg_nlb_word,
                    dbg_nlb_word_x);
            end

            dbg_sm_wr_cnt++;
        end

        if (`PS_ACT_PATH.WEA) begin
            dbg_ab_last_slot = dbg_ab_wr_cnt % DBG_AB_LAST_N;
            dbg_ab_last_time[dbg_ab_last_slot] = $time;
            dbg_ab_last_mode[dbg_ab_last_slot] = `PS_PC_PATH.ctrl_nl_mode_q;
            dbg_ab_last_word[dbg_ab_last_slot] = dbg_ab_wr_word;
            dbg_ab_last_x[dbg_ab_last_slot] = dbg_ab_wr_word_x;
            dbg_ab_last_pa0[dbg_ab_last_slot] = dbg_ab_pa0_addr;
            dbg_ab_last_pb0[dbg_ab_last_slot] = dbg_ab_pb0_addr;
            dbg_ab_last_pa7[dbg_ab_last_slot] = dbg_ab_pa7_addr;
            dbg_ab_last_pb7[dbg_ab_last_slot] = dbg_ab_pb7_addr;
            dbg_ab_last_we0[dbg_ab_last_slot] = dbg_ab_we0;
            dbg_ab_last_we7[dbg_ab_last_slot] = dbg_ab_we7;

            if (dbg_ab_wr_word_x) begin
                dbg_ab_x_cnt++;
            end else if (dbg_ab_wr_word != 64'h0) begin
                dbg_ab_nonzero_cnt++;
            end

            if (dbg_ab_wr_cnt < 24 ||
                (dbg_ab_wr_word_x && dbg_ab_x_cnt <= 8) ||
                (!dbg_ab_wr_word_x && dbg_ab_wr_word != 64'h0 && dbg_ab_nonzero_cnt <= 24)) begin
                $display("[DBG][AB WR  #%0d @%0t] mode=%0d word=%016h x=%0b we0=%0b we7=%0b b0_pa=%0d b0_pb=%0d b7_pa=%0d b7_pb=%0d",
                    dbg_ab_wr_cnt, $time,
                    `PS_PC_PATH.ctrl_nl_mode_q,
                    dbg_ab_wr_word,
                    dbg_ab_wr_word_x,
                    dbg_ab_we0,
                    dbg_ab_we7,
                    dbg_ab_pa0_addr,
                    dbg_ab_pb0_addr,
                    dbg_ab_pa7_addr,
                    dbg_ab_pb7_addr);
            end

            dbg_ab_wr_cnt++;
        end
    end

    final begin
        $display("[DBG][DEEP] FINAL sm_wr=%0d sm_nonzero=%0d sm_x=%0d ab_wr=%0d ab_nonzero=%0d ab_x=%0d",
            dbg_sm_wr_cnt, dbg_sm_nonzero_cnt, dbg_sm_x_cnt,
            dbg_ab_wr_cnt, dbg_ab_nonzero_cnt, dbg_ab_x_cnt);
        dbg_ab_last_n = (dbg_ab_wr_cnt < DBG_AB_LAST_N) ? dbg_ab_wr_cnt : DBG_AB_LAST_N;
        $display("[DBG][DEEP] Last %0d AB writes before finish:", dbg_ab_last_n);
        for (int j = 0; j < dbg_ab_last_n; j++) begin
            dbg_ab_last_idx = (dbg_ab_wr_cnt - dbg_ab_last_n + j) % DBG_AB_LAST_N;
            $display("[DBG][AB LAST #%0d/%0d @%0t] mode=%0d word=%016h x=%0b we0=%0b we7=%0b b0_pa=%0d b0_pb=%0d b7_pa=%0d b7_pb=%0d",
                j, dbg_ab_wr_cnt,
                dbg_ab_last_time[dbg_ab_last_idx],
                dbg_ab_last_mode[dbg_ab_last_idx],
                dbg_ab_last_word[dbg_ab_last_idx],
                dbg_ab_last_x[dbg_ab_last_idx],
                dbg_ab_last_we0[dbg_ab_last_idx],
                dbg_ab_last_we7[dbg_ab_last_idx],
                dbg_ab_last_pa0[dbg_ab_last_idx],
                dbg_ab_last_pb0[dbg_ab_last_idx],
                dbg_ab_last_pa7[dbg_ab_last_idx],
                dbg_ab_last_pb7[dbg_ab_last_idx]);
        end
    end
`else
    assign dbg_ab_pa0_addr = '0;
    assign dbg_ab_pb0_addr = '0;
    assign dbg_ab_pa7_addr = '0;
    assign dbg_ab_pb7_addr = '0;
`endif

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
    // AXI-Lite write / read tasks via PS7 VIP M_AXI_GP0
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
    // DRAM packing helpers — identical to behavioural TB.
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
    // Reset / handshake observability (boundary signal only)
    // =========================================================================
    initial begin
        @(posedge DUT.zedboard_via_bd_i.rst_zynq_ps_100M_peripheral_aresetn);
        $display("[DBG] peripheral_aresetn rose @%0t  FCLK_RESET0_N=%b",
            $time, DUT.zedboard_via_bd_i.zynq_ps_FCLK_RESET0_N);
    end

    // =========================================================================
    // Main stimulus
    // =========================================================================
    logic [AXI_LITE_DATA_W-1:0] rd_data;
    int timeout_cnt;
    int errors = 0;

    initial begin
        int shared_probe_fd;

        $display("[TB] tb_system_via_top_postsynth: Zedboard post-synth integration test start");
        $display("[TB] AXI_DATA_W=%0d  BEATS_PER_ROW=%0d", AXI_DATA_W, BEATS_PER_ROW);
        DUT.zedboard_via_bd_i.zynq_ps.inst.set_slave_profile("S_AXI_HP0", 2'd0);
        DUT.zedboard_via_bd_i.zynq_ps.inst.set_slave_profile("S_AXI_HP1", 2'd0);

        // Step 1: Load vector files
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

        // Step 2: PS_PORB / PS_SRSTB low->high, then VIP fpga_soft_reset
        $assertoff;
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

        // Step 3: Populate VIP DDR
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

        // Step 3.5: DDR backdoor sanity check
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

        // Step 4: Program CRF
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

        repeat (4) @(posedge clk);

        // Step 5: START
        $display("[TB] Sending START");
        axi_write(AXI_LITE_ADDR_W'(W_CTRL), 32'h0000_0009); // START=1, IRQ_EN=1

        // Step 6: Wait for IRQ (boundary signal via BD wire) or timeout
        timeout_cnt = 0;
        while (!DUT.zedboard_via_bd_i.system_top_0_irq && timeout_cnt < TIMEOUT_CYCLES) begin
            @(posedge clk);
            timeout_cnt++;
        end
        if (DUT.zedboard_via_bd_i.system_top_0_irq)
            $display("[TB] IRQ asserted after %0d cycles", timeout_cnt);
        else begin
            axi_read(AXI_LITE_ADDR_W'(W_STATUS), rd_data);
            $display("[TB] IRQ TIMEOUT — STATUS=0x%08h busy=%0b done=%0b",
                rd_data, rd_data[0], rd_data[1]);
            errors++;
        end

        // Step 7: Writeback verification against expected_final.mem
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

        // Step 8: Final result
        if (errors == 0)
            $display("\n*** SYSTEM_VIA_TOP_POSTSYNTH TEST PASSED ***\n");
        else begin
            $display("\n*** SYSTEM_VIA_TOP_POSTSYNTH TEST FAILED *** (%0d errors)\n", errors);
            $fatal(1, "tb_system_via_top_postsynth: FAIL");
        end
        $finish;
    end

    // Hard timeout safety
    initial begin
        #(TIMEOUT_CYCLES * 10ns + 200_000ns);
        $display("[TB] HARD TIMEOUT — simulation exceeded budget");
        $fatal(1, "tb_system_via_top_postsynth: hard timeout");
    end

endmodule
