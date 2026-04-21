// ============================================================================
// tb_mem_core_memory — Integration TB: mem_controller + buffer_subsystem +
//                                       processing_core (memory path only)
// ============================================================================
// Purpose
//   Verify that mem_controller correctly moves data between simulated DRAM
//   and processing_core's internal buffers via the buffer_subsystem
//   width-reshape bridge. Datapath / control logic inside processing_core
//   is NOT exercised — the systolic array, layernorm, attention, softmax,
//   and AGU/controller ports are tied to safe defaults.
//
// Tests
//   T1  MRU → u_act        (xfer_type=00) — verify via act_rd_addr
//   T2  MRU → u_wt         (xfer_type=01) — verify via wt_rd_addr
//   T3  MRU → u_sa_out_buf (xfer_type=10) — verify via saob_rd_addr
//   T4  MRU → u_sa_out_buf then MWU ← u_sa_out_buf  (full round-trip)
//
// Self-describing pattern
//   sim_dram[i] byte j = ((i * 16 + j) & 0xFF) for the source region.
//   Off-by-one / endian bugs show up as a clear diagonal in mismatch logs.
// ============================================================================

`timescale 1ns / 1ps

module tb_mem_core_memory;

    // =====================================================================
    // Geometry & parameters (matches processing_core defaults)
    // =====================================================================
    localparam int SA_ROW      = 49;
    localparam int SA_COL      = 96;
    localparam int DATA_WIDTH  = 8;
    localparam int ACC_WIDTH   = 32;
    localparam int DIM_WIDTH   = 16;
    localparam int LN_CHUNK_SZ = 16;

    localparam int WT_BANKS    = 3;
    localparam int ACT_BANKS   = 4;
    localparam int WT_DEPTH    = WT_BANKS * SA_COL;       // 288
    localparam int ACT_DEPTH   = ACT_BANKS * SA_ROW;      // 196
    localparam int ROW_CNT_W   = $clog2(SA_ROW);          // 6
    localparam int COL_CNT_W   = $clog2(SA_COL);          // 7
    localparam int WT_ADDR_W   = $clog2(WT_DEPTH);        // 9
    localparam int ACT_ADDR_W  = $clog2(ACT_DEPTH);       // 8

    localparam int LN_MAX_CHUNKS  = (SA_COL + LN_CHUNK_SZ - 1) / LN_CHUNK_SZ;
    localparam int LN_CHUNK_CNT_W = (LN_MAX_CHUNKS <= 1) ? 1 : $clog2(LN_MAX_CHUNKS);

    localparam int AXI_DATA_W     = 128;
    localparam int AXI_ADDR_W     = 32;
    localparam int BUF_ADDR_W     = 12;                   // mem_controller default
    localparam int BEATS_PER_ROW  = 6;                    // 96*8 / 128
    localparam int ELEMS_PER_BEAT = AXI_DATA_W / DATA_WIDTH;  // 16

    // Test sizes (kept small to keep sim fast; all fit in target buffers)
    localparam int T1_ROWS = ACT_BANKS * SA_ROW;          // 196 rows in act
    localparam int T2_ROWS = WT_BANKS * SA_COL;           // 288 rows in wt
    localparam int T3_ROWS = SA_ROW;                      // 49 rows in saob
    // To keep T1/T2 fast, use a smaller subset:
    localparam int T1_BEATS = SA_ROW * BEATS_PER_ROW;     // 49*6 = 294
    localparam int T2_BEATS = SA_COL * BEATS_PER_ROW;     // 96*6 = 576
    localparam int T3_BEATS = SA_ROW * BEATS_PER_ROW;     // 49*6 = 294
    localparam int T4_BEATS = SA_ROW * BEATS_PER_ROW;     // 49*6 = 294

    localparam int CLK_PERIOD = 10;

    // DRAM addresses for each test (16-byte aligned)
    localparam logic [31:0] T1_SRC_ADDR = 32'h0000_0000;
    localparam logic [31:0] T2_SRC_ADDR = 32'h0001_0000;
    localparam logic [31:0] T3_SRC_ADDR = 32'h0002_0000;
    localparam logic [31:0] T4_SRC_ADDR = 32'h0003_0000;
    localparam logic [31:0] T4_DST_ADDR = 32'h0004_0000;

    // =====================================================================
    // Clock & reset
    // =====================================================================
    logic clk = 0;
    logic rst_n;
    always #(CLK_PERIOD/2) clk = ~clk;

    // =====================================================================
    // Simulated DRAM (used by both AXI read & write slaves)
    // =====================================================================
    logic [AXI_DATA_W-1:0] sim_dram [0:131071];           // 2 Mb of test space

    initial begin
        for (int i = 0; i < 131072; i++) sim_dram[i] = '0;
    end

    // Helper: write a self-describing pattern into sim_dram starting at
    // word index `word_base` for `nbeats` beats. Byte j of beat i is
    // ((i * 16 + j) ^ tag) & 0xFF so different tests can use different tags.
    task automatic seed_pattern(input int word_base, input int nbeats, input byte tag);
        logic [AXI_DATA_W-1:0] beat;
        for (int i = 0; i < nbeats; i++) begin
            beat = '0;
            for (int j = 0; j < ELEMS_PER_BEAT; j++) begin
                beat[j*8 +: 8] = byte'((i * 16 + j) ^ tag);
            end
            sim_dram[word_base + i] = beat;
        end
    endtask

    // =====================================================================
    // mem_controller <-> AXI slave wires
    // =====================================================================
    // MRU AXI
    logic [AXI_ADDR_W-1:0]   mc_araddr;
    logic [7:0]              mc_arlen;
    logic [2:0]              mc_arsize;
    logic [1:0]              mc_arburst;
    logic                    mc_arvalid;
    logic                    mc_arready;
    logic [AXI_DATA_W-1:0]   mc_rdata;
    logic [1:0]              mc_rresp;
    logic                    mc_rvalid;
    logic                    mc_rlast;
    logic                    mc_rready;

    // MWU AXI
    logic [AXI_ADDR_W-1:0]   mc_awaddr;
    logic [7:0]              mc_awlen;
    logic [2:0]              mc_awsize;
    logic [1:0]              mc_awburst;
    logic                    mc_awvalid;
    logic                    mc_awready;
    logic [AXI_DATA_W-1:0]   mc_wdata;
    logic [AXI_DATA_W/8-1:0] mc_wstrb;
    logic                    mc_wvalid;
    logic                    mc_wlast;
    logic                    mc_wready;
    logic [1:0]              mc_bresp;
    logic                    mc_bvalid;
    logic                    mc_bready;

    // mem_controller cmd / status
    logic                    xfer_start;
    logic [1:0]              xfer_type;
    logic [AXI_ADDR_W-1:0]   xfer_addr;
    logic [BUF_ADDR_W-1:0]   xfer_len;
    logic [BUF_ADDR_W-1:0]   xfer_buf_base;
    logic                    xfer_done;
    logic                    xfer_busy;
    logic [3:0]              xfer_err;

    // mem_controller <-> buffer_subsystem
    logic                    buf_act_a_wr_en;
    logic [BUF_ADDR_W-1:0]   buf_act_a_addr;
    logic [AXI_DATA_W-1:0]   buf_act_a_wr_data;
    logic                    buf_wt_a_wr_en;
    logic [BUF_ADDR_W-1:0]   buf_wt_a_addr;
    logic [AXI_DATA_W-1:0]   buf_wt_a_wr_data;
    logic                    buf_sa_a_wr_en;
    logic [BUF_ADDR_W-1:0]   buf_sa_a_addr;
    logic [AXI_DATA_W-1:0]   buf_sa_a_wr_data;
    logic [BUF_ADDR_W-1:0]   buf_out_b_rd_addr;
    logic [AXI_DATA_W-1:0]   buf_out_b_rd_data;

    // straps
    logic                    pack_start;
    logic                    unpack_start;
    logic [1:0]              pack_type;

    // buffer_subsystem row-base inputs (TB-supplied)
    logic [ACT_ADDR_W-1:0]   pack_act_row_base;
    logic [WT_ADDR_W-1:0]    pack_wt_row_base;
    logic [ROW_CNT_W-1:0]    pack_saob_row_base;
    logic [ROW_CNT_W-1:0]    unpack_saob_row_base;

    // buffer_subsystem -> processing_core (preload)
    logic                                bs_act_wr_en;
    logic [ACT_ADDR_W-1:0]               bs_act_wr_addr;
    logic signed [DATA_WIDTH-1:0]        bs_act_wr_data [4][SA_COL];
    logic                                bs_wt_wr_en;
    logic [WT_ADDR_W-1:0]                bs_wt_wr_addr;
    logic signed [DATA_WIDTH-1:0]        bs_wt_wr_data [SA_COL];
    logic                                bs_saob_wr_en;
    logic [ROW_CNT_W-1:0]                bs_saob_wr_addr;
    logic signed [DATA_WIDTH-1:0]        bs_saob_wr_data [SA_COL];
    logic [ROW_CNT_W-1:0]                bs_saob_rd_addr;
    logic signed [DATA_WIDTH-1:0]        pc_saob_rd_data [SA_COL];

    logic                                bs_pack_busy;
    logic                                bs_unpack_busy;

    // TB-side read ports (drive processing_core read addresses for verify)
    logic [ACT_ADDR_W-1:0]   tb_act_rd_addr;
    logic                    tb_act_rd_en;
    logic [WT_ADDR_W-1:0]    tb_wt_rd_addr;
    logic                    tb_wt_rd_en;
    logic [ROW_CNT_W-1:0]    tb_saob_rd_addr;
    logic                    tb_saob_rd_en;

    // saob_rd_addr mux: buffer_subsystem owns it during MWU; else TB owns it.
    logic [ROW_CNT_W-1:0]    pc_saob_rd_addr_mux;
    assign pc_saob_rd_addr_mux = bs_unpack_busy ? bs_saob_rd_addr : tb_saob_rd_addr;

    // =====================================================================
    // AXI Read Slave (services MRU)
    // =====================================================================
    typedef enum logic [1:0] { RD_IDLE, RD_SEND } rd_state_t;
    rd_state_t rd_state;
    logic [AXI_ADDR_W-1:0] rd_addr_reg;
    logic [7:0]            rd_burst_cnt;
    logic [7:0]            rd_burst_len;
    logic                  rd_active;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rd_state    <= RD_IDLE;
            rd_active   <= 1'b0;
            rd_addr_reg <= '0;
            rd_burst_cnt <= '0;
            rd_burst_len <= '0;
        end else begin
            case (rd_state)
                RD_IDLE: begin
                    rd_active <= 1'b0;
                    if (mc_arvalid && !rd_active) begin
                        rd_addr_reg  <= mc_araddr;
                        rd_burst_len <= mc_arlen;
                        rd_burst_cnt <= '0;
                        rd_active    <= 1'b1;
                        rd_state     <= RD_SEND;
                    end
                end
                RD_SEND: begin
                    if (mc_rready && rd_active) begin
                        if (rd_burst_cnt == rd_burst_len) begin
                            rd_active <= 1'b0;
                            rd_state  <= RD_IDLE;
                        end else begin
                            rd_addr_reg  <= rd_addr_reg + 16;
                            rd_burst_cnt <= rd_burst_cnt + 1;
                        end
                    end
                end
            endcase
        end
    end

    assign mc_arready = (rd_state == RD_IDLE) && !rd_active;
    assign mc_rvalid  = rd_active;
    assign mc_rdata   = sim_dram[rd_addr_reg[20:4]];
    assign mc_rlast   = rd_active && (rd_burst_cnt == rd_burst_len);
    assign mc_rresp   = 2'b00;

    // =====================================================================
    // AXI Write Slave (services MWU)
    // =====================================================================
    typedef enum logic [1:0] { WR_AW_IDLE, WR_W_RECV, WR_B_SEND } wr_state_t;
    wr_state_t wr_state;
    logic [AXI_ADDR_W-1:0] wr_addr_reg;

    // Use plain always (not always_ff) because sim_dram is also written by
    // the initial block / seed_pattern task; always_ff requires single driver.
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_state    <= WR_AW_IDLE;
            mc_awready  <= 1'b1;
            mc_wready   <= 1'b0;
            mc_bvalid   <= 1'b0;
            mc_bresp    <= 2'b00;
            wr_addr_reg <= '0;
        end else begin
            case (wr_state)
                WR_AW_IDLE: begin
                    mc_awready <= 1'b1;
                    mc_bvalid  <= 1'b0;
                    if (mc_awvalid && mc_awready) begin
                        wr_addr_reg <= mc_awaddr;
                        mc_awready  <= 1'b0;
                        mc_wready   <= 1'b1;
                        wr_state    <= WR_W_RECV;
                    end
                end
                WR_W_RECV: begin
                    if (mc_wvalid && mc_wready) begin
                        sim_dram[wr_addr_reg[20:4]] <= mc_wdata;
                        wr_addr_reg <= wr_addr_reg + 16;
                        if (mc_wlast) begin
                            mc_wready <= 1'b0;
                            mc_bvalid <= 1'b1;
                            mc_bresp  <= 2'b00;
                            wr_state  <= WR_B_SEND;
                        end
                    end
                end
                WR_B_SEND: begin
                    if (mc_bready) begin
                        mc_bvalid <= 1'b0;
                        wr_state  <= WR_AW_IDLE;
                    end
                end
            endcase
        end
    end

    // =====================================================================
    // mem_controller
    // =====================================================================
    mem_controller #(
        .AXI_DATA_W(AXI_DATA_W),
        .AXI_ADDR_W(AXI_ADDR_W),
        .BUF_ADDR_W(BUF_ADDR_W)
    ) u_mc (
        .clk(clk), .rst_n(rst_n),
        .xfer_start(xfer_start),
        .xfer_type (xfer_type),
        .xfer_addr (xfer_addr),
        .xfer_len  (xfer_len),
        .xfer_buf_base(xfer_buf_base),
        .xfer_done (xfer_done),
        .xfer_busy (xfer_busy),
        .xfer_err  (xfer_err),

        .mru_m_axi_araddr (mc_araddr),
        .mru_m_axi_arlen  (mc_arlen),
        .mru_m_axi_arsize (mc_arsize),
        .mru_m_axi_arburst(mc_arburst),
        .mru_m_axi_arvalid(mc_arvalid),
        .mru_m_axi_arready(mc_arready),
        .mru_m_axi_rdata  (mc_rdata),
        .mru_m_axi_rresp  (mc_rresp),
        .mru_m_axi_rvalid (mc_rvalid),
        .mru_m_axi_rlast  (mc_rlast),
        .mru_m_axi_rready (mc_rready),

        .mwu_m_axi_awaddr (mc_awaddr),
        .mwu_m_axi_awlen  (mc_awlen),
        .mwu_m_axi_awsize (mc_awsize),
        .mwu_m_axi_awburst(mc_awburst),
        .mwu_m_axi_awvalid(mc_awvalid),
        .mwu_m_axi_awready(mc_awready),
        .mwu_m_axi_wdata  (mc_wdata),
        .mwu_m_axi_wstrb  (mc_wstrb),
        .mwu_m_axi_wvalid (mc_wvalid),
        .mwu_m_axi_wlast  (mc_wlast),
        .mwu_m_axi_wready (mc_wready),
        .mwu_m_axi_bresp  (mc_bresp),
        .mwu_m_axi_bvalid (mc_bvalid),
        .mwu_m_axi_bready (mc_bready),

        .buf_act_a_wr_en  (buf_act_a_wr_en),
        .buf_act_a_addr   (buf_act_a_addr),
        .buf_act_a_wr_data(buf_act_a_wr_data),
        .buf_wt_a_wr_en   (buf_wt_a_wr_en),
        .buf_wt_a_addr    (buf_wt_a_addr),
        .buf_wt_a_wr_data (buf_wt_a_wr_data),
        .buf_sa_a_wr_en   (buf_sa_a_wr_en),
        .buf_sa_a_addr    (buf_sa_a_addr),
        .buf_sa_a_wr_data (buf_sa_a_wr_data),
        .buf_out_b_rd_addr(buf_out_b_rd_addr),
        .buf_out_b_rd_data(buf_out_b_rd_data),

        .pack_start  (pack_start),
        .unpack_start(unpack_start),
        .pack_type   (pack_type)
    );

    // =====================================================================
    // buffer_subsystem
    // =====================================================================
    buffer_subsystem #(
        .SA_ROW(SA_ROW), .SA_COL(SA_COL), .DATA_WIDTH(DATA_WIDTH),
        .AXI_DATA_W(AXI_DATA_W), .BUF_ADDR_W(BUF_ADDR_W),
        .WT_BANKS(WT_BANKS), .ACT_BANKS(ACT_BANKS),
        .WT_DEPTH(WT_DEPTH), .ACT_DEPTH(ACT_DEPTH),
        .ROW_CNT_W(ROW_CNT_W), .WT_ADDR_W(WT_ADDR_W), .ACT_ADDR_W(ACT_ADDR_W)
    ) u_bs (
        .clk(clk), .rst_n(rst_n),
        .pack_start  (pack_start),
        .unpack_start(unpack_start),
        .pack_type   (pack_type),
        .pack_act_row_base   (pack_act_row_base),
        .pack_wt_row_base    (pack_wt_row_base),
        .pack_saob_row_base  (pack_saob_row_base),
        .unpack_saob_row_base(unpack_saob_row_base),

        .buf_act_a_wr_en  (buf_act_a_wr_en),
        .buf_act_a_addr   (buf_act_a_addr),
        .buf_act_a_wr_data(buf_act_a_wr_data),
        .buf_wt_a_wr_en   (buf_wt_a_wr_en),
        .buf_wt_a_addr    (buf_wt_a_addr),
        .buf_wt_a_wr_data (buf_wt_a_wr_data),
        .buf_sa_a_wr_en   (buf_sa_a_wr_en),
        .buf_sa_a_addr    (buf_sa_a_addr),
        .buf_sa_a_wr_data (buf_sa_a_wr_data),
        .buf_out_b_rd_addr(buf_out_b_rd_addr),
        .buf_out_b_rd_data(buf_out_b_rd_data),

        .act_wr_en   (bs_act_wr_en),
        .act_wr_addr (bs_act_wr_addr),
        .act_wr_data (bs_act_wr_data),
        .wt_wr_en    (bs_wt_wr_en),
        .wt_wr_addr  (bs_wt_wr_addr),
        .wt_wr_data  (bs_wt_wr_data),
        .saob_wr_en  (bs_saob_wr_en),
        .saob_wr_addr(bs_saob_wr_addr),
        .saob_wr_data(bs_saob_wr_data),
        .saob_rd_addr(bs_saob_rd_addr),
        .saob_rd_data(pc_saob_rd_data),

        .pack_busy  (bs_pack_busy),
        .unpack_busy(bs_unpack_busy)
    );

    // =====================================================================
    // processing_core (only memory pins active; everything else tied off)
    // =====================================================================
    // Read-back wires from processing_core
    logic signed [DATA_WIDTH-1:0] pc_fmib_rd_data [SA_COL];
    logic signed [DATA_WIDTH-1:0] pc_wt_rd_data   [3][SA_COL];
    logic signed [DATA_WIDTH-1:0] pc_bias_rd_data [SA_ROW];
    logic signed [DATA_WIDTH-1:0] pc_act_row_rd_data [4][SA_COL];
    logic signed [DATA_WIDTH-1:0] pc_act_col_rd_data [3][SA_ROW];

    // Tied-off inputs
    logic signed [DATA_WIDTH-1:0] zero_col [SA_COL];
    logic signed [DATA_WIDTH-1:0] zero_row [SA_ROW];
    logic signed [DATA_WIDTH-1:0] zero_chunk [LN_CHUNK_SZ];
    logic signed [DATA_WIDTH-1:0] zero_act4 [4][SA_COL];
    logic                         zero_mask [SA_ROW];

    initial begin
        for (int c = 0; c < SA_COL; c++) zero_col[c]   = '0;
        for (int r = 0; r < SA_ROW; r++) zero_row[r]   = '0;
        for (int c = 0; c < LN_CHUNK_SZ; c++) zero_chunk[c] = '0;
        for (int s = 0; s < 4; s++)
            for (int c = 0; c < SA_COL; c++) zero_act4[s][c] = '0;
        for (int r = 0; r < SA_ROW; r++) zero_mask[r] = 1'b0;
    end

    processing_core #(
        .SA_ROW(SA_ROW), .SA_COL(SA_COL), .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH(ACC_WIDTH), .DIM_WIDTH(DIM_WIDTH), .LN_CHUNK_SZ(LN_CHUNK_SZ),
        .ROW_CNT_W(ROW_CNT_W), .COL_CNT_W(COL_CNT_W),
        .WT_BANKS(WT_BANKS), .ACT_BANKS(ACT_BANKS),
        .WT_DEPTH(WT_DEPTH), .ACT_DEPTH(ACT_DEPTH),
        .WT_ADDR_W(WT_ADDR_W), .ACT_ADDR_W(ACT_ADDR_W),
        .LN_MAX_CHUNKS(LN_MAX_CHUNKS), .LN_CHUNK_CNT_W(LN_CHUNK_CNT_W)
    ) u_pc (
        .clk(clk), .rst_n(rst_n),
        .run_start(1'b0),
        .cfg_c_dim(DIM_WIDTH'(SA_COL)),

        // FMIB / bias / LN-cfg preload pins — unused, tie off
        .fmib_wr_en(1'b0), .fmib_wr_data(zero_col),
        .wt_wr_en(bs_wt_wr_en), .wt_wr_data(bs_wt_wr_data),
        .bias_wr_en(1'b0), .bias_wr_data(zero_row),
        .ln_cfg_wen(1'b0), .ln_cfg_addr('0),
        .ln_cfg_gamma(zero_chunk), .ln_cfg_beta(zero_chunk),

        // AGU-owned addressing — driven by TB for verification
        .fmib_wr_addr('0), .wt_wr_addr(bs_wt_wr_addr), .bias_wr_addr('0),

        .fmib_rd_addr('0), .fmib_rd_en(1'b0),
        .wt_rd_addr(tb_wt_rd_addr), .wt_rd_en(tb_wt_rd_en),
        .bias_rd_addr('0), .bias_rd_en(1'b0),

        .saob_wr_addr(bs_saob_wr_addr), .saob_wr_en(bs_saob_wr_en),
        .saob_rd_addr(pc_saob_rd_addr_mux), .saob_rd_en(tb_saob_rd_en | bs_unpack_busy),

        .act_wr_addr(bs_act_wr_addr), .act_wr_en(bs_act_wr_en),
        .act_rd_addr(tb_act_rd_addr), .act_rd_en(tb_act_rd_en),
        .act_col_rd_addr('0), .act_col_rd_en(1'b0),

        // Controller-owned controls — held idle
        .ctrl_sa_start(1'b0), .ctrl_sa_m('0), .ctrl_sa_n('0), .ctrl_sa_k('0),
        .ctrl_ln_chunk_valid(1'b0),
        .ctrl_attn_start_mat(1'b0), .ctrl_attn_row_valid_in(1'b0),
        .ctrl_attn_window_size('0), .ctrl_attn_shift_size('0),
        .ctrl_attn_is_last_row_win(1'b0), .ctrl_attn_is_last_col_win(1'b0),

        .sa_a_row_data(zero_row), .sa_b_col_data(zero_col),
        .saob_wr_data(bs_saob_wr_data), .act_wr_data(bs_act_wr_data),
        .ln_chunk_in(zero_chunk), .attn_data_in(zero_row),
        .sm_in_data(zero_row), .sm_mask(zero_mask),

        // Outputs (mostly observed; sa_busy etc. unused)
        .sa_busy(), .sa_res_valid(), .sa_res_last(),
        .ln_ready(), .ln_valid_out(),
        .attn_mask_ready(), .attn_row_valid_out(),
        .sa_a_row_addr(), .sa_a_col_addr(),
        .sa_b_row_addr(), .sa_b_col_addr(),
        .sa_res_row_addr(), .sa_res_col_addr(),

        .fmib_rd_data(pc_fmib_rd_data),
        .wt_rd_data(pc_wt_rd_data),
        .bias_rd_data(pc_bias_rd_data),
        .saob_rd_data(pc_saob_rd_data),
        .act_row_rd_data(pc_act_row_rd_data),
        .act_col_rd_data(pc_act_col_rd_data),
        .sa_res_data(),
        .ln_data_out(),
        .attn_data_out(),
        .sm_out_data(),
        .attn_gating_mask(),
        .result_rd_data()
    );

    // =====================================================================
    // Verification helpers
    // =====================================================================
    int total_errors = 0;
    int test_errors;

    // Expected byte at (row, col) for a given DRAM source word base & tag
    function automatic byte expected_byte(input int row, input int col, input byte tag);
        int beat_idx = row * BEATS_PER_ROW + (col / ELEMS_PER_BEAT);
        int j        = col % ELEMS_PER_BEAT;
        return byte'((beat_idx * 16 + j) ^ tag);
    endfunction

    task automatic check_row_against_pattern(
        input string label,
        input int row_in_buf,
        input int row_in_dram,           // logical row index inside the seeded pattern
        input byte tag,
        input logic signed [DATA_WIDTH-1:0] row_data [SA_COL],
        ref int err_cnt
    );
        byte exp;
        for (int c = 0; c < SA_COL; c++) begin
            exp = expected_byte(row_in_dram, c, tag);
            if (byte'(row_data[c]) !== exp) begin
                err_cnt++;
                if (err_cnt <= 16) begin
                    $display("  [%s] MISMATCH row=%0d col=%0d got=0x%02h exp=0x%02h",
                             label, row_in_buf, c, byte'(row_data[c]), exp);
                end
            end
        end
    endtask
    // Issue a single mem_controller xfer command and wait for done.
    task automatic do_xfer(
        input logic [1:0]            xtype,
        input logic [AXI_ADDR_W-1:0] addr,
        input logic [BUF_ADDR_W-1:0] beats,
        input logic [BUF_ADDR_W-1:0] buf_base,
        input logic [ACT_ADDR_W-1:0] act_row_base,
        input logic [WT_ADDR_W-1:0]  wt_row_base,
        input logic [ROW_CNT_W-1:0]  saob_row_base_pack,
        input logic [ROW_CNT_W-1:0]  saob_row_base_unpack
    );
        @(posedge clk);
        xfer_type            <= xtype;
        xfer_addr            <= addr;
        xfer_len             <= beats;
        xfer_buf_base        <= buf_base;
        pack_act_row_base    <= act_row_base;
        pack_wt_row_base     <= wt_row_base;
        pack_saob_row_base   <= saob_row_base_pack;
        unpack_saob_row_base <= saob_row_base_unpack;
        xfer_start           <= 1'b1;
        @(posedge clk);
        xfer_start <= 1'b0;
        // Wait for done (single-cycle pulse)
        wait(xfer_done);
        @(posedge clk);
    endtask

    // =====================================================================
    // Test sequence
    // =====================================================================
    initial begin
        rst_n                = 0;
        xfer_start           = 0;
        xfer_type            = '0;
        xfer_addr            = '0;
        xfer_len             = '0;
        xfer_buf_base        = '0;
        pack_act_row_base    = '0;
        pack_wt_row_base     = '0;
        pack_saob_row_base   = '0;
        unpack_saob_row_base = '0;
        tb_act_rd_addr       = '0; tb_act_rd_en = 0;
        tb_wt_rd_addr        = '0; tb_wt_rd_en  = 0;
        tb_saob_rd_addr      = '0; tb_saob_rd_en = 0;

        // Seed DRAM patterns
        seed_pattern(T1_SRC_ADDR >> 4, T1_BEATS, 8'hA1);
        seed_pattern(T2_SRC_ADDR >> 4, T2_BEATS, 8'hB2);
        seed_pattern(T3_SRC_ADDR >> 4, T3_BEATS, 8'hC3);
        seed_pattern(T4_SRC_ADDR >> 4, T4_BEATS, 8'hD4);

        repeat (5) @(posedge clk);
        rst_n = 1;
        repeat (3) @(posedge clk);

        // ─────────────────────────────────────────────────────────────────
        // T1: MRU → u_act
        // ─────────────────────────────────────────────────────────────────
        test_errors = 0;
        $display("\n=== T1: MRU -> u_act (xfer_type=00) %0d beats / %0d rows ===",
                 T1_BEATS, T1_BEATS / BEATS_PER_ROW);
        do_xfer(2'b00, T1_SRC_ADDR, BUF_ADDR_W'(T1_BEATS), '0,
                ACT_ADDR_W'(0), WT_ADDR_W'(0), ROW_CNT_W'(0), ROW_CNT_W'(0));

        // Verify: walk rows via tb_act_rd_addr, compare against seeded pattern.
        // Sync-BRAM read pipeline:
        //   addr set @ cycle T  ->  posedge T+1 latches BRAM read AND
        //                           act_rd_addr_q/act_rd_en_q registers.
        //   Data is valid AFTER posedge T+2 (BRAM NBA + slot decode settle).
        // Drive an extra @(posedge clk) plus #1 to slip past the NBA region.
        tb_act_rd_en = 1;
        begin
            int slot;
            for (int r = 0; r < T1_BEATS / BEATS_PER_ROW; r++) begin
                tb_act_rd_addr = ACT_ADDR_W'(r);
                @(posedge clk);  // BRAM samples addr
                @(posedge clk);  // act_rd_addr_q/en_q + decoder settled
                #1;              // past NBA region
                // act_row_rd_data slot is selected by act_rd_addr range
                // (slot 0: rows 0..48; slot 1: 49..97; slot 2: 98..146; slot 3: 147..195)
                slot = r / SA_ROW;
                check_row_against_pattern("T1", r, r, 8'hA1,
                                          pc_act_row_rd_data[slot], test_errors);
            end
        end
        tb_act_rd_en = 0;
        $display("    T1: %0d errors", test_errors);
        total_errors += test_errors;

        // ─────────────────────────────────────────────────────────────────
        // T2: MRU → u_wt
        // ─────────────────────────────────────────────────────────────────
        test_errors = 0;
        $display("\n=== T2: MRU -> u_wt (xfer_type=01) %0d beats / %0d rows ===",
                 T2_BEATS, T2_BEATS / BEATS_PER_ROW);
        do_xfer(2'b01, T2_SRC_ADDR, BUF_ADDR_W'(T2_BEATS), '0,
                ACT_ADDR_W'(0), WT_ADDR_W'(0), ROW_CNT_W'(0), ROW_CNT_W'(0));

        tb_wt_rd_en = 1;
        begin
            int slot;
            for (int r = 0; r < T2_BEATS / BEATS_PER_ROW; r++) begin
                tb_wt_rd_addr = WT_ADDR_W'(r);
                @(posedge clk);  // BRAM samples addr
                @(posedge clk);  // wt_rd_addr_q/en_q + decoder settled
                #1;              // past NBA region
                // wt_rd_data slot selection mirrors processing_core's logic
                slot = (r < SA_COL) ? 0 : ((r < 2*SA_COL) ? 1 : 2);
                check_row_against_pattern("T2", r, r, 8'hB2,
                                          pc_wt_rd_data[slot], test_errors);
            end
        end
        tb_wt_rd_en = 0;
        $display("    T2: %0d errors", test_errors);
        total_errors += test_errors;

        // ─────────────────────────────────────────────────────────────────
        // T3: MRU → u_sa_out_buf
        // ─────────────────────────────────────────────────────────────────
        test_errors = 0;
        $display("\n=== T3: MRU -> u_sa_out_buf (xfer_type=10) %0d beats / %0d rows ===",
                 T3_BEATS, T3_BEATS / BEATS_PER_ROW);
        do_xfer(2'b10, T3_SRC_ADDR, BUF_ADDR_W'(T3_BEATS), '0,
                ACT_ADDR_W'(0), WT_ADDR_W'(0), ROW_CNT_W'(0), ROW_CNT_W'(0));

        // saob path has no extra slot-decode register, so 1 posedge + #1
        // is enough (just the BRAM read latency).
        tb_saob_rd_en = 1;
        for (int r = 0; r < T3_BEATS / BEATS_PER_ROW; r++) begin
            tb_saob_rd_addr = ROW_CNT_W'(r);
            @(posedge clk);  // BRAM samples addr
            @(posedge clk);  // BRAM data latched
            #1;              // past NBA region
            check_row_against_pattern("T3", r, r, 8'hC3,
                                      pc_saob_rd_data, test_errors);
        end
        tb_saob_rd_en = 0;
        $display("    T3: %0d errors", test_errors);
        total_errors += test_errors;

        // ─────────────────────────────────────────────────────────────────
        // T4: MRU → u_sa_out_buf, then MWU ← u_sa_out_buf (round-trip)
        // ─────────────────────────────────────────────────────────────────
        test_errors = 0;
        $display("\n=== T4: round-trip MRU(10) then MWU(11) %0d beats ===", T4_BEATS);
        // Load u_sa_out_buf with T4 pattern
        do_xfer(2'b10, T4_SRC_ADDR, BUF_ADDR_W'(T4_BEATS), '0,
                ACT_ADDR_W'(0), WT_ADDR_W'(0), ROW_CNT_W'(0), ROW_CNT_W'(0));
        // Write back to a different DRAM location
        do_xfer(2'b11, T4_DST_ADDR, BUF_ADDR_W'(T4_BEATS), '0,
                ACT_ADDR_W'(0), WT_ADDR_W'(0), ROW_CNT_W'(0), ROW_CNT_W'(0));

        // Compare sim_dram[T4_DST] vs sim_dram[T4_SRC]
        begin
            logic [AXI_DATA_W-1:0] got;
            logic [AXI_DATA_W-1:0] exp;
            for (int i = 0; i < T4_BEATS; i++) begin
                got = sim_dram[(T4_DST_ADDR >> 4) + i];
                exp = sim_dram[(T4_SRC_ADDR >> 4) + i];
                if (got !== exp) begin
                    test_errors++;
                    if (test_errors <= 8) begin
                        $display("  [T4] beat %0d: got 0x%032h exp 0x%032h", i, got, exp);
                    end
                end
            end
        end
        $display("    T4: %0d errors", test_errors);
        total_errors += test_errors;

        // ─────────────────────────────────────────────────────────────────
        // Summary
        // ─────────────────────────────────────────────────────────────────
        $display("\n========================================");
        if (total_errors == 0)
            $display("  ALL TESTS PASSED");
        else
            $display("  FAIL: total_errors = %0d", total_errors);
        $display("========================================\n");

        $finish;
    end

    // Timeout watchdog
    initial begin
        #5000000;  // 5 ms
        $display("TIMEOUT");
        $finish;
    end

endmodule
