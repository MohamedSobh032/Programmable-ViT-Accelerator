// ============================================================================
// tb_mem_core_memory - Integration TB: mem_controller + buffer_subsystem +
//                                       processing_core (memory path only)
// ============================================================================
// Purpose
//   Verify that mem_controller correctly moves data between simulated DRAM
//   and processing_core's internal buffers via the buffer_subsystem
//   width-reshape bridge.  Datapath / control logic inside processing_core
//   is NOT exercised - the systolic array, NL block, SA-driver, softmax,
//   and AGU/controller ports are tied to safe defaults.
//
// Architecture under test (current, SA_DIM-based square array):
//   mem_controller  (MRU/MWU + AXI master)
//        ↕ 128-bit DMA beats + straps
//   buffer_subsystem  (width reshape: beat accumulator / packer)
//        ↕ SA_DIM-wide INT8 rows (base,row,col)
//   processing_core   (BRAM arrays only - compute idle)
//
// Tests
//   T1  MRU --> FMIB   (xfer_type=000) - verify DMA path + write pulses
//   T2  MRU --> WT     (xfer_type=001) - verify BRAM contents element-by-element
//   T3  MRU --> BIAS   (xfer_type=010) - verify BRAM contents element-by-element
//   T4  MRU --> LN     (xfer_type=011) - verify LN param buffer memory
//   T5  AB round-trip: TB-seed AB BRAM, then MWU <-- AB (xfer_type=100)
//       - compare destination DRAM vs pre-seeded source
//
// Note on T1 (FMIB):
//   FMIB uses COLUMN_MAJOR access pattern. The current buffer_subsystem writes
//   with (row=commit_row_idx, col=0), which means multiple committed rows
//   map to the same BRAM physical word (rows 0..SA_DIM-1 all --> word 0).
//   T1 only verifies the surviving word(s) - the last SA_DIM rows written to
//   each physical word.
//
// Self-describing pattern
//   sim_dram[i] byte j = ((i * 16 + j) ^ tag) & 0xFF per test region.
// ============================================================================

`timescale 1ns / 1ps

module tb_mem_core_memory;

    // =====================================================================
    // Geometry & parameters (matches processing_core defaults)
    // =====================================================================
    localparam int SA_DIM       = 16;
    localparam int DATA_WIDTH   = 8;
    localparam int ACC_WIDTH    = 32;
    localparam int DIM_WIDTH    = 16;
    localparam int BIAS_WIDTH   = 32;

    // Buffer depths
    localparam int FMIB_DEPTH   = 4096;
    localparam int WT_DEPTH     = 4096;
    localparam int BIAS_DEPTH   = 64;
    localparam int OB_DEPTH     = 4096;
    localparam int AB_DEPTH     = 8192;

    // Address widths
    localparam int FMIB_ADDR_W  = $clog2(FMIB_DEPTH);
    localparam int WT_ADDR_W    = $clog2(WT_DEPTH);
    localparam int BIAS_ADDR_W  = $clog2(BIAS_DEPTH);
    localparam int OB_ADDR_W    = $clog2(OB_DEPTH);
    localparam int AB_ADDR_W    = $clog2(AB_DEPTH);

    // LN parameters
    localparam int LN_MAX_CHUNKS   = 96;
    localparam int LN_PARAM_DEPTH  = 1024;
    localparam int LN_CHUNK_CNT_W  = $clog2(LN_MAX_CHUNKS + 1);
    localparam int LN_PARAM_ADDR_W = $clog2(LN_MAX_CHUNKS);
    localparam int LN_PARAM_ROW_W  = SA_DIM * (DATA_WIDTH + 16);  // 384 bits (8b gamma + 16b beta)

    // SoftMax / AttnMask
    localparam int SM_VECTOR_DIM  = 49;
    localparam int SM_ROW_LEN_W   = $clog2(SM_VECTOR_DIM + 1);

    // AXI / DMA
    localparam int AXI_DATA_W     = 128;
    localparam int AXI_ADDR_W     = 32;
    localparam int BUF_ADDR_W     = 12;

    // Packing constants
    localparam int ELEMS_PER_BEAT  = AXI_DATA_W / DATA_WIDTH;             // 16
    localparam int BEATS_PER_ROW   = (SA_DIM * DATA_WIDTH) / AXI_DATA_W;  // 1 for SA_DIM=16
    localparam int BIAS_ELEMS_PER_BEAT = AXI_DATA_W / BIAS_WIDTH;         // 4
    localparam int BIAS_BEATS_PER_ROW  = (SA_DIM * BIAS_WIDTH + AXI_DATA_W - 1) / AXI_DATA_W;
    localparam int LN_BEATS_GAMMA      = (SA_DIM * 8  + AXI_DATA_W - 1) / AXI_DATA_W;
    localparam int LN_BEATS_BETA       = (SA_DIM * 16 + AXI_DATA_W - 1) / AXI_DATA_W;
    localparam int LN_BEATS_PER_CHUNK  = LN_BEATS_GAMMA + LN_BEATS_BETA;
    localparam int REQUANT_SLOT_DEPTH  = SA_DIM;
    localparam int REQUANT_PARAM_ADDR_W = (REQUANT_SLOT_DEPTH > 1) ? $clog2(REQUANT_SLOT_DEPTH) : 1;
    localparam int REQUANT_ROW_W       = SA_DIM * (32 + 8 + DATA_WIDTH + 1);

    // Test sizes
    // T1 (FMIB, MODE_COL): the skewed-bank AGU bijectively maps a single
    // SA_DIM x SA_DIM tile when ROW_STRIDE=SA_DIM. Sending more than
    // SA_DIM column-beats causes (bank, addr) collisions across tiles.
    localparam int T1_ROWS  = 16;
    localparam int T1_BEATS = T1_ROWS * BEATS_PER_ROW;
    localparam int T2_ROWS  = 48;
    localparam int T2_BEATS = T2_ROWS * BEATS_PER_ROW;
    localparam int T3_ROWS  = 1;
    localparam int T3_BEATS = T3_ROWS * BIAS_BEATS_PER_ROW;
    localparam int T4_CHUNKS = 4;                            // LN param chunks
    localparam int T4_BEATS  = T4_CHUNKS * LN_BEATS_PER_CHUNK;
    localparam int T5_ROWS  = 16;
    localparam int T5_BEATS = T5_ROWS * BEATS_PER_ROW;

    localparam int CLK_PERIOD = 10;

    // DRAM base addresses (16-byte aligned)
    localparam logic [31:0] T1_SRC_ADDR = 32'h0000_0000;
    localparam logic [31:0] T2_SRC_ADDR = 32'h0001_0000;
    localparam logic [31:0] T3_SRC_ADDR = 32'h0002_0000;
    localparam logic [31:0] T4_SRC_ADDR = 32'h0003_0000;
    localparam logic [31:0] T5_DST_ADDR = 32'h0005_0000;

    // =====================================================================
    // Clock & reset
    // =====================================================================
    logic clk = 0;
    logic rst_n;
    always #(CLK_PERIOD/2) clk = ~clk;

    // =====================================================================
    // Simulated DRAM (serves AXI read & write slaves)
    // =====================================================================
    logic [AXI_DATA_W-1:0] sim_dram [0:131071];

    initial begin
        for (int i = 0; i < 131072; i++) sim_dram[i] = '0;
    end

    // Helper: seed a self-describing pattern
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

    // mem_controller command / status
    logic                    xfer_start;
    logic [2:0]              xfer_type;
    logic [AXI_ADDR_W-1:0]   xfer_addr;
    logic [BUF_ADDR_W-1:0]   xfer_len;
    logic                    xfer_done;
    logic                    xfer_busy;
    logic [3:0]              xfer_err;

    // mem_controller <-> buffer_subsystem
    logic                    buf_act_a_wr_en;
    logic [AXI_DATA_W-1:0]   buf_act_a_wr_data;
    logic                    buf_wt_a_wr_en;
    logic [AXI_DATA_W-1:0]   buf_wt_a_wr_data;
    logic                    buf_bias_a_wr_en;
    logic [AXI_DATA_W-1:0]   buf_bias_a_wr_data;
    logic [BUF_ADDR_W-1:0]   mwu_beat_idx;
    logic                    mwu_rd_advance;
    logic                    mwu_rd_rewind;
    logic [AXI_DATA_W-1:0]   buf_out_b_rd_data;

    // straps
    logic                    unpack_start;
    logic                    pack_start;
    logic [2:0]              unpack_type;

    // buffer_subsystem -> processing_core (preload write ports)
    logic                              bs_fmib_wr_en;
    logic [FMIB_ADDR_W-1:0]           bs_fmib_wr_row_addr;
    logic [FMIB_ADDR_W-1:0]           bs_fmib_wr_col_addr;
    logic signed [DATA_WIDTH-1:0]     bs_fmib_wr_data [SA_DIM];

    logic                              bs_wt_wr_en;
    logic [WT_ADDR_W-1:0]             bs_wt_wr_row_addr;
    logic signed [DATA_WIDTH-1:0]     bs_wt_wr_data [SA_DIM];

    logic                              bs_bias_wr_en;
    logic [BIAS_ADDR_W-1:0]           bs_bias_wr_row_addr;
    logic [BIAS_ADDR_W-1:0]           bs_bias_wr_col_addr;
    logic signed [BIAS_WIDTH-1:0]     bs_bias_wr_data [SA_DIM];

    // AB readback (MWU packer source) - base supplied externally (AGU)
    logic [AB_ADDR_W-1:0]             bs_ab_rd_row_c;
    logic [AB_ADDR_W-1:0]             bs_ab_rd_col_c;
    logic signed [DATA_WIDTH-1:0]     pc_ab_out_data [SA_DIM];

    // LN param buffer write
    logic                              bs_ln_param_wr_en;
    logic [LN_PARAM_ADDR_W-1:0]       bs_ln_param_wr_addr;
    logic [LN_PARAM_ROW_W-1:0]        bs_ln_param_wr_data;

    // Requant/GELU preload paths are not exercised here, but must be wired
    // through because processing_core owns those memories.
    logic                              bs_requant_param_wr_en;
    logic                              bs_requant_param_wr_slot;
    logic [REQUANT_PARAM_ADDR_W-1:0]  bs_requant_param_wr_addr;
    logic [REQUANT_ROW_W-1:0]         bs_requant_param_wr_data;
    logic                              bs_gelu_lut_wr_en;
    logic [DATA_WIDTH-1:0]            bs_gelu_lut_wr_beat_idx;
    logic [AXI_DATA_W-1:0]            bs_gelu_lut_wr_data;

    logic                              bs_unpack_busy;
    logic                              bs_pack_busy;

    // Idle/default controller-side signals required by the current
    // processing_core interface.
    logic                              pc_wt_read_slot;
    logic                              pc_wt_read_active;
    logic [DIM_WIDTH-1:0]              pc_requant_req_row_base;
    logic                              pc_requant_read_slot;
    logic                              pc_requant_read_active;
    logic                              pc_residual_enable [0:1];
    logic signed [31:0]                pc_residual_a_multiplier [0:1];
    logic [7:0]                        pc_residual_a_shift [0:1];
    logic signed [DATA_WIDTH-1:0]      pc_residual_a_zero_point [0:1];
    logic signed [31:0]                pc_residual_b_multiplier [0:1];
    logic [7:0]                        pc_residual_b_shift [0:1];
    logic signed [DATA_WIDTH-1:0]      pc_residual_b_zero_point [0:1];
    logic signed [DATA_WIDTH-1:0]      pc_residual_out_zero_point [0:1];

    always_comb begin
        for (int slot = 0; slot < 2; slot++) begin
            pc_residual_enable[slot]         = 1'b0;
            pc_residual_a_multiplier[slot]   = 32'sd1;
            pc_residual_a_shift[slot]        = '0;
            pc_residual_a_zero_point[slot]   = '0;
            pc_residual_b_multiplier[slot]   = 32'sd1;
            pc_residual_b_shift[slot]        = '0;
            pc_residual_b_zero_point[slot]   = '0;
            pc_residual_out_zero_point[slot] = '0;
        end
    end

    // =====================================================================
    // Counters for write-enable pulses (used by T1 to verify DMA path)
    // =====================================================================
    int fmib_wr_count;
    int wt_wr_count;
    int bias_wr_count;
    logic clear_wr_counts;

    always @(posedge clk or posedge clear_wr_counts) begin
        if (clear_wr_counts || !rst_n) begin
            fmib_wr_count <= 0;
            wt_wr_count   <= 0;
            bias_wr_count <= 0;
        end else begin
            if (bs_fmib_wr_en) fmib_wr_count <= fmib_wr_count + 1;
            if (bs_wt_wr_en)   wt_wr_count   <= wt_wr_count + 1;
            if (bs_bias_wr_en) bias_wr_count <= bias_wr_count + 1;
        end
    end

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
        .soft_reset(1'b0),
        .xfer_start   (xfer_start),
        .xfer_type    (xfer_type),
        .xfer_addr    (xfer_addr),
        .xfer_len     (xfer_len),
        .xfer_done    (xfer_done),
        .xfer_busy    (xfer_busy),
        .xfer_err     (xfer_err),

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
        .buf_act_a_wr_data(buf_act_a_wr_data),
        .buf_wt_a_wr_en   (buf_wt_a_wr_en),
        .buf_wt_a_wr_data (buf_wt_a_wr_data),
        .buf_bias_a_wr_en (buf_bias_a_wr_en),
        .buf_bias_a_wr_data(buf_bias_a_wr_data),
        .mwu_beat_idx     (mwu_beat_idx),
        .mwu_rd_advance   (mwu_rd_advance),
        .mwu_rd_rewind    (mwu_rd_rewind),
        .buf_out_b_rd_data(buf_out_b_rd_data),

        .unpack_start(unpack_start),
        .pack_start  (pack_start),
        .unpack_type (unpack_type)
    );

    // =====================================================================
    // buffer_subsystem
    // =====================================================================
    buffer_subsystem #(
        .SA_DIM       (SA_DIM),
        .DATA_WIDTH   (DATA_WIDTH),
        .BIAS_WIDTH   (BIAS_WIDTH),
        .AXI_DATA_W   (AXI_DATA_W),
        .BUF_ADDR_W   (BUF_ADDR_W),
        .FMIB_DEPTH   (FMIB_DEPTH),
        .WT_DEPTH     (WT_DEPTH),
        .BIAS_DEPTH   (BIAS_DEPTH),
        .AB_DEPTH     (AB_DEPTH),
        .FMIB_ADDR_W  (FMIB_ADDR_W),
        .WT_ADDR_W    (WT_ADDR_W),
        .BIAS_ADDR_W  (BIAS_ADDR_W),
        .AB_ADDR_W    (AB_ADDR_W),
        .LN_PARAM_ADDR_W(LN_PARAM_ADDR_W),
        .LN_PARAM_ROW_W (LN_PARAM_ROW_W),
        .REQUANT_SLOT_DEPTH(REQUANT_SLOT_DEPTH),
        .REQUANT_PARAM_ADDR_W(REQUANT_PARAM_ADDR_W),
        .REQUANT_ROW_W(REQUANT_ROW_W),
        .DIM_W        (DIM_WIDTH),
        .LN_MAX_CHUNKS(LN_MAX_CHUNKS)
    ) u_bs (
        .clk(clk), .rst_n(rst_n),
        .soft_reset(1'b0),

        .cfg_m_dim     (DIM_WIDTH'(SA_DIM)),  // single-tile width for this TB
        .cfg_c_dim     (DIM_WIDTH'(SA_DIM)),
        .cfg_c_mlp_dim (DIM_WIDTH'(SA_DIM)),

        .unpack_start  (unpack_start),
        .pack_start    (pack_start),
        .unpack_type   (unpack_type),
        .unpack_target_phase(4'd0),
        .unpack_wt_tile_col (16'd0),
        .unpack_requant_slot(1'b0),

        .buf_act_a_wr_en  (buf_act_a_wr_en),
        .buf_act_a_wr_data(buf_act_a_wr_data),
        .buf_wt_a_wr_en   (buf_wt_a_wr_en),
        .buf_wt_a_wr_data (buf_wt_a_wr_data),
        .buf_bias_a_wr_en (buf_bias_a_wr_en),
        .buf_bias_a_wr_data(buf_bias_a_wr_data),
        .mwu_beat_idx     (mwu_beat_idx),
        .mwu_rd_advance   (mwu_rd_advance),
        .mwu_rd_rewind    (mwu_rd_rewind),
        .buf_out_b_rd_data(buf_out_b_rd_data),

        .fmib_wr_en       (bs_fmib_wr_en),
        .fmib_wr_row_addr (bs_fmib_wr_row_addr),
        .fmib_wr_col_addr (bs_fmib_wr_col_addr),
        .fmib_wr_data     (bs_fmib_wr_data),

        .wt_wr_en       (bs_wt_wr_en),
        .wt_wr_row_addr (bs_wt_wr_row_addr),
        .wt_wr_data     (bs_wt_wr_data),

        .bias_wr_en       (bs_bias_wr_en),
        .bias_wr_row_addr (bs_bias_wr_row_addr),
        .bias_wr_col_addr (bs_bias_wr_col_addr),
        .bias_wr_data     (bs_bias_wr_data),

        .ab_rd_row_c (bs_ab_rd_row_c),
        .ab_rd_col_c (bs_ab_rd_col_c),
        .ab_out_data (pc_ab_out_data),

        .ln_param_wr_en  (bs_ln_param_wr_en),
        .ln_param_wr_addr(bs_ln_param_wr_addr),
        .ln_param_wr_data(bs_ln_param_wr_data),

        .requant_param_wr_en  (bs_requant_param_wr_en),
        .requant_param_wr_slot(bs_requant_param_wr_slot),
        .requant_param_wr_addr(bs_requant_param_wr_addr),
        .requant_param_wr_data(bs_requant_param_wr_data),

        .gelu_lut_wr_en      (bs_gelu_lut_wr_en),
        .gelu_lut_wr_beat_idx(bs_gelu_lut_wr_beat_idx),
        .gelu_lut_wr_data    (bs_gelu_lut_wr_data),

        .unpack_busy(bs_unpack_busy),
        .pack_busy  (bs_pack_busy)
    );

    // =====================================================================
    // processing_core (only memory pins active; compute tied off)
    // =====================================================================
    processing_core #(
        .DATA_WIDTH    (DATA_WIDTH),
        .ACC_WIDTH     (ACC_WIDTH),
        .DIM_WIDTH     (DIM_WIDTH),
        .BIAS_WIDTH    (BIAS_WIDTH),
        .SA_DIM        (SA_DIM),
        .LN_MAX_CHUNKS (LN_MAX_CHUNKS),
        .LN_PARAM_DEPTH(LN_PARAM_DEPTH),
        .LN_PARAM_ADDR_W(LN_PARAM_ADDR_W),
        .LN_PARAM_ROW_W (LN_PARAM_ROW_W),
        .SM_VECTOR_DIM (SM_VECTOR_DIM),
        .FMIB_DEPTH    (FMIB_DEPTH),
        .WT_DEPTH      (WT_DEPTH),
        .BIAS_DEPTH    (BIAS_DEPTH),
        .OB_DEPTH      (OB_DEPTH),
        .AB_DEPTH      (AB_DEPTH),
        .REQUANT_SLOT_DEPTH(REQUANT_SLOT_DEPTH),
        .REQUANT_ADDR_W(REQUANT_PARAM_ADDR_W),
        .REQUANT_ROW_W (REQUANT_ROW_W),
        .GELU_LUT_LOAD_W(AXI_DATA_W)
    ) u_pc (
        .clk(clk), .rst_n(rst_n),
        .soft_reset(1'b0),

        // ---- FMIB write (from buffer_subsystem) ----
        .fmib_wr_en       (bs_fmib_wr_en),
        .fmib_wr_base_addr({FMIB_ADDR_W{1'b0}}),
        .fmib_wr_row_addr (bs_fmib_wr_row_addr),
        .fmib_wr_col_addr (bs_fmib_wr_col_addr),
        .fmib_wr_data     (bs_fmib_wr_data),

        // ---- WT write (from buffer_subsystem) ----
        .wt_wr_en       (bs_wt_wr_en),
        .wt_wr_base_addr({WT_ADDR_W{1'b0}}),
        .wt_wr_row_addr (bs_wt_wr_row_addr),
        .wt_wr_data     (bs_wt_wr_data),

        // ---- BIAS write (from buffer_subsystem) ----
        .bias_wr_en       (bs_bias_wr_en),
        .bias_wr_row_addr (bs_bias_wr_row_addr),
        .bias_wr_col_addr (bs_bias_wr_col_addr),
        .bias_wr_data     (bs_bias_wr_data),

        // ---- LN / requant / GELU preload paths ----
        .ln_param_wr_en       (bs_ln_param_wr_en),
        .ln_param_wr_addr     (bs_ln_param_wr_addr),
        .ln_param_wr_data     (bs_ln_param_wr_data),
        .requant_param_wr_en  (bs_requant_param_wr_en),
        .requant_param_wr_slot(bs_requant_param_wr_slot),
        .requant_param_wr_addr(bs_requant_param_wr_addr),
        .requant_param_wr_data(bs_requant_param_wr_data),
        .gelu_lut_wr_en       (bs_gelu_lut_wr_en),
        .gelu_lut_wr_beat_idx (bs_gelu_lut_wr_beat_idx),
        .gelu_lut_wr_data     (bs_gelu_lut_wr_data),

        // ---- AGU base addresses + modes (idle - compute not used) ----
        .agu_rd_fmib_base      ('0),
        .agu_rd_fmib_resid_base('0),
        .agu_rd_fmib_mode      (1'b0),
        .agu_rd_fmib_resid_mode(1'b0),
        .agu_rd_bias_row_addr  ('0),
        .agu_wr_ob_base        ('0),
        .agu_rd_ob_base_addr   ('0),
        .agu_rd_ob_row_addr    ('0),
        .agu_rd_ob_col_addr    ('0),
        .agu_wr_ab_base        ('0),
        .agu_wr_ab_row         ('0),
        .agu_wr_ab_col         ('0),
        .agu_wr_ab_col_offset  ('0),
        .agu_rd_ab_base_a      ('0),
        .agu_rd_ab_base_b      ('0),
        .agu_rd_ab_a_col_offset    ('0),
        .agu_rd_ab_b_col_offset    ('0),
        .agu_rd_ab_b_transpose     (1'b0),
        .agu_rd_ab_out_base    ('0),
        .agu_rd_ab_out_row     (bs_ab_rd_row_c),
        .agu_rd_ab_out_col     (bs_ab_rd_col_c),
        .agu_rd_ab_mode_a      (1'b0),
        .agu_rd_ab_mode_b      (1'b0),
        .agu_rd_ab_out_mode    (1'b0),  // ROW mode for MWU readback
        .ab_out_data           (pc_ab_out_data),

        // ---- Controller commands (idle) ----
        .ctrl_sa_start     (1'b0),
        .ctrl_sa_m         ('0),
        .ctrl_sa_n         ('0),
        .ctrl_sa_k         ('0),
        .ctrl_si_mode      (2'b00),
        .ctrl_twa_add_bias (1'b0),
        .ctrl_sa_output_enable(1'b0),
        .ctrl_sa_a_unsigned(1'b0),
        .ctrl_bias_row_from_sa(1'b0),
        .ctrl_epilogue_post_bias_add(1'b0),
        .ctrl_epilogue_residual_sel(2'b00),
        .ctrl_sa_out_write_ob(1'b0),
        .ctrl_sa_out_write_fmib(1'b0),
        .ctrl_nl_mode      (3'd0),
        .ctrl_nl_valid     (1'b0),
        .ctrl_pv_read_softmax_a(1'b0),
        .ctrl_mmu_pv_read_softmax_a(1'b0),
        .ctrl_ab_wr_use_h_layout(1'b0),
        .ctrl_ab_rd_a_use_h_layout(1'b0),
        .ctrl_ab_rd_b_use_h_layout(1'b0),
        .ctrl_wt_slot_valid(2'b01),
        .ctrl_wt_slot0_col ('0),
        .ctrl_wt_slot1_col ('0),
        .wt_read_slot      (pc_wt_read_slot),
        .wt_read_active    (pc_wt_read_active),
        .requant_req_row_base(pc_requant_req_row_base),
        .requant_read_slot (pc_requant_read_slot),
        .requant_read_active(pc_requant_read_active),

        .sa_busy       (),
        .sa_res_valid  (),
        .sa_res_last   (),
        .nl_busy       (),
        .nl_out_valid  (),

        .ctrl_requant_slot_valid(2'b01),
        .ctrl_requant_slot_active(2'b01),
        .ctrl_requant_slot0_row_base('0),
        .ctrl_requant_slot1_row_base('0),
        .ctrl_residual_enable(pc_residual_enable),
        .ctrl_residual_a_multiplier(pc_residual_a_multiplier),
        .ctrl_residual_a_shift(pc_residual_a_shift),
        .ctrl_residual_a_zero_point(pc_residual_a_zero_point),
        .ctrl_residual_b_multiplier(pc_residual_b_multiplier),
        .ctrl_residual_b_shift(pc_residual_b_shift),
        .ctrl_residual_b_zero_point(pc_residual_b_zero_point),
        .ctrl_residual_out_zero_point(pc_residual_out_zero_point),

        .ctrl_ln_num_chunks ('0),
        .ctrl_ln_z_x        ('0),
        .ctrl_ln_z_y        ('0),
        .ctrl_ln_n_gamma    ('0),

        .ctrl_am_start_mat       (1'b0),
        .ctrl_am_use_shift_win   (1'b0),
        .ctrl_am_is_last_row_win (1'b0),
        .ctrl_am_is_last_col_win (1'b0),
        .ctrl_softmax_input_scale_m(32'sd1073741824),
        .ctrl_softmax_input_scale_shift(8'sd30)
    );

    // =====================================================================
    // Verification helpers
    // =====================================================================
    int total_errors = 0;
    int test_errors;

    // Expected byte at (beat_idx, element_in_beat) for a given tag.
    function automatic byte expected_byte_from_beat(input int beat_idx, input int elem, input byte tag);
        return byte'((beat_idx * 16 + elem) ^ tag);
    endfunction

    function automatic logic [BIAS_WIDTH-1:0] expected_bias_word(
        input int  row,
        input int  lane,
        input byte tag
    );
        automatic int beat_idx;
        automatic int elem_in_beat;

        beat_idx     = row * BIAS_BEATS_PER_ROW + (lane / BIAS_ELEMS_PER_BEAT);
        elem_in_beat = lane % BIAS_ELEMS_PER_BEAT;
        expected_bias_word = '0;

        for (int b = 0; b < BIAS_WIDTH / 8; b++) begin
            expected_bias_word[b * 8 +: 8] =
                expected_byte_from_beat(beat_idx,
                                        elem_in_beat * (BIAS_WIDTH / 8) + b,
                                        tag);
        end
    endfunction

    function automatic logic [15:0] expected_ln_beta_word(
        input int  chunk,
        input int  lane,
        input byte tag
    );
        automatic int beta_elems_per_beat;
        automatic int beat_idx;
        automatic int elem_in_beat;

        beta_elems_per_beat = AXI_DATA_W / 16;
        beat_idx = chunk * LN_BEATS_PER_CHUNK
                 + LN_BEATS_GAMMA
                 + (lane / beta_elems_per_beat);
        elem_in_beat = lane % beta_elems_per_beat;
        expected_ln_beta_word = '0;

        for (int b = 0; b < 2; b++) begin
            expected_ln_beta_word[b * 8 +: 8] =
                expected_byte_from_beat(beat_idx, elem_in_beat * 2 + b, tag);
        end
    endfunction

    //  BRAM peek helpers 
    // Generate-block instances cannot be indexed with a variable; each
    // function below uses a case statement with literal bank indices.

    function automatic byte peek_fmib(input int bank, input int addr);
        case (bank)
            0:  return byte'(u_pc.u_fmib.g_bank[0].mem[addr]);
            1:  return byte'(u_pc.u_fmib.g_bank[1].mem[addr]);
            2:  return byte'(u_pc.u_fmib.g_bank[2].mem[addr]);
            3:  return byte'(u_pc.u_fmib.g_bank[3].mem[addr]);
            4:  return byte'(u_pc.u_fmib.g_bank[4].mem[addr]);
            5:  return byte'(u_pc.u_fmib.g_bank[5].mem[addr]);
            6:  return byte'(u_pc.u_fmib.g_bank[6].mem[addr]);
            7:  return byte'(u_pc.u_fmib.g_bank[7].mem[addr]);
            8:  return byte'(u_pc.u_fmib.g_bank[8].mem[addr]);
            9:  return byte'(u_pc.u_fmib.g_bank[9].mem[addr]);
            10: return byte'(u_pc.u_fmib.g_bank[10].mem[addr]);
            11: return byte'(u_pc.u_fmib.g_bank[11].mem[addr]);
            12: return byte'(u_pc.u_fmib.g_bank[12].mem[addr]);
            13: return byte'(u_pc.u_fmib.g_bank[13].mem[addr]);
            14: return byte'(u_pc.u_fmib.g_bank[14].mem[addr]);
            15: return byte'(u_pc.u_fmib.g_bank[15].mem[addr]);
            default: return '0;
        endcase
    endfunction

    function automatic byte peek_wt(input int bank, input int addr);
        case (bank)
            0:  return byte'(u_pc.u_wt.g_bank[0].mem[addr]);
            1:  return byte'(u_pc.u_wt.g_bank[1].mem[addr]);
            2:  return byte'(u_pc.u_wt.g_bank[2].mem[addr]);
            3:  return byte'(u_pc.u_wt.g_bank[3].mem[addr]);
            4:  return byte'(u_pc.u_wt.g_bank[4].mem[addr]);
            5:  return byte'(u_pc.u_wt.g_bank[5].mem[addr]);
            6:  return byte'(u_pc.u_wt.g_bank[6].mem[addr]);
            7:  return byte'(u_pc.u_wt.g_bank[7].mem[addr]);
            8:  return byte'(u_pc.u_wt.g_bank[8].mem[addr]);
            9:  return byte'(u_pc.u_wt.g_bank[9].mem[addr]);
            10: return byte'(u_pc.u_wt.g_bank[10].mem[addr]);
            11: return byte'(u_pc.u_wt.g_bank[11].mem[addr]);
            12: return byte'(u_pc.u_wt.g_bank[12].mem[addr]);
            13: return byte'(u_pc.u_wt.g_bank[13].mem[addr]);
            14: return byte'(u_pc.u_wt.g_bank[14].mem[addr]);
            15: return byte'(u_pc.u_wt.g_bank[15].mem[addr]);
            default: return '0;
        endcase
    endfunction

    function automatic logic [BIAS_WIDTH-1:0] peek_bias(input int bank, input int addr);
        case (bank)
            0:  return u_pc.u_bias_buf.g_lane[0].mem[addr];
            1:  return u_pc.u_bias_buf.g_lane[1].mem[addr];
            2:  return u_pc.u_bias_buf.g_lane[2].mem[addr];
            3:  return u_pc.u_bias_buf.g_lane[3].mem[addr];
            4:  return u_pc.u_bias_buf.g_lane[4].mem[addr];
            5:  return u_pc.u_bias_buf.g_lane[5].mem[addr];
            6:  return u_pc.u_bias_buf.g_lane[6].mem[addr];
            7:  return u_pc.u_bias_buf.g_lane[7].mem[addr];
            8:  return u_pc.u_bias_buf.g_lane[8].mem[addr];
            9:  return u_pc.u_bias_buf.g_lane[9].mem[addr];
            10: return u_pc.u_bias_buf.g_lane[10].mem[addr];
            11: return u_pc.u_bias_buf.g_lane[11].mem[addr];
            12: return u_pc.u_bias_buf.g_lane[12].mem[addr];
            13: return u_pc.u_bias_buf.g_lane[13].mem[addr];
            14: return u_pc.u_bias_buf.g_lane[14].mem[addr];
            15: return u_pc.u_bias_buf.g_lane[15].mem[addr];
            default: return '0;
        endcase
    endfunction

    task automatic poke_act_buf(input int bank, input int addr, input byte val);
        case (bank)
            0:  u_pc.u_act_buf.g_bank[0].mem[addr]  = val;
            1:  u_pc.u_act_buf.g_bank[1].mem[addr]  = val;
            2:  u_pc.u_act_buf.g_bank[2].mem[addr]  = val;
            3:  u_pc.u_act_buf.g_bank[3].mem[addr]  = val;
            4:  u_pc.u_act_buf.g_bank[4].mem[addr]  = val;
            5:  u_pc.u_act_buf.g_bank[5].mem[addr]  = val;
            6:  u_pc.u_act_buf.g_bank[6].mem[addr]  = val;
            7:  u_pc.u_act_buf.g_bank[7].mem[addr]  = val;
            8:  u_pc.u_act_buf.g_bank[8].mem[addr]  = val;
            9:  u_pc.u_act_buf.g_bank[9].mem[addr]  = val;
            10: u_pc.u_act_buf.g_bank[10].mem[addr] = val;
            11: u_pc.u_act_buf.g_bank[11].mem[addr] = val;
            12: u_pc.u_act_buf.g_bank[12].mem[addr] = val;
            13: u_pc.u_act_buf.g_bank[13].mem[addr] = val;
            14: u_pc.u_act_buf.g_bank[14].mem[addr] = val;
            15: u_pc.u_act_buf.g_bank[15].mem[addr] = val;
            default: ;
        endcase
    endtask

    // Issue a single mem_controller xfer command and wait for done.
    task automatic do_xfer(
        input logic [2:0]            xtype,
        input logic [AXI_ADDR_W-1:0] addr,
        input logic [BUF_ADDR_W-1:0] beats
    );
        @(posedge clk);
        xfer_type       <= xtype;
        xfer_addr       <= addr;
        xfer_len        <= beats;
        xfer_start      <= 1'b1;
        @(posedge clk);
        xfer_start <= 1'b0;
        wait(xfer_done);
        @(posedge clk);
    endtask

    // =====================================================================
    // Test sequence
    // =====================================================================
    initial begin
        rst_n           = 0;
        xfer_start      = 0;
        xfer_type       = '0;
        xfer_addr       = '0;
        xfer_len        = '0;
        clear_wr_counts = 0;

        // Seed DRAM patterns
        seed_pattern(T1_SRC_ADDR >> 4, T1_BEATS, 8'hA1);
        seed_pattern(T2_SRC_ADDR >> 4, T2_BEATS, 8'hB2);
        seed_pattern(T3_SRC_ADDR >> 4, T3_BEATS, 8'hC3);
        seed_pattern(T4_SRC_ADDR >> 4, T4_BEATS, 8'hD4);

        repeat (5) @(posedge clk);
        rst_n = 1;
        repeat (3) @(posedge clk);

        // T1: MRU --> FMIB (xfer_type=000) - full element-by-element verify
        // FMIB uses COLUMN_MAJOR: buffer_subsystem sweeps col_addr so each
        // DMA row maps to a unique physical BRAM word.
        //   linearizer: elem = col * SA_DIM + 0 = idx * 16
        //   word = idx * 16 / 16 = idx  --> BRAM[idx]
        test_errors = 0;
        clear_wr_counts = 1; #1; clear_wr_counts = 0;
        $display("\n=== T1: MRU -> FMIB (xfer_type=000) %0d beats / %0d rows ===",
                 T1_BEATS, T1_ROWS);
        do_xfer(3'b000, T1_SRC_ADDR, BUF_ADDR_W'(T1_BEATS));
        repeat(2) @(posedge clk);

        // Check: did we get the expected number of write-enable pulses?
        if (fmib_wr_count !== T1_ROWS) begin
            $display("  [T1] FAIL: expected %0d fmib_wr_en pulses, got %0d",
                     T1_ROWS, fmib_wr_count);
            test_errors++;
        end else begin
            $display("  [T1] OK: %0d fmib_wr_en pulses observed", fmib_wr_count);
        end

        // Check: no AXI errors
        if (xfer_err !== 4'b0000) begin
            $display("  [T1] FAIL: xfer_err = 0x%01h (expected 0)", xfer_err);
            test_errors++;
        end

        // Full element-by-element verify with skewed-bank inverse mapping.
        // FMIB writes mode=COL with cfg_m_dim=SA_DIM=16 --> each beat r maps
        // to (row=0, col=r). Lane c lands at:
        //   bank = (0 + r + c) & (SA_DIM-1)
        //   addr = 0 + c + (r >> WORD_SHIFT)   (ROW_WORDS=1, WORD_SHIFT=4)
        for (int r = 0; r < T1_ROWS; r++) begin
            for (int c = 0; c < SA_DIM; c++) begin
                automatic int bank = (r + c) & (SA_DIM-1);
                automatic int addr = c + (r >> 4);
                automatic byte exp = expected_byte_from_beat(r, c, 8'hA1);
                automatic byte got = peek_fmib(bank, addr);
                if (got !== exp) begin
                    test_errors++;
                    if (test_errors <= 16)
                        $display("  [T1] MISMATCH row=%0d col=%0d got=0x%02h exp=0x%02h",
                                 r, c, got, exp);
                end
            end
        end
        $display("    T1: %0d errors", test_errors);
        total_errors += test_errors;

        // T2: MRU --> WT (xfer_type=001) - full element-by-element verify
        test_errors = 0;
        $display("\n=== T2: MRU -> WT (xfer_type=001) %0d beats / %0d rows ===",
                 T2_BEATS, T2_ROWS);
        do_xfer(3'b001, T2_SRC_ADDR, BUF_ADDR_W'(T2_BEATS));
        repeat(2) @(posedge clk);

        // WT preload lands directly in the PIPO bank matching the lane index.
        for (int r = 0; r < T2_ROWS; r++) begin
            for (int c = 0; c < SA_DIM; c++) begin
                automatic int bank = c;
                automatic int addr = r;
                automatic byte exp = expected_byte_from_beat(r, c, 8'hB2);
                automatic byte got = peek_wt(bank, addr);
                if (got !== exp) begin
                    test_errors++;
                    if (test_errors <= 16)
                        $display("  [T2] MISMATCH row=%0d col=%0d got=0x%02h exp=0x%02h",
                                 r, c, got, exp);
                end
            end
        end

        if (xfer_err !== 4'b0000) begin
            $display("  [T2] FAIL: xfer_err = 0x%01h (expected 0)", xfer_err);
            test_errors++;
        end
        $display("    T2: %0d errors", test_errors);
        total_errors += test_errors;

        // T3: MRU --> BIAS (xfer_type=010) - full element-by-element verify
        test_errors = 0;
        $display("\n=== T3: MRU -> BIAS (xfer_type=010) %0d beats / %0d rows ===",
                 T3_BEATS, T3_ROWS);
        do_xfer(3'b010, T3_SRC_ADDR, BUF_ADDR_W'(T3_BEATS));
        repeat(2) @(posedge clk);

        // BIAS stores 32-bit per-lane words. Four AXI beats form one SA_DIM row.
        for (int r = 0; r < T3_ROWS; r++) begin
            for (int c = 0; c < SA_DIM; c++) begin
                automatic logic [BIAS_WIDTH-1:0] exp = expected_bias_word(r, c, 8'hC3);
                automatic logic [BIAS_WIDTH-1:0] got = peek_bias(c, r);
                if (got !== exp) begin
                    test_errors++;
                    if (test_errors <= 16)
                        $display("  [T3] MISMATCH row=%0d col=%0d got=0x%08h exp=0x%08h",
                                 r, c, got, exp);
                end
            end
        end

        if (xfer_err !== 4'b0000) begin
            $display("  [T3] FAIL: xfer_err = 0x%01h (expected 0)", xfer_err);
            test_errors++;
        end
        $display("    T3: %0d errors", test_errors);
        total_errors += test_errors;

        // T4: MRU --> LN param buffer (xfer_type=011)
        test_errors = 0;
        $display("\n=== T4: MRU -> LN param buf (xfer_type=011) %0d beats / %0d chunks ===",
                 T4_BEATS, T4_CHUNKS);
        do_xfer(3'b011, T4_SRC_ADDR, BUF_ADDR_W'(T4_BEATS));
        repeat(2) @(posedge clk);

        // LN param buffer: u_pc.u_ln_param_buf.mem[chunk] is LN_PARAM_ROW_W bits.
        // buffer_subsystem assembles one gamma beat followed by two beta beats.
        // The row layout is gamma[127:0] then beta[383:128].
        for (int chunk = 0; chunk < T4_CHUNKS; chunk++) begin
            for (int c = 0; c < SA_DIM; c++) begin
                automatic int gamma_beat = chunk * LN_BEATS_PER_CHUNK;
                automatic byte exp_g = expected_byte_from_beat(gamma_beat, c, 8'hD4);
                automatic byte got_g = byte'(u_pc.u_ln_param_buf.mem[chunk][c * DATA_WIDTH +: DATA_WIDTH]);
                automatic logic [15:0] exp_b = expected_ln_beta_word(chunk, c, 8'hD4);
                automatic logic [15:0] got_b = u_pc.u_ln_param_buf.mem[chunk][SA_DIM * DATA_WIDTH + c * 16 +: 16];
                // γ check
                if (got_g !== exp_g) begin
                    test_errors++;
                    if (test_errors <= 16)
                        $display("  [T4] GAMMA MISMATCH chunk=%0d elem=%0d got=0x%02h exp=0x%02h",
                                 chunk, c, got_g, exp_g);
                end
                // β check
                if (got_b !== exp_b) begin
                    test_errors++;
                    if (test_errors <= 16)
                        $display("  [T4] BETA MISMATCH chunk=%0d elem=%0d got=0x%04h exp=0x%04h",
                                 chunk, c, got_b, exp_b);
                end
            end
        end

        if (xfer_err !== 4'b0000) begin
            $display("  [T4] FAIL: xfer_err = 0x%01h (expected 0)", xfer_err);
            test_errors++;
        end
        $display("    T4: %0d errors", test_errors);
        total_errors += test_errors;

        // T5: MWU <-- AB round-trip (xfer_type=100)
        //     Write known data to AB BRAM, then MWU reads it back to DRAM.
        test_errors = 0;
        $display("\n=== T5: MWU <- AB round-trip (xfer_type=100) %0d beats / %0d rows ===",
                 T5_BEATS, T5_ROWS);

        // Seed the Activation Buffer BRAM directly using the skewed mapping.
        // Port C reads at (row=R, col=0, mode=ROW): lane c --> mem[(R+c)&15][R].
        // To make logical (r,c) round-trip cleanly, store at that location.
        for (int r = 0; r < T5_ROWS; r++) begin
            for (int c = 0; c < SA_DIM; c++) begin
                automatic int bank = (r + c) & (SA_DIM-1);
                automatic int addr = r;
                poke_act_buf(bank, addr, byte'((r * 16 + c) ^ 8'hE5));
            end
        end
        repeat(2) @(posedge clk);

        // Clear destination DRAM to avoid false positives
        for (int i = 0; i < T5_BEATS; i++)
            sim_dram[(T5_DST_ADDR >> 4) + i] = '0;

        // Trigger MWU transfer: xfer_type=100
        do_xfer(3'b100, T5_DST_ADDR, BUF_ADDR_W'(T5_BEATS));
        repeat(2) @(posedge clk);

        // Verify: compare destination DRAM against expected pattern
        for (int r = 0; r < T5_ROWS; r++) begin
            for (int b = 0; b < BEATS_PER_ROW; b++) begin
                automatic int dram_idx = (T5_DST_ADDR >> 4) + r * BEATS_PER_ROW + b;
                for (int e = 0; e < ELEMS_PER_BEAT; e++) begin
                    automatic int col  = b * ELEMS_PER_BEAT + e;
                    automatic byte exp = byte'((r * 16 + col) ^ 8'hE5);
                    automatic byte got = byte'(sim_dram[dram_idx][e * 8 +: 8]);
                    if (col < SA_DIM && got !== exp) begin
                        test_errors++;
                        if (test_errors <= 16)
                            $display("  [T5] MISMATCH row=%0d col=%0d got=0x%02h exp=0x%02h",
                                     r, col, got, exp);
                    end
                end
            end
        end

        if (xfer_err !== 4'b0000) begin
            $display("  [T5] FAIL: xfer_err = 0x%01h (expected 0)", xfer_err);
            test_errors++;
        end
        $display("    T5: %0d errors", test_errors);
        total_errors += test_errors;

        // Summary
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
        #5_000_000;  // 5 ms
        $display("TIMEOUT");
        $finish;
    end

endmodule
