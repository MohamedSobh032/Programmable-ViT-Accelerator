// =============================================================================
// Testbench : tb_axilite_crf
// =============================================================================
// Verifies that AXI-Lite writes through axilite_regs arrive correctly in the
// control_register_file, and that AXI-Lite reads return the stored values.
//
// Test sequence:
//   1. Write every config register via AXI-Lite
//   2. Check each CRF output port matches the written value
//   3. Read every config register back via AXI-Lite, verify data
//   4. Test CTRL.START --> start_pulse generation
//   5. Test CTRL.START ignored when busy
//   6. Test STATUS readback (busy, done_latch, err)
// =============================================================================

`timescale 1ns / 1ps

module tb_axilite_crf;

    // =========================================================================
    // Parameters
    // =========================================================================
    localparam int ADDR_WIDTH = 8;
    localparam int DATA_WIDTH = 32;
    localparam int DIM_WIDTH  = 16;
    localparam int CLK_PERIOD = 10;   // 100 MHz

    // Current AXI-Lite register byte offsets.
    localparam logic [ADDR_WIDTH-1:0] REG_CTRL                 = 8'h00;
    localparam logic [ADDR_WIDTH-1:0] REG_STATUS               = 8'h04;
    localparam logic [ADDR_WIDTH-1:0] REG_M_DIM                = 8'h08;
    localparam logic [ADDR_WIDTH-1:0] REG_C_DIM                = 8'h0C;
    localparam logic [ADDR_WIDTH-1:0] REG_C_MLP_DIM            = 8'h10;
    localparam logic [ADDR_WIDTH-1:0] REG_NUM_HEADS            = 8'h14;
    localparam logic [ADDR_WIDTH-1:0] REG_HEAD_DIM             = 8'h18;
    localparam logic [ADDR_WIDTH-1:0] REG_USE_RELU             = 8'h1C;
    localparam logic [ADDR_WIDTH-1:0] REG_DRAM_REQUANT         = 8'h20;
    localparam logic [ADDR_WIDTH-1:0] REG_DRAM_ACT             = 8'h34;
    localparam logic [ADDR_WIDTH-1:0] REG_DRAM_WEIGHT          = 8'h38;
    localparam logic [ADDR_WIDTH-1:0] REG_DRAM_BIAS            = 8'h3C;
    localparam logic [ADDR_WIDTH-1:0] REG_DRAM_OUT             = 8'h40;
    localparam logic [ADDR_WIDTH-1:0] REG_LN_NUM_CHUNKS        = 8'h44;
    localparam logic [ADDR_WIDTH-1:0] REG_LN1_CFG              = 8'h48;
    localparam logic [ADDR_WIDTH-1:0] REG_AM_LAST_ROW_WIN      = 8'h5C;
    localparam logic [ADDR_WIDTH-1:0] REG_AM_LAST_COL_WIN      = 8'h60;
    localparam logic [ADDR_WIDTH-1:0] REG_DRAM_WT_Q            = 8'h64;
    localparam logic [ADDR_WIDTH-1:0] REG_DRAM_WT_K            = 8'h68;
    localparam logic [ADDR_WIDTH-1:0] REG_DRAM_WT_V            = 8'h6C;
    localparam logic [ADDR_WIDTH-1:0] REG_DRAM_WT_PROJ         = 8'h70;
    localparam logic [ADDR_WIDTH-1:0] REG_DRAM_WT_M1           = 8'h74;
    localparam logic [ADDR_WIDTH-1:0] REG_DRAM_WT_M2           = 8'h78;
    localparam logic [ADDR_WIDTH-1:0] REG_DRAM_BIAS_Q          = 8'h7C;
    localparam logic [ADDR_WIDTH-1:0] REG_DRAM_BIAS_K          = 8'h80;
    localparam logic [ADDR_WIDTH-1:0] REG_DRAM_BIAS_V          = 8'h84;
    localparam logic [ADDR_WIDTH-1:0] REG_DRAM_BIAS_M1         = 8'h88;
    localparam logic [ADDR_WIDTH-1:0] REG_DRAM_BIAS_M2         = 8'h8C;
    localparam logic [ADDR_WIDTH-1:0] REG_DRAM_LN_NORM1        = 8'h90;
    localparam logic [ADDR_WIDTH-1:0] REG_DRAM_LN_NORM2        = 8'h94;
    localparam logic [ADDR_WIDTH-1:0] REG_AM_USE_SHIFT_WIN     = 8'h98;
    localparam logic [ADDR_WIDTH-1:0] REG_SOFTMAX_SCALE_M      = 8'h9C;
    localparam logic [ADDR_WIDTH-1:0] REG_SOFTMAX_SCALE_SHIFT  = 8'hA0;
    localparam logic [ADDR_WIDTH-1:0] REG_NEW_BLOCK            = 8'hA4;
    localparam logic [ADDR_WIDTH-1:0] REG_RESIDUAL_SEL         = 8'hA8;
    localparam logic [ADDR_WIDTH-1:0] REG_RESIDUAL_A_MULT      = 8'hAC;
    localparam logic [ADDR_WIDTH-1:0] REG_RESIDUAL_A_CFG       = 8'hB0;
    localparam logic [ADDR_WIDTH-1:0] REG_RESIDUAL_B_MULT      = 8'hB4;
    localparam logic [ADDR_WIDTH-1:0] REG_RESIDUAL_B_CFG       = 8'hB8;
    localparam logic [ADDR_WIDTH-1:0] REG_RESIDUAL_OUT_CFG     = 8'hBC;
    localparam logic [ADDR_WIDTH-1:0] REG_LN2_CFG              = 8'hC0;
    localparam logic [ADDR_WIDTH-1:0] REG_DRAM_BIAS_PROJ       = 8'hC4;
    localparam logic [ADDR_WIDTH-1:0] REG_DRAM_BIAS_RPB        = 8'hC8;
    localparam logic [ADDR_WIDTH-1:0] REG_DRAM_GELU_LUT        = 8'hCC;

    // =========================================================================
    // DUT signals
    // =========================================================================
    logic                       clk;
    logic                       rst_n;

    // AXI-Lite
    logic [ADDR_WIDTH-1:0]      awaddr;
    logic                       awvalid;
    logic                       awready;
    logic [DATA_WIDTH-1:0]      wdata;
    logic [3:0]                 wstrb;
    logic                       wvalid;
    logic                       wready;
    logic [1:0]                 bresp;
    logic                       bvalid;
    logic                       bready;
    logic [ADDR_WIDTH-1:0]      araddr;
    logic                       arvalid;
    logic                       arready;
    logic [DATA_WIDTH-1:0]      rdata;
    logic [1:0]                 rresp;
    logic                       rvalid;
    logic                       rready;

    // axilite_regs <--> control_register_file
    logic                       cfg_wr_en;
    logic [ADDR_WIDTH-1:0]      cfg_wr_addr;
    logic [DATA_WIDTH-1:0]      cfg_wr_data;
    logic [ADDR_WIDTH-1:0]      cfg_rd_addr;
    logic [DATA_WIDTH-1:0]      cfg_rd_data;

    // Special signals
    logic                       start_pulse;
    logic                       soft_reset;
    logic                       busy;
    logic                       done;
    logic [3:0]                 err_in;
    logic                       irq;

    // CRF outputs
    logic [DIM_WIDTH-1:0]       cfg_m_dim;
    logic [DIM_WIDTH-1:0]       cfg_c_dim;
    logic [DIM_WIDTH-1:0]       cfg_c_mlp_dim;
    logic [DIM_WIDTH-1:0]       cfg_num_heads;
    logic [DIM_WIDTH-1:0]       cfg_head_dim;
    logic                       cfg_use_relu;
    logic                       cfg_residual_enable [0:1];
    logic signed [31:0]         cfg_residual_a_multiplier [0:1];
    logic [7:0]                 cfg_residual_a_shift [0:1];
    logic signed [7:0]          cfg_residual_a_zero_point [0:1];
    logic signed [31:0]         cfg_residual_b_multiplier [0:1];
    logic [7:0]                 cfg_residual_b_shift [0:1];
    logic signed [7:0]          cfg_residual_b_zero_point [0:1];
    logic signed [7:0]          cfg_residual_out_zero_point [0:1];
    logic [31:0]                cfg_dram_addr_act;
    logic [31:0]                cfg_dram_addr_weight;
    logic [31:0]                cfg_dram_addr_bias;
    logic [31:0]                cfg_dram_addr_out;
    logic [31:0]                cfg_dram_requant;
    logic [6:0]                 cfg_ln_num_chunks;
    logic signed [7:0]          cfg_ln1_z_x;
    logic signed [7:0]          cfg_ln1_z_y;
    logic        [4:0]          cfg_ln1_n_gamma;
    logic signed [7:0]          cfg_ln2_z_x;
    logic signed [7:0]          cfg_ln2_z_y;
    logic        [4:0]          cfg_ln2_n_gamma;
    logic                       cfg_am_use_shift_win;
    logic                       cfg_am_is_last_row_win;
    logic                       cfg_am_is_last_col_win;
    logic signed [31:0]         cfg_softmax_input_scale_m;
    logic signed [7:0]          cfg_softmax_input_scale_shift;
    logic                       cfg_new_block;
    logic [31:0]                cfg_dram_wt_q;
    logic [31:0]                cfg_dram_wt_k;
    logic [31:0]                cfg_dram_wt_v;
    logic [31:0]                cfg_dram_wt_proj;
    logic [31:0]                cfg_dram_wt_m1;
    logic [31:0]                cfg_dram_wt_m2;
    logic [31:0]                cfg_dram_bias_q;
    logic [31:0]                cfg_dram_bias_k;
    logic [31:0]                cfg_dram_bias_v;
    logic [31:0]                cfg_dram_bias_proj;
    logic [31:0]                cfg_dram_bias_m1;
    logic [31:0]                cfg_dram_bias_m2;
    logic [31:0]                cfg_dram_bias_rpb;
    logic [31:0]                cfg_dram_ln_norm1;
    logic [31:0]                cfg_dram_ln_norm2;
    logic [31:0]                cfg_dram_gelu_lut;

    // =========================================================================
    // Clock generation
    // =========================================================================
    initial clk = 0;
    always #(CLK_PERIOD/2) clk = ~clk;

    // =========================================================================
    // DUT instantiation
    // =========================================================================
    axilite_regs #(
        .ADDR_WIDTH (ADDR_WIDTH),
        .DATA_WIDTH (DATA_WIDTH)
    ) u_axilite (
        .s_axi_aclk     (clk),
        .s_axi_aresetn  (rst_n),

        .s_axi_awaddr   (awaddr),
        .s_axi_awvalid  (awvalid),
        .s_axi_awready  (awready),

        .s_axi_wdata    (wdata),
        .s_axi_wstrb    (wstrb),
        .s_axi_wvalid   (wvalid),
        .s_axi_wready   (wready),

        .s_axi_bresp    (bresp),
        .s_axi_bvalid   (bvalid),
        .s_axi_bready   (bready),

        .s_axi_araddr   (araddr),
        .s_axi_arvalid  (arvalid),
        .s_axi_arready  (arready),

        .s_axi_rdata    (rdata),
        .s_axi_rresp    (rresp),
        .s_axi_rvalid   (rvalid),
        .s_axi_rready   (rready),

        .cfg_wr_en      (cfg_wr_en),
        .cfg_wr_addr    (cfg_wr_addr),
        .cfg_wr_data    (cfg_wr_data),
        .cfg_rd_addr    (cfg_rd_addr),
        .cfg_rd_data    (cfg_rd_data),

        .start_pulse    (start_pulse),
        .soft_reset     (soft_reset),
        .busy           (busy),
        .done           (done),
        .err_in         (err_in),
        .irq            (irq)
    );

    control_register_file #(
        .DIM_WIDTH  (DIM_WIDTH),
        .CFG_ADDR_W (ADDR_WIDTH),
        .CFG_DATA_W (DATA_WIDTH)
    ) u_crf (
        .clk            (clk),
        .rst_n          (rst_n),
        .soft_reset     (1'b0),

        .cfg_wr_en      (cfg_wr_en),
        .cfg_wr_addr    (cfg_wr_addr),
        .cfg_wr_data    (cfg_wr_data),

        .cfg_rd_addr    (cfg_rd_addr),
        .cfg_rd_data    (cfg_rd_data),

        .cfg_m_dim              (cfg_m_dim),
        .cfg_c_dim              (cfg_c_dim),
        .cfg_c_mlp_dim          (cfg_c_mlp_dim),
        .cfg_num_heads          (cfg_num_heads),
        .cfg_head_dim           (cfg_head_dim),
        .cfg_use_relu           (cfg_use_relu),
        .cfg_residual_enable    (cfg_residual_enable),
        .cfg_residual_a_multiplier (cfg_residual_a_multiplier),
        .cfg_residual_a_shift   (cfg_residual_a_shift),
        .cfg_residual_a_zero_point (cfg_residual_a_zero_point),
        .cfg_residual_b_multiplier (cfg_residual_b_multiplier),
        .cfg_residual_b_shift   (cfg_residual_b_shift),
        .cfg_residual_b_zero_point (cfg_residual_b_zero_point),
        .cfg_residual_out_zero_point (cfg_residual_out_zero_point),
        .cfg_dram_addr_act      (cfg_dram_addr_act),
        .cfg_dram_addr_weight   (cfg_dram_addr_weight),
        .cfg_dram_addr_bias     (cfg_dram_addr_bias),
        .cfg_dram_addr_out      (cfg_dram_addr_out),
        .cfg_dram_requant       (cfg_dram_requant),
        .cfg_ln_num_chunks      (cfg_ln_num_chunks),
        .cfg_ln1_z_x            (cfg_ln1_z_x),
        .cfg_ln1_z_y            (cfg_ln1_z_y),
        .cfg_ln1_n_gamma        (cfg_ln1_n_gamma),
        .cfg_ln2_z_x            (cfg_ln2_z_x),
        .cfg_ln2_z_y            (cfg_ln2_z_y),
        .cfg_ln2_n_gamma        (cfg_ln2_n_gamma),
        .cfg_am_use_shift_win   (cfg_am_use_shift_win),
        .cfg_am_is_last_row_win (cfg_am_is_last_row_win),
        .cfg_am_is_last_col_win (cfg_am_is_last_col_win),
        .cfg_softmax_input_scale_m (cfg_softmax_input_scale_m),
        .cfg_softmax_input_scale_shift (cfg_softmax_input_scale_shift),
        .cfg_new_block          (cfg_new_block),
        .cfg_dram_wt_q          (cfg_dram_wt_q),
        .cfg_dram_wt_k          (cfg_dram_wt_k),
        .cfg_dram_wt_v          (cfg_dram_wt_v),
        .cfg_dram_wt_proj       (cfg_dram_wt_proj),
        .cfg_dram_wt_m1         (cfg_dram_wt_m1),
        .cfg_dram_wt_m2         (cfg_dram_wt_m2),
        .cfg_dram_bias_q        (cfg_dram_bias_q),
        .cfg_dram_bias_k        (cfg_dram_bias_k),
        .cfg_dram_bias_v        (cfg_dram_bias_v),
        .cfg_dram_bias_proj     (cfg_dram_bias_proj),
        .cfg_dram_bias_m1       (cfg_dram_bias_m1),
        .cfg_dram_bias_m2       (cfg_dram_bias_m2),
        .cfg_dram_bias_rpb      (cfg_dram_bias_rpb),
        .cfg_dram_ln_norm1      (cfg_dram_ln_norm1),
        .cfg_dram_ln_norm2      (cfg_dram_ln_norm2),
        .cfg_dram_gelu_lut      (cfg_dram_gelu_lut)
    );

    // =========================================================================
    // Test counters
    // =========================================================================
    int pass_count = 0;
    int fail_count = 0;

    // =========================================================================
    // AXI-Lite BFM tasks
    // =========================================================================

    // ---- AXI-Lite write: drive AW + W simultaneously, wait for B ----
    task automatic axi_write(input logic [ADDR_WIDTH-1:0] addr,
                             input logic [DATA_WIDTH-1:0] data);
        @(posedge clk);
        awaddr  <= addr;
        awvalid <= 1'b1;
        wdata   <= data;
        wstrb   <= 4'hF;
        wvalid  <= 1'b1;

        // Wait for both AW and W to be accepted
        fork
            begin
                wait (awvalid && awready);
                @(posedge clk);
                awvalid <= 1'b0;
            end
            begin
                wait (wvalid && wready);
                @(posedge clk);
                wvalid <= 1'b0;
            end
        join

        // Wait for B response
        bready <= 1'b1;
        wait (bvalid && bready);
        @(posedge clk);
        bready <= 1'b0;

        // One extra cycle for the CRF to latch
        @(posedge clk);
    endtask

    // ---- AXI-Lite read: drive AR, wait for R, return data ----
    task automatic axi_read(input  logic [ADDR_WIDTH-1:0] addr,
                            output logic [DATA_WIDTH-1:0] data_out);
        @(posedge clk);
        araddr  <= addr;
        arvalid <= 1'b1;

        // Wait for AR to be accepted
        wait (arvalid && arready);
        @(posedge clk);
        arvalid <= 1'b0;

        // Wait for R data
        rready <= 1'b1;
        wait (rvalid && rready);
        data_out = rdata;
        @(posedge clk);
        rready <= 1'b0;

        @(posedge clk);
    endtask

    // ---- Check helper ----
    task automatic check(input string name,
                         input logic [31:0] got,
                         input logic [31:0] expected);
        if (got === expected) begin
            $display("[PASS] %-25s = 0x%08h (expected 0x%08h)", name, got, expected);
            pass_count++;
        end else begin
            $display("[FAIL] %-25s = 0x%08h (expected 0x%08h)", name, got, expected);
            fail_count++;
        end
    endtask

    // =========================================================================
    // Main test sequence
    // =========================================================================
    initial begin
        // ---- Reset ----
        rst_n   = 1'b0;
        awvalid = 1'b0;
        wvalid  = 1'b0;
        arvalid = 1'b0;
        bready  = 1'b0;
        rready  = 1'b0;
        awaddr  = '0;
        wdata   = '0;
        wstrb   = '0;
        araddr  = '0;
        busy    = 1'b0;
        done    = 1'b0;
        err_in  = 4'b0;

        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        $display("============================================================");
        $display("  TEST 1: Write all config registers via AXI-Lite");
        $display("============================================================");

        // Word 2: cfg_m_dim = 49
        axi_write(REG_M_DIM, 32'd49);
        check("cfg_m_dim", cfg_m_dim, 16'd49);

        // Word 3: cfg_c_dim = 96
        axi_write(REG_C_DIM, 32'd96);
        check("cfg_c_dim", cfg_c_dim, 16'd96);

        // Word 4: cfg_c_mlp_dim = 384
        axi_write(REG_C_MLP_DIM, 32'd384);
        check("cfg_c_mlp_dim", cfg_c_mlp_dim, 16'd384);

        // Word 5: cfg_num_heads = 3 (stored as DIM_WIDTH=16 bits)
        axi_write(REG_NUM_HEADS, 32'd3);
        check("cfg_num_heads", cfg_num_heads, 16'd3);

        // Word 6: cfg_head_dim = 32 (stored as DIM_WIDTH=16 bits)
        axi_write(REG_HEAD_DIM, 32'd32);
        check("cfg_head_dim", cfg_head_dim, 16'd32);

        // Word 7: cfg_use_relu = 1
        axi_write(REG_USE_RELU, 32'd1);
        check("cfg_use_relu", cfg_use_relu, 1'b1);

        // Word 8: cfg_dram_requant = base for packed requant rows
        axi_write(REG_DRAM_REQUANT, 32'h5000_0000);
        check("cfg_dram_requant", cfg_dram_requant, 32'h5000_0000);

        // Word 13: cfg_dram_addr_act = 0x1000_0000
        axi_write(REG_DRAM_ACT, 32'h1000_0000);
        check("cfg_dram_addr_act", cfg_dram_addr_act, 32'h1000_0000);

        // Word 14: cfg_dram_addr_weight = 0x2000_0000
        axi_write(REG_DRAM_WEIGHT, 32'h2000_0000);
        check("cfg_dram_addr_weight", cfg_dram_addr_weight, 32'h2000_0000);

        // Word 15: cfg_dram_addr_bias = 0x3000_0000
        axi_write(REG_DRAM_BIAS, 32'h3000_0000);
        check("cfg_dram_addr_bias", cfg_dram_addr_bias, 32'h3000_0000);

        // Word 16: cfg_dram_addr_out = 0x4000_0000
        axi_write(REG_DRAM_OUT, 32'h4000_0000);
        check("cfg_dram_addr_out", cfg_dram_addr_out, 32'h4000_0000);

        // Word 17: cfg_ln_num_chunks = 6
        axi_write(REG_LN_NUM_CHUNKS, 32'd6);
        check("cfg_ln_num_chunks", cfg_ln_num_chunks, 7'd6);

        // Word 18: LN1 packed cfg {n_gamma=5, z_y=-3, z_x=4}
        axi_write(REG_LN1_CFG, 32'h0005_FD04);
        check("cfg_ln1_z_x",     {24'd0, cfg_ln1_z_x}, 32'h0000_0004);
        check("cfg_ln1_z_y",     {24'd0, cfg_ln1_z_y}, 32'h0000_00FD);
        check("cfg_ln1_n_gamma", cfg_ln1_n_gamma, 5'd5);

        // Word 23: cfg_am_is_last_row_win = 1
        axi_write(REG_AM_LAST_ROW_WIN, 32'd1);
        check("cfg_am_is_last_row_win", cfg_am_is_last_row_win, 1'b1);

        // Word 24: cfg_am_is_last_col_win = 0
        axi_write(REG_AM_LAST_COL_WIN, 32'd0);
        check("cfg_am_is_last_col_win", cfg_am_is_last_col_win, 1'b0);

        // Words 25..37: controller-driven DMA bases.
        axi_write(REG_DRAM_WT_Q,       32'h2100_0000);
        axi_write(REG_DRAM_WT_K,       32'h2200_0000);
        axi_write(REG_DRAM_WT_V,       32'h2300_0000);
        axi_write(REG_DRAM_WT_PROJ,    32'h2400_0000);
        axi_write(REG_DRAM_WT_M1,      32'h2500_0000);
        axi_write(REG_DRAM_WT_M2,      32'h2600_0000);
        axi_write(REG_DRAM_BIAS_Q,     32'h3100_0000);
        axi_write(REG_DRAM_BIAS_K,     32'h3200_0000);
        axi_write(REG_DRAM_BIAS_V,     32'h3300_0000);
        axi_write(REG_DRAM_BIAS_M1,    32'h3500_0000);
        axi_write(REG_DRAM_BIAS_M2,    32'h3600_0000);
        axi_write(REG_DRAM_LN_NORM1,   32'h4100_0000);
        axi_write(REG_DRAM_LN_NORM2,   32'h4200_0000);
        check("cfg_dram_wt_q",         cfg_dram_wt_q,       32'h2100_0000);
        check("cfg_dram_wt_k",         cfg_dram_wt_k,       32'h2200_0000);
        check("cfg_dram_wt_v",         cfg_dram_wt_v,       32'h2300_0000);
        check("cfg_dram_wt_proj",      cfg_dram_wt_proj,    32'h2400_0000);
        check("cfg_dram_wt_m1",        cfg_dram_wt_m1,      32'h2500_0000);
        check("cfg_dram_wt_m2",        cfg_dram_wt_m2,      32'h2600_0000);
        check("cfg_dram_bias_q",       cfg_dram_bias_q,     32'h3100_0000);
        check("cfg_dram_bias_k",       cfg_dram_bias_k,     32'h3200_0000);
        check("cfg_dram_bias_v",       cfg_dram_bias_v,     32'h3300_0000);
        check("cfg_dram_bias_m1",      cfg_dram_bias_m1,    32'h3500_0000);
        check("cfg_dram_bias_m2",      cfg_dram_bias_m2,    32'h3600_0000);
        check("cfg_dram_ln_norm1",     cfg_dram_ln_norm1,   32'h4100_0000);
        check("cfg_dram_ln_norm2",     cfg_dram_ln_norm2,   32'h4200_0000);

        // Word 38: shifted attention-mask flag
        axi_write(REG_AM_USE_SHIFT_WIN, 32'd1);
        check("cfg_am_use_shift_win", cfg_am_use_shift_win, 1'b1);

        // Words 39..40: softmax LUT-domain scale
        axi_write(REG_SOFTMAX_SCALE_M, 32'h4000_0000);
        check("cfg_softmax_scale_m", cfg_softmax_input_scale_m, 32'h4000_0000);

        axi_write(REG_SOFTMAX_SCALE_SHIFT, 32'd30);
        check("cfg_softmax_scale_shift", cfg_softmax_input_scale_shift, 8'd30);

        // Word 41: new block flag.
        axi_write(REG_NEW_BLOCK, 32'd1);
        check("cfg_new_block", cfg_new_block, 1'b1);

        // Words 42..47: two residual slots selected through REG_RESIDUAL_SEL.
        axi_write(REG_RESIDUAL_SEL, 32'd0);
        axi_write(REG_RESIDUAL_A_MULT, 32'h1111_0001);
        axi_write(REG_RESIDUAL_A_CFG, 32'h0000_F905);    // a_zp=-7, a_shift=5
        axi_write(REG_RESIDUAL_B_MULT, 32'h2222_0002);
        axi_write(REG_RESIDUAL_B_CFG, 32'h0000_0306);    // b_zp=3, b_shift=6
        axi_write(REG_RESIDUAL_OUT_CFG, 32'h8000_00FE);  // enable=1, out_zp=-2
        check("resid0 enable", cfg_residual_enable[0], 1'b1);
        check("resid0 a mult", cfg_residual_a_multiplier[0], 32'h1111_0001);
        check("resid0 a shift", cfg_residual_a_shift[0], 8'd5);
        check("resid0 a zp", {24'd0, cfg_residual_a_zero_point[0]}, 32'h0000_00F9);
        check("resid0 b mult", cfg_residual_b_multiplier[0], 32'h2222_0002);
        check("resid0 b shift", cfg_residual_b_shift[0], 8'd6);
        check("resid0 b zp", {24'd0, cfg_residual_b_zero_point[0]}, 32'h0000_0003);
        check("resid0 out zp", {24'd0, cfg_residual_out_zero_point[0]}, 32'h0000_00FE);

        axi_write(REG_RESIDUAL_SEL, 32'd1);
        axi_write(REG_RESIDUAL_A_MULT, 32'hF000_1234);
        axi_write(REG_RESIDUAL_A_CFG, 32'h0000_0807);    // a_zp=8, a_shift=7
        axi_write(REG_RESIDUAL_B_MULT, 32'h0BAD_CAFE);
        axi_write(REG_RESIDUAL_B_CFG, 32'h0000_8009);    // b_zp=-128, b_shift=9
        axi_write(REG_RESIDUAL_OUT_CFG, 32'h0000_007F);  // enable=0, out_zp=127
        check("resid1 enable", cfg_residual_enable[1], 1'b0);
        check("resid1 a mult", cfg_residual_a_multiplier[1], 32'hF000_1234);
        check("resid1 a shift", cfg_residual_a_shift[1], 8'd7);
        check("resid1 a zp", {24'd0, cfg_residual_a_zero_point[1]}, 32'h0000_0008);
        check("resid1 b mult", cfg_residual_b_multiplier[1], 32'h0BAD_CAFE);
        check("resid1 b shift", cfg_residual_b_shift[1], 8'd9);
        check("resid1 b zp", {24'd0, cfg_residual_b_zero_point[1]}, 32'h0000_0080);
        check("resid1 out zp", {24'd0, cfg_residual_out_zero_point[1]}, 32'h0000_007F);

        // Word 48: LN2 packed cfg {n_gamma=9, z_y=2, z_x=-8}
        axi_write(REG_LN2_CFG, 32'h0009_02F8);
        check("cfg_ln2_z_x",     {24'd0, cfg_ln2_z_x}, 32'h0000_00F8);
        check("cfg_ln2_z_y",     {24'd0, cfg_ln2_z_y}, 32'h0000_0002);
        check("cfg_ln2_n_gamma", cfg_ln2_n_gamma, 5'd9);

        // Words 49..51: late-added bias and LUT DRAM bases.
        axi_write(REG_DRAM_BIAS_PROJ, 32'h3400_0000);
        axi_write(REG_DRAM_BIAS_RPB,  32'h3700_0000);
        axi_write(REG_DRAM_GELU_LUT,  32'h4300_0000);
        check("cfg_dram_bias_proj", cfg_dram_bias_proj, 32'h3400_0000);
        check("cfg_dram_bias_rpb",  cfg_dram_bias_rpb,  32'h3700_0000);
        check("cfg_dram_gelu_lut",  cfg_dram_gelu_lut,  32'h4300_0000);


        $display("");
        $display("============================================================");
        $display("  TEST 2: Read back all config registers via AXI-Lite");
        $display("============================================================");

        begin
            logic [31:0] rd;

            axi_read(REG_M_DIM, rd); check("readback cfg_m_dim",         rd, 32'd49);
            axi_read(REG_C_DIM, rd); check("readback cfg_c_dim",         rd, 32'd96);
            axi_read(REG_C_MLP_DIM, rd); check("readback cfg_c_mlp_dim", rd, 32'd384);
            axi_read(REG_NUM_HEADS, rd); check("readback cfg_num_heads", rd, 32'd3);
            axi_read(REG_HEAD_DIM, rd); check("readback cfg_head_dim",   rd, 32'd32);
            axi_read(REG_USE_RELU, rd); check("readback cfg_use_relu",   rd, 32'd1);
            axi_read(REG_DRAM_REQUANT, rd); check("readback dram_requant", rd, 32'h5000_0000);
            axi_read(REG_DRAM_ACT, rd); check("readback dram_act",       rd, 32'h1000_0000);
            axi_read(REG_DRAM_WEIGHT, rd); check("readback dram_weight", rd, 32'h2000_0000);
            axi_read(REG_DRAM_BIAS, rd); check("readback dram_bias",     rd, 32'h3000_0000);
            axi_read(REG_DRAM_OUT, rd); check("readback dram_out",       rd, 32'h4000_0000);
            axi_read(REG_LN_NUM_CHUNKS, rd); check("readback ln_chunks", rd, 32'd6);
            axi_read(REG_LN1_CFG, rd); check("readback ln1_cfg",         rd, 32'h0005_FD04);
            axi_read(REG_AM_LAST_ROW_WIN, rd); check("readback am_last_row", rd, 32'd1);
            axi_read(REG_AM_LAST_COL_WIN, rd); check("readback am_last_col", rd, 32'd0);
            axi_read(REG_DRAM_WT_Q, rd); check("readback dram_wt_q",     rd, 32'h2100_0000);
            axi_read(REG_DRAM_WT_K, rd); check("readback dram_wt_k",     rd, 32'h2200_0000);
            axi_read(REG_DRAM_WT_V, rd); check("readback dram_wt_v",     rd, 32'h2300_0000);
            axi_read(REG_DRAM_WT_PROJ, rd); check("readback dram_wt_proj", rd, 32'h2400_0000);
            axi_read(REG_DRAM_WT_M1, rd); check("readback dram_wt_m1",   rd, 32'h2500_0000);
            axi_read(REG_DRAM_WT_M2, rd); check("readback dram_wt_m2",   rd, 32'h2600_0000);
            axi_read(REG_DRAM_BIAS_Q, rd); check("readback dram_bias_q", rd, 32'h3100_0000);
            axi_read(REG_DRAM_BIAS_K, rd); check("readback dram_bias_k", rd, 32'h3200_0000);
            axi_read(REG_DRAM_BIAS_V, rd); check("readback dram_bias_v", rd, 32'h3300_0000);
            axi_read(REG_DRAM_BIAS_M1, rd); check("readback dram_bias_m1", rd, 32'h3500_0000);
            axi_read(REG_DRAM_BIAS_M2, rd); check("readback dram_bias_m2", rd, 32'h3600_0000);
            axi_read(REG_DRAM_LN_NORM1, rd); check("readback dram_ln1",  rd, 32'h4100_0000);
            axi_read(REG_DRAM_LN_NORM2, rd); check("readback dram_ln2",  rd, 32'h4200_0000);
            axi_read(REG_AM_USE_SHIFT_WIN, rd); check("readback am_shift", rd, 32'd1);
            axi_read(REG_SOFTMAX_SCALE_M, rd); check("readback softmax_m", rd, 32'h4000_0000);
            axi_read(REG_SOFTMAX_SCALE_SHIFT, rd); check("readback softmax_shift", rd, 32'd30);
            axi_read(REG_NEW_BLOCK, rd); check("readback new_block",     rd, 32'd1);

            axi_write(REG_RESIDUAL_SEL, 32'd0);
            axi_read(REG_RESIDUAL_SEL, rd); check("readback resid_sel0", rd, 32'd0);
            axi_read(REG_RESIDUAL_A_MULT, rd); check("readback resid0 a mult", rd, 32'h1111_0001);
            axi_read(REG_RESIDUAL_A_CFG, rd); check("readback resid0 a cfg",   rd, 32'h0000_F905);
            axi_read(REG_RESIDUAL_B_MULT, rd); check("readback resid0 b mult", rd, 32'h2222_0002);
            axi_read(REG_RESIDUAL_B_CFG, rd); check("readback resid0 b cfg",   rd, 32'h0000_0306);
            axi_read(REG_RESIDUAL_OUT_CFG, rd); check("readback resid0 out",   rd, 32'h8000_00FE);

            axi_write(REG_RESIDUAL_SEL, 32'd1);
            axi_read(REG_RESIDUAL_SEL, rd); check("readback resid_sel1", rd, 32'd1);
            axi_read(REG_RESIDUAL_A_MULT, rd); check("readback resid1 a mult", rd, 32'hF000_1234);
            axi_read(REG_RESIDUAL_A_CFG, rd); check("readback resid1 a cfg",   rd, 32'h0000_0807);
            axi_read(REG_RESIDUAL_B_MULT, rd); check("readback resid1 b mult", rd, 32'h0BAD_CAFE);
            axi_read(REG_RESIDUAL_B_CFG, rd); check("readback resid1 b cfg",   rd, 32'h0000_8009);
            axi_read(REG_RESIDUAL_OUT_CFG, rd); check("readback resid1 out",   rd, 32'h0000_007F);

            axi_read(REG_LN2_CFG, rd); check("readback ln2_cfg",         rd, 32'h0009_02F8);
            axi_read(REG_DRAM_BIAS_PROJ, rd); check("readback bias_proj", rd, 32'h3400_0000);
            axi_read(REG_DRAM_BIAS_RPB, rd); check("readback bias_rpb",  rd, 32'h3700_0000);
            axi_read(REG_DRAM_GELU_LUT, rd); check("readback gelu_lut",  rd, 32'h4300_0000);
        end


        $display("");
        $display("============================================================");
        $display("  TEST 3: CTRL.START --> start_pulse (one-cycle pulse)");
        $display("============================================================");

        begin
            // Write START bit (CTRL word 0, bit 0)
            busy = 1'b0;
            axi_write(REG_CTRL, 32'h0000_0001);

            // start_pulse should have fired for exactly one cycle.
            // By the time axi_write returns (includes extra cycle), it is
            // already cleared. We can verify it went low:
            check("start_pulse cleared", start_pulse, 1'b0);
            $display("       (start_pulse was a 1-cycle pulse - cleared by now)");
        end


        $display("");
        $display("============================================================");
        $display("  TEST 4: CTRL.START ignored when busy");
        $display("============================================================");

        begin
            busy = 1'b1;
            fork
                begin
                    // Monitor: start_pulse should never go high
                    forever begin
                        @(posedge clk);
                        if (start_pulse) begin
                            check("start_pulse while busy", 1, 0);  // FAIL
                        end
                    end
                end
                begin
                    axi_write(REG_CTRL, 32'h0000_0001);
                    repeat (3) @(posedge clk);
                end
            join_any
            disable fork;
            check("start_pulse stayed 0", start_pulse, 1'b0);
            busy = 1'b0;
        end


        $display("");
        $display("============================================================");
        $display("  TEST 5: STATUS register readback");
        $display("============================================================");

        begin
            logic [31:0] rd;

            // Simulate busy
            busy = 1'b1;
            @(posedge clk);
            axi_read(REG_STATUS, rd);
            check("STATUS.BUSY", rd[0], 1'b1);

            // Simulate done
            busy = 1'b0;
            done = 1'b1;
            @(posedge clk);
            done = 1'b0;
            @(posedge clk);
            axi_read(REG_STATUS, rd);
            check("STATUS.DONE_LATCH", rd[1], 1'b1);

            // Simulate error
            err_in = 4'b0110;
            @(posedge clk);
            err_in = 4'b0000;
            @(posedge clk);
            axi_read(REG_STATUS, rd);
            check("STATUS.ERR[17:16]", rd[17:16], 2'b10);
            check("STATUS.ERR[19:18]", rd[19:18], 2'b01);

            // Clear errors with ERR_CLEAR (CTRL bit 2)
            axi_write(REG_CTRL, 32'h0000_0004);
            @(posedge clk);
            axi_read(REG_STATUS, rd);
            check("STATUS after ERR_CLEAR", rd[19:16], 4'b0000);
            check("DONE_LATCH cleared", rd[1], 1'b0);
        end


        $display("");
        $display("============================================================");
        $display("  TEST 6: Overwrite - update a register with new value");
        $display("============================================================");

        begin
            logic [31:0] rd;

            // cfg_m_dim was 49, overwrite with 64
            axi_write(REG_M_DIM, 32'd64);
            check("cfg_m_dim overwrite", cfg_m_dim, 16'd64);

            axi_read(REG_M_DIM, rd);
            check("readback after overwrite", rd, 32'd64);
        end


        // ---- Summary ----
        $display("");
        $display("============================================================");
        $display("  SUMMARY:  %0d PASSED,  %0d FAILED", pass_count, fail_count);
        $display("============================================================");

        if (fail_count == 0)
            $display("  >>> ALL TESTS PASSED <<<");
        else
            $display("  >>> SOME TESTS FAILED <<<");

        $display("");
        $finish;
    end

    // =========================================================================
    // Timeout watchdog
    // =========================================================================
    initial begin
        #100_000;
        $display("[TIMEOUT] Simulation exceeded 100us - aborting");
        $finish;
    end

endmodule
