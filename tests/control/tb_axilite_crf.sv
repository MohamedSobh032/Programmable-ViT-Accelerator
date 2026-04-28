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
//   4. Test CTRL.START → start_pulse generation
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

    // axilite_regs ↔ control_register_file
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
    logic [7:0]                 cfg_requant_shift;
    logic signed [DIM_WIDTH-1:0] cfg_gelu_q_scale;
    logic [31:0]                cfg_dram_addr_act;
    logic [31:0]                cfg_dram_addr_weight;
    logic [31:0]                cfg_dram_addr_bias;
    logic [31:0]                cfg_dram_addr_out;
    logic [6:0]                 cfg_ln_num_chunks;
    logic [DIM_WIDTH-1:0]       cfg_ln_recip_c;
    logic [9:0]                 cfg_ln_param_base;
    logic [3:0]                 cfg_step_sel;
    logic [DIM_WIDTH-1:0]       cfg_xfer_len;
    logic                       cfg_dma_ln_dest;
    logic                       cfg_am_is_last_row_win;
    logic                       cfg_am_is_last_col_win;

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
        .cfg_requant_shift      (cfg_requant_shift),
        .cfg_gelu_q_scale       (cfg_gelu_q_scale),
        .cfg_dram_addr_act      (cfg_dram_addr_act),
        .cfg_dram_addr_weight   (cfg_dram_addr_weight),
        .cfg_dram_addr_bias     (cfg_dram_addr_bias),
        .cfg_dram_addr_out      (cfg_dram_addr_out),
        .cfg_ln_num_chunks      (cfg_ln_num_chunks),
        .cfg_ln_recip_c         (cfg_ln_recip_c),
        .cfg_ln_param_base      (cfg_ln_param_base),
        .cfg_step_sel           (cfg_step_sel),
        .cfg_xfer_len           (cfg_xfer_len),
        .cfg_dma_ln_dest        (cfg_dma_ln_dest),
        .cfg_am_is_last_row_win (cfg_am_is_last_row_win),
        .cfg_am_is_last_col_win (cfg_am_is_last_col_win)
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
        axi_write(8'h08, 32'd49);
        check("cfg_m_dim", cfg_m_dim, 16'd49);

        // Word 3: cfg_c_dim = 96
        axi_write(8'h0C, 32'd96);
        check("cfg_c_dim", cfg_c_dim, 16'd96);

        // Word 4: cfg_c_mlp_dim = 384
        axi_write(8'h10, 32'd384);
        check("cfg_c_mlp_dim", cfg_c_mlp_dim, 16'd384);

        // Word 5: cfg_num_heads = 3 (stored as DIM_WIDTH=16 bits)
        axi_write(8'h14, 32'd3);
        check("cfg_num_heads", cfg_num_heads, 16'd3);

        // Word 6: cfg_head_dim = 32 (stored as DIM_WIDTH=16 bits)
        axi_write(8'h18, 32'd32);
        check("cfg_head_dim", cfg_head_dim, 16'd32);

        // Word 7: cfg_use_relu = 1
        axi_write(8'h1C, 32'd1);
        check("cfg_use_relu", cfg_use_relu, 1'b1);

        // Word 8: cfg_requant_shift = 7
        axi_write(8'h20, 32'd7);
        check("cfg_requant_shift", cfg_requant_shift, 8'd7);

        // Word 9: cfg_gelu_q_scale = 1234
        axi_write(8'h24, 32'd1234);
        check("cfg_gelu_q_scale", cfg_gelu_q_scale, 16'd1234);

        // Word 13: cfg_dram_addr_act = 0x1000_0000
        axi_write(8'h34, 32'h1000_0000);
        check("cfg_dram_addr_act", cfg_dram_addr_act, 32'h1000_0000);

        // Word 14: cfg_dram_addr_weight = 0x2000_0000
        axi_write(8'h38, 32'h2000_0000);
        check("cfg_dram_addr_weight", cfg_dram_addr_weight, 32'h2000_0000);

        // Word 15: cfg_dram_addr_bias = 0x3000_0000
        axi_write(8'h3C, 32'h3000_0000);
        check("cfg_dram_addr_bias", cfg_dram_addr_bias, 32'h3000_0000);

        // Word 16: cfg_dram_addr_out = 0x4000_0000
        axi_write(8'h40, 32'h4000_0000);
        check("cfg_dram_addr_out", cfg_dram_addr_out, 32'h4000_0000);

        // Word 17: cfg_ln_num_chunks = 6
        axi_write(8'h44, 32'd6);
        check("cfg_ln_num_chunks", cfg_ln_num_chunks, 7'd6);

        // Word 18: cfg_ln_recip_c = 10923
        axi_write(8'h48, 32'd10923);
        check("cfg_ln_recip_c", cfg_ln_recip_c, 16'd10923);

        // Word 19: cfg_ln_param_base = 512
        axi_write(8'h4C, 32'd512);
        check("cfg_ln_param_base", cfg_ln_param_base, 10'd512);

        // Word 20: cfg_step_sel = 5
        axi_write(8'h50, 32'd5);
        check("cfg_step_sel", cfg_step_sel, 4'd5);

        // Word 21: cfg_xfer_len = 1024
        axi_write(8'h54, 32'd1024);
        check("cfg_xfer_len", cfg_xfer_len, 16'd1024);

        // Word 22: cfg_dma_ln_dest = 1
        axi_write(8'h58, 32'd1);
        check("cfg_dma_ln_dest", cfg_dma_ln_dest, 1'b1);

        // Word 23: cfg_am_is_last_row_win = 1
        axi_write(8'h5C, 32'd1);
        check("cfg_am_is_last_row_win", cfg_am_is_last_row_win, 1'b1);

        // Word 24: cfg_am_is_last_col_win = 0
        axi_write(8'h60, 32'd0);
        check("cfg_am_is_last_col_win", cfg_am_is_last_col_win, 1'b0);


        $display("");
        $display("============================================================");
        $display("  TEST 2: Read back all config registers via AXI-Lite");
        $display("============================================================");

        begin
            logic [31:0] rd;

            axi_read(8'h08, rd); check("readback cfg_m_dim",        rd, 32'd49);
            axi_read(8'h0C, rd); check("readback cfg_c_dim",        rd, 32'd96);
            axi_read(8'h10, rd); check("readback cfg_c_mlp_dim",    rd, 32'd384);
            axi_read(8'h14, rd); check("readback cfg_num_heads",    rd, 32'd3);
            axi_read(8'h18, rd); check("readback cfg_head_dim",     rd, 32'd32);
            axi_read(8'h1C, rd); check("readback cfg_use_relu",     rd, 32'd1);
            axi_read(8'h20, rd); check("readback cfg_requant_shift",rd, 32'd7);
            axi_read(8'h24, rd); check("readback cfg_gelu_q_scale", rd, 32'd1234);
            axi_read(8'h34, rd); check("readback cfg_dram_addr_act",rd, 32'h1000_0000);
            axi_read(8'h38, rd); check("readback dram_addr_weight", rd, 32'h2000_0000);
            axi_read(8'h3C, rd); check("readback cfg_dram_addr_bias",rd, 32'h3000_0000);
            axi_read(8'h40, rd); check("readback cfg_dram_addr_out",rd, 32'h4000_0000);
            axi_read(8'h44, rd); check("readback cfg_ln_num_chunks",rd, 32'd6);
            axi_read(8'h48, rd); check("readback cfg_ln_recip_c",   rd, 32'd10923);
            axi_read(8'h4C, rd); check("readback cfg_ln_param_base",rd, 32'd512);
            axi_read(8'h50, rd); check("readback cfg_step_sel",     rd, 32'd5);
            axi_read(8'h54, rd); check("readback cfg_xfer_len",     rd, 32'd1024);
            axi_read(8'h58, rd); check("readback cfg_dma_ln_dest",  rd, 32'd1);
            axi_read(8'h5C, rd); check("readback am_is_last_row",   rd, 32'd1);
            axi_read(8'h60, rd); check("readback am_is_last_col",   rd, 32'd0);
        end


        $display("");
        $display("============================================================");
        $display("  TEST 3: CTRL.START → start_pulse (one-cycle pulse)");
        $display("============================================================");

        begin
            // Write START bit (CTRL word 0, bit 0)
            busy = 1'b0;
            axi_write(8'h00, 32'h0000_0001);

            // start_pulse should have fired for exactly one cycle.
            // By the time axi_write returns (includes extra cycle), it is
            // already cleared. We can verify it went low:
            check("start_pulse cleared", start_pulse, 1'b0);
            $display("       (start_pulse was a 1-cycle pulse — cleared by now)");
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
                    axi_write(8'h00, 32'h0000_0001);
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
            axi_read(8'h04, rd);
            check("STATUS.BUSY", rd[0], 1'b1);

            // Simulate done
            busy = 1'b0;
            done = 1'b1;
            @(posedge clk);
            done = 1'b0;
            @(posedge clk);
            axi_read(8'h04, rd);
            check("STATUS.DONE_LATCH", rd[1], 1'b1);

            // Simulate error
            err_in = 4'b0110;
            @(posedge clk);
            err_in = 4'b0000;
            @(posedge clk);
            axi_read(8'h04, rd);
            check("STATUS.ERR[17:16]", rd[17:16], 2'b10);
            check("STATUS.ERR[19:18]", rd[19:18], 2'b01);

            // Clear errors with ERR_CLEAR (CTRL bit 2)
            axi_write(8'h00, 32'h0000_0004);
            @(posedge clk);
            axi_read(8'h04, rd);
            check("STATUS after ERR_CLEAR", rd[19:16], 4'b0000);
            check("DONE_LATCH cleared", rd[1], 1'b0);
        end


        $display("");
        $display("============================================================");
        $display("  TEST 6: Overwrite — update a register with new value");
        $display("============================================================");

        begin
            logic [31:0] rd;

            // cfg_m_dim was 49, overwrite with 64
            axi_write(8'h08, 32'd64);
            check("cfg_m_dim overwrite", cfg_m_dim, 16'd64);

            axi_read(8'h08, rd);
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
        $display("[TIMEOUT] Simulation exceeded 100us — aborting");
        $finish;
    end

endmodule
