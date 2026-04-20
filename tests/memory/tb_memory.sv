// ============================================================================
// tb_memory — Testbench for Memory Read/Write Units
// ============================================================================
// Tests the round-trip: MRU reads from simulated DRAM → BRAM buffer →
// MWU writes to a different DRAM location. Compares source and destination.
//
// Uses a simple AXI slave model (combinational, no wait states) to simulate
// DRAM. This is not cycle-accurate to real DDR4 but verifies functional
// correctness of the MRU/MWU FSMs and BRAM interfacing.
// ============================================================================

`timescale 1ns / 1ps

module tb_memory;

    // =====================================================================
    // Parameters
    // =====================================================================
    localparam int AXI_DATA_W = 128;
    localparam int AXI_ADDR_W = 32;
    localparam int BUF_ADDR_W = 16;
    localparam int BUF_DEPTH  = 4096;

    localparam int CLK_PERIOD = 10;  // 100 MHz

    // Test configuration
    localparam int TEST_BEATS     = 294;        // 49 × 96 / 16 = 294 beats
    localparam int SRC_ADDR       = 32'h0000_0000;
    localparam int DST_ADDR       = 32'h0001_0000;

    // =====================================================================
    // Signals
    // =====================================================================
    logic clk, rst_n;

    // ── MRU control ──
    logic                       mru_start;
    logic [AXI_ADDR_W-1:0]      mru_src_addr;
    logic [BUF_ADDR_W-1:0]      mru_num_beats;
    logic [BUF_ADDR_W-1:0]      mru_buf_base;
    logic                       mru_done;
    logic                       mru_busy;

    // ── MRU AXI signals ──
    logic [AXI_ADDR_W-1:0]      mru_araddr;
    logic [7:0]                 mru_arlen;
    logic [2:0]                 mru_arsize;
    logic [1:0]                 mru_arburst;
    logic                       mru_arvalid;
    wire                        mru_arready;    // driven by assign (AXI slave)
    wire  [AXI_DATA_W-1:0]      mru_rdata;      // driven by assign (AXI slave)
    wire  [1:0]                 mru_rresp;      // driven by assign (AXI slave)
    wire                        mru_rvalid;     // driven by assign (AXI slave)
    wire                        mru_rlast;      // driven by assign (AXI slave)
    logic                       mru_rready;

    // ── MRU buffer write port ──
    logic                       mru_buf_wr_en;
    logic [BUF_ADDR_W-1:0]      mru_buf_wr_addr;
    logic [AXI_DATA_W-1:0]      mru_buf_wr_data;

    // ── MWU control ──
    logic                       mwu_start;
    logic [AXI_ADDR_W-1:0]      mwu_dst_addr;
    logic [BUF_ADDR_W-1:0]      mwu_num_beats;
    logic [BUF_ADDR_W-1:0]      mwu_buf_base;
    logic                       mwu_done;
    logic                       mwu_busy;

    // ── MWU AXI signals ──
    logic [AXI_ADDR_W-1:0]      mwu_awaddr;
    logic [7:0]                 mwu_awlen;
    logic [2:0]                 mwu_awsize;
    logic [1:0]                 mwu_awburst;
    logic                       mwu_awvalid;
    logic                       mwu_awready;
    logic [AXI_DATA_W-1:0]      mwu_wdata;
    logic [AXI_DATA_W/8-1:0]    mwu_wstrb;
    logic                       mwu_wvalid;
    logic                       mwu_wlast;
    logic                       mwu_wready;
    logic [1:0]                 mwu_bresp;
    logic                       mwu_bvalid;
    logic                       mwu_bready;

    // ── MWU buffer read port ──
    logic [BUF_ADDR_W-1:0]      mwu_buf_rd_addr;
    logic [AXI_DATA_W-1:0]      mwu_buf_rd_data;

    // ── Shared BRAM buffer ──
    logic [BUF_ADDR_W-1:0]      bram_rd_addr;
    logic [AXI_DATA_W-1:0]      bram_rd_data;

    // =====================================================================
    // Clock and Reset
    // =====================================================================
    initial clk = 0;
    always #(CLK_PERIOD / 2) clk = ~clk;

    // =====================================================================
    // Simulated DRAM (AXI slave model)
    // =====================================================================
    // Simple memory model: 64K entries × 128 bits
    logic [AXI_DATA_W-1:0] sim_dram [0:65535];

    // Fill DRAM with known test patterns
    initial begin
        for (int i = 0; i < 65536; i++)
            sim_dram[i] = '0;

        // Fill source region with recognizable patterns
        // Each beat contains the beat index in the lower 16 bits
        // and an inverted pattern in the upper bits
        for (int i = 0; i < TEST_BEATS; i++) begin
            sim_dram[i] = {
                {7{16'hCAFE}},    // upper 112 bits: recognizable pattern
                16'(i)            // lower 16 bits: beat index
            };
        end
    end

    // ── AXI Read Slave (for MRU) ──
    // Simple FSM with combinational outputs to avoid nonblocking races.
    typedef enum logic [1:0] {
        RD_IDLE,
        RD_SEND
    } rd_state_t;

    rd_state_t rd_state;
    logic [AXI_ADDR_W-1:0] rd_addr_reg;
    logic [7:0]            rd_burst_cnt;
    logic [7:0]            rd_burst_len;
    logic                  rd_active;

    // Sequential: state + registers only
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rd_state     <= RD_IDLE;
            rd_active    <= 1'b0;
            rd_addr_reg  <= '0;
            rd_burst_cnt <= '0;
            rd_burst_len <= '0;
        end else begin
            case (rd_state)
                RD_IDLE: begin
                    rd_active <= 1'b0;
                    if (mru_arvalid && !rd_active) begin
                        rd_addr_reg  <= mru_araddr;
                        rd_burst_len <= mru_arlen;
                        rd_burst_cnt <= '0;
                        rd_active    <= 1'b1;
                        rd_state     <= RD_SEND;
                    end
                end

                RD_SEND: begin
                    if (mru_rready && rd_active) begin
                        if (rd_burst_cnt == rd_burst_len) begin
                            // Last beat consumed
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

    // Combinational outputs — no nonblocking races
    assign mru_arready = (rd_state == RD_IDLE) && !rd_active;
    assign mru_rvalid  = rd_active;
    assign mru_rdata   = sim_dram[rd_addr_reg[19:4]];
    assign mru_rlast   = rd_active && (rd_burst_cnt == rd_burst_len);
    assign mru_rresp   = 2'b00;

    // ── AXI Write Slave (for MWU) ──
    typedef enum logic [1:0] {
        WR_AW_IDLE,
        WR_W_RECV,
        WR_B_SEND
    } wr_state_t;

    wr_state_t wr_state;
    logic [AXI_ADDR_W-1:0] wr_addr_reg;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_state    <= WR_AW_IDLE;
            mwu_awready <= 1'b1;
            mwu_wready  <= 1'b0;
            mwu_bvalid  <= 1'b0;
            mwu_bresp   <= 2'b00;
            wr_addr_reg <= '0;
        end else begin
            case (wr_state)
                WR_AW_IDLE: begin
                    mwu_awready <= 1'b1;
                    mwu_bvalid  <= 1'b0;
                    if (mwu_awvalid && mwu_awready) begin
                        wr_addr_reg <= mwu_awaddr;
                        mwu_awready <= 1'b0;
                        mwu_wready  <= 1'b1;
                        wr_state    <= WR_W_RECV;
                    end
                end

                WR_W_RECV: begin
                    if (mwu_wvalid && mwu_wready) begin
                        // Write data to simulated DRAM
                        sim_dram[wr_addr_reg[19:4]] <= mwu_wdata;
                        wr_addr_reg <= wr_addr_reg + 16;

                        if (mwu_wlast) begin
                            mwu_wready <= 1'b0;
                            mwu_bvalid <= 1'b1;
                            mwu_bresp  <= 2'b00;
                            wr_state   <= WR_B_SEND;
                        end
                    end
                end

                WR_B_SEND: begin
                    if (mwu_bready) begin
                        mwu_bvalid <= 1'b0;
                        wr_state   <= WR_AW_IDLE;
                    end
                end
            endcase
        end
    end

    // =====================================================================
    // DUT Instantiations
    // =====================================================================

    // On-chip BRAM buffer — inline simple dual-port model.
    // The synth-target `bram_dp` uses an array-of-elements port shape, but
    // this TB drives flat 128-bit vectors directly from MRU/MWU. We model a
    // 1W/1R synchronous-read BRAM here (write on Port A, read on Port B).
    logic [AXI_DATA_W-1:0] tb_bram_mem [0:BUF_DEPTH-1];
    logic [AXI_DATA_W-1:0] tb_bram_b_rd;

    always_ff @(posedge clk) begin
        if (mru_buf_wr_en)
            tb_bram_mem[mru_buf_wr_addr[$clog2(BUF_DEPTH)-1:0]] <= mru_buf_wr_data;
        tb_bram_b_rd <= tb_bram_mem[bram_rd_addr[$clog2(BUF_DEPTH)-1:0]];
    end

    assign bram_rd_data = tb_bram_b_rd;

    // MRU reads from sim-DRAM, writes to BRAM
    memory_read_unit #(
        .AXI_DATA_W (AXI_DATA_W),
        .AXI_ADDR_W (AXI_ADDR_W),
        .BUF_ADDR_W (BUF_ADDR_W)
    ) u_mru (
        .clk            (clk),
        .rst_n          (rst_n),
        .start          (mru_start),
        .src_addr       (mru_src_addr),
        .num_beats      (mru_num_beats),
        .buf_base_addr  (mru_buf_base),
        .done           (mru_done),
        .busy           (mru_busy),
        .m_axi_araddr   (mru_araddr),
        .m_axi_arlen    (mru_arlen),
        .m_axi_arsize   (mru_arsize),
        .m_axi_arburst  (mru_arburst),
        .m_axi_arvalid  (mru_arvalid),
        .m_axi_arready  (mru_arready),
        .m_axi_rdata    (mru_rdata),
        .m_axi_rresp    (mru_rresp),
        .m_axi_rvalid   (mru_rvalid),
        .m_axi_rlast    (mru_rlast),
        .m_axi_rready   (mru_rready),
        .buf_wr_en      (mru_buf_wr_en),
        .buf_wr_addr    (mru_buf_wr_addr),
        .buf_wr_data    (mru_buf_wr_data),
        .err_rresp      ()
    );

    // MWU reads from BRAM, writes to sim-DRAM
    memory_write_unit #(
        .AXI_DATA_W (AXI_DATA_W),
        .AXI_ADDR_W (AXI_ADDR_W),
        .BUF_ADDR_W (BUF_ADDR_W)
    ) u_mwu (
        .clk            (clk),
        .rst_n          (rst_n),
        .start          (mwu_start),
        .dst_addr       (mwu_dst_addr),
        .num_beats      (mwu_num_beats),
        .buf_base_addr  (mwu_buf_base),
        .done           (mwu_done),
        .busy           (mwu_busy),
        .m_axi_awaddr   (mwu_awaddr),
        .m_axi_awlen    (mwu_awlen),
        .m_axi_awsize   (mwu_awsize),
        .m_axi_awburst  (mwu_awburst),
        .m_axi_awvalid  (mwu_awvalid),
        .m_axi_awready  (mwu_awready),
        .m_axi_wdata    (mwu_wdata),
        .m_axi_wstrb    (mwu_wstrb),
        .m_axi_wvalid   (mwu_wvalid),
        .m_axi_wlast    (mwu_wlast),
        .m_axi_wready   (mwu_wready),
        .m_axi_bresp    (mwu_bresp),
        .m_axi_bvalid   (mwu_bvalid),
        .m_axi_bready   (mwu_bready),
        .buf_rd_addr    (mwu_buf_rd_addr),
        .buf_rd_data    (mwu_buf_rd_data),
        .err_bresp      ()
    );

    // BRAM read port mux: during MWU operation, MWU drives rd_addr
    assign bram_rd_addr  = mwu_buf_rd_addr;
    assign mwu_buf_rd_data = bram_rd_data;

    // =====================================================================
    // Test Sequence
    // =====================================================================
    int errors;

    initial begin
        // Initialize
        rst_n          = 0;
        mru_start      = 0;
        mru_src_addr   = '0;
        mru_num_beats  = '0;
        mru_buf_base   = '0;
        mwu_start      = 0;
        mwu_dst_addr   = '0;
        mwu_num_beats  = '0;
        mwu_buf_base   = '0;
        errors         = 0;

        // Reset
        repeat(5) @(posedge clk);
        rst_n = 1;
        repeat(2) @(posedge clk);

        // ═══════════════════════════════════════════════════════════
        // TEST 1: MRU reads from DRAM → BRAM
        // ═══════════════════════════════════════════════════════════
        $display("\n=== TEST 1: MRU Read (DRAM → BRAM) ===");
        $display("    Reading %0d beats from DRAM addr 0x%08h", TEST_BEATS, SRC_ADDR);

        @(posedge clk);
        mru_src_addr  = SRC_ADDR;
        mru_num_beats = TEST_BEATS;
        mru_buf_base  = 0;
        mru_start     = 1;
        @(posedge clk);
        mru_start = 0;

        // Wait for completion
        wait(mru_done);
        @(posedge clk);
        $display("    MRU done. Verifying BRAM contents...");

        // Verify BRAM contents match source DRAM
        for (int i = 0; i < TEST_BEATS; i++) begin
            // Read from BRAM (takes 1 cycle)
            @(posedge clk);
            // We can check directly against the BRAM memory array
            if (tb_bram_mem[i] !== sim_dram[i]) begin
                $display("    ERROR: BRAM[%0d] = 0x%032h, expected 0x%032h",
                         i, tb_bram_mem[i], sim_dram[i]);
                errors++;
                if (errors > 10) begin
                    $display("    Too many errors, stopping...");
                    break;
                end
            end
        end

        if (errors == 0)
            $display("    PASS: All %0d BRAM entries match DRAM source.", TEST_BEATS);
        else
            $display("    FAIL: %0d mismatches found.", errors);

        // ═══════════════════════════════════════════════════════════
        // TEST 2: MWU writes from BRAM → DRAM (different address)
        // ═══════════════════════════════════════════════════════════
        errors = 0;
        $display("\n=== TEST 2: MWU Write (BRAM → DRAM) ===");
        $display("    Writing %0d beats to DRAM addr 0x%08h", TEST_BEATS, DST_ADDR);

        @(posedge clk);
        mwu_dst_addr  = DST_ADDR;
        mwu_num_beats = TEST_BEATS;
        mwu_buf_base  = 0;
        mwu_start     = 1;
        @(posedge clk);
        mwu_start = 0;

        // Wait for completion
        wait(mwu_done);
        @(posedge clk);
        $display("    MWU done. Verifying DRAM contents...");

        // Verify destination DRAM matches source DRAM
        for (int i = 0; i < TEST_BEATS; i++) begin
            automatic int dst_idx = (DST_ADDR / 16) + i;
            if (sim_dram[dst_idx] !== sim_dram[i]) begin
                $display("    ERROR: DRAM[0x%04h] = 0x%032h, expected 0x%032h",
                         dst_idx, sim_dram[dst_idx], sim_dram[i]);
                errors++;
                if (errors > 10) begin
                    $display("    Too many errors, stopping...");
                    break;
                end
            end
        end

        if (errors == 0)
            $display("    PASS: All %0d DRAM entries match source.", TEST_BEATS);
        else
            $display("    FAIL: %0d mismatches found.", errors);

        // ═══════════════════════════════════════════════════════════
        // TEST 3: Small transfer (edge case)
        // ═══════════════════════════════════════════════════════════
        errors = 0;
        $display("\n=== TEST 3: Small Transfer (1 beat) ===");

        // Write a unique pattern to DRAM[500]
        sim_dram[500] = 128'hDEADBEEF_DEADBEEF_DEADBEEF_DEADBEEF;

        @(posedge clk);
        mru_src_addr  = 32'(500 * 16);  // byte address
        mru_num_beats = 1;
        mru_buf_base  = 1000;           // write to BRAM addr 1000
        mru_start     = 1;
        @(posedge clk);
        mru_start = 0;

        wait(mru_done);
        @(posedge clk);

        if (tb_bram_mem[1000] === 128'hDEADBEEF_DEADBEEF_DEADBEEF_DEADBEEF)
            $display("    PASS: Single beat transfer correct.");
        else begin
            $display("    FAIL: BRAM[1000] = 0x%032h", tb_bram_mem[1000]);
            errors++;
        end

        // ═══════════════════════════════════════════════════════════
        // Summary
        // ═══════════════════════════════════════════════════════════
        $display("\n========================================");
        if (errors == 0)
            $display("  ALL TESTS PASSED");
        else
            $display("  SOME TESTS FAILED (%0d errors)", errors);
        $display("========================================\n");

        #100;
        $finish;
    end

    // Timeout watchdog
    initial begin
        #1_000_000;
        $display("ERROR: Simulation timeout!");
        $finish;
    end

endmodule
