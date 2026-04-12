// =============================================================================
// Testbench : tb_i_gelu
//
// Verifies i_gelu.sv — I-BERT integer-only GELU approximation.
//
// ── Fixed-point convention ────────────────────────────────────────────────────
//
//   The GELU module takes INT32 input (SA accumulator) and outputs INT8.
//   All quantization constants are runtime inputs from the Control Unit.
//
//   For this test: S_acc = 2^-10 = 1/1024  (realistic for Swin-T K=96)
//
//   Config constants derivation:
//     a = 0.2888,  b = -1.769,  T = 6.0,  S = 1/1024
//     q_scale = floor(1.702 * 256 / S) = floor(1.702 * 256 * 1024) = 447283
//       but q_scale is 16-bit, so we need a different approach.
//     Actually: we want q_scaled = q_in * 1.702 in a canonical scale.
//       Let S_canonical = 1/256. Then:
//       q_scale_factor = S_acc / S_canonical = (1/1024)/(1/256) = 0.25
//       q_scale = floor(1.702 * 256 * q_scale_factor) = floor(1.702*64) = 108
//     q_b = floor(b / S_canonical) = floor(-1.769 * 256) = -453
//     q_upper = floor(T / S_canonical) = floor(6.0 * 256) = 1536
//     q_lower = floor(-T / S_canonical) = floor(-6.0 * 256) = -1536
//     out_shift = 0  (S_acc is already small enough for direct INT8 mapping)
//       Actually, out_shift = floor(log2(max_gelu / 127))
//       For K=96: max_acc ~ 1548384, max_gelu ~ 1548384
//       out_shift = ceil(log2(1548384/127)) = ceil(13.6) = 14
//
// ── Test plan ────────────────────────────────────────────────────────────────
//
//   1. Directed tests with known GELU values
//   2. Sweep test
//   3. Back-to-back throughput
//   4. GELU properties check: GELU(0)=0, GELU(x)~x for large x, GELU(x)~0 for large -x
//
// =============================================================================

`timescale 1ns/1ps

module tb_i_gelu;

    // ── Parameters ──────────────────────────────────────────────────────────
    localparam integer DATA_W = 32;
    localparam integer OUT_W  = 8;
    localparam integer PIPE   = 4;  // i_gelu pipeline depth

    // ── DUT signals ─────────────────────────────────────────────────────────
    reg                      clk, rst_n;
    reg                      valid_i;
    reg  signed [DATA_W-1:0] q_in;

    // Runtime config
    reg  signed [15:0]       q_scale;
    reg  signed [15:0]       q_b;
    reg  signed [15:0]       q_upper;
    reg  signed [15:0]       q_lower;
    reg  [7:0]               out_shift;

    wire signed [OUT_W-1:0]  q_out;
    wire                     valid_o;

    // ── Clock ───────────────────────────────────────────────────────────────
    initial clk = 0;
    always #5 clk = ~clk;

    // ── DUT ─────────────────────────────────────────────────────────────────
    i_gelu #(
        .DATA_W (DATA_W),
        .OUT_W  (OUT_W)
    ) dut (
        .clk       (clk),
        .rst_n     (rst_n),
        .q_scale   (q_scale),
        .q_b       (q_b),
        .q_upper   (q_upper),
        .q_lower   (q_lower),
        .out_shift (out_shift),
        .valid_i   (valid_i),
        .q_in      (q_in),
        .q_out     (q_out),
        .valid_o   (valid_o)
    );

    // ── Pass/fail counters ──────────────────────────────────────────────────
    integer pass_cnt, fail_cnt;

    // ── Reference pipeline for tracking ─────────────────────────────────────
    reg signed [DATA_W-1:0] input_pipe [0:PIPE-1];
    reg                     valid_pipe [0:PIPE-1];
    integer k;

    always @(posedge clk) begin
        for (k = PIPE-1; k > 0; k = k-1) begin
            input_pipe[k] <= input_pipe[k-1];
            valid_pipe[k] <= valid_pipe[k-1];
        end
        input_pipe[0] <= q_in;
        valid_pipe[0] <= valid_i;
    end

    // ── Output monitor ──────────────────────────────────────────────────────
    always @(posedge clk) begin
        if (rst_n && valid_o) begin
            $display("  t=%0t | q_in=%0d | q_out=%0d",
                     $time, input_pipe[PIPE-1], q_out);
        end
    end

    // ── Drive task ──────────────────────────────────────────────────────────
    task drive_one;
        input signed [DATA_W-1:0] q;
        begin
            @(negedge clk);
            q_in    = q;
            valid_i = 1;
            @(posedge clk); #1;
            valid_i = 0;
            repeat(PIPE-1) @(posedge clk); #1;
        end
    endtask

    // ── Check GELU properties ───────────────────────────────────────────────
    task check_gelu;
        input signed [DATA_W-1:0] q;
        input signed [OUT_W-1:0]  expected;
        input [8*16-1:0]          label;
        begin
            drive_one(q);
            if (!valid_o) begin
                $display("FAIL [%s] valid_o not asserted for q_in=%0d", label, q);
                fail_cnt = fail_cnt + 1;
            end else if (q_out !== expected) begin
                $display("FAIL [%s] q_in=%0d: q_out=%0d, expected=%0d",
                         label, q, q_out, expected);
                fail_cnt = fail_cnt + 1;
            end else begin
                $display("PASS [%s] q_in=%0d: q_out=%0d", label, q, q_out);
                pass_cnt = pass_cnt + 1;
            end
        end
    endtask

    // ── Main test ───────────────────────────────────────────────────────────
    integer i;
    reg signed [OUT_W-1:0] captured;

    initial begin
        // Init
        rst_n   = 0;
        valid_i = 0;
        q_in    = 0;
        pass_cnt = 0;
        fail_cnt = 0;
        for (i = 0; i < PIPE; i = i+1) begin
            input_pipe[i] = 0;
            valid_pipe[i] = 0;
        end

        // Config: for S_acc = 1/1024
        q_scale  = 16'sd108;     // floor(1.702 * 64)
        q_b      = -16'sd453;    // floor(-1.769 * 256)
        q_upper  = 16'sd1536;    // floor(6.0 * 256)
        q_lower  = -16'sd1536;   // floor(-6.0 * 256)
        out_shift = 8'd14;       // for K=96 accumulator range

        // Reset
        repeat(4) @(posedge clk);
        rst_n = 1;
        @(posedge clk);

        // =================================================================
        // Phase 1: GELU properties
        // =================================================================
        $display("\n=== Phase 1: GELU Property Tests ===");

        // GELU(0) = 0
        check_gelu(32'sd0, 8'sd0, "GELU(0)=0");

        // GELU(very negative) = 0  (e.g., q_in = -100000)
        check_gelu(-32'sd100000, 8'sd0, "GELU(-100k)=0");

        // GELU(very positive) > 0  (e.g., q_in = 100000)
        // GELU(x) ~ x for large positive x
        // q_out should be ~ 100000 >> 14 = ~6
        drive_one(32'sd100000);
        if (valid_o && q_out > 0) begin
            $display("PASS [GELU(100k)>0] q_out=%0d (expected ~6)", q_out);
            pass_cnt = pass_cnt + 1;
        end else begin
            $display("FAIL [GELU(100k)>0] q_out=%0d", q_out);
            fail_cnt = fail_cnt + 1;
        end

        // GELU is monotonic: GELU(a) < GELU(b) when a < b
        $display("\n=== Phase 2: Monotonicity Check ===");
        begin : mono
            reg signed [OUT_W-1:0] prev_out;
            integer mono_pass, mono_fail;
            mono_pass = 0;
            mono_fail = 0;

            // First value
            drive_one(-32'sd50000);
            prev_out = q_out;

            // Sweep increasing values
            for (i = -40000; i <= 200000; i = i + 10000) begin
                drive_one($signed(i));
                if (q_out < prev_out) begin
                    $display("MONO FAIL: q_in=%0d -> q_out=%0d, prev=%0d",
                             i, q_out, prev_out);
                    mono_fail = mono_fail + 1;
                end else begin
                    mono_pass = mono_pass + 1;
                end
                prev_out = q_out;
            end
            $display("Monotonicity: %0d pass, %0d fail", mono_pass, mono_fail);
            pass_cnt = pass_cnt + mono_pass;
            fail_cnt = fail_cnt + mono_fail;
        end

        // =================================================================
        // Phase 3: Sweep with output dump
        // =================================================================
        $display("\n=== Phase 3: Full Sweep (q_in from -200000 to 200000) ===");
        $display("  %10s | %6s", "q_in", "q_out");
        $display("  %s", {20{"-"}});
        for (i = -200000; i <= 200000; i = i + 10000) begin
            drive_one($signed(i));
            // output printed by monitor
        end

        // =================================================================
        // Phase 4: Back-to-back throughput
        // =================================================================
        $display("\n=== Phase 4: Back-to-back (16 consecutive inputs) ===");
        for (i = 0; i < 16; i = i + 1) begin
            @(negedge clk);
            q_in    = 32'sd10000 * (i - 8);  // -80000 to +70000
            valid_i = 1;
        end
        @(negedge clk);
        valid_i = 0;
        repeat(PIPE+2) @(posedge clk); #1;
        $display("Phase 4 complete.");

        // =================================================================
        // Summary
        // =================================================================
        repeat(4) @(posedge clk);
        $display("\n=========================================");
        $display("  TOTAL PASSED : %0d", pass_cnt);
        $display("  TOTAL FAILED : %0d", fail_cnt);
        if (fail_cnt == 0)
            $display("  *** ALL TESTS PASSED ***");
        else
            $display("  *** FAILURES DETECTED ***");
        $display("=========================================");
        $finish;
    end

    // Watchdog
    initial begin
        #5_000_000;
        $display("TIMEOUT");
        $finish;
    end

endmodule
