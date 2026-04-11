// =============================================================================
// Testbench : tb_i_exp
//
// Verifies i_exp.v — integer-only exponential approximation.
//
// ── Fixed-point convention ────────────────────────────────────────────────────
//
//   S         = 2^(-8)  = 1/256     (FRAC_BITS = 8)
//   q_in      : signed 16-bit;  real value  x = q_in × S
//   SOUT_HW   = 23495  (Q0.32);  real scale  Sout = SOUT_HW / 2^32
//   Reconstructed real value:  approx = qout × SOUT_HW / 2^32
//
// ── Python derivation of constants (re-run to retarget S) ────────────────────
//
//   import math
//   S = 1/256; a,b,c = 0.3585, 1.353, 0.344
//   QLN2    = math.floor(math.log(2) / S)       # → 177
//   QB      = math.floor(b / S)                  # → 346
//   QC      = math.floor(c / (a * S**2))         # → 62885
//   SOUT_HW = round(a * S**2 * 2**32)            # → 23495
//
// ── How to simulate ──────────────────────────────────────────────────────────
//
//   iverilog -g2012 -o sim tb_i_exp.v i_exp.v && vvp sim
//
// ── Test plan ─────────────────────────────────────────────────────────────────
//
//   Phase 1  Directed tests (7 hand-picked x values)
//            – prints a real-valued error table for human inspection
//            – drives the DUT and checks bit-exact match with reference model
//   Phase 2  Reset-in-flight: assert rst_n mid-computation, confirm outputs clear
//   Phase 3  Sweep: x ∈ {−8.0, −7.9, …, 0.0} step 0.1  (81 values)
//   Phase 4  Back-to-back throughput: 8 consecutive valid inputs, no bubbles
//
//   A continuous always-block checker performs bit-exact DUT-vs-reference
//   comparison on every cycle where valid_o is high.  All four phases benefit.
//
// ── Expected results ──────────────────────────────────────────────────────────
//
//   All four phases should print "PASS" with zero FAIL lines.
//   The directed-test table will show real-valued errors < 1.5 % for x ≥ −5.
// =============================================================================

`timescale 1ns/1ps

module tb_i_exp;

    // ── Parameters — must match the DUT ──────────────────────────────────────
    localparam integer DATA_W    = 16;
    localparam integer OUT_W     = 32;
    localparam integer SOUT_W    = 32;
    localparam integer FRAC_BITS = 8;   // S = 1/256

    localparam signed [DATA_W-1:0] QLN2    = 16'sd177;
    localparam signed [DATA_W-1:0] QB      = 16'sd346;
    localparam        [OUT_W-1:0]  QC      = 32'd62885;
    localparam        [SOUT_W-1:0] SOUT_HW = 32'd23495;  // Q0.32

    // POLY_W = 2*(DATA_W+1) = 34; needed in the ref function
    localparam integer SUM_W  = DATA_W + 1;    // 17
    localparam integer POLY_W = 2 * SUM_W;     // 34

    // Pipeline depth of i_exp
    localparam integer PIPE = 3;

    // ── DUT signals ──────────────────────────────────────────────────────────
    reg                      clk, rst_n, valid_i;
    reg  signed [DATA_W-1:0] q_in;
    wire signed [OUT_W-1:0]  qout;
    wire        [SOUT_W-1:0] sout;
    wire                     valid_o;

    // ── Clock: 10 ns ─────────────────────────────────────────────────────────
    initial clk = 0;
    always  #5 clk = ~clk;

    // ── DUT instantiation ────────────────────────────────────────────────────
    i_exp #(
        .DATA_W  (DATA_W  ), .OUT_W  (OUT_W  ), .SOUT_W  (SOUT_W  ),
        .FRAC_BITS(FRAC_BITS),
        .QLN2    (QLN2    ), .QB     (QB     ), .QC      (QC      ),
        .SOUT_HW (SOUT_HW )
    ) dut (
        .clk    (clk    ), .rst_n  (rst_n  ),
        .valid_i(valid_i), .q_in   (q_in   ),
        .qout   (qout   ), .sout   (sout   ), .valid_o (valid_o)
    );

    // =========================================================================
    // Integer reference model
    // Exactly mirrors the Verilog pipeline so we get bit-identical results.
    // =========================================================================
    function automatic signed [OUT_W-1:0] ref_qout;
        input signed [DATA_W-1:0] q;
        reg        [DATA_W-1:0] neg_q;
        reg        [DATA_W-1:0] z;
        reg signed [DATA_W-1:0] qp;
        reg signed [SUM_W-1:0]  sum;
        reg        [POLY_W-1:0] sq, qL, shifted;
        begin
            // Stage 1
            neg_q = (~q) + 1'b1;
            z     = neg_q / QLN2;
            qp    = q + $signed(z) * QLN2;
            // Stage 2
            sum   = $signed(qp) + $signed({{(SUM_W-DATA_W){1'b0}}, QB});
            sq    = sum * sum;
            qL    = sq  + {{(POLY_W-OUT_W){1'b0}}, QC};
            // Stage 3
            shifted = (z >= POLY_W[DATA_W-1:0]) ? {POLY_W{1'b0}} : (qL >> z);
            ref_qout = $signed(shifted[OUT_W-1:0]);
        end
    endfunction

    // =========================================================================
    // Pass/fail counters
    // =========================================================================
    integer pass_cnt, fail_cnt;

    // =========================================================================
    // Reference shift register — tracks what the DUT should output PIPE
    // cycles after each input.
    // =========================================================================
    reg signed [OUT_W-1:0] ref_pipe [0:PIPE-1];
    reg                     val_pipe [0:PIPE-1];
    integer k;

    always @(posedge clk) begin : pipe_shift
        for (k = PIPE-1; k > 0; k = k-1) begin
            ref_pipe[k] <= ref_pipe[k-1];
            val_pipe[k] <= val_pipe[k-1];
        end
        ref_pipe[0] <= ref_qout(q_in);
        val_pipe[0] <= valid_i;
    end

    // =========================================================================
    // Continuous bit-exact checker
    // On every cycle where valid_o is high, compare DUT output against the
    // reference that was captured PIPE cycles earlier.
    // =========================================================================
    always @(posedge clk) begin : checker
        if (rst_n && valid_o) begin
            if (qout !== ref_pipe[PIPE-1]) begin
                $display("[CONT-CHECK FAIL] t=%0t  qout=%0d  ref=%0d",
                         $time, qout, ref_pipe[PIPE-1]);
                fail_cnt = fail_cnt + 1;
            end
        end
    end

    // =========================================================================
    // Task: drive one q_in, wait for output, check via pipe reference
    // =========================================================================
    task drive_and_check;
        input signed [DATA_W-1:0] q;
        input [8*12-1:0]          label;   // up to 12-char ASCII tag
        begin
            @(negedge clk);
            q_in    = q;
            valid_i = 1;
            @(posedge clk); #1;
            valid_i = 0;
            // Output emerges PIPE cycles after the input cycle's rising edge.
            // We already consumed 1 cycle above, so wait PIPE-1 more.
            repeat(PIPE-1) @(posedge clk); #1;
            if (!valid_o) begin
                $display("FAIL [%s q=%0d] valid_o not asserted", label, q);
                fail_cnt = fail_cnt + 1;
            end else if (qout !== ref_pipe[PIPE-1]) begin
                $display("FAIL [%s q=%0d] qout=%0d  ref=%0d",
                         label, q, qout, ref_pipe[PIPE-1]);
                fail_cnt = fail_cnt + 1;
            end else begin
                pass_cnt = pass_cnt + 1;
            end
        end
    endtask

    // =========================================================================
    // Main test sequence
    // =========================================================================
    integer i;

    initial begin
        // ── Initialise ───────────────────────────────────────────────────────
        rst_n   = 0;
        valid_i = 0;
        q_in    = 0;
        pass_cnt = 0;  fail_cnt = 0;
        for (i = 0; i < PIPE; i = i+1) begin
            ref_pipe[i] = 0;
            val_pipe[i] = 0;
        end

        // ── Reset sequence ───────────────────────────────────────────────────
        repeat(4) @(posedge clk);
        rst_n = 1;
        @(posedge clk);

        // ── Constant sout check ──────────────────────────────────────────────
        $display("=== sout constant check ===");
        if (sout !== SOUT_HW)
            $display("FAIL  sout=%0d  expected %0d", sout, SOUT_HW);
        else
            $display("PASS  sout = %0d  (Q0.32 → %.3e real)", sout,
                     $itor(SOUT_HW) / 4294967296.0);

        // =====================================================================
        // Phase 1 — Directed tests with real-value error table
        //
        //   Reconstructed real value:  approx = qout × SOUT_HW / 2^32
        //   We use $itor() for the display; the checker still does integer match.
        // =====================================================================
        $display("\n=== Phase 1: Directed tests ===");
        $display("%-10s │ %6s │ %8s │ %12s │ %12s │ %8s",
                 "x", "q", "qout_ref", "approx", "exp(x)", "err%");
        $display("%s", {75{"-"}});

        begin : dir_print
            reg signed [OUT_W-1:0] rq;
            real approx_r, exp_r, err_r;
            // (exp values pre-computed; Verilog has no math.exp)
            // x=0.000 exp=1.000000
            rq=ref_qout(16'sd0);
            approx_r=$itor(rq)*$itor(SOUT_HW)/4294967296.0; exp_r=1.000000;
            err_r=(approx_r-exp_r)/exp_r*100.0;
            $display("%-10s │ %6d │ %8d │ %12.6f │ %12.6f │ %7.3f%%",
                     "x= 0.000",16'sd0,rq,approx_r,exp_r,err_r);

            // x=-0.500 exp=0.606531
            rq=ref_qout(-16'sd128);
            approx_r=$itor(rq)*$itor(SOUT_HW)/4294967296.0; exp_r=0.606531;
            err_r=(approx_r-exp_r)/exp_r*100.0;
            $display("%-10s │ %6d │ %8d │ %12.6f │ %12.6f │ %7.3f%%",
                     "x=-0.500",-16'sd128,rq,approx_r,exp_r,err_r);

            // x=-1.000 exp=0.367879
            rq=ref_qout(-16'sd256);
            approx_r=$itor(rq)*$itor(SOUT_HW)/4294967296.0; exp_r=0.367879;
            err_r=(approx_r-exp_r)/exp_r*100.0;
            $display("%-10s │ %6d │ %8d │ %12.6f │ %12.6f │ %7.3f%%",
                     "x=-1.000",-16'sd256,rq,approx_r,exp_r,err_r);

            // x=-2.000 exp=0.135335
            rq=ref_qout(-16'sd512);
            approx_r=$itor(rq)*$itor(SOUT_HW)/4294967296.0; exp_r=0.135335;
            err_r=(approx_r-exp_r)/exp_r*100.0;
            $display("%-10s │ %6d │ %8d │ %12.6f │ %12.6f │ %7.3f%%",
                     "x=-2.000",-16'sd512,rq,approx_r,exp_r,err_r);

            // x=-3.000 exp=0.049787
            rq=ref_qout(-16'sd768);
            approx_r=$itor(rq)*$itor(SOUT_HW)/4294967296.0; exp_r=0.049787;
            err_r=(approx_r-exp_r)/exp_r*100.0;
            $display("%-10s │ %6d │ %8d │ %12.6f │ %12.6f │ %7.3f%%",
                     "x=-3.000",-16'sd768,rq,approx_r,exp_r,err_r);

            // x=-5.000 exp=0.006738
            rq=ref_qout(-16'sd1280);
            approx_r=$itor(rq)*$itor(SOUT_HW)/4294967296.0; exp_r=0.006738;
            err_r=(approx_r-exp_r)/exp_r*100.0;
            $display("%-10s │ %6d │ %8d │ %12.6f │ %12.6f │ %7.3f%%",
                     "x=-5.000",-16'sd1280,rq,approx_r,exp_r,err_r);

            // x=-8.000 exp=0.000335
            rq=ref_qout(-16'sd2048);
            approx_r=$itor(rq)*$itor(SOUT_HW)/4294967296.0; exp_r=0.000335;
            err_r=(approx_r-exp_r)/exp_r*100.0;
            $display("%-10s │ %6d │ %8d │ %12.6f │ %12.6f │ %7.3f%%",
                     "x=-8.000",-16'sd2048,rq,approx_r,exp_r,err_r);
        end

        // Now drive same inputs through the DUT and check bit-exact match
        drive_and_check( 16'sd0,    "x= 0.000");
        drive_and_check(-16'sd128,  "x=-0.500");
        drive_and_check(-16'sd256,  "x=-1.000");
        drive_and_check(-16'sd512,  "x=-2.000");
        drive_and_check(-16'sd768,  "x=-3.000");
        drive_and_check(-16'sd1280, "x=-5.000");
        drive_and_check(-16'sd2048, "x=-8.000");
        $display("Phase 1 complete  (PASS=%0d  FAIL=%0d)", pass_cnt, fail_cnt);

        // =====================================================================
        // Phase 2 — Reset-in-flight
        // =====================================================================
        $display("\n=== Phase 2: Reset-in-flight ===");
        @(negedge clk);
        q_in    = -16'sd300;
        valid_i = 1;
        @(posedge clk); #1;
        rst_n   = 0;           // assert reset while data is mid-pipeline
        valid_i = 0;
        repeat(3) @(posedge clk); #1;
        if (qout !== 0 || valid_o !== 0)
            $display("FAIL  qout=%0d  valid_o=%b  (expected 0/0)", qout, valid_o);
        else
            $display("PASS  reset drains pipeline: qout=0, valid_o=0");
        rst_n = 1;
        repeat(2) @(posedge clk);

        // =====================================================================
        // Phase 3 — Sweep x ∈ [−8.0 .. 0.0], step ≈ 0.1 (step q by 26)
        // =====================================================================
        $display("\n=== Phase 3: Sweep x ∈ [-8.0 .. 0.0] step ~0.1 ===");
        begin : sweep
            integer q_step;
            integer p3_pass, p3_fail;
            p3_pass = pass_cnt; p3_fail = fail_cnt;
            for (q_step = -2048; q_step <= 0; q_step = q_step + 26)
                drive_and_check($signed(q_step[DATA_W-1:0]), "sweep");
            $display("Phase 3 complete  (%0d new PASS, %0d new FAIL)",
                     pass_cnt-p3_pass, fail_cnt-p3_fail);
        end

        // =====================================================================
        // Phase 4 — Back-to-back: 8 consecutive valid inputs (full pipeline)
        // =====================================================================
        $display("\n=== Phase 4: Back-to-back throughput (8 samples) ===");
        begin : bkbk
            reg signed [DATA_W-1:0] ins [0:7];
            integer idx;
            ins[0] = -16'sd50;   ins[1] = -16'sd100; ins[2] = -16'sd200;
            ins[3] = -16'sd400;  ins[4] = -16'sd600; ins[5] = -16'sd800;
            ins[6] = -16'sd1000; ins[7] = -16'sd1200;

            // Drive all 8 inputs with no bubbles
            for (idx = 0; idx < 8; idx = idx+1) begin
                @(negedge clk);
                q_in    = ins[idx];
                valid_i = 1;
            end
            @(negedge clk);
            valid_i = 0;

            // Wait for last output to emerge
            repeat(PIPE+1) @(posedge clk); #1;
            // The continuous checker already counted any mismatches above.
            $display("Phase 4 complete  (continuous checker monitored all outputs)");
        end

        // ── Final summary ────────────────────────────────────────────────────
        repeat(2) @(posedge clk);
        $display("\n=========================================");
        $display("  TOTAL PASSED : %0d", pass_cnt);
        $display("  TOTAL FAILED : %0d", fail_cnt);
        if (fail_cnt == 0)
            $display("  *** ALL TESTS PASSED ***");
        else
            $display("  *** FAILURES DETECTED — see FAIL lines above ***");
        $display("=========================================");
        $finish;
    end

    // ── Watchdog ─────────────────────────────────────────────────────────────
    initial begin
        #2_000_000;
        $display("TIMEOUT — simulation hung");
        $finish;
    end

endmodule
