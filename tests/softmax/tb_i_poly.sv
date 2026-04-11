// =============================================================================
// Testbench : tb_i_poly
// Description : Verifies the i_poly module against a software reference model.
//
//   Polynomial under test:  f(x) = 2*(x + 3)^2 + 5
//       a = 2,  b = 3,  c = 5
//
//   Quantization parameters chosen for easy mental arithmetic:
//       S    = 1   (scale factor, so q == x numerically)
//
//   Pre-computed integer coefficients (as the host would calculate offline):
//       QB   = floor(b / S)       = floor(3 / 1) = 3
//       QC   = floor(c / (a*S^2)) = floor(5 / 2) = 2
//       SOUT = floor(a * S^2)     = floor(2 * 1) = 2
//
//   For each test vector x, the module computes:
//       qout = (q + QB)^2 + QC = (x+3)^2 + 2
//       result ≈ qout * SOUT   = 2*((x+3)^2 + 2) = 2*(x+3)^2 + 4
//
//   Note: The approximation error here is 1 (c=5 vs quantized 4) because QC
//   truncates. This is expected integer-quantization behaviour and is checked.
//
// Test strategy:
//   1. Directed tests: hand-crafted inputs with known exact answers.
//   2. Exhaustive sweep: all 8-bit signed inputs (-128 to 127).
//   3. Reset test: assert rst_n mid-stream, confirm outputs clear.
// =============================================================================

`timescale 1ns/1ps

module tb_i_poly;

    // -------------------------------------------------------------------------
    // Parameters  -- must match the DUT instantiation below
    // -------------------------------------------------------------------------
    localparam integer DATA_W  = 8;
    localparam integer COEFF_W = 16;
    localparam integer OUT_W   = 32;

    // Polynomial: 2*(x+3)^2 + 5  with S=1
    localparam signed [COEFF_W-1:0] QB   = 16'sd3;
    localparam signed [COEFF_W-1:0] QC   = 16'sd2;   // floor(5/2) = 2
    localparam        [COEFF_W-1:0] SOUT = 16'd2;

    // -------------------------------------------------------------------------
    // Clock & DUT signals
    // -------------------------------------------------------------------------
    reg                      clk;
    reg                      rst_n;
    reg                      valid_i;
    reg  signed [DATA_W-1:0] q_in;

    wire signed [OUT_W-1:0]  qout;
    wire        [COEFF_W-1:0] sout;
    wire                      valid_o;

    // -------------------------------------------------------------------------
    // Clock generation: 10 ns period (100 MHz)
    // -------------------------------------------------------------------------
    initial clk = 0;
    always #5 clk = ~clk;

    // -------------------------------------------------------------------------
    // DUT instantiation
    // -------------------------------------------------------------------------
    i_poly #(
        .DATA_W  (DATA_W ),
        .COEFF_W (COEFF_W),
        .OUT_W   (OUT_W  ),
        .QB      (QB     ),
        .QC      (QC     ),
        .SOUT    (SOUT   )
    ) dut (
        .clk     (clk    ),
        .rst_n   (rst_n  ),
        .valid_i (valid_i),
        .q_in    (q_in   ),
        .qout    (qout   ),
        .sout    (sout   ),
        .valid_o (valid_o)
    );

    // -------------------------------------------------------------------------
    // Reference model  (pure integer, mirrors the algorithm exactly)
    //   qout_ref = (q + QB)^2 + QC
    //   The full approximate result is qout_ref * SOUT
    // -------------------------------------------------------------------------
    function automatic signed [OUT_W-1:0] ref_qout;
        input signed [DATA_W-1:0] q;
        reg signed [COEFF_W-1:0]  s;
        reg signed [2*COEFF_W-1:0] sq;
        begin
            s  = {{(COEFF_W-DATA_W){q[DATA_W-1]}}, q} + QB;
            sq = s * s;
            ref_qout = sq + {{COEFF_W{QC[COEFF_W-1]}}, QC};
        end
    endfunction

    // -------------------------------------------------------------------------
    // Task: apply one input and check the output
    // -------------------------------------------------------------------------
    integer pass_count;
    integer fail_count;

    task apply_and_check;
        input signed [DATA_W-1:0] x;
        reg   signed [OUT_W-1:0]  expected;
        begin
            expected = ref_qout(x);

            // Drive input
            @(negedge clk);
            q_in    = x;
            valid_i = 1;

            @(posedge clk); #1;   // output appears here

            if (!valid_o) begin
                $display("FAIL [x=%0d] valid_o not asserted", x);
                fail_count = fail_count + 1;
            end else if (qout !== expected) begin
                $display("FAIL [x=%0d] qout=%0d  expected=%0d", x, qout, expected);
                fail_count = fail_count + 1;
            end else begin
                pass_count = pass_count + 1;
                // Uncomment the line below for verbose passing output:
                // $display("PASS [x=%0d] qout=%0d", x, qout);
            end

            // Clear input
            valid_i = 0;
        end
    endtask

    // -------------------------------------------------------------------------
    // Main test sequence
    // -------------------------------------------------------------------------
    integer i;
    reg signed [DATA_W-1:0] x_sweep;

    initial begin
        // Initialise
        rst_n   = 0;
        valid_i = 0;
        q_in    = 0;
        pass_count = 0;
        fail_count = 0;

        // ---- Reset sequence ------------------------------------------------
        repeat(3) @(posedge clk);
        rst_n = 1;
        @(posedge clk);

        $display("=== SOUT constant check ===");
        if (sout !== SOUT)
            $display("FAIL sout=%0d, expected %0d", sout, SOUT);
        else
            $display("PASS sout=%0d", sout);

        // ---- Directed tests ------------------------------------------------
        $display("\n=== Directed tests (2*(x+3)^2 + ~5) ===");
        apply_and_check( 8'sd0  );   // f(0)  = 2*(3)^2+5  = 23, approx 22
        apply_and_check( 8'sd1  );   // f(1)  = 2*(4)^2+5  = 37, approx 36
        apply_and_check(-8'sd3  );   // f(-3) = 2*(0)^2+5  =  5, approx  4
        apply_and_check( 8'sd10 );   // f(10) = 2*(13)^2+5 = 343,approx342
        apply_and_check(-8'sd10 );   // f(-10)= 2*(-7)^2+5 = 103,approx102
        apply_and_check( 8'sd127);   // max positive input
        apply_and_check(-8'sd128);   // most-negative input

        // ---- Exhaustive sweep over all signed 8-bit values -----------------
        $display("\n=== Exhaustive sweep [-128 .. 127] ===");
        for (i = -128; i <= 127; i = i + 1) begin
            x_sweep = i;
            apply_and_check(x_sweep);
        end

        // ---- Reset-in-flight test ------------------------------------------
        $display("\n=== Reset-in-flight test ===");
        @(negedge clk);
        q_in    = 8'sd5;
        valid_i = 1;
        @(posedge clk); #1;
        rst_n   = 0;           // assert reset while data is in-flight
        valid_i = 0;
        @(posedge clk); #1;
        if (qout !== 0 || valid_o !== 0)
            $display("FAIL reset: qout=%0d valid_o=%0b (expected 0/0)", qout, valid_o);
        else
            $display("PASS reset cleared outputs correctly");
        rst_n = 1;

        // ---- Summary -------------------------------------------------------
        $display("\n=== Test Summary ===");
        $display("PASSED: %0d   FAILED: %0d", pass_count, fail_count);
        if (fail_count == 0)
            $display("ALL TESTS PASSED");
        else
            $display("*** SOME TESTS FAILED ***");

        $finish;
    end

    // -------------------------------------------------------------------------
    // Timeout watchdog — abort if simulation hangs
    // -------------------------------------------------------------------------
    initial begin
        #500000;
        $display("TIMEOUT - simulation did not finish");
        $finish;
    end

endmodule
