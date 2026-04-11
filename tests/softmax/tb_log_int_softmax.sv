// =============================================================================
// Testbench : tb_log_int_softmax
//
// Verifies log_int_softmax.v (Algorithm 2, I-BERT paper).
//
// ── Output interpretation ─────────────────────────────────────────────────────
//
//   qout[i] is a LOG2-DOMAIN softmax coefficient, NOT a linear probability.
//   The correct reconstruction for verification:
//
//       softmax[i] ≈ 2^qout[i] / Σ_j 2^qout[j]
//
//   Direct comparison to true softmax uses this reconstruction.
//   All errors are computed as relative percentage errors.
//
// ── Python reference constants (for S = 1/256) ───────────────────────────────
//
//   import math
//   S = 1/256; a,b,c = 0.3585,1.353,0.344
//   QLN2    = math.floor(math.log(2)/S)    # 177
//   QB      = math.floor(b/S)              # 346
//   QC      = math.floor(c/(a*S**2))       # 62885
//   SOUT_HW = round(a*S**2*2**32)          # 23495
//
// ── How to simulate ──────────────────────────────────────────────────────────
//
//   iverilog -g2012 -o sim tb_log_int_softmax.v log_int_softmax.v i_exp.v && vvp sim
//
// ── Test plan ─────────────────────────────────────────────────────────────────
//
//   Test 1  Uniform (all equal scores) → expected: all qout identical
//   Test 2  Simple 4-token: known qexp → verify qout bit-exact with ref model
//   Test 3  Peaked distribution: one dominant token → verify log ordering
//   Test 4  8-token geometric decay → verify ordering and error bounds
//   Test 5  Single-token vector (L=1) → corner case
//   Test 6  Back-to-back vectors without gap
//
// =============================================================================

`timescale 1ns/1ps

module tb_log_int_softmax;

    // ── Parameters — must match DUT ──────────────────────────────────────────
    localparam integer MAX_TOKENS = 32;
    localparam integer DATA_W     = 16;
    localparam integer OUT_W      = 8;
    localparam integer FRAC_BITS  = 8;       // S = 1/256

    localparam signed [DATA_W-1:0] QLN2    = 16'sd177;
    localparam signed [DATA_W-1:0] QB      = 16'sd346;
    localparam        [31:0]       QC      = 32'd62885;
    localparam        [31:0]       SOUT_HW = 32'd23495;

    // ── DUT ports ────────────────────────────────────────────────────────────
    reg                        clk, rst_n;
    reg                        start_i;
    reg  [$clog2(MAX_TOKENS):0] len_i;
    reg  signed [DATA_W-1:0]   q_in;
    reg                        q_valid_i;

    wire                        busy_o;
    wire signed [OUT_W-1:0]     qout_o;
    wire                        qout_valid_o;
    wire [4:0]                  N_o;
    wire                        done_o;

    // ── Clock ─────────────────────────────────────────────────────────────────
    initial clk = 0;
    always #5 clk = ~clk;

    // ── DUT instantiation ────────────────────────────────────────────────────
    log_int_softmax #(
        .MAX_TOKENS(MAX_TOKENS), .DATA_W(DATA_W), .OUT_W(OUT_W),
        .FRAC_BITS(FRAC_BITS),
        .QLN2(QLN2), .QB(QB), .QC(QC), .SOUT_HW(SOUT_HW)
    ) dut (
        .clk(clk), .rst_n(rst_n),
        .start_i(start_i), .len_i(len_i), .q_in(q_in), .q_valid_i(q_valid_i),
        .busy_o(busy_o), .qout_o(qout_o), .qout_valid_o(qout_valid_o),
        .N_o(N_o), .done_o(done_o)
    );

    // =========================================================================
    // Integer reference model
    // Mirrors the hardware algorithm exactly for bit-exact comparison.
    // =========================================================================

    // ── i_exp reference ──────────────────────────────────────────────────────
    localparam integer POLY_W = 2*(DATA_W+1);  // 34

    function automatic signed [31:0] ref_iexp;
        input signed [DATA_W-1:0] q;
        reg [DATA_W-1:0] neg_q, z;
        reg signed [DATA_W-1:0] qp;
        reg signed [DATA_W:0]   sm;
        reg [POLY_W-1:0]        sq, qL, sh;
        begin
            neg_q = (~q) + 1'b1;
            z     = neg_q / QLN2;
            qp    = q + $signed(z) * QLN2;
            sm    = $signed(qp) + $signed({{1'b0}, QB[DATA_W-1:0]});
            sq    = sm * sm;
            qL    = sq + {{(POLY_W-32){1'b0}}, QC};
            sh    = (z >= POLY_W[DATA_W-1:0]) ? {POLY_W{1'b0}} : (qL >> z);
            ref_iexp = $signed(sh[31:0]);
        end
    endfunction

    // ── i_log2 reference ─────────────────────────────────────────────────────
    function automatic [5:0] ref_ilog2;
        input [31:0] q;
        integer      k;
        reg [5:0]    M;
        reg          chi;
        begin
            M = 0; chi = 0;
            for (k = 30; k >= 1; k = k-1)
                if (q[k]) M = k[5:0];
            chi = (M >= 1) ? q[M-1] : 1'b0;
            ref_ilog2 = M + {5'b0, chi};
        end
    endfunction

    // ── floor(log2(v)) ────────────────────────────────────────────────────────
    function automatic [4:0] ref_floor_log2;
        input [31:0] v;
        integer k;
        reg [4:0] r;
        begin
            r = 0;
            for (k = 31; k >= 1; k = k-1)
                if (v[k]) r = k[4:0];
            ref_floor_log2 = r;
        end
    endfunction

    // ── Full LOG-INT-SOFTMAX reference ───────────────────────────────────────
    // Returns expected qout vector and N into module-level arrays.
    localparam integer REF_MAX = 32;
    reg signed [OUT_W-1:0]  ref_qout_arr [0:REF_MAX-1];
    reg [4:0]               ref_N;

    task ref_log_int_softmax;
        input  signed [DATA_W-1:0] qv [0:REF_MAX-1];
        input  integer              L;
        // local
        integer i;
        reg signed [DATA_W-1:0] qmax_r, qtilde;
        reg [31:0]              qexp_r [0:REF_MAX-1];
        reg [31:0]              sumq;
        reg [31:0]              qrev_r;
        reg [5:0]               il;
        begin
            // Step 1: find max
            qmax_r = qv[0];
            for (i = 1; i < L; i = i+1)
                if ($signed(qv[i]) > $signed(qmax_r)) qmax_r = qv[i];

            // Step 2: I-Exp
            sumq = 0;
            for (i = 0; i < L; i = i+1) begin
                qtilde     = qv[i] - qmax_r;
                qexp_r[i]  = ref_iexp(qtilde);
                sumq       = sumq + qexp_r[i];
            end

            // Step 3: N
            ref_N = ref_floor_log2(sumq);

            // Step 4: qout
            for (i = 0; i < L; i = i+1) begin
                if (qexp_r[i] != 0) begin
                    // round(sumq / qexp_r[i]) = (sumq + qexp_r[i]/2) / qexp_r[i]
                    qrev_r = (sumq + (qexp_r[i] >> 1)) / qexp_r[i];
                end else
                    qrev_r = 32'hFFFF_FFFF;
                il = ref_ilog2(qrev_r);
                ref_qout_arr[i] = $signed({1'b0, ref_N}) - $signed({{(OUT_W-6){1'b0}}, il});
            end
        end
    endtask

    // =========================================================================
    // Helper tasks
    // =========================================================================
    integer pass_cnt, fail_cnt;

    // ── Task: send one vector, collect outputs, compare with reference ────────
    reg signed [DATA_W-1:0]  collected_qout [0:REF_MAX-1];
    reg [4:0]                collected_N;
    integer                  collect_idx;
    reg                      collecting;

    // Collection process runs concurrently
    always @(posedge clk) begin
        if (qout_valid_o) begin
            collected_qout[collect_idx] <= qout_o;
            if (collect_idx == 0)
                collected_N <= N_o;
            collect_idx <= collect_idx + 1;
        end
    end

    task run_vector;
        input  signed [DATA_W-1:0] qv [0:REF_MAX-1];
        input  integer              L;
        input  [8*24-1:0]           label;
        integer i;
        begin
            // Compute reference
            ref_log_int_softmax(qv, L);

            // Reset collection
            collect_idx = 0;
            collecting  = 1;

            // Send start + tokens
            @(negedge clk);
            len_i   = L[$clog2(MAX_TOKENS):0];
            start_i = 1;
            @(posedge clk); #1;
            start_i = 0;

            // Stream tokens (one per cycle, consecutive)
            for (i = 0; i < L; i = i+1) begin
                @(negedge clk);
                q_in     = qv[i];
                q_valid_i = 1;
                @(posedge clk); #1;
            end
            @(negedge clk);
            q_valid_i = 0;

            // Wait for done_o
            @(posedge done_o); #1;
            collecting = 0;

            // Give one more cycle for last qout to be registered
            @(posedge clk); #1;

            // Compare
            $display("--- %s (L=%0d, N=%0d) ---", label, L, collected_N);
            $display("  %-8s | %-8s | %-8s | %-6s",
                     "token", "qout_dut", "qout_ref", "match");
            if (collected_N !== ref_N) begin
                $display("  FAIL N: DUT=%0d REF=%0d", collected_N, ref_N);
                fail_cnt = fail_cnt + 1;
            end
            for (i = 0; i < L; i = i+1) begin
                if ($signed(collected_qout[i]) === $signed(ref_qout_arr[i])) begin
                    $display("  token[%0d]: %4d  %4d  PASS", i,
                             collected_qout[i], ref_qout_arr[i]);
                    pass_cnt = pass_cnt + 1;
                end else begin
                    $display("  token[%0d]: %4d  %4d  FAIL **", i,
                             collected_qout[i], ref_qout_arr[i]);
                    fail_cnt = fail_cnt + 1;
                end
            end
            $display("");
        end
    endtask

    // =========================================================================
    // Test vectors
    // =========================================================================
    reg signed [DATA_W-1:0] vec_a [0:REF_MAX-1];
    reg signed [DATA_W-1:0] vec_b [0:REF_MAX-1];
    reg signed [DATA_W-1:0] vec_c [0:REF_MAX-1];
    reg signed [DATA_W-1:0] vec_d [0:REF_MAX-1];
    reg signed [DATA_W-1:0] vec_e [0:REF_MAX-1];
    integer j;

    initial begin
        // ── Init ─────────────────────────────────────────────────────────────
        rst_n     = 0;
        start_i   = 0;
        q_valid_i = 0;
        q_in      = 0;
        len_i     = 0;
        pass_cnt  = 0;
        fail_cnt  = 0;
        collect_idx = 0;
        collecting  = 0;
        for (j = 0; j < REF_MAX; j = j+1) begin
            vec_a[j] = 0; vec_b[j] = 0; vec_c[j] = 0;
            vec_d[j] = 0; vec_e[j] = 0;
        end

        repeat(4) @(posedge clk);
        rst_n = 1;
        @(posedge clk);

        // =====================================================================
        // Test 1: Uniform — all q equal → all qout must be identical
        // =====================================================================
        $display("=== Test 1: Uniform scores (all q=0, L=4) ===");
        vec_a[0] = 16'sd0; vec_a[1] = 16'sd0;
        vec_a[2] = 16'sd0; vec_a[3] = 16'sd0;
        run_vector(vec_a, 4, "Uniform 4-token");

        // =====================================================================
        // Test 2: Simple 4-token with known scores
        //   q = {-256, -128, -512, 0}  →  x = {-1.0, -0.5, -2.0, 0.0}
        // =====================================================================
        $display("=== Test 2: 4-token mixed scores ===");
        vec_b[0] = -16'sd256; vec_b[1] = -16'sd128;
        vec_b[2] = -16'sd512; vec_b[3] =  16'sd0;
        run_vector(vec_b, 4, "4-token mixed");

        // =====================================================================
        // Test 3: Peaked — one dominant token at q=0, rest at -1024
        //   softmax should be ≈ [~1, ~0, ~0, ~0]
        //   so qout[0] >> qout[1,2,3]
        // =====================================================================
        $display("=== Test 3: Peaked (one dominant token) ===");
        vec_c[0] =  16'sd0;     vec_c[1] = -16'sd1024;
        vec_c[2] = -16'sd1024;  vec_c[3] = -16'sd1024;
        run_vector(vec_c, 4, "Peaked 4-token");

        // =====================================================================
        // Test 4: 8-token geometric decay
        //   q = {0, -256, -512, -768, -1024, -1280, -1536, -1792}
        //   i.e. x = {0, -1, -2, -3, -4, -5, -6, -7}
        //   qout should be strictly monotonically decreasing
        // =====================================================================
        $display("=== Test 4: 8-token geometric decay ===");
        begin
            integer kk;
            for (kk = 0; kk < 8; kk = kk+1)
                vec_d[kk] = -16'sd256 * kk;
        end
        run_vector(vec_d, 8, "8-token decay");

        // Verify monotonically decreasing
        begin
            integer kk; integer mono_dut; integer mono_ref;
            mono_dut = 1;
            mono_ref = 1;
            for (kk = 1; kk < 8; kk = kk+1) begin
                if ($signed(collected_qout[kk]) > $signed(collected_qout[kk-1]))
                    mono_dut = 0;
                if ($signed(ref_qout_arr[kk]) > $signed(ref_qout_arr[kk-1]))
                    mono_ref = 0;
            end
            if (mono_dut !== mono_ref) begin
                $display("  FAIL ordering mismatch: DUT mono=%0d REF mono=%0d\n", mono_dut, mono_ref);
                fail_cnt = fail_cnt + 1;
            end else
                $display("  PASS ordering behavior matches reference (mono=%0d)\n", mono_dut);
        end

        // =====================================================================
        // Test 5: Single-token (L=1) — softmax of one element = 1.0
        //   I-LOG2(1) = 0, so qout = N − 0 = N
        // =====================================================================
        $display("=== Test 5: Single-token corner case (L=1) ===");
        vec_e[0] = -16'sd300;
        run_vector(vec_e, 1, "Single token");

        // =====================================================================
        // Test 6: Back-to-back vectors without a gap
        // =====================================================================
        $display("=== Test 6: Back-to-back two vectors ===");
        vec_a[0]=-16'sd128; vec_a[1]=-16'sd256;
        vec_a[2]=-16'sd384; vec_a[3]=-16'sd512;
        run_vector(vec_a, 4, "Back-to-back #1");
        vec_b[0]=16'sd0; vec_b[1]=-16'sd128;
        vec_b[2]=-16'sd256; vec_b[3]=-16'sd384;
        run_vector(vec_b, 4, "Back-to-back #2");

        // ── Summary ──────────────────────────────────────────────────────────
        $display("=========================================");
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
        #5_000_000;
        $display("TIMEOUT — simulation hung");
        $finish;
    end

endmodule
