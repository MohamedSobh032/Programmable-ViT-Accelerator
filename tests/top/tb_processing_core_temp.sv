`timescale 1ns/1ps

// =============================================================================
// tb_processing_core_temp — Iteration 5
// -----------------------------------------------------------------------------
// Adds sa_output_buffer validation:
//   After every processing run, the TB reads back the full result matrix from
//   the DUT's sa_output_buffer (u_sa_ob) using its combinational read port and
//   compares against expected_mem.
//
// The always_ff capture of twa_res_data is removed; all assertions now use
// the authoritative data stored in the BRAM.
//
// Two-way adder modes tested (unchanged):
//   2'b00 — passthrough
//   2'b01 — SA + bias
//   2'b10 — SA + residual_1  (FMIB Port B)
//   2'b11 — SA + bias + residual_2 (activation_input[0:SA_DIM-1])
// =============================================================================

module tb_processing_core_temp;

    localparam int SA_DIM      = 3;
    localparam int DATA_WIDTH  = 8;
    localparam int ACC_WIDTH   = 32;
    localparam int DIM_WIDTH   = 16;

    localparam int M_MAX       = 9;
    localparam int K_MAX       = 9;   // K_MAX == SA_DIM*SA_DIM intentional
    localparam int N_MAX       = 9;

    // FMIB layout: same single ROW_STRIDE for both Port A and Port B reads.
    localparam int FMIB_ROW_STRIDE = SA_DIM;         // 3
    // FMIB_DEPTH must cover:
    //   Port A preload  max phys = (M_MAX-SA_DIM)*SA_DIM + (K_MAX-1) = 6*3+8 = 26
    //   Port B reads    max phys = (M_MAX-1)*SA_DIM + (N_MAX-SA_DIM) = 8*3+6 = 30
    localparam int FMIB_DEPTH      = 64;

    localparam int WT_ROW_STRIDE   = N_MAX;               // 9 (full N row)
    localparam int WT_DEPTH        = K_MAX * WT_ROW_STRIDE; // 81

    localparam int FMIB_ADDR_W = (FMIB_DEPTH <= 1) ? 1 : $clog2(FMIB_DEPTH);
    localparam int WT_ADDR_W   = (WT_DEPTH   <= 1) ? 1 : $clog2(WT_DEPTH);

    // SA Output Buffer — OB_ROW_STRIDE == N_MAX so each result row occupies
    // N_MAX slots; OB_DEPTH covers the full M_MAX × N_MAX result matrix.
    localparam int OB_ROW_STRIDE = N_MAX;                  // 9
    localparam int OB_DEPTH      = M_MAX * OB_ROW_STRIDE;  // 81
    localparam int OB_ADDR_W     = $clog2(OB_DEPTH);       // 7

    // ---- DUT I/O ----
    logic                                clk;
    logic                                rst_n;

    logic                                ctrl_sa_start;
    logic [DIM_WIDTH-1:0]                ctrl_sa_m;
    logic [DIM_WIDTH-1:0]                ctrl_sa_n;
    logic [DIM_WIDTH-1:0]                ctrl_sa_k;
    logic [1:0]                          ctrl_si_mode;
    logic [1:0]                          ctrl_twa_mode;

    logic [FMIB_ADDR_W-1:0]              agu_fmib_base;
    logic [WT_ADDR_W-1:0]                agu_wt_base;
    logic [FMIB_ADDR_W-1:0]              agu_fmib_resid_base;

    logic                                fmib_wr_en;
    logic [FMIB_ADDR_W-1:0]              fmib_wr_base_addr;
    logic [FMIB_ADDR_W-1:0]              fmib_wr_row_addr;
    logic [FMIB_ADDR_W-1:0]              fmib_wr_col_addr;
    logic signed [DATA_WIDTH-1:0]        fmib_wr_data [SA_DIM];

    logic                                wt_wr_en;
    logic [WT_ADDR_W-1:0]                wt_wr_base_addr;
    logic [WT_ADDR_W-1:0]                wt_wr_row_addr;
    logic [WT_ADDR_W-1:0]                wt_wr_col_addr;
    logic signed [DATA_WIDTH-1:0]        wt_wr_data [SA_DIM];

    // activation_input[0:SA_DIM-1]   → residual_2 inside the DUT
    // activation_input[SA_DIM:SA_DIM*2-1] → systolic input selector
    logic signed [DATA_WIDTH-1:0]        activation_input [SA_DIM*2];
    logic signed [DATA_WIDTH-1:0]        bias_in          [SA_DIM];

    logic                                sa_busy;
    logic                                sa_res_valid;
    logic                                sa_res_last;
    logic signed [ACC_WIDTH-1:0]         twa_res_data [SA_DIM];

    // ---- SA Output Buffer read port (iter-5) ----
    logic [OB_ADDR_W-1:0]                ob_rd_base_addr;
    logic [OB_ADDR_W-1:0]                ob_rd_row_addr;
    logic [OB_ADDR_W-1:0]                ob_rd_col_addr;
    logic signed [ACC_WIDTH-1:0]         ob_rd_data [SA_DIM];

    // ---- TB reference data ----
    logic signed [DATA_WIDTH-1:0]        a_matrix    [M_MAX][K_MAX];
    logic signed [DATA_WIDTH-1:0]        b_matrix    [K_MAX][N_MAX];
    logic signed [DATA_WIDTH-1:0]        res2_matrix [M_MAX][N_MAX]; // for mode 11
    logic signed [DATA_WIDTH-1:0]        bias_vec    [N_MAX];
    logic signed [ACC_WIDTH-1:0]         result_mem   [M_MAX][N_MAX];
    logic signed [ACC_WIDTH-1:0]         expected_mem [M_MAX][N_MAX];

    int                                  cycle_count;
    int                                  start_cycle;

    // -----------------------------------------------------------------------
    // DUT
    // -----------------------------------------------------------------------
    processing_core_temp #(
        .SA_DIM          (SA_DIM),
        .DATA_WIDTH      (DATA_WIDTH),
        .ACC_WIDTH       (ACC_WIDTH),
        .DIM_WIDTH       (DIM_WIDTH),
        .FMIB_DEPTH      (FMIB_DEPTH),
        .WT_DEPTH        (WT_DEPTH),
        .OB_DEPTH        (OB_DEPTH),
        .FMIB_ADDR_W     (FMIB_ADDR_W),
        .WT_ADDR_W       (WT_ADDR_W),
        .OB_ADDR_W       (OB_ADDR_W),
        .FMIB_ROW_STRIDE (FMIB_ROW_STRIDE),
        .WT_ROW_STRIDE   (WT_ROW_STRIDE),
        .OB_ROW_STRIDE   (OB_ROW_STRIDE)
    ) dut (
        .clk                  (clk),
        .rst_n                (rst_n),
        .ctrl_sa_start        (ctrl_sa_start),
        .ctrl_sa_m            (ctrl_sa_m),
        .ctrl_sa_n            (ctrl_sa_n),
        .ctrl_sa_k            (ctrl_sa_k),
        .ctrl_si_mode         (ctrl_si_mode),
        .ctrl_twa_mode        (ctrl_twa_mode),
        .agu_fmib_base        (agu_fmib_base),
        .agu_wt_base          (agu_wt_base),
        .agu_fmib_resid_base  (agu_fmib_resid_base),
        .fmib_wr_en           (fmib_wr_en),
        .fmib_wr_base_addr    (fmib_wr_base_addr),
        .fmib_wr_row_addr     (fmib_wr_row_addr),
        .fmib_wr_col_addr     (fmib_wr_col_addr),
        .fmib_wr_data         (fmib_wr_data),
        .wt_wr_en             (wt_wr_en),
        .wt_wr_base_addr      (wt_wr_base_addr),
        .wt_wr_row_addr       (wt_wr_row_addr),
        .wt_wr_col_addr       (wt_wr_col_addr),
        .wt_wr_data           (wt_wr_data),
        .activation_input     (activation_input),
        .bias_in              (bias_in),
        .sa_busy              (sa_busy),
        .sa_res_valid         (sa_res_valid),
        .sa_res_last          (sa_res_last),
        .twa_res_data         (twa_res_data),
        .ob_rd_base_addr      (ob_rd_base_addr),
        .ob_rd_row_addr       (ob_rd_row_addr),
        .ob_rd_col_addr       (ob_rd_col_addr),
        .ob_rd_data           (ob_rd_data)
    );

    // -----------------------------------------------------------------------
    // Clock + cycle counter
    // -----------------------------------------------------------------------
    always #5 clk = ~clk;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) cycle_count <= 0;
        else        cycle_count <= cycle_count + 1;
    end

    // -----------------------------------------------------------------------
    // Mock AGU: drive bias_in and activation_input[0:SA_DIM-1] (= residual_2)
    // combinationally from SA result coordinates.
    // sa_res_row/col_addr are now internal DUT signals; accessed via hierarchy.
    // activation_input[SA_DIM:SA_DIM*2-1] is unused (SI mode is always 00).
    // -----------------------------------------------------------------------
    always_comb begin
        for (int c = 0; c < SA_DIM; c++) begin
            automatic int col_idx = int'(dut.sa_res_col_addr) + c;
            if (sa_res_valid &&
                int'(dut.sa_res_row_addr) < M_MAX &&
                col_idx < N_MAX) begin
                bias_in[c]          = bias_vec[col_idx];
                activation_input[c] = res2_matrix[dut.sa_res_row_addr][col_idx];
            end else begin
                bias_in[c]          = '0;
                activation_input[c] = '0;
            end
        end
        for (int c = SA_DIM; c < SA_DIM*2; c++)
            activation_input[c] = '0;
    end

    // -----------------------------------------------------------------------
    // read_ob: read the sa_output_buffer back into result_mem.
    // The BRAM read is combinational so no clock is required; a #1 step lets
    // the combinational path settle before sampling ob_rd_data.
    // Call this AFTER waiting one extra clock past sa_res_last so all BRAM
    // writes from the last valid beat have committed.
    // -----------------------------------------------------------------------
    task automatic read_ob(input int cur_m, input int cur_n);
        for (int r = 0; r < cur_m; r++) begin
            for (int cb = 0; cb < cur_n; cb += SA_DIM) begin
                ob_rd_base_addr = '0;
                ob_rd_row_addr  = OB_ADDR_W'(r);
                ob_rd_col_addr  = OB_ADDR_W'(cb);
                #1;
                for (int c = 0; c < SA_DIM; c++) begin
                    if ((cb + c) < cur_n)
                        result_mem[r][cb + c] = ob_rd_data[c];
                end
            end
        end
        ob_rd_base_addr = '0;
        ob_rd_row_addr  = '0;
        ob_rd_col_addr  = '0;
    endtask

    // -----------------------------------------------------------------------
    // FMIB preload (Port A) — column-major per M-tile.
    //   phys = base + mo * ROW_STRIDE + k  =  0 + mo * SA_DIM + k
    //   data[r] = a_matrix[mo+r][k]
    // -----------------------------------------------------------------------
    task automatic preload_fmib(input int cur_m, input int cur_k);
        // Zero-fill the entire FMIB first so stale Port-B residual reads from
        // a previous (larger) test do not corrupt this test's mode-10 result.
        fmib_wr_base_addr = '0;
        fmib_wr_row_addr  = '0;
        for (int r = 0; r < SA_DIM; r++) fmib_wr_data[r] = '0;
        @(posedge clk);
        for (int p = 0; p < FMIB_DEPTH; p++) begin
            fmib_wr_en       = 1'b1;
            fmib_wr_col_addr = FMIB_ADDR_W'(p);
            @(posedge clk);
        end
        fmib_wr_en        = 1'b0;
        fmib_wr_col_addr  = '0;

        for (int mo = 0; mo < cur_m; mo += SA_DIM) begin
            for (int k = 0; k < cur_k; k++) begin
                fmib_wr_en        = 1'b1;
                fmib_wr_base_addr = '0;
                fmib_wr_row_addr  = FMIB_ADDR_W'(mo);
                fmib_wr_col_addr  = FMIB_ADDR_W'(k);
                for (int r = 0; r < SA_DIM; r++)
                    fmib_wr_data[r] = ((mo + r) < cur_m) ? a_matrix[mo + r][k] : '0;
                @(posedge clk);
            end
        end

        fmib_wr_en        = 1'b0;
        fmib_wr_base_addr = '0;
        fmib_wr_row_addr  = '0;
        fmib_wr_col_addr  = '0;
        for (int r = 0; r < SA_DIM; r++) fmib_wr_data[r] = '0;
    endtask

    // -----------------------------------------------------------------------
    // WT preload — row-major, ROW_STRIDE = N_MAX.
    // -----------------------------------------------------------------------
    task automatic preload_wt(input int cur_k, input int cur_n);
        wt_wr_en        = 1'b0;
        wt_wr_base_addr = '0;
        wt_wr_row_addr  = '0;
        wt_wr_col_addr  = '0;
        for (int c = 0; c < SA_DIM; c++) wt_wr_data[c] = '0;

        @(posedge clk);
        for (int k = 0; k < cur_k; k++) begin
            for (int n_off = 0; n_off < cur_n; n_off += SA_DIM) begin
                wt_wr_en        = 1'b1;
                wt_wr_base_addr = '0;
                wt_wr_row_addr  = WT_ADDR_W'(k);
                wt_wr_col_addr  = WT_ADDR_W'(n_off);
                for (int c = 0; c < SA_DIM; c++)
                    wt_wr_data[c] = ((n_off + c) < cur_n) ? b_matrix[k][n_off + c] : '0;
                @(posedge clk);
            end
        end

        wt_wr_en        = 1'b0;
        wt_wr_base_addr = '0;
        wt_wr_row_addr  = '0;
        wt_wr_col_addr  = '0;
        for (int c = 0; c < SA_DIM; c++) wt_wr_data[c] = '0;
    endtask

    // -----------------------------------------------------------------------
    // run_test: executes one test with the given dimensions and TWA mode.
    //
    // Mode-10 residual-1 expected derivation (agu_fmib_resid_base = 0,
    //   ROW_STRIDE = SA_DIM = 3, K_MAX = SA_DIM^2 = 9):
    //
    //   Q = sa_res_row_addr * SA_DIM + sa_res_col_addr
    //     = r * 3 + c_base
    //
    //   Preload wrote: phys = mo * SA_DIM + k  →  data[j] = a_matrix[mo+j][k]
    //   Inverse:  tile = Q / (SA_DIM^2),  mo = tile * SA_DIM,  k = Q % (SA_DIM^2)
    //   Valid when k < cur_k and (mo+j) < cur_m.
    // -----------------------------------------------------------------------
    task automatic run_test(
        input int         cur_m,
        input int         cur_k,
        input int         cur_n,
        input logic [1:0] twa_mode
    );
        int    timeout, errors, elapsed;
        string mode_str;

        ctrl_sa_m            = DIM_WIDTH'(cur_m);
        ctrl_sa_k            = DIM_WIDTH'(cur_k);
        ctrl_sa_n            = DIM_WIDTH'(cur_n);
        ctrl_si_mode         = 2'b00;
        ctrl_twa_mode        = twa_mode;
        agu_fmib_base        = '0;
        agu_wt_base          = '0;
        agu_fmib_resid_base  = '0;  // Port B reads from same region as Port A

        case (twa_mode)
            2'b00: mode_str = "PASSTHROUGH";
            2'b01: mode_str = "+BIAS";
            2'b10: mode_str = "+RESIDUAL_1 (FMIB Port B)";
            2'b11: mode_str = "+BIAS+RESIDUAL_2 (activation_input[0:SA_DIM-1])";
        endcase

        // ---- Compute expected SA result ----
        for (int r = 0; r < M_MAX; r++)
            for (int c = 0; c < N_MAX; c++)
                expected_mem[r][c] = '0;

        for (int r = 0; r < cur_m; r++)
            for (int c = 0; c < cur_n; c++)
                for (int kk = 0; kk < cur_k; kk++)
                    expected_mem[r][c] = expected_mem[r][c]
                                       + ACC_WIDTH'(a_matrix[r][kk]) * ACC_WIDTH'(b_matrix[kk][c]);

        // ---- Preload buffers (FMIB Port A + WT) ----
        preload_fmib(cur_m, cur_k);
        preload_wt  (cur_k, cur_n);

        // ---- Add mode-dependent residual/bias to expected ----
        case (twa_mode)

            // mode 01: + bias_vec[c]
            2'b01: begin
                for (int r = 0; r < cur_m; r++)
                    for (int c = 0; c < cur_n; c++)
                        expected_mem[r][c] = expected_mem[r][c] + ACC_WIDTH'(bias_vec[c]);
            end

            // mode 10: + FMIB Port B read
            // Q = r*SA_DIM + c_base, tile = Q/(SA_DIM^2), mo = tile*SA_DIM,
            // k = Q%(SA_DIM^2).  fmib_resid[j] = a_matrix[mo+j][k] if valid.
            2'b10: begin
                for (int r = 0; r < cur_m; r++) begin
                    for (int cb = 0; cb < cur_n; cb += SA_DIM) begin
                        automatic int Q    = r * SA_DIM + cb;
                        automatic int tile = Q / (SA_DIM * SA_DIM);
                        automatic int mo   = tile * SA_DIM;
                        automatic int k    = Q % (SA_DIM * SA_DIM);
                        for (int j = 0; j < SA_DIM && (cb + j) < cur_n; j++) begin
                            if (k < cur_k && (mo + j) < cur_m)
                                expected_mem[r][cb + j] =
                                    expected_mem[r][cb + j] + ACC_WIDTH'(a_matrix[mo + j][k]);
                        end
                    end
                end
            end

            // mode 11: + bias_vec[c] + res2_matrix[r][c]
            2'b11: begin
                for (int r = 0; r < cur_m; r++)
                    for (int c = 0; c < cur_n; c++)
                        expected_mem[r][c] = expected_mem[r][c]
                                           + ACC_WIDTH'(bias_vec[c])
                                           + ACC_WIDTH'(res2_matrix[r][c]);
            end

            default: ; // mode 00: no addition
        endcase

        $display("==============================================");
        $display("  TEST: A[%0d x %0d] * B[%0d x %0d]  TWA=%s",
                 cur_m, cur_k, cur_k, cur_n, mode_str);
        $display("==============================================");

        // ---- Start SA ----
        @(posedge clk);
        ctrl_sa_start <= 1'b1;
        start_cycle = cycle_count;
        @(posedge clk);
        ctrl_sa_start <= 1'b0;

        timeout = 4000;
        while (!sa_res_last && timeout > 0) begin
            @(posedge clk);
            timeout = timeout - 1;
        end

        if (timeout == 0) begin
            $display("ERROR: Timeout waiting for sa_res_last.");
            $finish;
        end

        // One extra clock so the last BRAM write (clocked on the sa_res_last
        // edge) completes before we attempt a combinational read-back.
        @(posedge clk);
        elapsed = cycle_count - start_cycle;
        $display("  Completed in %0d cycles", elapsed);

        // ---- Read back results from sa_output_buffer ----
        read_ob(cur_m, cur_n);

        // ---- Print DUT result ----
        $display("--- DUT Result (%0d x %0d) ---", cur_m, cur_n);
        for (int r = 0; r < cur_m; r++) begin
            $write("  Row %0d: ", r);
            for (int c = 0; c < cur_n; c++) $write("%6d ", result_mem[r][c]);
            $write("\n");
        end

        $display("--- Expected (%0d x %0d) ---", cur_m, cur_n);
        for (int r = 0; r < cur_m; r++) begin
            $write("  Row %0d: ", r);
            for (int c = 0; c < cur_n; c++) $write("%6d ", expected_mem[r][c]);
            $write("\n");
        end

        // ---- Check ----
        errors = 0;
        for (int r = 0; r < cur_m; r++)
            for (int c = 0; c < cur_n; c++)
                if (result_mem[r][c] !== expected_mem[r][c]) begin
                    $display("  MISMATCH [%0d][%0d]: got=%0d  exp=%0d",
                             r, c, result_mem[r][c], expected_mem[r][c]);
                    errors = errors + 1;
                end

        if (errors == 0)
            $display("*** PASS: %s on %0dx%0dx%0d (%0d elements) ***\n",
                     mode_str, cur_m, cur_k, cur_n, cur_m * cur_n);
        else begin
            $display("*** FAIL: %0d mismatches ***\n", errors);
            $finish;
        end
    endtask

    // -----------------------------------------------------------------------
    // Main stimulus
    // -----------------------------------------------------------------------
    initial begin
        clk           = 1'b0;
        rst_n         = 1'b0;
        ctrl_sa_start = 1'b0;
        ctrl_sa_m     = '0;
        ctrl_sa_n     = '0;
        ctrl_sa_k     = '0;
        ctrl_si_mode  = 2'b00;
        ctrl_twa_mode = 2'b00;

        agu_fmib_base       = '0;
        agu_wt_base         = '0;
        agu_fmib_resid_base = '0;

        fmib_wr_en        = 1'b0;
        fmib_wr_base_addr = '0;
        fmib_wr_row_addr  = '0;
        fmib_wr_col_addr  = '0;
        wt_wr_en          = 1'b0;
        wt_wr_base_addr   = '0;
        wt_wr_row_addr    = '0;
        wt_wr_col_addr    = '0;

        ob_rd_base_addr   = '0;
        ob_rd_row_addr    = '0;
        ob_rd_col_addr    = '0;
        for (int r = 0; r < SA_DIM; r++) begin
            fmib_wr_data[r] = '0;
            wt_wr_data[r]   = '0;
        end

        // Reference matrices
        for (int r = 0; r < M_MAX; r++)
            for (int c = 0; c < K_MAX; c++)
                a_matrix[r][c] = DATA_WIDTH'((r * K_MAX) + c + 1);

        for (int r = 0; r < K_MAX; r++)
            for (int c = 0; c < N_MAX; c++)
                b_matrix[r][c] = DATA_WIDTH'((r + 1) * (c + 2));

        for (int r = 0; r < M_MAX; r++)
            for (int c = 0; c < N_MAX; c++)
                res2_matrix[r][c] = DATA_WIDTH'((r * 2) + c + 3);

        for (int c = 0; c < N_MAX; c++)
            bias_vec[c] = DATA_WIDTH'(c - 4);   // signed mix

        repeat (2) @(posedge clk);
        rst_n <= 1'b1;
        @(posedge clk);

        // Passthrough — sanity baseline.
        run_test(3, 3, 3, 2'b00);
        repeat (5) @(posedge clk);

        // +bias.
        run_test(6, 6, 4, 2'b01);
        repeat (5) @(posedge clk);

        // +residual_1 from FMIB Port B (same data as SA input, no extra write).
        run_test(9, 9, 9, 2'b10);
        repeat (5) @(posedge clk);

        // +bias + residual_2 from activation_input[0:SA_DIM-1].
        run_test(6, 6, 4, 2'b11);
        repeat (5) @(posedge clk);

        // Small residual_1 case (K=3, N=3, SA_DIM tiles = 1×1×1).
        run_test(3, 3, 3, 2'b10);

        $display("All processing_core_temp iteration-5 tests passed.");
        $finish;
    end
endmodule
