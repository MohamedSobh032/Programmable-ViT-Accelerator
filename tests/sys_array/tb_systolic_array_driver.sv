`timescale 1ns/1ps

module tb_systolic_array_driver;

    // ----------------------------------------------------------------
    // Parameters
    // ----------------------------------------------------------------
    localparam int ROW        = 3;
    localparam int COL        = 3;
    localparam int DATA_WIDTH = 16;
    localparam int ACC_WIDTH  = 40;
    localparam int M_MAX      = 6;
    localparam int N_MAX      = 6;
    localparam int K_MAX      = 6;
    localparam int DIM_WIDTH  = 16;

    // ----------------------------------------------------------------
    // DUT signals
    // ----------------------------------------------------------------
    logic                                    clk;
    logic                                    rst_n;
    logic                                    start_mul;
    logic [DIM_WIDTH-1:0]                    M_size;
    logic [DIM_WIDTH-1:0]                    N_size;
    logic [DIM_WIDTH-1:0]                    K_size;

    logic signed [DATA_WIDTH-1:0]            a_data [M_MAX][K_MAX];
    logic signed [DATA_WIDTH-1:0]            b_data [K_MAX][N_MAX];

    logic signed [ACC_WIDTH-1:0]             result [M_MAX][N_MAX];
    logic                                    result_valid;
    logic                                    busy;

    // ----------------------------------------------------------------
    // Expected result (max-sized so it works for all test cases)
    // ----------------------------------------------------------------
    logic signed [ACC_WIDTH-1:0]             expected [M_MAX][N_MAX];

    // ----------------------------------------------------------------
    // DUT instantiation
    // ----------------------------------------------------------------
    systolic_array_driver #(
        .ROW       (ROW),
        .COL       (COL),
        .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH (ACC_WIDTH),
        .M_MAX     (M_MAX),
        .N_MAX     (N_MAX),
        .K_MAX     (K_MAX),
        .DIM_WIDTH (DIM_WIDTH)
    ) dut (
        .clk         (clk),
        .rst_n       (rst_n),
        .start_mul   (start_mul),
        .M_size      (M_size),
        .N_size      (N_size),
        .K_size      (K_size),
        .a_data      (a_data),
        .b_data      (b_data),
        .result      (result),
        .result_valid(result_valid),
        .busy        (busy)
    );

    // ----------------------------------------------------------------
    // Clock generation: 10 ns period
    // ----------------------------------------------------------------
    always #5 clk = ~clk;

    // ----------------------------------------------------------------
    // Task: run one multiply, print inputs/outputs, check result
    // ----------------------------------------------------------------
    task automatic run_test(
        input int cur_M,
        input int cur_K,
        input int cur_N
    );
        int timeout, errors;

        // -- Set runtime dimensions --
        M_size = DIM_WIDTH'(cur_M);
        N_size = DIM_WIDTH'(cur_N);
        K_size = DIM_WIDTH'(cur_K);

        // -- Compute expected C = A * B --
        for (int r = 0; r < cur_M; r++)
            for (int c = 0; c < cur_N; c++) begin
                expected[r][c] = '0;
                for (int kk = 0; kk < cur_K; kk++)
                    expected[r][c] = expected[r][c]
                                   + ACC_WIDTH'(a_data[r][kk])
                                   * ACC_WIDTH'(b_data[kk][c]);
            end

        // -- Print input matrices --
        $display("==============================================");
        $display("  TEST: A[%0d x %0d]  *  B[%0d x %0d]", cur_M, cur_K, cur_K, cur_N);
        $display("  Array size: %0d x %0d  (tiling: M=%0d K=%0d N=%0d tiles)",
                 ROW, COL,
                 (cur_M + ROW - 1) / ROW,
                 (cur_K + COL - 1) / COL,
                 (cur_N + COL - 1) / COL);
        $display("==============================================");

        $display("\n--- Matrix A (%0dx%0d) ---", cur_M, cur_K);
        for (int r = 0; r < cur_M; r++) begin
            $write("  Row %0d: ", r);
            for (int c = 0; c < cur_K; c++)
                $write("%4d ", a_data[r][c]);
            $write("\n");
        end

        $display("\n--- Matrix B (%0dx%0d) ---", cur_K, cur_N);
        for (int r = 0; r < cur_K; r++) begin
            $write("  Row %0d: ", r);
            for (int c = 0; c < cur_N; c++)
                $write("%4d ", b_data[r][c]);
            $write("\n");
        end

        $display("\n--- Expected C = A * B (%0dx%0d) ---", cur_M, cur_N);
        for (int r = 0; r < cur_M; r++) begin
            $write("  Row %0d: ", r);
            for (int c = 0; c < cur_N; c++)
                $write("%6d ", expected[r][c]);
            $write("\n");
        end

        // -- Kick off multiplication --
        @(posedge clk);
        start_mul <= 1'b1;
        @(posedge clk);
        start_mul <= 1'b0;

        // -- Wait for result_valid (with timeout) --
        timeout = 1000;
        while (!result_valid && timeout > 0) begin
            @(posedge clk);
            timeout = timeout - 1;
        end
        if (timeout == 0) begin
            $display("\nERROR: Timed out waiting for result_valid!");
            $finish;
        end

        // -- Print result --
        $display("\n--- DUT Result (%0dx%0d) ---", cur_M, cur_N);
        for (int r = 0; r < cur_M; r++) begin
            $write("  Row %0d: ", r);
            for (int c = 0; c < cur_N; c++)
                $write("%6d ", result[r][c]);
            $write("\n");
        end

        // -- Check result --
        errors = 0;
        for (int r = 0; r < cur_M; r++)
            for (int c = 0; c < cur_N; c++)
                if (result[r][c] !== expected[r][c]) begin
                    $display("MISMATCH at [%0d][%0d]: got %0d, expected %0d",
                             r, c, result[r][c], expected[r][c]);
                    errors = errors + 1;
                end

        if (errors == 0)
            $display("\n*** PASS: All %0d output elements match! ***", cur_M * cur_N);
        else
            $display("\n*** FAIL: %0d mismatches ***", errors);

        $display("");
    endtask

    // ----------------------------------------------------------------
    // Stimulus
    // ----------------------------------------------------------------
    initial begin
        // -- Defaults --
        clk       = 1'b0;
        rst_n     = 1'b0;
        start_mul = 1'b0;
        M_size    = '0;
        N_size    = '0;
        K_size    = '0;

        // -- Zero out full arrays --
        for (int r = 0; r < M_MAX; r++)
            for (int c = 0; c < K_MAX; c++)
                a_data[r][c] = '0;

        for (int r = 0; r < K_MAX; r++)
            for (int c = 0; c < N_MAX; c++)
                b_data[r][c] = '0;

        // -- Fill A matrix (6x6), shared by both tests --
        // A = [ [ 1,  2,  3,  4,  5,  6],
        //       [ 7,  8,  9, 10, 11, 12],
        //       [13, 14, 15, 16, 17, 18],
        //       [19, 20, 21, 22, 23, 24],
        //       [25, 26, 27, 28, 29, 30],
        //       [31, 32, 33, 34, 35, 36] ]
        for (int r = 0; r < 6; r++)
            for (int c = 0; c < 6; c++)
                a_data[r][c] = DATA_WIDTH'(r * 6 + c + 1);

        // -- Release reset --
        repeat (2) @(posedge clk);
        rst_n <= 1'b1;
        @(posedge clk);

        // ============================================================
        // TEST 1: 6x6 * 6x1  (K-tiling: 2 tiles, N fits in 1 tile)
        // ============================================================

        // -- Fill B matrix (6x1) --
        for (int r = 0; r < K_MAX; r++)
            for (int c = 0; c < N_MAX; c++)
                b_data[r][c] = '0;

        for (int r = 0; r < 6; r++)
            b_data[r][0] = DATA_WIDTH'(r + 1);

        run_test(6, 6, 1);

        // Small gap between tests
        repeat (5) @(posedge clk);

        // ============================================================
        // TEST 2: 6x6 * 6x4  (K-tiling: 2 tiles, N-tiling: 2 tiles)
        // ============================================================

        // -- Fill B matrix (6x4) --
        // B = [ [ 1,  2,  3,  4],
        //       [ 5,  6,  7,  8],
        //       [ 9, 10, 11, 12],
        //       [13, 14, 15, 16],
        //       [17, 18, 19, 20],
        //       [21, 22, 23, 24] ]
        for (int r = 0; r < K_MAX; r++)
            for (int c = 0; c < N_MAX; c++)
                b_data[r][c] = '0;

        for (int r = 0; r < 6; r++)
            for (int c = 0; c < 4; c++)
                b_data[r][c] = DATA_WIDTH'(r * 4 + c + 1);

        run_test(6, 6, 4);

        // ============================================================
        $display("==============================================");
        $display("  All tests complete");
        $display("==============================================");
        $finish;
    end

endmodule
