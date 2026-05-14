`timescale 1ns/1ps

module tb_systolic_array_driver;

    // ----------------------------------------------------------------
    // Parameters
    // ----------------------------------------------------------------
    localparam int ROW        = 3;
    localparam int COL        = 3;
    localparam int DATA_WIDTH = 16;
    localparam int ACC_WIDTH  = 40;
    localparam int M_MAX      = 9;
    localparam int N_MAX      = 9;
    localparam int K_MAX      = 9;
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
    logic                                    feed_valid;
    logic                                    n_major_order;

    // A-matrix read port
    logic [DIM_WIDTH-1:0]                    a_row_addr;
    logic [DIM_WIDTH-1:0]                    a_col_addr;
    logic                                    a_rd_en;
    logic signed [DATA_WIDTH-1:0]            a_row_data [ROW];

    // B-matrix read port
    logic [DIM_WIDTH-1:0]                    b_row_addr;
    logic [DIM_WIDTH-1:0]                    b_col_addr;
    logic [DIM_WIDTH-1:0]                    b_req_col_addr;
    logic                                    b_rd_en;
    logic signed [DATA_WIDTH-1:0]            b_col_data [COL];

    // Result write port
    logic [DIM_WIDTH-1:0]                    res_row_addr;
    logic [DIM_WIDTH-1:0]                    res_col_addr;
    logic signed [ACC_WIDTH-1:0]             res_data [COL];
    logic                                    res_valid;
    logic                                    res_last;

    logic                                    busy;

    // ----------------------------------------------------------------
    // Memory model: local register arrays
    // ----------------------------------------------------------------
    logic signed [DATA_WIDTH-1:0]            a_mem [M_MAX][K_MAX];
    logic signed [DATA_WIDTH-1:0]            b_mem [K_MAX][N_MAX];

    // Collected result
    logic signed [ACC_WIDTH-1:0]             result [M_MAX][N_MAX];
    logic signed [ACC_WIDTH-1:0]             expected [M_MAX][N_MAX];

    // Cycle counter
    int cycle_count;
    int start_cycle;

    // ----------------------------------------------------------------
    // DUT instantiation
    // ----------------------------------------------------------------
    systolic_array_driver #(
        .ROW       (ROW),
        .COL       (COL),
        .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH (ACC_WIDTH),
        .DIM_WIDTH (DIM_WIDTH)
    ) dut (
        .clk         (clk),
        .rst_n       (rst_n),
        .start_mul   (start_mul),
        .M_size      (M_size),
        .N_size      (N_size),
        .K_size      (K_size),
        .feed_valid  (feed_valid),
        .n_major_order(n_major_order),
        .a_row_addr  (a_row_addr),
        .a_col_addr  (a_col_addr),
        .a_rd_en     (a_rd_en),
        .a_row_data  (a_row_data),
        .b_row_addr  (b_row_addr),
        .b_col_addr  (b_col_addr),
        .b_req_col_addr(b_req_col_addr),
        .b_rd_en     (b_rd_en),
        .b_col_data  (b_col_data),
        .res_row_addr(res_row_addr),
        .res_col_addr(res_col_addr),
        .res_data    (res_data),
        .res_valid   (res_valid),
        .res_last    (res_last),
        .busy        (busy)
    );

    // ----------------------------------------------------------------
    // Clock generation: 10 ns period
    // ----------------------------------------------------------------
    always #5 clk = ~clk;

    // ----------------------------------------------------------------
    // Global cycle counter
    // ----------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            cycle_count <= 0;
        else
            cycle_count <= cycle_count + 1;
    end

    // ----------------------------------------------------------------
    // Memory model: registered (1-cycle latency) read response
    // ----------------------------------------------------------------
    always_ff @(posedge clk) begin
        // A-matrix: return ROW elements from row [a_row_addr..a_row_addr+ROW-1], column a_col_addr
        for (int r = 0; r < ROW; r++) begin
            if (a_rd_en && (a_row_addr + DIM_WIDTH'(r)) < DIM_WIDTH'(M_MAX) &&
                a_col_addr < DIM_WIDTH'(K_MAX))
                a_row_data[r] <= a_mem[a_row_addr + r][a_col_addr];
            else
                a_row_data[r] <= '0;
        end

        // B-matrix: return COL elements from row b_row_addr, columns [b_col_addr..b_col_addr+COL-1]
        for (int c = 0; c < COL; c++) begin
            if (b_rd_en && b_row_addr < DIM_WIDTH'(K_MAX) &&
                (b_col_addr + DIM_WIDTH'(c)) < DIM_WIDTH'(N_MAX))
                b_col_data[c] <= b_mem[b_row_addr][b_col_addr + c];
            else
                b_col_data[c] <= '0;
        end
    end

    // ----------------------------------------------------------------
    // Result collector: capture res_data beats into result matrix
    // ----------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (start_mul) begin
            for (int r = 0; r < M_MAX; r++)
                for (int c = 0; c < N_MAX; c++)
                    result[r][c] <= '0;
        end else if (res_valid) begin
            for (int c = 0; c < COL; c++) begin
                if ((res_col_addr + DIM_WIDTH'(c)) < DIM_WIDTH'(N_MAX) &&
                    res_row_addr < DIM_WIDTH'(M_MAX))
                    result[res_row_addr][res_col_addr + c] <= res_data[c];
            end
        end
    end

    // ----------------------------------------------------------------
    // Task: run one multiply, print inputs/outputs, check result
    // ----------------------------------------------------------------
    task automatic run_test(
        input int cur_M,
        input int cur_K,
        input int cur_N
    );
        int timeout, errors, elapsed;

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
                                   + ACC_WIDTH'(a_mem[r][kk])
                                   * ACC_WIDTH'(b_mem[kk][c]);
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
                $write("%4d ", a_mem[r][c]);
            $write("\n");
        end

        $display("\n--- Matrix B (%0dx%0d) ---", cur_K, cur_N);
        for (int r = 0; r < cur_K; r++) begin
            $write("  Row %0d: ", r);
            for (int c = 0; c < cur_N; c++)
                $write("%4d ", b_mem[r][c]);
            $write("\n");
        end

        $display("\n--- Expected C = A * B (%0dx%0d) ---", cur_M, cur_N);
        for (int r = 0; r < cur_M; r++) begin
            $write("  Row %0d: ", r);
            for (int c = 0; c < cur_N; c++)
                $write("%6d ", expected[r][c]);
            $write("\n");
        end

        // -- Clear result matrix (handled synchronously via start_mul) --

        // -- Kick off multiplication --
        @(posedge clk);
        start_mul <= 1'b1;
        start_cycle = cycle_count;
        @(posedge clk);
        start_mul <= 1'b0;

        // -- Wait for res_last (with timeout) --
        timeout = 2000;
        while (!res_last && timeout > 0) begin
            @(posedge clk);
            timeout = timeout - 1;
        end
        if (timeout == 0) begin
            $display("\nERROR: Timed out waiting for res_last!");
            $finish;
        end

        // Wait one more cycle for result collector to capture last beat
        @(posedge clk);

        elapsed = cycle_count - start_cycle;
        $display("\n*** Completed in %0d cycles ***", elapsed);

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
        feed_valid = 1'b1;
        n_major_order = 1'b0;

        // -- Zero out memory arrays --
        for (int r = 0; r < M_MAX; r++)
            for (int c = 0; c < K_MAX; c++)
                a_mem[r][c] = '0;

        for (int r = 0; r < K_MAX; r++)
            for (int c = 0; c < N_MAX; c++)
                b_mem[r][c] = '0;

        // -- Zero out result (now handled synchronously via start_mul in always_ff) --

        // -- Fill A matrix (9x9): a[r][c] = r*9 + c + 1 --
        for (int r = 0; r < 9; r++)
            for (int c = 0; c < 9; c++)
                a_mem[r][c] = DATA_WIDTH'(r * 9 + c + 1);

        // -- Release reset --
        repeat (2) @(posedge clk);
        rst_n <= 1'b1;
        @(posedge clk);

        // ============================================================
        // TEST 0: 3x3 * 3x3  (K-tiling: 1 tile, 1 tile)
        // ============================================================

        // -- Fill B matrix (6x1) --
        for (int r = 0; r < K_MAX; r++)
            for (int c = 0; c < N_MAX; c++)
                b_mem[r][c] = '0;

        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                b_mem[r][0] = DATA_WIDTH'(3 * r + c + 1);

        run_test(3, 3, 3);

        // Small gap between tests
        repeat (5) @(posedge clk);

        // ============================================================
        // TEST 1: 6x6 * 6x1  (K-tiling: 2 tiles, N fits in 1 tile)
        // ============================================================

        // -- Fill B matrix (6x1) --
        for (int r = 0; r < K_MAX; r++)
            for (int c = 0; c < N_MAX; c++)
                b_mem[r][c] = '0;

        for (int r = 0; r < 6; r++)
            b_mem[r][0] = DATA_WIDTH'(r + 1);

        run_test(6, 6, 1);

        // Small gap between tests
        repeat (5) @(posedge clk);

        // ============================================================
        // TEST 2: 6x6 * 6x4  (K-tiling: 2 tiles, N-tiling: 2 tiles)
        // ============================================================

        // -- Fill B matrix (6x4) --
        for (int r = 0; r < K_MAX; r++)
            for (int c = 0; c < N_MAX; c++)
                b_mem[r][c] = '0;

        for (int r = 0; r < 6; r++)
            for (int c = 0; c < 4; c++)
                b_mem[r][c] = DATA_WIDTH'(r * 4 + c + 1);

        run_test(6, 6, 4);

        // Small gap between tests
        repeat (5) @(posedge clk);

        // ============================================================
        // TEST 3: 9x9 * 9x9  (M/K/N tiling: 3 tiles each)
        // ============================================================

        // -- Fill B matrix (9x9): b[r][c] = r*9 + c + 1 --
        for (int r = 0; r < K_MAX; r++)
            for (int c = 0; c < N_MAX; c++)
                b_mem[r][c] = DATA_WIDTH'(r * 9 + c + 1);

        run_test(9, 9, 9);

        // ============================================================
        $display("==============================================");
        $display("  All tests complete");
        $display("==============================================");
        $finish;
    end

endmodule
