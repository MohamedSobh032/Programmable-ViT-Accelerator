`timescale 1ns/1ps

module tb_processing_core_temp;

    localparam int SA_DIM      = 3;
    localparam int DATA_WIDTH  = 8;
    localparam int ACC_WIDTH   = 32;
    localparam int DIM_WIDTH   = 16;

    localparam int M_MAX       = 9;
    localparam int K_MAX       = 9;
    localparam int N_MAX       = 9;

    // FMIB: column-major per M tile — address (m_offset * SA_DIM + k) holds
    //       column k of A across SA_DIM rows starting at m_offset.
    //       Depth >= M_MAX * SA_DIM.
    // WT:   row-major — address (k * WT_ROW_STRIDE + n_offset) holds the
    //       SA_DIM-wide N-slice of row k of B starting at column n_offset.
    //       Depth >= K_MAX * WT_ROW_STRIDE.
    localparam int FMIB_DEPTH      = M_MAX * SA_DIM;        // 27
    localparam int WT_ROW_STRIDE   = N_MAX;                 // 9 (full N row)
    localparam int FMIB_ROW_STRIDE = SA_DIM;                // legacy block layout
    localparam int WT_DEPTH        = K_MAX * WT_ROW_STRIDE; // 81
    localparam int FMIB_ADDR_W = (FMIB_DEPTH <= 1) ? 1 : $clog2(FMIB_DEPTH);
    localparam int WT_ADDR_W   = (WT_DEPTH <= 1) ? 1 : $clog2(WT_DEPTH);

    logic                                clk;
    logic                                rst_n;

    logic                                ctrl_sa_start;
    logic [DIM_WIDTH-1:0]                ctrl_sa_m;
    logic [DIM_WIDTH-1:0]                ctrl_sa_n;
    logic [DIM_WIDTH-1:0]                ctrl_sa_k;
    logic [1:0]                          ctrl_si_mode;

    // AGU base addresses (tied to 0 for single-bank tests)
    logic [FMIB_ADDR_W-1:0]              agu_fmib_base;
    logic [WT_ADDR_W-1:0]                agu_wt_base;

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

    logic signed [DATA_WIDTH-1:0]        activation_input [SA_DIM*2];

    logic                                sa_busy;
    logic                                sa_res_valid;
    logic                                sa_res_last;
    logic [DIM_WIDTH-1:0]                sa_res_row_addr;
    logic [DIM_WIDTH-1:0]                sa_res_col_addr;
    logic signed [ACC_WIDTH-1:0]         sa_res_data [SA_DIM];

    logic signed [DATA_WIDTH-1:0]        a_matrix [M_MAX][K_MAX];
    logic signed [DATA_WIDTH-1:0]        b_matrix [K_MAX][N_MAX];
    logic signed [ACC_WIDTH-1:0]         result_mem [M_MAX][N_MAX];
    logic signed [ACC_WIDTH-1:0]         expected_mem [M_MAX][N_MAX];

    int                                  cycle_count;
    int                                  start_cycle;

    processing_core_temp #(
        .SA_DIM         (SA_DIM),
        .DATA_WIDTH     (DATA_WIDTH),
        .ACC_WIDTH      (ACC_WIDTH),
        .DIM_WIDTH      (DIM_WIDTH),
        .FMIB_DEPTH     (FMIB_DEPTH),
        .WT_DEPTH       (WT_DEPTH),
        .FMIB_ADDR_W    (FMIB_ADDR_W),
        .WT_ADDR_W      (WT_ADDR_W),
        .FMIB_ROW_STRIDE(FMIB_ROW_STRIDE),
        .WT_ROW_STRIDE  (WT_ROW_STRIDE)
    ) dut (
        .clk                  (clk),
        .rst_n                (rst_n),
        .ctrl_sa_start        (ctrl_sa_start),
        .ctrl_sa_m            (ctrl_sa_m),
        .ctrl_sa_n            (ctrl_sa_n),
        .ctrl_sa_k            (ctrl_sa_k),
        .ctrl_si_mode         (ctrl_si_mode),
        .agu_fmib_base        (agu_fmib_base),
        .agu_wt_base          (agu_wt_base),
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
        .sa_busy              (sa_busy),
        .sa_res_valid         (sa_res_valid),
        .sa_res_last          (sa_res_last),
        .sa_res_row_addr      (sa_res_row_addr),
        .sa_res_col_addr      (sa_res_col_addr),
        .sa_res_data          (sa_res_data)
    );

    always #5 clk = ~clk;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            cycle_count <= 0;
        else
            cycle_count <= cycle_count + 1;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int r = 0; r < M_MAX; r++) begin
                for (int c = 0; c < N_MAX; c++)
                    result_mem[r][c] <= '0;
            end
        end else if (ctrl_sa_start) begin
            for (int r = 0; r < M_MAX; r++) begin
                for (int c = 0; c < N_MAX; c++)
                    result_mem[r][c] <= '0;
            end
         end else if (sa_res_valid) begin
             for (int c = 0; c < SA_DIM; c++) begin
                 if ((sa_res_col_addr + DIM_WIDTH'(c)) < DIM_WIDTH'(N_MAX) &&
                     sa_res_row_addr < DIM_WIDTH'(M_MAX))
                     result_mem[sa_res_row_addr][sa_res_col_addr + c] <= sa_res_data[c];
             end
         end
     end

    // FMIB preload: column-major per M tile.
    // Write address: base=0, row=mo (M-tile offset), col=k
    // → physical = mo * SA_DIM + k, matching the read path.
    task automatic preload_fmib(
        input int cur_m,
        input int cur_k
    );
        fmib_wr_en        = 1'b0;
        fmib_wr_base_addr = '0;
        fmib_wr_row_addr  = '0;
        fmib_wr_col_addr  = '0;
        for (int r = 0; r < SA_DIM; r++)
            fmib_wr_data[r] = '0;

        @(posedge clk);
        for (int mo = 0; mo < cur_m; mo += SA_DIM) begin
            for (int k = 0; k < cur_k; k++) begin
                fmib_wr_en        = 1'b1;
                fmib_wr_base_addr = '0;
                fmib_wr_row_addr  = FMIB_ADDR_W'(mo);
                fmib_wr_col_addr  = FMIB_ADDR_W'(k);
                for (int r = 0; r < SA_DIM; r++) begin
                    if ((mo + r) < cur_m)
                        fmib_wr_data[r] = a_matrix[mo + r][k];
                    else
                        fmib_wr_data[r] = '0;
                end
                @(posedge clk);
            end
        end

        fmib_wr_en        = 1'b0;
        fmib_wr_base_addr = '0;
        fmib_wr_row_addr  = '0;
        fmib_wr_col_addr  = '0;
        for (int r = 0; r < SA_DIM; r++)
            fmib_wr_data[r] = '0;
    endtask

    // WT preload: row-major across full N.
    // Write address: base=0, row=k, col=n_off (0, SA_DIM, 2*SA_DIM, ...)
    // → physical = k * WT_ROW_STRIDE + n_off, matching the read path.
    task automatic preload_wt(
        input int cur_k,
        input int cur_n
    );
        wt_wr_en        = 1'b0;
        wt_wr_base_addr = '0;
        wt_wr_row_addr  = '0;
        wt_wr_col_addr  = '0;
        for (int c = 0; c < SA_DIM; c++)
            wt_wr_data[c] = '0;

        @(posedge clk);
        for (int k = 0; k < cur_k; k++) begin
            for (int n_off = 0; n_off < cur_n; n_off += SA_DIM) begin
                wt_wr_en        = 1'b1;
                wt_wr_base_addr = '0;
                wt_wr_row_addr  = WT_ADDR_W'(k);
                wt_wr_col_addr  = WT_ADDR_W'(n_off);
                for (int c = 0; c < SA_DIM; c++) begin
                    if ((n_off + c) < cur_n)
                        wt_wr_data[c] = b_matrix[k][n_off + c];
                    else
                        wt_wr_data[c] = '0;
                end
                @(posedge clk);
            end
        end

        wt_wr_en        = 1'b0;
        wt_wr_base_addr = '0;
        wt_wr_row_addr  = '0;
        wt_wr_col_addr  = '0;
        for (int c = 0; c < SA_DIM; c++)
            wt_wr_data[c] = '0;
    endtask

    task automatic run_test(
        input int cur_m,
        input int cur_k,
        input int cur_n
    );
        int timeout;
        int errors;
        int elapsed;

        ctrl_sa_m    = DIM_WIDTH'(cur_m);
        ctrl_sa_k    = DIM_WIDTH'(cur_k);
        ctrl_sa_n    = DIM_WIDTH'(cur_n);
        ctrl_si_mode = 2'b00; // FMIB * Weights

        // -- Compute expected --
        for (int r = 0; r < M_MAX; r++)
            for (int c = 0; c < N_MAX; c++)
                expected_mem[r][c] = '0;

        for (int r = 0; r < cur_m; r++)
            for (int c = 0; c < cur_n; c++)
                for (int kk = 0; kk < cur_k; kk++)
                    expected_mem[r][c] = expected_mem[r][c]
                                       + ACC_WIDTH'(a_matrix[r][kk]) * ACC_WIDTH'(b_matrix[kk][c]);

        // -- Print header --
        $display("==============================================");
        $display("  TEST: A[%0d x %0d]  *  B[%0d x %0d]", cur_m, cur_k, cur_k, cur_n);
        $display("  SA tile: %0d x %0d  (M tiles=%0d  K tiles=%0d  N tiles=%0d)",
                 SA_DIM, SA_DIM,
                 (cur_m + SA_DIM - 1) / SA_DIM,
                 (cur_k + SA_DIM - 1) / SA_DIM,
                 (cur_n + SA_DIM - 1) / SA_DIM);
        $display("==============================================");

        // -- Print Matrix A --
        $display("\n--- Matrix A (%0d x %0d) ---", cur_m, cur_k);
        for (int r = 0; r < cur_m; r++) begin
            $write("  Row %0d: ", r);
            for (int c = 0; c < cur_k; c++)
                $write("%4d ", a_matrix[r][c]);
            $write("\n");
        end

        // -- Print Matrix B --
        $display("\n--- Matrix B (%0d x %0d) ---", cur_k, cur_n);
        for (int r = 0; r < cur_k; r++) begin
            $write("  Row %0d: ", r);
            for (int c = 0; c < cur_n; c++)
                $write("%4d ", b_matrix[r][c]);
            $write("\n");
        end

        // -- Print expected result --
        $display("\n--- Expected C = A * B (%0d x %0d) ---", cur_m, cur_n);
        for (int r = 0; r < cur_m; r++) begin
            $write("  Row %0d: ", r);
            for (int c = 0; c < cur_n; c++)
                $write("%6d ", expected_mem[r][c]);
            $write("\n");
        end

        // -- Preload buffers and run --
        preload_fmib(cur_m, cur_k);
        preload_wt(cur_k, cur_n);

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
            $display("\nERROR: Timeout waiting for sa_res_last.");
            $finish;
        end

        @(posedge clk);
        elapsed = cycle_count - start_cycle;
        $display("\n*** Completed in %0d cycles ***", elapsed);

        // -- Print DUT result --
        $display("\n--- DUT Result (%0d x %0d) ---", cur_m, cur_n);
        for (int r = 0; r < cur_m; r++) begin
            $write("  Row %0d: ", r);
            for (int c = 0; c < cur_n; c++)
                $write("%6d ", result_mem[r][c]);
            $write("\n");
        end

        // -- Check --
        errors = 0;
        for (int r = 0; r < cur_m; r++)
            for (int c = 0; c < cur_n; c++)
                if (result_mem[r][c] !== expected_mem[r][c]) begin
                    $display("  MISMATCH [%0d][%0d]: got=%0d  exp=%0d",
                             r, c, result_mem[r][c], expected_mem[r][c]);
                    errors = errors + 1;
                end

        if (errors == 0)
            $display("\n*** PASS: All %0d output elements match! ***\n", cur_m * cur_n);
        else begin
            $display("\n*** FAIL: %0d mismatches ***\n", errors);
            $finish;
        end
    endtask

    initial begin
        clk           = 1'b0;
        rst_n         = 1'b0;
        ctrl_sa_start = 1'b0;
        ctrl_sa_m     = '0;
        ctrl_sa_n     = '0;
        ctrl_sa_k     = '0;
        ctrl_si_mode  = 2'b00;
        agu_fmib_base = '0;
        agu_wt_base   = '0;

        fmib_wr_en        = 1'b0;
        fmib_wr_base_addr = '0;
        fmib_wr_row_addr  = '0;
        fmib_wr_col_addr  = '0;
        wt_wr_en          = 1'b0;
        wt_wr_base_addr   = '0;
        wt_wr_row_addr    = '0;
        wt_wr_col_addr    = '0;

        for (int r = 0; r < SA_DIM; r++) begin
            fmib_wr_data[r] = '0;
            wt_wr_data[r]   = '0;
        end
        for (int r = 0; r < SA_DIM*2; r++)
            activation_input[r] = '0;

        for (int r = 0; r < M_MAX; r++) begin
            for (int c = 0; c < K_MAX; c++)
                a_matrix[r][c] = DATA_WIDTH'((r * K_MAX) + c + 1);
        end

        for (int r = 0; r < K_MAX; r++) begin
            for (int c = 0; c < N_MAX; c++)
                b_matrix[r][c] = DATA_WIDTH'((r + 1) * (c + 2));
        end

        repeat (2) @(posedge clk);
        rst_n <= 1'b1;
        @(posedge clk);

        run_test(3, 3, 3);
        repeat (5) @(posedge clk);

        run_test(6, 6, 4);
        repeat (5) @(posedge clk);

        run_test(9, 9, 9);

        $display("All processing_core_temp iteration-3 tests passed.");
        $finish;
    end

endmodule
