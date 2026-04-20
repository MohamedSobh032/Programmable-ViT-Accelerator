`timescale 1ns/1ps

// =============================================================================
// tb_processing_core_temp — Iteration 8
// -----------------------------------------------------------------------------
// Bias and Activation buffers are internal BRAMs inside the DUT.
//
// Changes from iteration 6:
//   • bias_in and activation_input top-level ports REMOVED.
//   • Bias Buffer (bram_sp) preloaded via bias_wr_* interface.
//   • Activation Buffer (bram_dp) is now FULLY INTERNAL:
//        - Write port driven by Non-Linear Block (nl_out_data /
//          nl_out_valid), addressed by agu_ab_wr_*.
//        - Read Port A driven by SA input A (sa_a_row/col_addr).
//        - Read Port B driven by SA input B (sa_b_row/col_addr).
//     There is NO external AB write port and NO external Port-B address
//     interface.  Consequently the residual_2 (TWA mode 2'b11) path can no
//     longer be exercised from the TB and that test has been removed.
//   • nl_out_data port REMOVED; DUT-internal nl_out_data accessed via
//     hierarchy (dut.nl_out_data).
//   • ab_out_data output ADDED (taps Activation Buffer Read Port A).
//
// Two-way adder modes still exercised:
//   2'b00 — passthrough
//   2'b01 — SA + bias              (read from internal Bias Buffer)
//   2'b10 — SA + residual_1        (FMIB Port B)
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

    // ---- Softmax buffer sizing ----
    localparam int SM_VECTOR_DIM = 7;   // > SA_DIM so accumulation is exercised
    localparam int SM_ROW_LEN_W  = $clog2(SM_VECTOR_DIM + 1);

    // ---- Bias Buffer sizing ----
    localparam int BIAS_DEPTH    = N_MAX;
    localparam int BIAS_ADDR_W   = (BIAS_DEPTH <= 1) ? 1 : $clog2(BIAS_DEPTH);

    // ---- Activation Buffer sizing ----
    localparam int AB_ROW_STRIDE = N_MAX;
    localparam int AB_DEPTH      = M_MAX * AB_ROW_STRIDE;  // 81
    localparam int AB_ADDR_W     = (AB_DEPTH <= 1) ? 1 : $clog2(AB_DEPTH);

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

    // ---- Bias Buffer write port ----
    logic                                bias_wr_en;
    logic [BIAS_ADDR_W-1:0]              bias_wr_base_addr;
    logic [BIAS_ADDR_W-1:0]              bias_wr_row_addr;
    logic [BIAS_ADDR_W-1:0]              bias_wr_col_addr;
    logic signed [DATA_WIDTH-1:0]        bias_wr_data [SA_DIM];

    // ---- Activation Buffer write AGU (NL→AB write address) ----
    logic [AB_ADDR_W-1:0]                agu_ab_wr_base;
    logic [AB_ADDR_W-1:0]                agu_ab_wr_row;
    logic [AB_ADDR_W-1:0]                agu_ab_wr_col;

    // ---- AGU read addresses for internalized buffers ----
    logic [BIAS_ADDR_W-1:0]              agu_bias_base;
    logic [AB_ADDR_W-1:0]                agu_ab_rd_a_base;
    logic [AB_ADDR_W-1:0]                agu_ab_rd_a_row;
    logic [AB_ADDR_W-1:0]                agu_ab_rd_a_col;
    logic [AB_ADDR_W-1:0]                agu_ab_rd_b_base;

    logic                                sa_busy;
    logic                                sa_res_valid;
    logic                                sa_res_last;

    // ---- SA Output Buffer read port (iter-5) ----
    logic [OB_ADDR_W-1:0]                ob_rd_base_addr;
    logic [OB_ADDR_W-1:0]                ob_rd_row_addr;
    logic [OB_ADDR_W-1:0]                ob_rd_col_addr;
    logic signed [ACC_WIDTH-1:0]         ob_rd_data [SA_DIM];

    // ---- Non-Linear Block control / status (iter-6) ----
    logic [2:0]                          ctrl_nl_mode;
    logic                                ctrl_nl_valid;
    logic [7:0]                          ctrl_requant_shift;

    // LayerNorm config (tied off — not exercised in this iteration)
    localparam int LN_CHUNK_SZ    = SA_DIM;
    localparam int LN_MAX_CHUNKS  = 96;
    localparam int LN_CHUNK_CNT_W = $clog2(LN_MAX_CHUNKS + 1);
    logic [LN_CHUNK_CNT_W-1:0]           ctrl_ln_num_chunks;
    logic [15:0]                         ctrl_ln_recip_c;
    logic [9:0]                          ctrl_ln_param_base_addr;
    logic                                ln_cfg_wen;
    logic [9:0]                          ln_cfg_addr;
    logic signed [DATA_WIDTH-1:0]        ln_cfg_gamma [LN_CHUNK_SZ];
    logic signed [DATA_WIDTH-1:0]        ln_cfg_beta  [LN_CHUNK_SZ];

    // GELU / AttnMask config (tied off)
    logic signed [15:0]                  ctrl_gelu_q_scale;
    logic                                ctrl_am_config_valid;
    logic [3:0]                          ctrl_am_window_M;
    logic [3:0]                          ctrl_am_shift_s;
    logic                                ctrl_am_start_mat;
    logic                                ctrl_am_is_last_row_win;
    logic                                ctrl_am_is_last_col_win;

    logic [SM_ROW_LEN_W-1:0]            ctrl_sm_row_len;

    logic                                nl_busy;
    logic                                nl_out_valid;
    logic signed [DATA_WIDTH-1:0]        ab_out_data [SA_DIM];

    // ---- TB reference data ----
    logic signed [DATA_WIDTH-1:0]        a_matrix    [M_MAX][K_MAX];
    logic signed [DATA_WIDTH-1:0]        b_matrix    [K_MAX][N_MAX];
    logic signed [DATA_WIDTH-1:0]        res2_matrix [M_MAX][N_MAX]; // for mode 11
    logic signed [DATA_WIDTH-1:0]        bias_vec    [N_MAX];
    logic signed [ACC_WIDTH-1:0]         expected_mem [M_MAX][N_MAX];
    logic signed [DATA_WIDTH-1:0]        result_mem   [M_MAX][N_MAX];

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
        .OB_ROW_STRIDE   (OB_ROW_STRIDE),
        .BIAS_DEPTH      (BIAS_DEPTH),
        .BIAS_ADDR_W     (BIAS_ADDR_W),
        .AB_DEPTH        (AB_DEPTH),
        .AB_ADDR_W       (AB_ADDR_W),
        .AB_ROW_STRIDE   (AB_ROW_STRIDE),
        .SM_VECTOR_DIM   (SM_VECTOR_DIM)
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
        .bias_wr_en           (bias_wr_en),
        .bias_wr_base_addr    (bias_wr_base_addr),
        .bias_wr_row_addr     (bias_wr_row_addr),
        .bias_wr_col_addr     (bias_wr_col_addr),
        .bias_wr_data         (bias_wr_data),
        .agu_bias_base        (agu_bias_base),
        .agu_ab_rd_a_base     (agu_ab_rd_a_base),
        .agu_ab_rd_a_row      (agu_ab_rd_a_row),
        .agu_ab_rd_a_col      (agu_ab_rd_a_col),
        .agu_ab_rd_b_base     (agu_ab_rd_b_base),
        .agu_ab_wr_base       (agu_ab_wr_base),
        .agu_ab_wr_row        (agu_ab_wr_row),
        .agu_ab_wr_col        (agu_ab_wr_col),
        .sa_busy                  (sa_busy),
        .sa_res_valid             (sa_res_valid),
        .sa_res_last              (sa_res_last),
        .ob_rd_base_addr          (ob_rd_base_addr),
        .ob_rd_row_addr           (ob_rd_row_addr),
        .ob_rd_col_addr           (ob_rd_col_addr),
        .ob_rd_data               (ob_rd_data),
        .ctrl_nl_mode             (ctrl_nl_mode),
        .ctrl_nl_valid            (ctrl_nl_valid),
        .ctrl_requant_shift       (ctrl_requant_shift),
        .ctrl_ln_num_chunks       (ctrl_ln_num_chunks),
        .ctrl_ln_recip_c          (ctrl_ln_recip_c),
        .ctrl_ln_param_base_addr  (ctrl_ln_param_base_addr),
        .ln_cfg_wen               (ln_cfg_wen),
        .ln_cfg_addr              (ln_cfg_addr),
        .ln_cfg_gamma             (ln_cfg_gamma),
        .ln_cfg_beta              (ln_cfg_beta),
        .ctrl_gelu_q_scale        (ctrl_gelu_q_scale),
        .ctrl_am_config_valid     (ctrl_am_config_valid),
        .ctrl_am_window_M         (ctrl_am_window_M),
        .ctrl_am_shift_s          (ctrl_am_shift_s),
        .ctrl_am_start_mat        (ctrl_am_start_mat),
        .ctrl_am_is_last_row_win  (ctrl_am_is_last_row_win),
        .ctrl_am_is_last_col_win  (ctrl_am_is_last_col_win),
        .ctrl_sm_row_len          (ctrl_sm_row_len),
        .nl_busy                  (nl_busy),
        .nl_out_valid             (nl_out_valid),
        .ab_out_data              (ab_out_data)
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
    // verify_relu: pulse ctrl_nl_valid with ctrl_nl_mode=ReLU for every OB
    // address covering the cur_m × cur_n result, sample nl_out_data on the
    // following clock (ReLU output is registered) and compare against the
    // software ReLU(requant(expected_mem)) reference.  The reference must
    // mirror the DUT-side INT32→INT8 right-shift + saturate that occurs
    // INSIDE the NL block before the ReLU clamp.
    //
    // Pre-condition: u_sa_ob has been populated by a preceding run_test().
    // -----------------------------------------------------------------------
    task automatic verify_relu(input int cur_m, input int cur_n);
        int errors;
        logic signed [ACC_WIDTH-1:0] shifted;
        logic signed [DATA_WIDTH-1:0] sat_int8;
        logic signed [DATA_WIDTH-1:0] exp_relu;
        logic signed [DATA_WIDTH-1:0] relu_result [M_MAX][N_MAX];
        localparam logic signed [ACC_WIDTH-1:0] SAT_POS_8 =  ACC_WIDTH'(127);
        localparam logic signed [ACC_WIDTH-1:0] SAT_NEG_8 = -ACC_WIDTH'(128);

        errors = 0;
        ctrl_nl_mode = 3'd2;

        for (int r = 0; r < M_MAX; r++)
            for (int c = 0; c < N_MAX; c++)
                relu_result[r][c] = '0;

        $display("--- ReLU verification (%0d x %0d, requant_shift=%0d) ---",
                 cur_m, cur_n, ctrl_requant_shift);
        for (int r = 0; r < cur_m; r++) begin
            for (int cb = 0; cb < cur_n; cb += SA_DIM) begin
                // Drive the OB read address; ReLU consumes ob_rd_data combinationally.
                ob_rd_base_addr = '0;
                ob_rd_row_addr  = OB_ADDR_W'(r);
                ob_rd_col_addr  = OB_ADDR_W'(cb);
                ctrl_nl_valid   = 1'b1;
                @(posedge clk);
                ctrl_nl_valid   = 1'b0;
                // Output / nl_out_valid registered — sample after the edge.
                #1;
                if (!nl_out_valid) begin
                    $display("  ReLU MISMATCH [%0d][%0d..]: nl_out_valid=0", r, cb);
                    errors = errors + 1;
                end
                for (int c = 0; c < SA_DIM; c++) begin
                    if ((cb + c) < cur_n) begin
                        relu_result[r][cb + c] = dut.nl_out_data[c];
                        // Reproduce DUT path: arithmetic right-shift + sat INT8 + ReLU clamp.
                        shifted = expected_mem[r][cb + c] >>> ctrl_requant_shift;
                        if (shifted > SAT_POS_8)      sat_int8 = DATA_WIDTH'(SAT_POS_8);
                        else if (shifted < SAT_NEG_8) sat_int8 = DATA_WIDTH'(SAT_NEG_8);
                        else                          sat_int8 = shifted[DATA_WIDTH-1:0];
                        exp_relu = (sat_int8 < 0) ? '0 : sat_int8;
                        if (dut.nl_out_data[c] !== exp_relu) begin
                            $display("  ReLU MISMATCH [%0d][%0d]: got=%0d  exp=%0d  (sat=%0d, raw=%0d)",
                                     r, cb + c, dut.nl_out_data[c], exp_relu,
                                     sat_int8, expected_mem[r][cb + c]);
                            errors = errors + 1;
                        end
                    end
                end
            end
        end

        ob_rd_base_addr = '0;
        ob_rd_row_addr  = '0;
        ob_rd_col_addr  = '0;
        ctrl_nl_mode    = 3'd0;

        // Print OB input (raw INT32) and ReLU output side-by-side
        $display("--- OB input (INT32)  vs  ReLU output (INT8) ---");
        for (int r = 0; r < cur_m; r++) begin
            $write("  Row %0d OB: ", r);
            for (int c = 0; c < cur_n; c++) $write("%6d ", expected_mem[r][c]);
            $write("\n");
            $write("  Row %0d RL: ", r);
            for (int c = 0; c < cur_n; c++) $write("%6d ", relu_result[r][c]);
            $write("\n");
        end

        if (errors == 0)
            $display("*** PASS: ReLU on %0dx%0d ***\n", cur_m, cur_n);
        else begin
            $display("*** FAIL: ReLU %0d mismatches ***\n", errors);
            $finish;
        end
    endtask

    // -----------------------------------------------------------------------
    // verify_softmax_buffer: feed SA_DIM-wide beats from the OB through the
    // NL block in softmax mode (3'd4).  The Softmax Vector Buffer (SVB)
    // accumulates SM_VECTOR_DIM elements before dispatching to AttnMask →
    // SoftMax.  Verifies:
    //   1. svb_row_ready stays low until the last beat is captured.
    //   2. svb_row_ready goes high after the final (partial) beat.
    //   3. SVB buffer contents match expected requant(expected_mem).
    //   4. SVB clears after dispatch.
    //
    // Pre-condition: u_sa_ob populated by a preceding run_test().
    // -----------------------------------------------------------------------
    task automatic verify_softmax_buffer(input int cur_m, input int cur_n);
        int errors;
        int sm_row_len;
        int num_beats;
        logic signed [ACC_WIDTH-1:0] shifted;
        logic signed [DATA_WIDTH-1:0] sat_int8;
        logic signed [DATA_WIDTH-1:0] expected_svb [SM_VECTOR_DIM];
        localparam logic signed [ACC_WIDTH-1:0] SAT_POS_8 =  ACC_WIDTH'(127);
        localparam logic signed [ACC_WIDTH-1:0] SAT_NEG_8 = -ACC_WIDTH'(128);

        errors     = 0;
        sm_row_len = (cur_n > SM_VECTOR_DIM) ? SM_VECTOR_DIM : cur_n;
        num_beats  = (sm_row_len + SA_DIM - 1) / SA_DIM;

        ctrl_nl_mode    = 3'd4;
        ctrl_sm_row_len = SM_ROW_LEN_W'(sm_row_len);

        // -- Configure AttnMask so mask_unit_ready goes high. --
        // (After reset it is 0; a config_valid pulse triggers the setup FSM
        //  which takes M²+1 cycles, after which mask_unit_ready = 1.)
        ctrl_am_config_valid    = 1'b1;
        ctrl_am_window_M        = 4'd2;
        ctrl_am_shift_s         = 4'd1;
        ctrl_am_is_last_row_win = 1'b0;
        ctrl_am_is_last_col_win = 1'b0;
        @(posedge clk);
        ctrl_am_config_valid = 1'b0;
        // Wait for attnmask setup (M²=4 setup cycles + margin).
        repeat (8) @(posedge clk);

        // Signal start-of-matrix for attnmask query tracking.
        ctrl_am_start_mat = 1'b1;
        @(posedge clk);
        ctrl_am_start_mat = 1'b0;
        @(posedge clk);

        $display("--- Softmax Buffer verification (%0d x %0d, sm_row_len=%0d, num_beats=%0d, shift=%0d) ---",
                 cur_m, cur_n, sm_row_len, num_beats, ctrl_requant_shift);

        for (int r = 0; r < cur_m; r++) begin
            // Compute expected SVB contents for this row.
            for (int i = 0; i < SM_VECTOR_DIM; i++) begin
                if (i < sm_row_len && i < cur_n) begin
                    shifted = expected_mem[r][i] >>> ctrl_requant_shift;
                    if (shifted > SAT_POS_8)      sat_int8 = DATA_WIDTH'(SAT_POS_8);
                    else if (shifted < SAT_NEG_8) sat_int8 = DATA_WIDTH'(SAT_NEG_8);
                    else                          sat_int8 = shifted[DATA_WIDTH-1:0];
                    expected_svb[i] = sat_int8;
                end else begin
                    expected_svb[i] = '0;
                end
            end

            // Feed num_beats beats, one every 2 cycles (pulse + requant capture).
            for (int beat = 0; beat < num_beats; beat++) begin
                ob_rd_base_addr = '0;
                ob_rd_row_addr  = OB_ADDR_W'(r);
                ob_rd_col_addr  = OB_ADDR_W'(beat * SA_DIM);
                ctrl_nl_valid   = 1'b1;
                @(posedge clk);                 // requantizer latches
                ctrl_nl_valid   = 1'b0;
                @(posedge clk);                 // requant8_valid → SVB captures
                #1;                             // combinational settle

                if (beat < num_beats - 1) begin
                    if (dut.u_nl_block.svb_row_ready !== 1'b0) begin
                        $display("  FAIL row %0d: svb_row_ready=1 after beat %0d/%0d (expected 0)",
                                 r, beat, num_beats);
                        errors++;
                    end
                end else begin
                    if (dut.u_nl_block.svb_row_ready !== 1'b1) begin
                        $display("  FAIL row %0d: svb_row_ready=0 after beat %0d/%0d (expected 1)",
                                 r, beat, num_beats);
                        errors++;
                    end
                end
            end

            // Verify buffer contents before dispatch.
            for (int i = 0; i < sm_row_len; i++) begin
                if (dut.u_nl_block.svb_buf[i] !== expected_svb[i]) begin
                    $display("  SVB DATA MISMATCH row %0d, idx %0d: got=%0d exp=%0d",
                             r, i, dut.u_nl_block.svb_buf[i], expected_svb[i]);
                    errors++;
                end
            end

            // Wait for dispatch (svb_dispatched) + attnmask pipeline + margin.
            @(posedge clk);  // SVB dispatches
            @(posedge clk);  // attnmask pipeline
            @(posedge clk);  // margin

            // Check that SVB cleared after dispatch.
            #1;
            if (dut.u_nl_block.svb_count !== '0) begin
                $display("  FAIL row %0d: svb_count=%0d after dispatch (expected 0)",
                         r, dut.u_nl_block.svb_count);
                errors++;
            end
        end

        ob_rd_base_addr = '0;
        ob_rd_row_addr  = '0;
        ob_rd_col_addr  = '0;
        ctrl_nl_mode    = 3'd0;

        if (errors == 0)
            $display("*** PASS: Softmax Buffer on %0dx%0d (sm_row_len=%0d) ***\n",
                     cur_m, cur_n, sm_row_len);
        else begin
            $display("*** FAIL: Softmax Buffer %0d mismatches ***\n", errors);
            $finish;
        end
    endtask

    // -----------------------------------------------------------------------
    // preload_bias: write bias_vec into the internal Bias Buffer.
    //   Layout: 1 row, ROW_STRIDE = SA_DIM.
    //   phys = base + 0 * ROW_STRIDE + col = col
    //   data[i] = bias_vec[col + i]
    // -----------------------------------------------------------------------
    task automatic preload_bias();
        bias_wr_en        = 1'b0;
        bias_wr_base_addr = '0;
        bias_wr_row_addr  = '0;
        bias_wr_col_addr  = '0;
        for (int i = 0; i < SA_DIM; i++) bias_wr_data[i] = '0;
        @(posedge clk);

        for (int cb = 0; cb < N_MAX; cb += SA_DIM) begin
            bias_wr_en        = 1'b1;
            bias_wr_base_addr = '0;
            bias_wr_row_addr  = '0;
            bias_wr_col_addr  = BIAS_ADDR_W'(cb);
            for (int i = 0; i < SA_DIM; i++)
                bias_wr_data[i] = ((cb + i) < N_MAX) ? bias_vec[cb + i] : '0;
            @(posedge clk);
        end

        bias_wr_en        = 1'b0;
        bias_wr_base_addr = '0;
        bias_wr_row_addr  = '0;
        bias_wr_col_addr  = '0;
        for (int i = 0; i < SA_DIM; i++) bias_wr_data[i] = '0;
    endtask

    // -----------------------------------------------------------------------
    // preload_ab: REMOVED in iteration 8.  The Activation Buffer no longer has
    // an external write port; it is written exclusively by the Non-Linear
    // Block.  Tests that depended on externally-loaded residual_2 data
    // (TWA mode 2'b11) are no longer supported from the TB.
    // -----------------------------------------------------------------------

    // -----------------------------------------------------------------------
    // nl_feed_to_ab: feeds every OB beat through the NL block (passthrough
    // INT8, mode 0) and writes the INT8 output into the Activation Buffer via
    // nl_out_valid / agu_ab_wr_*.  The AB write address mirrors the OB read
    // address (row=r, col=cb, base=0), so AB and OB share the same layout.
    //
    // Timing per beat (mode-0 NL has 1-cycle requantizer latency):
    //   Cycle N  : ctrl_nl_valid=1, NL latches nl_src_data from OB.
    //   Cycle N+1: nl_out_valid=1 → AB BRAM write occurs at posedge N+1.
    //   (agu_ab_wr_row/col must be stable across both cycles.)
    // -----------------------------------------------------------------------
    task automatic nl_feed_to_ab(input int cur_m, input int cur_n);
        logic [2:0] saved_mode;
        saved_mode      = ctrl_nl_mode;
        ctrl_nl_mode    = 3'd0;             // passthrough INT8 (requant only)
        ob_rd_base_addr = '0;
        agu_ab_wr_base  = '0;

        for (int r = 0; r < cur_m; r++) begin
            for (int cb = 0; cb < cur_n; cb += SA_DIM) begin
                ob_rd_row_addr = OB_ADDR_W'(r);
                ob_rd_col_addr = OB_ADDR_W'(cb);
                agu_ab_wr_row  = AB_ADDR_W'(r);
                agu_ab_wr_col  = AB_ADDR_W'(cb);
                ctrl_nl_valid  = 1'b1;
                @(posedge clk);             // NL requantizer latches input
                ctrl_nl_valid  = 1'b0;
                @(posedge clk);             // nl_out_valid=1 → AB BRAM write
            end
        end

        @(posedge clk);                     // final write committed

        ob_rd_base_addr = '0;
        ob_rd_row_addr  = '0;
        ob_rd_col_addr  = '0;
        agu_ab_wr_base  = '0;
        agu_ab_wr_row   = '0;
        agu_ab_wr_col   = '0;
        ctrl_nl_mode    = saved_mode;
    endtask

    // -----------------------------------------------------------------------
    // read_ab: reads the Activation Buffer Port A back into result_mem.
    // Valid only when SA is idle (sa_busy=0); the mux inside the DUT then
    // routes agu_ab_rd_a_row/col to the AB Port A lineariser.
    // The BRAM read is combinational — a #1 settle is sufficient.
    // -----------------------------------------------------------------------
    task automatic read_ab(input int cur_m, input int cur_n);
        agu_ab_rd_a_base = '0;
        agu_ab_rd_a_row  = '0;
        agu_ab_rd_a_col  = '0;

        for (int r = 0; r < cur_m; r++) begin
            for (int cb = 0; cb < cur_n; cb += SA_DIM) begin
                agu_ab_rd_a_row = AB_ADDR_W'(r);
                agu_ab_rd_a_col = AB_ADDR_W'(cb);
                #1;
                for (int c = 0; c < SA_DIM; c++) begin
                    if ((cb + c) < cur_n)
                        result_mem[r][cb + c] = ab_out_data[c];
                end
            end
        end

        agu_ab_rd_a_row = '0;
        agu_ab_rd_a_col = '0;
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
        logic signed [ACC_WIDTH-1:0]  shifted;
        logic signed [DATA_WIDTH-1:0] exp_int8;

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
            2'b11: mode_str = "+BIAS+RESIDUAL_2 (UNSUPPORTED in iter-8 TB)";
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

        // ---- Feed OB → NL (passthrough INT8) → Activation Buffer ----
        nl_feed_to_ab(cur_m, cur_n);

        // ---- Read back INT8 results from Activation Buffer ----
        read_ab(cur_m, cur_n);

        // ---- Print DUT result (INT8 from AB) ----
        $display("--- DUT Result (AB INT8, %0d x %0d, shift=%0d) ---",
                 cur_m, cur_n, ctrl_requant_shift);
        for (int r = 0; r < cur_m; r++) begin
            $write("  Row %0d: ", r);
            for (int c = 0; c < cur_n; c++) $write("%6d ", result_mem[r][c]);
            $write("\n");
        end

        $display("--- Expected INT32 (%0d x %0d) ---", cur_m, cur_n);
        for (int r = 0; r < cur_m; r++) begin
            $write("  Row %0d: ", r);
            for (int c = 0; c < cur_n; c++) $write("%6d ", expected_mem[r][c]);
            $write("\n");
        end

        // ---- Check (INT8 result vs requantized INT32 expected) ----
        errors = 0;
        for (int r = 0; r < cur_m; r++) begin
            for (int c = 0; c < cur_n; c++) begin
                shifted = expected_mem[r][c] >>> ctrl_requant_shift;
                if      (shifted >  127) exp_int8 = DATA_WIDTH'(127);
                else if (shifted < -128) exp_int8 = DATA_WIDTH'(-128);
                else                     exp_int8 = shifted[DATA_WIDTH-1:0];
                if (result_mem[r][c] !== exp_int8) begin
                    $display("  MISMATCH [%0d][%0d]: got=%0d  exp_int8=%0d  (raw_int32=%0d)",
                             r, c, result_mem[r][c], exp_int8, expected_mem[r][c]);
                    errors = errors + 1;
                end
            end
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

        // ---- Bias Buffer write port defaults ----
        bias_wr_en        = 1'b0;
        bias_wr_base_addr = '0;
        bias_wr_row_addr  = '0;
        bias_wr_col_addr  = '0;
        for (int i = 0; i < SA_DIM; i++) bias_wr_data[i] = '0;

        // ---- Activation Buffer write-AGU defaults ----
        agu_ab_wr_base    = '0;
        agu_ab_wr_row     = '0;
        agu_ab_wr_col     = '0;

        // ---- AGU for internalized buffers ----
        agu_bias_base     = '0;
        agu_ab_rd_a_base  = '0;
        agu_ab_rd_a_row   = '0;
        agu_ab_rd_a_col   = '0;
        agu_ab_rd_b_base  = '0;

        ob_rd_base_addr   = '0;
        ob_rd_row_addr    = '0;
        ob_rd_col_addr    = '0;

        // ---- NL block control: idle defaults ----
        ctrl_nl_mode             = 3'd0;
        ctrl_nl_valid            = 1'b0;
        ctrl_requant_shift       = 8'd0;   // shift=0 → INT32 saturates to INT8 directly
        ctrl_ln_num_chunks       = '0;
        ctrl_ln_recip_c          = '0;
        ctrl_ln_param_base_addr  = '0;
        ln_cfg_wen               = 1'b0;
        ln_cfg_addr              = '0;
        for (int i = 0; i < LN_CHUNK_SZ; i++) begin
            ln_cfg_gamma[i] = '0;
            ln_cfg_beta [i] = '0;
        end
        ctrl_gelu_q_scale        = '0;
        ctrl_am_config_valid     = 1'b0;
        ctrl_am_window_M         = '0;
        ctrl_am_shift_s          = '0;
        ctrl_am_start_mat        = 1'b0;
        ctrl_am_is_last_row_win  = 1'b0;
        ctrl_am_is_last_col_win  = 1'b0;
        ctrl_sm_row_len          = '0;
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

        // ---- Preload Bias buffer (Activation Buffer is fully internal in
        //      iter-8; written by NL block, not the TB). ----
        preload_bias();

        // Passthrough — sanity baseline.
        run_test(3, 3, 3, 2'b00);
        // ReLU verification on the same OB contents.
        verify_relu(3, 3);
        repeat (5) @(posedge clk);

        // +bias.
        run_test(6, 6, 4, 2'b01);
        // ReLU verification — with bias_vec including negatives this exercises
        // the saturating branch of the activation.
        verify_relu(6, 4);
        repeat (5) @(posedge clk);

        // +residual_1 from FMIB Port B (same data as SA input, no extra write).
        run_test(9, 9, 9, 2'b10);
        repeat (5) @(posedge clk);

        // (TWA mode 2'b11 / residual_2 test removed in iter-8: the activation
        //  buffer can no longer be preloaded externally, and Port B reads now
        //  track sa_b_row/col_addr rather than result-write addresses.)

        // Small residual_1 case (K=3, N=3, SA_DIM tiles = 1×1×1).
        run_test(3, 3, 3, 2'b10);
        repeat (5) @(posedge clk);

        // ---- Softmax Vector Buffer accumulation test ----
        // M=3, K=3, N=9 populates OB with 3×9 result.
        // SM_VECTOR_DIM=7 requires ceil(7/3)=3 beats: [0-2],[3-5],[6].
        // Beat 3 writes only 1 element (partial last chunk).
        ctrl_requant_shift = 8'd4;
        run_test(3, 3, 9, 2'b00);
        verify_softmax_buffer(3, 9);
        repeat (5) @(posedge clk);

        // ---- Negative-data ReLU demo ----
        // Overwrite a_matrix[0..2][0..2] so that:
        //   row 0 of C = A*B is entirely negative  → ReLU clamps to 0
        //   row 1 of C is entirely positive         → ReLU passes through
        //   row 2 of C is small mixed              → ReLU clamps negatives
        //
        //   b_matrix unchanged: b[r][c] = (r+1)*(c+2), all positive.
        //
        //   C[0][c] = (-2)*(c+2) + (-1)*2*(c+2) + 0 = -4*(c+2)  → neg
        //   C[1][c] = 1*(c+2) + 2*2*(c+2) + 3*3*(c+2) = 14*(c+2) → pos
        //   C[2][c] = (-1)*(c+2) + 0 + 1*3*(c+2) = 2*(c+2)       → pos
        a_matrix[0][0] = -8'd2; a_matrix[0][1] = -8'd1; a_matrix[0][2] = 8'd0;
        a_matrix[1][0] =  8'd1; a_matrix[1][1] =  8'd2; a_matrix[1][2] = 8'd3;
        a_matrix[2][0] = -8'd1; a_matrix[2][1] =  8'd0; a_matrix[2][2] = 8'd1;

        // requant_shift=0: INT32 saturates to INT8 as-is (values fit in INT8).
        // ReLU on row 0 → all 0; rows 1,2 → unchanged.
        ctrl_requant_shift = 8'd0;

        run_test(3, 3, 3, 2'b00);
        verify_relu(3, 3);
        repeat (5) @(posedge clk);

        $display("All processing_core_temp iteration-8 tests passed.");
        $finish;
    end
endmodule
