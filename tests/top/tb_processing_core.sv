`timescale 1ns/1ps

module tb_processing_core;
    localparam int DATA_WIDTH    = 8;
    localparam int ACC_WIDTH     = 32;
    localparam int DIM_WIDTH     = 16;

    localparam int SA_DIM        = 16;
    localparam int M_DIM         = 49;
    localparam int N_DIM         = 96;
    localparam int K_DIM         = 96;

    localparam int LN_NUM_CHUNKS = K_DIM / SA_DIM;       // 6
    localparam int LN_RECIP_C    = (1 << 16) / K_DIM;         // 682
    localparam int LN_PARAM_DEPTH = 1024;
    localparam int LN_MAX_CHUNKS  = 96;
    localparam int LN_CHUNK_CNT_W = $clog2(LN_MAX_CHUNKS + 1);

    localparam int SM_VECTOR_DIM  = 49;
    localparam int SM_ROW_LEN_W   = $clog2(SM_VECTOR_DIM + 1);

    localparam int M_TILES = (M_DIM + SA_DIM - 1) / SA_DIM;
    localparam int FMIB_ROW_STRIDE = N_DIM;
    localparam int WT_ROW_STRIDE   = N_DIM;
    localparam int BIAS_ROW_STRIDE = 0;
    localparam int OB_ROW_STRIDE   = N_DIM;
    localparam int AB_ROW_STRIDE   = N_DIM;

    localparam int FMIB_DEPTH = M_TILES * K_DIM;                // 384
    localparam int WT_DEPTH   = K_DIM   * (N_DIM / SA_DIM);     // 576
    localparam int BIAS_DEPTH = N_DIM;                          // 96  (ADDR_W ≥ 7b)
    localparam int OB_DEPTH   = M_DIM   * (N_DIM / SA_DIM);     // 294
    localparam int AB_DEPTH   = M_DIM   * (N_DIM / SA_DIM);     // 882 (Q + K + V)

    localparam int FMIB_ADDR_W = $clog2(FMIB_DEPTH);
    localparam int WT_ADDR_W   = $clog2(WT_DEPTH);
    localparam int BIAS_ADDR_W = $clog2(BIAS_DEPTH);
    localparam int OB_ADDR_W   = $clog2(OB_DEPTH);
    localparam int AB_ADDR_W   = $clog2(AB_DEPTH);

    localparam int LN_PARAM_ROW_W  = 2 * SA_DIM * DATA_WIDTH;
    localparam int LN_PARAM_ADDR_W = $clog2(LN_MAX_CHUNKS);

    localparam int LN_REQ_SH   = 0;
    localparam int RELU_REQ_SH = 6;

    // Path is relative to the simulator CWD (== repo root, matching other .do files).
    localparam string VEC_DIR = "software_verifications/top/vectors";

    logic clk;
    logic rst_n;
    initial clk = 0;
    always  #5 clk = ~clk;             // 100 MHz

    // Cycle counter (increments every posedge clk after reset)
    int cycle_count;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) cycle_count <= 0;
        else        cycle_count <= cycle_count + 1;
    end

    // FMIB write
    logic                          fmib_wr_en;
    logic [FMIB_ADDR_W-1:0]        fmib_wr_base_addr;
    logic [FMIB_ADDR_W-1:0]        fmib_wr_row_addr;
    logic [FMIB_ADDR_W-1:0]        fmib_wr_col_addr;
    logic signed [DATA_WIDTH-1:0]  fmib_wr_data [SA_DIM];

    // WT write
    logic                          wt_wr_en;
    logic [WT_ADDR_W-1:0]          wt_wr_base_addr;
    logic [WT_ADDR_W-1:0]          wt_wr_row_addr;
    logic [WT_ADDR_W-1:0]          wt_wr_col_addr;
    logic signed [DATA_WIDTH-1:0]  wt_wr_data [SA_DIM];

    // Bias write
    logic                          bias_wr_en;
    logic [BIAS_ADDR_W-1:0]        bias_wr_base_addr;
    logic [BIAS_ADDR_W-1:0]        bias_wr_row_addr;
    logic [BIAS_ADDR_W-1:0]        bias_wr_col_addr;
    logic signed [DATA_WIDTH-1:0]  bias_wr_data [SA_DIM];

    // AGU bases / addresses
    logic [FMIB_ADDR_W-1:0]        agu_rd_fmib_base;
    logic [FMIB_ADDR_W-1:0]        agu_rd_fmib_resid_base;
    logic                          agu_rd_fmib_mode;
    logic                          agu_rd_fmib_resid_mode;
    logic [WT_ADDR_W-1:0]          agu_rd_wt_base;
    logic                          agu_rd_wt_mode;
    logic [BIAS_ADDR_W-1:0]        agu_rd_bias_base;
    logic [BIAS_ADDR_W-1:0]        agu_rd_bias_row_addr;
    logic                          agu_rd_bias_mode;
    logic [OB_ADDR_W-1:0]          agu_wr_ob_base;
    logic [OB_ADDR_W-1:0]          agu_rd_ob_base_addr;
    logic [OB_ADDR_W-1:0]          agu_rd_ob_base_addr_b;
    logic [OB_ADDR_W-1:0]          agu_rd_ob_row_addr;
    logic [OB_ADDR_W-1:0]          agu_rd_ob_col_addr;
    logic                          agu_rd_ob_mode;
    logic [AB_ADDR_W-1:0]          agu_wr_ab_base;

    // AB write-address tracker — see always_ff block after DUT instantiation.
    logic                          ab_trk_clear;
    logic [AB_ADDR_W-1:0]          ab_trk_row;
    logic [AB_ADDR_W-1:0]          ab_trk_col;
    logic [AB_ADDR_W-1:0]          agu_rd_ab_base_a;
    logic [AB_ADDR_W-1:0]          agu_rd_ab_base_b;
    logic [AB_ADDR_W-1:0]          agu_rd_ab_a_col_offset;
    logic [AB_ADDR_W-1:0]          agu_rd_ab_b_col_offset;
    logic                          agu_rd_ab_b_transpose;
    logic [AB_ADDR_W-1:0]          agu_rd_ab_out_base;
    logic [AB_ADDR_W-1:0]          agu_rd_ab_out_row;
    logic [AB_ADDR_W-1:0]          agu_rd_ab_out_col;
    logic                          agu_rd_ab_mode_a;
    logic                          agu_rd_ab_mode_b;
    logic                          agu_rd_ab_out_mode;
    logic signed [DATA_WIDTH-1:0]  ab_out_data [SA_DIM];

    // Control
    logic                          ctrl_sa_start;
    logic [DIM_WIDTH-1:0]          ctrl_sa_m;
    logic [DIM_WIDTH-1:0]          ctrl_sa_n;
    logic [DIM_WIDTH-1:0]          ctrl_sa_k;
    logic [1:0]                    ctrl_si_mode;
    logic [1:0]                    ctrl_twa_mode;
    logic                          ctrl_ob_load_valid;
    logic [2:0]                    ctrl_nl_mode;
    logic                          ctrl_nl_valid;
    logic                          sa_busy;
    logic                          sa_res_valid;
    logic                          sa_res_last;
    logic                          nl_busy;
    logic                          nl_out_valid;

    // Quant + LN cfg
    logic [7:0]                    ctrl_requant_shift;
    logic [LN_CHUNK_CNT_W-1:0]     ctrl_ln_num_chunks;
    logic signed [7:0]             ctrl_ln_z_x;
    logic signed [7:0]             ctrl_ln_z_y;
    logic        [4:0]             ctrl_ln_n_gamma;
    logic [9:0]                    ctrl_ln_param_base_addr;
    logic                          ln_cfg_wen;
    logic [LN_PARAM_ADDR_W-1:0]    ln_cfg_addr;
    logic signed [LN_PARAM_ROW_W-1:0] ln_data;

    // GELU / AttnMask / Softmax (unused — tied off)
    logic signed [15:0]            ctrl_gelu_q_scale;
    logic                          ctrl_am_start_mat;
    logic                          ctrl_am_is_last_row_win;
    logic                          ctrl_am_is_last_col_win;

    // ------------------------------------------------------------------------
    // DUT instance
    // ------------------------------------------------------------------------
    processing_core #(
        .DATA_WIDTH      (DATA_WIDTH),
        .ACC_WIDTH       (ACC_WIDTH),
        .DIM_WIDTH       (DIM_WIDTH),
        .SA_DIM          (SA_DIM),
        .LN_MAX_CHUNKS   (LN_MAX_CHUNKS),
        .LN_PARAM_DEPTH  (LN_PARAM_DEPTH),
        .LN_CHUNK_CNT_W  (LN_CHUNK_CNT_W),
        .SM_VECTOR_DIM   (SM_VECTOR_DIM),
        .SM_ROW_LEN_W    (SM_ROW_LEN_W),
        .FMIB_DEPTH      (FMIB_DEPTH),
        .FMIB_ROW_STRIDE (FMIB_ROW_STRIDE),
        .WT_DEPTH        (WT_DEPTH),
        .WT_ROW_STRIDE   (WT_ROW_STRIDE),
        .BIAS_DEPTH      (BIAS_DEPTH),
        .BIAS_ROW_STRIDE (BIAS_ROW_STRIDE),
        .OB_DEPTH        (OB_DEPTH),
        .OB_ROW_STRIDE   (OB_ROW_STRIDE),
        .AB_DEPTH        (AB_DEPTH),
        .AB_ROW_STRIDE   (AB_ROW_STRIDE)
    ) dut (
        .clk                    (clk),
        .soft_reset             (1'b0),
        .rst_n                  (rst_n),
        .fmib_wr_en             (fmib_wr_en),
        .fmib_wr_base_addr      (fmib_wr_base_addr),
        .fmib_wr_row_addr       (fmib_wr_row_addr),
        .fmib_wr_col_addr       (fmib_wr_col_addr),
        .fmib_wr_data           (fmib_wr_data),
        .wt_wr_en               (wt_wr_en),
        .wt_wr_base_addr        (wt_wr_base_addr),
        .wt_wr_row_addr         (wt_wr_row_addr),
        .wt_wr_col_addr         (wt_wr_col_addr),
        .wt_wr_data             (wt_wr_data),
        .bias_wr_en             (bias_wr_en),
        .bias_wr_base_addr      (bias_wr_base_addr),
        .bias_wr_row_addr       (bias_wr_row_addr),
        .bias_wr_col_addr       (bias_wr_col_addr),
        .bias_wr_data           (bias_wr_data),
        .agu_rd_fmib_base       (agu_rd_fmib_base),
        .agu_rd_fmib_resid_base (agu_rd_fmib_resid_base),
        .agu_rd_fmib_mode       (agu_rd_fmib_mode),
        .agu_rd_fmib_resid_mode (agu_rd_fmib_resid_mode),
        .agu_rd_wt_base         (agu_rd_wt_base),
        .agu_rd_wt_mode         (agu_rd_wt_mode),
        .agu_rd_bias_base       (agu_rd_bias_base),
        .agu_rd_bias_row_addr   (agu_rd_bias_row_addr),
        .agu_rd_bias_mode       (agu_rd_bias_mode),
        .agu_wr_ob_base         (agu_wr_ob_base),
        .agu_rd_ob_base_addr    (agu_rd_ob_base_addr),
        .agu_rd_ob_base_addr_b  (agu_rd_ob_base_addr_b),
        .agu_rd_ob_row_addr     (agu_rd_ob_row_addr),
        .agu_rd_ob_col_addr     (agu_rd_ob_col_addr),
        .agu_rd_ob_mode         (agu_rd_ob_mode),
        .agu_wr_ab_base         (agu_wr_ab_base),
        .agu_wr_ab_row          (ab_trk_row),
        .agu_wr_ab_col          (ab_trk_col),
        .agu_rd_ab_base_a       (agu_rd_ab_base_a),
        .agu_rd_ab_base_b       (agu_rd_ab_base_b),
        .agu_rd_ab_a_col_offset (agu_rd_ab_a_col_offset),
        .agu_rd_ab_b_col_offset (agu_rd_ab_b_col_offset),
        .agu_rd_ab_b_transpose  (agu_rd_ab_b_transpose),
        .agu_rd_ab_out_base     (agu_rd_ab_out_base),
        .agu_rd_ab_out_row      (agu_rd_ab_out_row),
        .agu_rd_ab_out_col      (agu_rd_ab_out_col),
        .agu_rd_ab_mode_a       (agu_rd_ab_mode_a),
        .agu_rd_ab_mode_b       (agu_rd_ab_mode_b),
        .agu_rd_ab_out_mode     (agu_rd_ab_out_mode),
        .ab_out_data            (ab_out_data),
        .ctrl_sa_start          (ctrl_sa_start),
        .ctrl_sa_m              (ctrl_sa_m),
        .ctrl_sa_n              (ctrl_sa_n),
        .ctrl_sa_k              (ctrl_sa_k),
        .ctrl_si_mode           (ctrl_si_mode),
        .ctrl_twa_mode          (ctrl_twa_mode),
        .ctrl_ob_load_valid     (ctrl_ob_load_valid),
        .ctrl_nl_mode           (ctrl_nl_mode),
        .ctrl_nl_valid          (ctrl_nl_valid),
        .sa_busy                (sa_busy),
        .sa_res_valid           (sa_res_valid),
        .sa_res_last            (sa_res_last),
        .nl_busy                (nl_busy),
        .nl_out_valid           (nl_out_valid),
        .ctrl_requant_shift     (ctrl_requant_shift),
        .ctrl_ln_num_chunks     (ctrl_ln_num_chunks),
        .ctrl_ln_z_x            (ctrl_ln_z_x),
        .ctrl_ln_z_y            (ctrl_ln_z_y),
        .ctrl_ln_n_gamma        (ctrl_ln_n_gamma),
        .ln_param_wr_en         (ln_cfg_wen),
        .ln_param_wr_addr       (ln_cfg_addr),
        .ln_param_wr_data       (ln_data),
        .ctrl_gelu_q_scale      (ctrl_gelu_q_scale),
        .ctrl_am_start_mat      (ctrl_am_start_mat),
        .ctrl_am_use_shift_win  (1'b0),
        .ctrl_am_is_last_row_win(ctrl_am_is_last_row_win),
        .ctrl_am_is_last_col_win(ctrl_am_is_last_col_win)
    );

    // ------------------------------------------------------------------------
    // TB-local stimulus & expected memories  (loaded via $readmemh, then
    // walked into the BRAMs through the DUT's write ports — see preload_*).
    // ------------------------------------------------------------------------
    // FMIB image is preloaded as SA_DIM-tall column vectors. The skewed-bank
    // wrapper maps those column vectors into banks so both SA column reads and
    // TWA row reads can be served without a register-file transpose.
    // Source layout (matches gen_golden_model.transpose_by_tile):
    //     mem_a_t[(m_tile_idx*K_DIM + k)*SA_DIM + r] = A[m_tile_idx*SA_DIM+r][k]
    logic [7:0] mem_a_t     [0:M_TILES*K_DIM*SA_DIM-1];
    logic [7:0] mem_b       [0:K_DIM*N_DIM-1];
    logic [7:0] mem_bias    [0:N_DIM-1];
    logic [7:0] mem_gamma   [0:K_DIM-1];
    logic [7:0] mem_beta    [0:K_DIM-1];
    logic [7:0] mem_expect  [0:M_DIM*N_DIM-1];

    // ------------------------------------------------------------------------
    // AB write-address tracker.
    //
    // The Activation Buffer's BRAM is an `always_ff @posedge clk` that samples
    // `wr_en (= nl_out_valid)`, `wr_addr` and `wr_data` *in the active region*
    // of every clock edge — i.e. it sees the value of nl_out_valid produced by
    // the previous cycle's NBA region.  If the AB write address is driven from
    // a TB process that resumes from `@(posedge clk)` and increments based on
    // the *post-NBA* value of nl_out_valid, the BRAM and the TB drift by one
    // chunk: the first chunk is lost, every subsequent chunk lands one slot
    // too late, and column 0..15 of every row reads back as 0 — which is
    // exactly the failure pattern we observed (~16 mismatches × 49 rows).
    //
    // To eliminate the race, the AB write address is sourced from THIS
    // always_ff: it samples `nl_out_valid` in the same scheduling region as
    // the BRAM, so the address advance and the actual write fire on the same
    // edge with consistent values.  The tracker is reset to (0, 0) by a
    // one-cycle `ab_trk_clear` pulse at the start of every NL pass.
    // ------------------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ab_trk_row <= '0;
            ab_trk_col <= '0;
        end else if (ab_trk_clear) begin
            ab_trk_row <= '0;
            ab_trk_col <= '0;
        end else if (nl_out_valid) begin
            if (int'(ab_trk_col) + SA_DIM >= N_DIM) begin
                ab_trk_col <= '0;
                ab_trk_row <= ab_trk_row + AB_ADDR_W'(1);
            end else begin
                ab_trk_col <= ab_trk_col + AB_ADDR_W'(SA_DIM);
            end
        end
    end

    // ------------------------------------------------------------------------
    // Reset & default-value initialiser
    // ------------------------------------------------------------------------
    task automatic clear_inputs();
        fmib_wr_en              = 0;
        fmib_wr_base_addr       = 0;
        fmib_wr_row_addr        = 0;
        fmib_wr_col_addr        = 0;
        wt_wr_en                = 0;
        wt_wr_base_addr         = 0;
        wt_wr_row_addr          = 0;
        wt_wr_col_addr          = 0;
        bias_wr_en              = 0;
        bias_wr_base_addr       = 0;
        bias_wr_row_addr        = 0;
        bias_wr_col_addr        = 0;
        for (int i = 0; i < SA_DIM; i++) begin
            fmib_wr_data[i] = '0;
            wt_wr_data[i]   = '0;
            bias_wr_data[i] = '0;
            ln_data[i] = '0;
        end
        agu_rd_fmib_base        = 0;
        agu_rd_fmib_resid_base  = 0;
        agu_rd_fmib_mode        = 1'b1;
        agu_rd_fmib_resid_mode  = 1'b0;
        agu_rd_wt_base          = 0;
        agu_rd_wt_mode          = 1'b0;
        agu_rd_bias_base        = 0;
        agu_rd_bias_row_addr    = 0;   // 1-D bias: always row 0
        agu_rd_bias_mode        = 1'b0;
        agu_wr_ob_base          = 0;
        agu_rd_ob_base_addr     = 0;
        agu_rd_ob_base_addr_b   = 0;
        agu_rd_ob_row_addr      = 0;
        agu_rd_ob_col_addr      = 0;
        agu_rd_ob_mode          = 1'b0;
        agu_wr_ab_base          = 0;
        agu_rd_ab_base_a        = 0;
        agu_rd_ab_base_b        = 0;
        agu_rd_ab_a_col_offset  = 0;
        agu_rd_ab_b_col_offset  = 0;
        agu_rd_ab_b_transpose   = 0;
        agu_rd_ab_out_base      = 0;
        agu_rd_ab_out_row       = 0;
        agu_rd_ab_out_col       = 0;
        agu_rd_ab_mode_a        = 1'b1;
        agu_rd_ab_mode_b        = 1'b0;
        agu_rd_ab_out_mode      = 1'b0;
        ctrl_sa_start           = 0;
        ctrl_sa_m               = 0;
        ctrl_sa_n               = 0;
        ctrl_sa_k               = 0;
        ctrl_si_mode            = 2'b00;
        ctrl_twa_mode           = 2'b00;
        ctrl_ob_load_valid      = 0;
        ctrl_nl_mode            = 3'd0;
        ctrl_nl_valid           = 0;
        ctrl_requant_shift      = 8'd0;
        ctrl_ln_num_chunks      = LN_CHUNK_CNT_W'(LN_NUM_CHUNKS);
        ctrl_ln_z_x             = '0;
        ctrl_ln_z_y             = '0;
        ctrl_ln_n_gamma         = '0;
        ctrl_ln_param_base_addr = 10'd0;
        ln_cfg_wen              = 0;
        ln_cfg_addr             = 0;
        ctrl_gelu_q_scale       = 16'sd0;
        ctrl_am_start_mat       = 0;
        ctrl_am_is_last_row_win = 0;
        ctrl_am_is_last_col_win = 0;
    endtask

    task automatic preload_fmib();
        $display("[%0t] preload_fmib: writing %0d M-tiles x %0d K-cols transposed into FMIB",
                 $time, M_TILES, K_DIM);
        @(posedge clk);
        for (int mt = 0; mt < M_TILES; mt++) begin
            for (int k = 0; k < K_DIM; k++) begin
                fmib_wr_en        <= 1'b1;
                fmib_wr_base_addr <= '0;
                fmib_wr_row_addr  <= FMIB_ADDR_W'(mt * SA_DIM);
                fmib_wr_col_addr  <= FMIB_ADDR_W'(k);
                for (int i = 0; i < SA_DIM; i++)
                    fmib_wr_data[i] <= signed'(mem_a_t[(mt*K_DIM + k)*SA_DIM + i]);
                @(posedge clk);
            end
        end
        fmib_wr_en <= 1'b0;
    endtask

    task automatic preload_wt();
        $display("[%0t] preload_wt: writing %0dx%0d INT8 into Weights Buffer", $time, K_DIM, N_DIM);
        @(posedge clk);
        for (int r = 0; r < K_DIM; r++) begin
            for (int cw = 0; cw < (N_DIM/SA_DIM); cw++) begin
                wt_wr_en        <= 1'b1;
                wt_wr_base_addr <= '0;
                wt_wr_row_addr  <= WT_ADDR_W'(r);
                wt_wr_col_addr  <= WT_ADDR_W'(cw * SA_DIM);
                for (int i = 0; i < SA_DIM; i++)
                    wt_wr_data[i] <= signed'(mem_b[r*N_DIM + cw*SA_DIM + i]);
                @(posedge clk);
            end
        end
        wt_wr_en <= 1'b0;
    endtask

    task automatic preload_bias();
        // Bias is an N-vector; we model it as a single "row 0" of N elements
        // and read it at sa_res_col_addr (==n_offset) during matmul.
        $display("[%0t] preload_bias: writing %0d INT8 bias values", $time, N_DIM);
        @(posedge clk);
        for (int cw = 0; cw < (N_DIM/SA_DIM); cw++) begin
            bias_wr_en        <= 1'b1;
            bias_wr_base_addr <= '0;
            bias_wr_row_addr  <= '0;
            bias_wr_col_addr  <= BIAS_ADDR_W'(cw * SA_DIM);
            for (int i = 0; i < SA_DIM; i++)
                bias_wr_data[i] <= signed'(mem_bias[cw*SA_DIM + i]);
            @(posedge clk);
        end
        bias_wr_en <= 1'b0;
    endtask

    task automatic run_matmul_pass();
        int sa_start_cycle, sa_end_cycle;
        $display("[%0t] === Phase 4: FMIB x WT + bias -> OB ===", $time);
        @(posedge clk);
        ctrl_si_mode           <= 2'b00;     // FMIB x Weights
        ctrl_twa_mode          <= 2'b01;     // Add bias
        ctrl_nl_mode           <= 3'd0;
        ctrl_nl_valid          <= 1'b0;
        agu_rd_fmib_base       <= '0;
        agu_rd_wt_base         <= '0;
        agu_rd_bias_base       <= '0;
        agu_rd_bias_row_addr   <= '0;  // 1-D GEMM bias: always row 0
        agu_wr_ob_base         <= '0;
        ctrl_sa_m              <= DIM_WIDTH'(M_DIM);
        ctrl_sa_n              <= DIM_WIDTH'(N_DIM);
        ctrl_sa_k              <= DIM_WIDTH'(K_DIM);
        @(posedge clk);
        ctrl_sa_start <= 1'b1;
        sa_start_cycle = cycle_count;
        @(posedge clk);
        ctrl_sa_start <= 1'b0;
        wait (sa_res_last == 1'b1);
        sa_end_cycle = cycle_count;
        @(posedge clk);
        $display("[%0t] MATMUL done — systolic array took %0d cycles",
                 $time, sa_end_cycle - sa_start_cycle);
    endtask

    task automatic run_relu_pass();
        $display("[%0t] === Phase 5: ReLU OB -> AB ===", $time);
        @(posedge clk);
        ctrl_nl_mode       <= 3'd2;
        ctrl_requant_shift <= 8'(RELU_REQ_SH);
        agu_wr_ab_base     <= '0;
        // Reset AB write tracker to (row=0, col=0) for this pass.
        ab_trk_clear       <= 1'b1;
        @(posedge clk);
        ab_trk_clear       <= 1'b0;

        for (int row = 0; row < M_DIM; row++) begin
            int feed_idx;
            int captured;
            feed_idx   = 0;
            captured   = 0;

            // Stream chunks; ReLU has 1-cycle latency (requantizer register).
            // AB write address is owned by the tracker.
            while (captured < (N_DIM/SA_DIM)) begin
                if (feed_idx < (N_DIM/SA_DIM)) begin
                    ctrl_nl_valid       <= 1'b1;
                    agu_rd_ob_base_addr <= '0;
                    agu_rd_ob_row_addr  <= OB_ADDR_W'(row);
                    agu_rd_ob_col_addr  <= OB_ADDR_W'(feed_idx * SA_DIM);
                    feed_idx++;
                end else begin
                    ctrl_nl_valid <= 1'b0;
                end
                @(posedge clk);
                if (nl_out_valid)
                    captured++;
            end
            ctrl_nl_valid <= 1'b0;
        end
        @(posedge clk);
        $display("[%0t] ReLU done", $time);
    endtask

    int err_cnt;
    int chk_cnt;

    task automatic run_readback_check();
        $display("[%0t] === Phase 6: Readback shared AB Port B vs expected_out ===", $time);
        err_cnt = 0;
        chk_cnt = 0;
        @(posedge clk);
        agu_rd_ab_out_base <= '0;
        for (int row = 0; row < M_DIM; row++) begin
            for (int cw = 0; cw < (N_DIM/SA_DIM); cw++) begin
            agu_rd_ab_out_row <= AB_ADDR_W'(row);
            agu_rd_ab_out_col <= AB_ADDR_W'(cw * SA_DIM);
                @(posedge clk);  // address registered into BRAM on this edge
                @(posedge clk);  // data available after registered read latency
                for (int i = 0; i < SA_DIM; i++) begin
                    automatic logic signed [7:0] got = ab_out_data[i];
                    automatic logic signed [7:0] exp = signed'(mem_expect[row*N_DIM + cw*SA_DIM + i]);
                    chk_cnt++;
                    if (got !== exp) begin
                        if (err_cnt < 32)
                            $display("  MISMATCH row=%0d col=%0d  got=%0d exp=%0d",
                                     row, cw*SA_DIM+i, $signed(got), $signed(exp));
                        err_cnt++;
                    end
                end
            end
        end
        $display("[%0t] Readback complete: %0d / %0d checks failed", $time, err_cnt, chk_cnt);
    endtask

    initial begin
        // Dump waves only if requested
        if ($test$plusargs("DUMP")) begin
            $dumpfile("tb_processing_core.vcd");
            $dumpvars(0, tb_processing_core);
        end

        // Default tracker control — cleared from reset until the first NL pass.
        ab_trk_clear = 1'b0;

        // Load stimulus / expected vectors into TB-local memories.
        // input_a_t.mem holds A pre-transposed-by-tile (see header in
        // gen_golden_model.py).  input_a.mem (row-major) is intentionally NOT
        // loaded — it is emitted only for debugging / reference.
        $readmemh({VEC_DIR, "/input_a_t.mem"},    mem_a_t);
        $readmemh({VEC_DIR, "/weights.mem"},      mem_b);
        $readmemh({VEC_DIR, "/bias.mem"},         mem_bias);
        $readmemh({VEC_DIR, "/gamma.mem"},        mem_gamma);
        $readmemh({VEC_DIR, "/beta.mem"},         mem_beta);
        $readmemh({VEC_DIR, "/expected_out.mem"}, mem_expect);

        // Reset
        clear_inputs();
        rst_n = 1'b0;
        repeat (8) @(posedge clk);
        rst_n = 1'b1;
        repeat (4) @(posedge clk);

        // Phase 1: preload all on-chip BRAMs through the write ports
        preload_fmib();
        preload_wt();
        preload_bias();
        // LN params left un-loaded — the LN/skip phases are disabled below.
        @(posedge clk);

        // Phase 2 (SKIP) and Phase 3 (LN) are intentionally skipped: the SA
        // requires A laid out column-major-by-tile (which the transposed FMIB
        // already provides), but LN writes AB row-major.  Re-enabling these
        // phases requires an AB-side transpose unit — see KNOWN ISSUE in repo
        // notes.  The matmul phase below reads A directly from FMIB instead.

        // Phase 4 : MATMUL FMIB x WT + bias -> OB
        run_matmul_pass();
        repeat (4) @(posedge clk);

        // Phase 5 : ReLU   OB -> AB
        run_relu_pass();
        repeat (4) @(posedge clk);

        // Phase 6 : compare AB Port-C readback vs expected_out
        run_readback_check();

        if (err_cnt == 0)
            $display("\n*** TEST PASSED *** (%0d/%0d outputs match)\n", chk_cnt, chk_cnt);
        else
            $display("\n*** TEST FAILED *** (%0d / %0d mismatches)\n", err_cnt, chk_cnt);

        $finish;
    end

    // Safety watchdog
    initial begin
        #5_000_000;
        $display("[%0t] *** TIMEOUT — simulation watchdog ***", $time);
        $finish;
    end

endmodule
