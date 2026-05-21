// ============================================================================
// tb_buffer_subsystem_unaligned
// ============================================================================
// Focused unit testbench for buffer_subsystem's tail-lane masking logic.
// Drives the MRU/DMA write ports directly (no mem_controller, no
// processing_core) and snoops the preload write ports.
//
// Scenario: cfg_m_dim = 49, SA_DIM = 16  (Swin-T window matmul case).
//   - 49 = 3*16 + 1, so each row needs ceil(49/16)=4 beats along the
//     vector axis. The tail beat carries 1 valid lane + 15 garbage lanes.
//
// Three sub-tests, one per channel:
//   T1: WT   (MODE_ROW, vector spans cols) — col_q walks 0,16,32,48
//   T2: BIAS (MODE_ROW, vector spans cols) — col_q walks 0,16,32,48
//   T3: FMIB (MODE_COL, vector spans rows) — row_q walks 0,16,32,48
//
// Pass criteria for every commit:
//   - Exactly 4 commits per logical row.
//   - On commits where col_q (or row_q for FMIB) ∈ {0,16,32}: all 16 lanes
//     equal the known data pattern (no spurious masking).
//   - On the tail commit (axis_off=48): lane 0 equals the data pattern,
//     lanes 1..15 are zero (DMA garbage masked off).
//   - After a full row, the col counter (or row for FMIB) wraps to 0 and
//     the row counter (or col for FMIB) increments by 1.
// ============================================================================

`timescale 1ns/1ps

module tb_buffer_subsystem_unaligned;

    // ── Parameters (must match buffer_subsystem defaults) ────────────────
    localparam int SA_DIM       = 16;
    localparam int DATA_WIDTH   = 8;
    localparam int AXI_DATA_W   = 128;
    localparam int BUF_ADDR_W   = 12;
    localparam int FMIB_DEPTH   = 4096;
    localparam int WT_DEPTH     = 4096;
    localparam int BIAS_DEPTH   = 64;
    localparam int AB_DEPTH     = 8192;
    localparam int FMIB_ADDR_W  = $clog2(FMIB_DEPTH);
    localparam int WT_ADDR_W    = $clog2(WT_DEPTH);
    localparam int BIAS_ADDR_W  = $clog2(BIAS_DEPTH);
    localparam int LN_MAX_CHUNKS= 96;
    localparam int LN_PARAM_ADDR_W = $clog2(LN_MAX_CHUNKS);
    localparam int AB_ADDR_W    = $clog2(AB_DEPTH);
    localparam int ELEMS_PER_BEAT  = AXI_DATA_W / DATA_WIDTH;             // 16
    localparam int BEATS_PER_ROW   = (SA_DIM * DATA_WIDTH) / AXI_DATA_W;  // 1

    localparam int DIM_W = 16;

    // Test geometry
    localparam int M_DIM         = 49;                    // unaligned
    localparam int BEATS_PER_LROW= (M_DIM + SA_DIM - 1) / SA_DIM;  // 4
    localparam int N_ROWS        = 3;                     // logical rows per test

    // ── DUT I/O ──────────────────────────────────────────────────────────
    logic                              clk = 0;
    logic                              rst_n = 0;
    logic [DIM_W-1:0]                  cfg_m_dim;

    logic                              unpack_start;
    logic                              pack_start;
    logic [2:0]                        unpack_type;

    logic                              buf_act_a_wr_en;
    logic [AXI_DATA_W-1:0]             buf_act_a_wr_data;

    logic                              buf_wt_a_wr_en;
    logic [AXI_DATA_W-1:0]             buf_wt_a_wr_data;

    logic                              buf_bias_a_wr_en;
    logic [AXI_DATA_W-1:0]             buf_bias_a_wr_data;

    logic [BUF_ADDR_W-1:0]             mwu_beat_idx;
    logic [AXI_DATA_W-1:0]             buf_out_b_rd_data;

    logic                              fmib_wr_en;
    logic [FMIB_ADDR_W-1:0]            fmib_wr_row_addr;
    logic [FMIB_ADDR_W-1:0]            fmib_wr_col_addr;
    logic signed [DATA_WIDTH-1:0]      fmib_wr_data [SA_DIM];

    logic                              wt_wr_en;
    logic [WT_ADDR_W-1:0]              wt_wr_row_addr;
    logic [WT_ADDR_W-1:0]              wt_wr_col_addr;
    logic signed [DATA_WIDTH-1:0]      wt_wr_data [SA_DIM];

    logic                              bias_wr_en;
    logic [BIAS_ADDR_W-1:0]            bias_wr_row_addr;
    logic [BIAS_ADDR_W-1:0]            bias_wr_col_addr;
    logic signed [DATA_WIDTH-1:0]      bias_wr_data [SA_DIM];

    logic [AB_ADDR_W-1:0]              ab_rd_row_c;
    logic [AB_ADDR_W-1:0]              ab_rd_col_c;
    logic signed [DATA_WIDTH-1:0]      ab_out_data [SA_DIM];

    logic                              ln_param_wr_en;
    logic [LN_PARAM_ADDR_W-1:0]        ln_param_wr_addr;
    logic [2*AXI_DATA_W-1:0]           ln_param_wr_data;

    logic                              unpack_busy;
    logic                              pack_busy;

    // ── DUT ──────────────────────────────────────────────────────────────
    buffer_subsystem #(
        .SA_DIM       (SA_DIM),
        .DATA_WIDTH   (DATA_WIDTH),
        .AXI_DATA_W   (AXI_DATA_W),
        .BUF_ADDR_W   (BUF_ADDR_W),
        .FMIB_DEPTH   (FMIB_DEPTH),
        .WT_DEPTH     (WT_DEPTH),
        .BIAS_DEPTH   (BIAS_DEPTH),
        .AB_DEPTH     (AB_DEPTH),
        .LN_MAX_CHUNKS(LN_MAX_CHUNKS),
        .DIM_W        (DIM_W)
    ) dut (
        .clk(clk), .rst_n(rst_n),
        .soft_reset(1'b0),
        .cfg_m_dim(cfg_m_dim),
        .unpack_start(unpack_start),
        .pack_start(pack_start),
        .unpack_type(unpack_type),
        .buf_act_a_wr_en (buf_act_a_wr_en),
        .buf_act_a_wr_data(buf_act_a_wr_data),
        .buf_wt_a_wr_en  (buf_wt_a_wr_en),
        .buf_wt_a_wr_data(buf_wt_a_wr_data),
        .buf_bias_a_wr_en(buf_bias_a_wr_en),
        .buf_bias_a_wr_data(buf_bias_a_wr_data),
        .mwu_beat_idx    (mwu_beat_idx),
        .buf_out_b_rd_data(buf_out_b_rd_data),
        .fmib_wr_en      (fmib_wr_en),
        .fmib_wr_row_addr(fmib_wr_row_addr),
        .fmib_wr_col_addr(fmib_wr_col_addr),
        .fmib_wr_data    (fmib_wr_data),
        .wt_wr_en        (wt_wr_en),
        .wt_wr_row_addr  (wt_wr_row_addr),
        .wt_wr_col_addr  (wt_wr_col_addr),
        .wt_wr_data      (wt_wr_data),
        .bias_wr_en      (bias_wr_en),
        .bias_wr_row_addr(bias_wr_row_addr),
        .bias_wr_col_addr(bias_wr_col_addr),
        .bias_wr_data    (bias_wr_data),
        .ab_rd_row_c     (ab_rd_row_c),
        .ab_rd_col_c     (ab_rd_col_c),
        .ab_out_data     (ab_out_data),
        .ln_param_wr_en  (ln_param_wr_en),
        .ln_param_wr_addr(ln_param_wr_addr),
        .ln_param_wr_data(ln_param_wr_data),
        .unpack_busy     (unpack_busy),
        .pack_busy       (pack_busy)
    );

    // ── Clock ────────────────────────────────────────────────────────────
    always #5 clk = ~clk;

    // ── Bookkeeping ──────────────────────────────────────────────────────
    int errors = 0;
    int commits_seen = 0;

    // Build a 128-bit beat where the lower `valid_lanes` bytes carry the
    // expected pattern (row_idx, beat_idx) and the upper lanes carry
    // garbage (0xFF) to prove masking actually fires.
    function automatic logic [AXI_DATA_W-1:0] make_beat(
        input int row_idx, input int beat_idx, input int valid_lanes);
        logic [AXI_DATA_W-1:0] b;
        b = '0;
        for (int e = 0; e < ELEMS_PER_BEAT; e++) begin
            logic [7:0] byte_val;
            if (e < valid_lanes)
                // Encode (row, beat, lane) into a unique nonzero byte so
                // the checker can verify positional integrity.
                byte_val = 8'((row_idx * 64) + (beat_idx * 16) + e + 1);
            else
                byte_val = 8'hFF;  // garbage — must be masked to 0
            b[e*8 +: 8] = byte_val;
        end
        return b;
    endfunction

    // Per-channel commit checker
    task automatic check_commit(
        input string ch_name,
        input int    expected_axis_off,  // col_q for WT/BIAS, row_q for FMIB
        input int    expected_other,     // row_q for WT/BIAS, col_q for FMIB
        input int    actual_axis_off,
        input int    actual_other,
        input logic signed [DATA_WIDTH-1:0] actual_data [SA_DIM],
        input int    row_idx,
        input int    beat_idx);

        int valid_lanes;
        valid_lanes = (M_DIM - expected_axis_off >= SA_DIM)
                        ? SA_DIM
                        : (M_DIM - expected_axis_off);

        if (actual_axis_off !== expected_axis_off) begin
            $display("[%0t] ERR (%s) axis_off mismatch row=%0d beat=%0d: got %0d expected %0d",
                     $time, ch_name, row_idx, beat_idx, actual_axis_off, expected_axis_off);
            errors++;
        end
        if (actual_other !== expected_other) begin
            $display("[%0t] ERR (%s) other-axis mismatch row=%0d beat=%0d: got %0d expected %0d",
                     $time, ch_name, row_idx, beat_idx, actual_other, expected_other);
            errors++;
        end

        for (int e = 0; e < SA_DIM; e++) begin
            logic signed [DATA_WIDTH-1:0] exp;
            if (e < valid_lanes)
                exp = 8'((row_idx * 64) + (beat_idx * 16) + e + 1);
            else
                exp = '0;  // masked
            if (actual_data[e] !== exp) begin
                $display("[%0t] ERR (%s) lane %0d mismatch row=%0d beat=%0d axis=%0d valid_lanes=%0d: got %0h expected %0h",
                         $time, ch_name, e, row_idx, beat_idx,
                         expected_axis_off, valid_lanes,
                         actual_data[e], exp);
                errors++;
            end
        end
    endtask

    // ── Driver: stream one row's worth of beats on a chosen channel ─────
    task automatic send_row(input int row_idx, input int channel /*0=FMIB,1=WT,2=BIAS*/);
        for (int b = 0; b < BEATS_PER_LROW; b++) begin
            int valid_lanes;
            logic [AXI_DATA_W-1:0] beat;
            valid_lanes = (M_DIM - b*SA_DIM >= SA_DIM) ? SA_DIM : (M_DIM - b*SA_DIM);
            beat = make_beat(row_idx, b, valid_lanes);

            @(posedge clk);
            #1;
            case (channel)
                0: begin buf_act_a_wr_en  = 1'b1; buf_act_a_wr_data  = beat; end
                1: begin buf_wt_a_wr_en   = 1'b1; buf_wt_a_wr_data   = beat; end
                2: begin buf_bias_a_wr_en = 1'b1; buf_bias_a_wr_data = beat; end
            endcase
        end
        @(posedge clk);
        #1;
        buf_act_a_wr_en  = 1'b0;
        buf_wt_a_wr_en   = 1'b0;
        buf_bias_a_wr_en = 1'b0;
    endtask

    // ── Snoopers (sample on rising edge of write enable) ────────────────
    int wt_beat_idx, wt_row_idx;
    int bias_beat_idx, bias_row_idx;
    int fmib_beat_idx, fmib_row_idx;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wt_beat_idx   <= 0; wt_row_idx   <= 0;
            bias_beat_idx <= 0; bias_row_idx <= 0;
            fmib_beat_idx <= 0; fmib_row_idx <= 0;
        end else begin
            // WT
            if (wt_wr_en) begin
                automatic int exp_axis  = wt_beat_idx * SA_DIM;
                automatic int exp_other = wt_row_idx;
                check_commit("WT", exp_axis, exp_other,
                             int'(wt_wr_col_addr), int'(wt_wr_row_addr),
                             wt_wr_data, wt_row_idx, wt_beat_idx);
                commits_seen++;
                if (wt_beat_idx == BEATS_PER_LROW - 1) begin
                    wt_beat_idx <= 0;
                    wt_row_idx  <= wt_row_idx + 1;
                end else begin
                    wt_beat_idx <= wt_beat_idx + 1;
                end
            end

            // BIAS
            if (bias_wr_en) begin
                automatic int exp_axis  = bias_beat_idx * SA_DIM;
                automatic int exp_other = bias_row_idx;
                check_commit("BIAS", exp_axis, exp_other,
                             int'(bias_wr_col_addr), int'(bias_wr_row_addr),
                             bias_wr_data, bias_row_idx, bias_beat_idx);
                commits_seen++;
                if (bias_beat_idx == BEATS_PER_LROW - 1) begin
                    bias_beat_idx <= 0;
                    bias_row_idx  <= bias_row_idx + 1;
                end else begin
                    bias_beat_idx <= bias_beat_idx + 1;
                end
            end

            // FMIB (vector axis is row, "other" is col)
            if (fmib_wr_en) begin
                automatic int exp_axis  = fmib_beat_idx * SA_DIM;
                automatic int exp_other = fmib_row_idx;
                check_commit("FMIB", exp_axis, exp_other,
                             int'(fmib_wr_row_addr), int'(fmib_wr_col_addr),
                             fmib_wr_data, fmib_row_idx, fmib_beat_idx);
                commits_seen++;
                if (fmib_beat_idx == BEATS_PER_LROW - 1) begin
                    fmib_beat_idx <= 0;
                    fmib_row_idx  <= fmib_row_idx + 1;
                end else begin
                    fmib_beat_idx <= fmib_beat_idx + 1;
                end
            end
        end
    end

    // ── Test sequence ────────────────────────────────────────────────────
    initial begin
        // Defaults
        cfg_m_dim          = M_DIM;
        unpack_start       = 1'b0;
        pack_start         = 1'b0;
        unpack_type        = 3'b000;
        buf_act_a_wr_en    = 1'b0;
        buf_act_a_wr_data  = '0;
        buf_wt_a_wr_en     = 1'b0;
        buf_wt_a_wr_data   = '0;
        buf_bias_a_wr_en   = 1'b0;
        buf_bias_a_wr_data = '0;
        mwu_beat_idx       = '0;
        for (int i = 0; i < SA_DIM; i++) ab_out_data[i] = '0;

        // Reset
        repeat (4) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        // ─── T1: WT (MODE_ROW) ──────────────────────────────────────────
        $display("[%0t] T1: WT, M_DIM=%0d, beats/row=%0d", $time, M_DIM, BEATS_PER_LROW);
        @(posedge clk); #1;
        unpack_type  = 3'b001;
        unpack_start = 1'b1;
        @(posedge clk); #1;
        unpack_start = 1'b0;

        for (int r = 0; r < N_ROWS; r++)
            send_row(r, 1);

        repeat (4) @(posedge clk);
        if (wt_row_idx != N_ROWS) begin
            $display("[%0t] ERR T1: only %0d WT rows committed (expected %0d)",
                     $time, wt_row_idx, N_ROWS);
            errors++;
        end

        // ─── T2: BIAS (MODE_ROW) ────────────────────────────────────────
        $display("[%0t] T2: BIAS", $time);
        @(posedge clk); #1;
        unpack_type  = 3'b010;
        unpack_start = 1'b1;
        @(posedge clk); #1;
        unpack_start = 1'b0;

        for (int r = 0; r < N_ROWS; r++)
            send_row(r, 2);

        repeat (4) @(posedge clk);
        if (bias_row_idx != N_ROWS) begin
            $display("[%0t] ERR T2: only %0d BIAS rows committed (expected %0d)",
                     $time, bias_row_idx, N_ROWS);
            errors++;
        end

        // ─── T3: FMIB (MODE_COL) ────────────────────────────────────────
        $display("[%0t] T3: FMIB", $time);
        @(posedge clk); #1;
        unpack_type  = 3'b000;
        unpack_start = 1'b1;
        @(posedge clk); #1;
        unpack_start = 1'b0;

        for (int r = 0; r < N_ROWS; r++)
            send_row(r, 0);

        repeat (4) @(posedge clk);
        if (fmib_row_idx != N_ROWS) begin
            $display("[%0t] ERR T3: only %0d FMIB rows committed (expected %0d)",
                     $time, fmib_row_idx, N_ROWS);
            errors++;
        end

        // ─── Final report ───────────────────────────────────────────────
        repeat (4) @(posedge clk);
        $display("=========================================================");
        $display("[%0t] tb_buffer_subsystem_unaligned: commits=%0d errors=%0d",
                 $time, commits_seen, errors);
        if (errors == 0)
            $display(" >>> PASS <<<");
        else
            $display(" >>> FAIL (%0d errors) <<<", errors);
        $display("=========================================================");
        $finish;
    end

    // Safety timeout
    initial begin
        #50000;
        $display("[%0t] TIMEOUT", $time);
        $finish;
    end

endmodule
