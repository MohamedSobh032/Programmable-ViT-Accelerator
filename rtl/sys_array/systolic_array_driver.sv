// =============================================================================
// systolic_array_driver
// =============================================================================
// Top-level memory-interface wrapper for systolic_array_core.  Converts flat
// (M, N, K) tiled matrix multiply requests into time-multiplexed BRAM reads
// and routes tile outputs to the downstream result bus.
//
// BRAM read latency compensation:
//   systolic_array_controller issues feed_valid one cycle before the data is
//   needed.  a_row_data and b_col_data arrive with one read-latency cycle.
//   Two pipeline stages (issue-->q and q-->pipe) absorb this latency so the PE
//   grid sees valid data on the exact cycle it expects it.
//
//   a_feed / b_feed:  combinational: mask off inactive rows/cols with 0
//   *_q registers:    capture controller issue signals
//   *_pipe registers: data arrives here from BRAM (aligned to feed_valid_pipe)
//
// M/N/K capture:
//   M_size_run, N_size_run, K_size_run are latched from the input ports on the
//   cycle start_mul fires to keep the dimensions stable for the entire multiply.
//
// Result mux (res_data):
//   Per-column, drain_bank_lane[c] selects acc_bank1 or acc_bank0 for column c
//   to match the tile that has just retired.  write_row indexes the M axis.
//   res_row_addr = drain_m_offset + write_row, res_col_addr = drain_n_offset.
//
// Upstream: matrix_multiply_unit (start_mul, M/N/K, feed_valid, a/b BRAMs)
// Downstream: matmul_epilogue_pipeline (res_data/row/col/valid/last)
// =============================================================================

module systolic_array_driver #(
    parameter int ROW,
    parameter int COL,
    parameter int DATA_WIDTH,
    parameter int ACC_WIDTH,
    parameter int DIM_WIDTH = 16
) (
    input  logic                         clk,
    input  logic                         rst_n,
    input  logic                         soft_reset,

    // Control
    input  logic                         start_mul,
    input  logic [DIM_WIDTH-1:0]         M_size,
    input  logic [DIM_WIDTH-1:0]         N_size,
    input  logic [DIM_WIDTH-1:0]         K_size,
    input  logic                         feed_valid,
    input  logic                         n_major_order, // 1: B-stationary weight reuse order
    input  logic                         a_unsigned,

    // A-matrix read port
    output logic [DIM_WIDTH-1:0]         a_row_addr,
    output logic [DIM_WIDTH-1:0]         a_col_addr,
    input  logic signed [DATA_WIDTH-1:0] a_row_data [ROW],

    // B-matrix read port
    output logic [DIM_WIDTH-1:0]         b_row_addr,
    output logic [DIM_WIDTH-1:0]         b_col_addr,
    output logic [DIM_WIDTH-1:0]         b_req_col_addr,
    input  logic signed [DATA_WIDTH-1:0] b_col_data [COL],

    // Result write port
    output logic [DIM_WIDTH-1:0]         res_row_addr,
    output logic [DIM_WIDTH-1:0]         res_col_addr,
    output logic signed [ACC_WIDTH-1:0]  res_data [COL],
    output logic                         res_valid,
    output logic                         res_last,

    // Status
    output logic                         busy
);

    logic [DIM_WIDTH-1:0]              feed_m_offset;
    logic [DIM_WIDTH-1:0]              feed_n_offset;
    logic [DIM_WIDTH-1:0]              feed_req_n_offset;
    logic [DIM_WIDTH-1:0]              feed_count;
    logic [DIM_WIDTH-1:0]              drain_m_offset;
    logic [DIM_WIDTH-1:0]              drain_n_offset;
    logic [DIM_WIDTH-1:0]              write_row;
    logic [COL-1:0]                    drain_bank_lane;
    logic                              feed_issue_valid;
    logic                              feed_last_issue;
    logic                              feed_valid_q;
    logic                              feed_last_q;
    logic [ROW-1:0]                    row_active_issue;
    logic [COL-1:0]                    col_active_issue;
    logic [ROW-1:0]                    row_active_q;
    logic [COL-1:0]                    col_active_q;
    logic signed [DATA_WIDTH-1:0]      a_feed [ROW];
    logic signed [DATA_WIDTH-1:0]      b_feed [COL];
    logic signed [DATA_WIDTH-1:0]      a_feed_pipe [ROW];
    logic signed [DATA_WIDTH-1:0]      b_feed_pipe [COL];
    logic                              feed_valid_pipe;
    logic                              feed_last_pipe;
    logic [COL-1:0]                    col_active_pipe;
    logic                              clear_acc;
    logic                              tile_done;
    logic                              sa_start_req;
    logic                              a_unsigned_run;
    logic [DIM_WIDTH-1:0]              M_size_run;
    logic [DIM_WIDTH-1:0]              N_size_run;
    logic [DIM_WIDTH-1:0]              K_size_run;
    logic signed [ACC_WIDTH-1:0]       acc_bank0 [ROW][COL];
    logic signed [ACC_WIDTH-1:0]       acc_bank1 [ROW][COL];
    localparam int ROW_IDX_W = (ROW > 1) ? $clog2(ROW) : 1;
    localparam int COL_IDX_W = (COL > 1) ? $clog2(COL) : 1;
    logic [ROW_IDX_W-1:0]              done_row_index;
    logic [COL_IDX_W-1:0]              done_col_index;

    // B-stationary mode: a B column tile is held while A row tiles stream across
    // it.  The controller captures n_major_order on start_mul so that all tile
    // sequencing remains consistent even if the port value changes mid-multiply.

    assign sa_start_req = start_mul && !soft_reset;

    always_comb begin
        // Address generation: combinationally derived from controller offsets.
        // feed_count advances each K-beat; feed_*_offset changes per tile.
        a_row_addr = feed_m_offset;
        a_col_addr = feed_count;          // K index for A (row offset into weight col)
        b_row_addr = feed_count;          // K index for B (row into weight matrix)
        b_col_addr = feed_n_offset;       // N tile base for B
        b_req_col_addr = feed_req_n_offset; // Look-ahead N address for WT PIPO prefetch
    end

    always_comb begin
        // Mask inactive rows/cols with zero so partial-tile PE rows/cols do not
        // accumulate garbage from uninitialised BRAM entries.
        a_feed[0] = a_row_data[0];
        for (int r = 1; r < ROW; r++)
            a_feed[r] = row_active_q[r] ? a_row_data[r] : '0;
        b_feed[0] = b_col_data[0];
        for (int c = 1; c < COL; c++)
            b_feed[c] = col_active_q[c] ? b_col_data[c] : '0;
    end

    // Result output mux - selects the committed accumulator bank per column.
    always_comb begin
        res_row_addr = drain_m_offset + write_row;
        res_col_addr = drain_n_offset;
        for (int c = 0; c < COL; c++) begin
            if (drain_bank_lane[c])
                res_data[c] = acc_bank1[write_row][c];
            else
                res_data[c] = acc_bank0[write_row][c];
        end
    end

    systolic_array_controller #(
        .ROW       (ROW),
        .COL       (COL),
        .DIM_WIDTH (DIM_WIDTH)
    ) u_controller (
        .clk             (clk),
        .rst_n           (rst_n),
        .soft_reset      (soft_reset),
        .start_mul       (sa_start_req),
        .M_size          (M_size_run),
        .N_size          (N_size_run),
        .K_size          (K_size_run),
        .tile_done       (tile_done),
        .feed_ready      (feed_valid),
        .n_major_order   (n_major_order),
        .feed_m_offset   (feed_m_offset),
        .feed_n_offset   (feed_n_offset),
        .feed_req_n_offset(feed_req_n_offset),
        .feed_count      (feed_count),
        .feed_row_active (row_active_issue),
        .feed_col_active (col_active_issue),
        .drain_m_offset  (drain_m_offset),
        .drain_n_offset  (drain_n_offset),
        .write_row       (write_row),
        .drain_bank_lane (drain_bank_lane),
        .done_row_index  (done_row_index),
        .done_col_index  (done_col_index),
        .feed_valid      (feed_issue_valid),
        .feed_last       (feed_last_issue),
        .clear_acc       (clear_acc),
        .res_valid       (res_valid),
        .res_last        (res_last),
        .busy            (busy)
    );

    // Two-stage input pipeline to compensate for BRAM read latency.
    // Stage 1 (q): controller issue signals
    // Stage 2 (pipe): BRAM output arrives here, aligned with feed_valid_pipe
    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            feed_valid_q <= '0;
            feed_last_q <= '0;
            row_active_q <= '0;
            col_active_q <= '0;
            feed_valid_pipe <= '0;
            feed_last_pipe <= '0;
            col_active_pipe <= '0;
            for (int r = 0; r < ROW; r++)
                a_feed_pipe[r] <= '0;
            for (int c = 0; c < COL; c++)
                b_feed_pipe[c] <= '0;
            a_unsigned_run <= 1'b0;
            M_size_run <= '0;
            N_size_run <= '0;
            K_size_run <= '0;
        end else begin
            feed_valid_q <= feed_issue_valid;
            feed_last_q <= feed_last_issue;
            row_active_q <= row_active_issue;
            col_active_q <= col_active_issue;
            feed_valid_pipe <= feed_valid_q;
            feed_last_pipe <= feed_last_q;
            col_active_pipe <= col_active_q;
            for (int r = 0; r < ROW; r++)
                a_feed_pipe[r] <= a_feed[r];
            for (int c = 0; c < COL; c++)
                b_feed_pipe[c] <= b_feed[c];
            if (sa_start_req && !busy) begin
                a_unsigned_run <= a_unsigned;
                M_size_run <= M_size;
                N_size_run <= N_size;
                K_size_run <= K_size;
            end
        end
    end

    systolic_array_core #(
        .ROW        (ROW),
        .COL        (COL),
        .DATA_WIDTH (DATA_WIDTH),
        .ACC_WIDTH  (ACC_WIDTH),
        .DIM_WIDTH  (DIM_WIDTH)
    ) u_core (
        .clk             (clk),
        .rst_n           (rst_n),
        .clear_acc       (clear_acc),
        .a_unsigned      (a_unsigned_run),
        .feed_valid      (feed_valid_pipe),
        .feed_last       (feed_last_pipe),
        .col_active      (col_active_pipe),
        .done_row_index  (done_row_index),
        .done_col_index  (done_col_index),
        .a_feed          (a_feed_pipe),
        .b_feed          (b_feed_pipe),
        .acc_bank0       (acc_bank0),
        .acc_bank1       (acc_bank1),
        .tile_done       (tile_done)
    );

endmodule