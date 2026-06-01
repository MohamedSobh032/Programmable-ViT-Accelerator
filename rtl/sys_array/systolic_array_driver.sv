// =============================================================================
// systolic_array_driver (v3 — Overlapped Feed/Drain)
// =============================================================================
// Wraps systolic_array_core with:
//   1. SRAM-style streaming memory interface (no flat matrix ports).
//   2. Continuous K-dimension feeding with one-tile feed/drain overlap.
//   3. Serialized result output (one tile-row per cycle).
//   4. M/N spatial tiling for arbitrarily large matrices.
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
    input  logic                         res_ready,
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

    // B-stationary mode keeps a B column tile fixed while A row tiles stream
    // across it. The controller latches this per run so launch, retire, and
    // prefetch address ownership stay phase-stable.

    assign sa_start_req = start_mul && !soft_reset;

    always_comb begin
        a_row_addr = feed_m_offset;
        a_col_addr = feed_count;
        b_row_addr = feed_count;
        b_col_addr = feed_n_offset;
        b_req_col_addr = feed_req_n_offset;
    end

    always_comb begin
        a_feed[0] = a_row_data[0];
        for (int r = 1; r < ROW; r++)
            a_feed[r] = row_active_q[r] ? a_row_data[r] : '0;
        b_feed[0] = b_col_data[0];
        for (int c = 1; c < COL; c++)
            b_feed[c] = col_active_q[c] ? b_col_data[c] : '0;
    end

    // Result output mux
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
        .res_ready       (res_ready),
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