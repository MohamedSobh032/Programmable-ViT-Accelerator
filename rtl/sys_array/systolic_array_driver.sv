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

    // Control
    input  logic                         start_mul,
    input  logic [DIM_WIDTH-1:0]         M_size,
    input  logic [DIM_WIDTH-1:0]         N_size,
    input  logic [DIM_WIDTH-1:0]         K_size,
    input  logic                         feed_valid,
    input  logic                         n_major_order,
    input  logic                         a_unsigned,

    // A-matrix read port
    output logic [DIM_WIDTH-1:0]         a_row_addr,
    output logic [DIM_WIDTH-1:0]         a_col_addr,
    output logic                         a_rd_en,
    input  logic signed [DATA_WIDTH-1:0] a_row_data [ROW],

    // B-matrix read port
    output logic [DIM_WIDTH-1:0]         b_row_addr,
    output logic [DIM_WIDTH-1:0]         b_col_addr,
    output logic [DIM_WIDTH-1:0]         b_req_col_addr,
    output logic                         b_rd_en,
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
    logic                              drain_bank;
    logic                              feed_issue_valid;
    logic                              feed_valid_q;
    logic [ROW-1:0]                    row_active_issue;
    logic [COL-1:0]                    col_active_issue;
    logic [ROW-1:0]                    row_active_q;
    logic [COL-1:0]                    col_active_q;
    logic signed [DATA_WIDTH-1:0]      a_feed [ROW];
    logic signed [DATA_WIDTH-1:0]      b_feed [COL];
    logic                              clear_acc;
    logic [ROW-1:0]                    row_done;
    logic signed [ACC_WIDTH-1:0]       acc_bank0 [ROW][COL];
    logic signed [ACC_WIDTH-1:0]       acc_bank1 [ROW][COL];
    logic [COL-1:0]                    done_col_active;

    always_comb begin
        for (int r = 0; r < ROW; r++)
            row_active_issue[r] = (feed_m_offset + DIM_WIDTH'(r) < M_size);
        for (int c = 0; c < COL; c++)
            col_active_issue[c] = (feed_n_offset + DIM_WIDTH'(c) < N_size);
    end

    always_comb begin
        a_rd_en    = feed_issue_valid;
        b_rd_en    = feed_issue_valid;
        a_row_addr = feed_m_offset;
        a_col_addr = feed_count;
        b_row_addr = feed_count;
        b_col_addr = feed_n_offset;
        b_req_col_addr = feed_req_n_offset;
    end

    always_comb begin
        for (int r = 0; r < ROW; r++)
            a_feed[r] = row_active_q[r] ? a_row_data[r] : '0;
        for (int c = 0; c < COL; c++)
            b_feed[c] = col_active_q[c] ? b_col_data[c] : '0;
    end

    // Result output mux
    always_comb begin
        res_row_addr = drain_m_offset + write_row;
        res_col_addr = drain_n_offset;
        for (int c = 0; c < COL; c++) begin
            if (drain_bank)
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
        .start_mul       (start_mul),
        .M_size          (M_size),
        .N_size          (N_size),
        .K_size          (K_size),
        .row_done        (row_done),
        .feed_ready      (feed_valid),
        .n_major_order   (n_major_order),
        .feed_m_offset   (feed_m_offset),
        .feed_n_offset   (feed_n_offset),
        .feed_req_n_offset(feed_req_n_offset),
        .feed_count      (feed_count),
        .drain_m_offset  (drain_m_offset),
        .drain_n_offset  (drain_n_offset),
        .write_row       (write_row),
        .drain_bank      (drain_bank),
        .done_col_active (done_col_active),
        .feed_valid      (feed_issue_valid),
        .clear_acc       (clear_acc),
        .res_valid       (res_valid),
        .res_last        (res_last),
        .busy            (busy)
    );

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            feed_valid_q <= '0;
            row_active_q <= '0;
            col_active_q <= '0;
        end else begin
            feed_valid_q <= feed_issue_valid;
            row_active_q <= row_active_issue;
            col_active_q <= col_active_issue;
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
        .a_unsigned      (a_unsigned),
        .feed_valid      (feed_valid_q),
        .K_size          (K_size),
        .row_active      (row_active_q),
        .col_active      (col_active_q),
        .done_col_active (done_col_active),
        .a_feed          (a_feed),
        .b_feed          (b_feed),
        .acc_bank0       (acc_bank0),
        .acc_bank1       (acc_bank1),
        .row_done        (row_done)
    );

endmodule