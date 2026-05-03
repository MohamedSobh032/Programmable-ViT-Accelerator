// =============================================================================
// systolic_array_driver (v2 — Streaming Interface)
// =============================================================================
// Wraps systolic_array_core with:
//   1. SRAM-style streaming memory interface (no flat matrix ports).
//   2. Continuous K-dimension feeding (no per-K-tile drain overhead).
//   3. Serialized result output (one tile-row per cycle).
//   4. M/N spatial tiling for arbitrarily large matrices.
//
// Memory interface:
//   - A read port: (row_base, col_idx) → ROW elements, 1-cycle latency
//   - B read port: (row_idx, col_base) → COL elements, 1-cycle latency
//   - Result write port: (row_addr, col_addr) + COL acc values + valid strobe
// =============================================================================

module systolic_array_driver #(
    parameter int ROW,
    parameter int COL,
    parameter int DATA_WIDTH,
    parameter int ACC_WIDTH,
    parameter int DIM_WIDTH = 16
) (
    input  logic                                    clk,
    input  logic                                    rst_n,

    // Control
    input  logic                                    start_mul,
    input  logic [DIM_WIDTH-1:0]                    M_size,
    input  logic [DIM_WIDTH-1:0]                    N_size,
    input  logic [DIM_WIDTH-1:0]                    K_size,

    // A-matrix read port
    output logic [DIM_WIDTH-1:0]                    a_row_addr,
    output logic [DIM_WIDTH-1:0]                    a_col_addr,
    output logic                                    a_rd_en,
    input  logic signed [DATA_WIDTH-1:0]            a_row_data [ROW],

    // B-matrix read port
    output logic [DIM_WIDTH-1:0]                    b_row_addr,
    output logic [DIM_WIDTH-1:0]                    b_col_addr,
    output logic                                    b_rd_en,
    input  logic signed [DATA_WIDTH-1:0]            b_col_data [COL],

    // Result write port
    output logic [DIM_WIDTH-1:0]                    res_row_addr,
    output logic [DIM_WIDTH-1:0]                    res_col_addr,
    output logic signed [ACC_WIDTH-1:0]             res_data [COL],
    output logic                                    res_valid,
    output logic                                    res_last,

    // Status
    output logic                                    busy
);

    logic [2:0]           state;
    logic [DIM_WIDTH-1:0] m_offset;
    logic [DIM_WIDTH-1:0] n_offset;
    logic [DIM_WIDTH-1:0] feed_count;   // 0 .. K_size-1, continuous across K
    logic [DIM_WIDTH-1:0] write_row;

    // Core interface
    logic                               feed_valid;
    logic                               feed_valid_q;  // 1-cycle delayed for sync BRAM
    logic [ROW-1:0]                     row_active;
    logic [COL-1:0]                     col_active;
    logic signed [DATA_WIDTH-1:0]       a_feed [ROW];
    logic signed [DATA_WIDTH-1:0]       b_feed [COL];
    logic                               clear_acc;
    logic signed [ACC_WIDTH-1:0]        acc [ROW][COL];

    always_comb begin
        for (int r = 0; r < ROW; r++)
            row_active[r] = (m_offset + DIM_WIDTH'(r) < M_size);
        for (int c = 0; c < COL; c++)
            col_active[c] = (n_offset + DIM_WIDTH'(c) < N_size);
    end

    always_comb begin
        a_rd_en    = feed_valid;
        b_rd_en    = feed_valid;
        a_row_addr = m_offset;
        a_col_addr = feed_count;
        b_row_addr = feed_count;
        b_col_addr = n_offset;
    end

    always_comb begin
        for (int r = 0; r < ROW; r++)
            a_feed[r] = (m_offset + DIM_WIDTH'(r) < M_size) ? a_row_data[r] : '0;
        for (int c = 0; c < COL; c++)
            b_feed[c] = (n_offset + DIM_WIDTH'(c) < N_size) ? b_col_data[c] : '0;
    end

    // Result output mux
    always_comb begin
        res_row_addr = m_offset + write_row;
        res_col_addr = n_offset;
        for (int c = 0; c < COL; c++)
            res_data[c] = acc[write_row][c];
    end

    systolic_array_controller #(
        .ROW      (ROW),
        .COL      (COL),
        .DIM_WIDTH(DIM_WIDTH)
    ) u_controller (
        .clk       (clk),
        .rst_n     (rst_n),
        .start_mul (start_mul),
        .M_size    (M_size),
        .N_size    (N_size),
        .K_size    (K_size),
        .state_dbg (state),
        .m_offset  (m_offset),
        .n_offset  (n_offset),
        .feed_count(feed_count),
        .write_row (write_row),
        .feed_valid(feed_valid),
        .clear_acc (clear_acc),
        .res_valid (res_valid),
        .res_last  (res_last),
        .busy      (busy)
    );

    // Pipeline register: delay feed_valid by 1 cycle to align with sync BRAM
    // read latency. BRAM data arrives 1 cycle after the address, so the core
    // must see feed_valid_q (delayed) to match the data it receives.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            feed_valid_q <= '0;
        else
            feed_valid_q <= feed_valid;
    end

    systolic_array_core #(
        .ROW       (ROW),
        .COL       (COL),
        .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH (ACC_WIDTH)
    ) u_core (
        .clk       (clk),
        .rst_n     (rst_n),
        .clear_acc (clear_acc),
        .feed_valid(feed_valid_q),   // delayed to match sync BRAM latency
        .row_active(row_active),
        .col_active(col_active),
        .a_feed    (a_feed),
        .b_feed    (b_feed),
        .acc       (acc)
    );

endmodule