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
//   - A read port: (row_base, col_idx) → ROW elements combinationally
//   - B read port: (row_idx, col_base) → COL elements combinationally
//   - Result write port: (row_addr, col_addr) + COL acc values + valid strobe
//
// Timing note:
//   feed_valid is registered and naturally lags a_rd_en by one cycle.
//   The core sees K_size valid beats: columns 1..K_size-1 during S_FEED,
//   plus column 0 during the "leaked" first S_DRAIN cycle.  Since MAC is
//   commutative, reordering is harmless.  a_rd_en tracks feed_valid so the
//   memory read stays active during the leaked beat.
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

    // =========================================================================
    // FSM
    // =========================================================================
    typedef enum logic [2:0] {
        S_IDLE,
        S_CLEAR,
        S_FEED,
        S_DRAIN,
        S_WRITE_RESULT,
        S_DONE
    } state_t;

    state_t state;

    // =========================================================================
    // Counters
    // =========================================================================
    logic [DIM_WIDTH-1:0] m_offset;
    logic [DIM_WIDTH-1:0] n_offset;
    logic [DIM_WIDTH-1:0] feed_count;   // 0 .. K_size-1, continuous across K
    logic                 last_m_tile;
    logic                 last_n_tile;

    logic [DIM_WIDTH-1:0] write_row;

    // =========================================================================
    // Core interface
    // =========================================================================
    logic                               feed_valid;
    logic [ROW-1:0]                     row_active;
    logic [COL-1:0]                     col_active;
    logic signed [DATA_WIDTH-1:0]       a_feed [ROW];
    logic signed [DATA_WIDTH-1:0]       b_feed [COL];
    logic                               clear_acc;
    logic signed [ACC_WIDTH-1:0]        acc [ROW][COL];

    logic det_start, det_done;

    // =========================================================================
    // Combinational: tile geometry & active masks
    // =========================================================================
    always_comb begin
        last_m_tile = (m_offset + DIM_WIDTH'(ROW) >= M_size);
        last_n_tile = (n_offset + DIM_WIDTH'(COL) >= N_size);

        for (int r = 0; r < ROW; r++)
            row_active[r] = (m_offset + DIM_WIDTH'(r) < M_size);
        for (int c = 0; c < COL; c++)
            col_active[c] = (n_offset + DIM_WIDTH'(c) < N_size);
    end

    // =========================================================================
    // Memory address generation
    // a_rd_en tracks feed_valid (registered) so reads stay active during the
    // leaked S_DRAIN beat where feed_valid is still high from S_FEED.
    // =========================================================================
    always_comb begin
        a_rd_en    = feed_valid;
        b_rd_en    = feed_valid;
        a_row_addr = m_offset;
        a_col_addr = feed_count;
        b_row_addr = feed_count;
        b_col_addr = n_offset;
    end

    // =========================================================================
    // Feed mux
    // =========================================================================
    always_comb begin
        for (int r = 0; r < ROW; r++)
            a_feed[r] = (m_offset + DIM_WIDTH'(r) < M_size) ? a_row_data[r] : '0;
        for (int c = 0; c < COL; c++)
            b_feed[c] = (n_offset + DIM_WIDTH'(c) < N_size) ? b_col_data[c] : '0;
    end

    // =========================================================================
    // Result output mux
    // =========================================================================
    always_comb begin
        res_row_addr = m_offset + write_row;
        res_col_addr = n_offset;
        for (int c = 0; c < COL; c++)
            res_data[c] = acc[write_row][c];
    end

    // =========================================================================
    // Main FSM
    // =========================================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state      <= S_IDLE;
            m_offset   <= '0;
            n_offset   <= '0;
            feed_count <= '0;
            write_row  <= '0;
            feed_valid <= '0;
            clear_acc  <= '0;
            det_start  <= '0;
            res_valid  <= '0;
            res_last   <= '0;
            busy       <= '0;
        end else begin
            // Defaults
            det_start  <= '0;
            res_valid  <= '0;
            res_last   <= '0;
            feed_valid <= '0;
            clear_acc  <= '0;

            unique case (state)

                S_IDLE: begin
                    busy <= '0;
                    if (start_mul) begin
                        m_offset   <= '0;
                        n_offset   <= '0;
                        feed_count <= '0;
                        write_row  <= '0;
                        busy       <= '1;
                        state      <= S_CLEAR;
                    end
                end

                S_CLEAR: begin
                    clear_acc  <= '1;
                    feed_count <= '0;
                    state      <= S_FEED;
                end

                // Continuous feed: 0 .. K_size-1 (no K-tile boundaries)
                S_FEED: begin
                    feed_valid <= '1;
                    det_start  <= (feed_count == '0);

                    if (feed_count == K_size - 1) begin
                        feed_count <= '0;
                        state      <= S_DRAIN;
                    end else begin
                        feed_count <= feed_count + 1;
                    end
                end

                // Wait for done_detector (feed_valid leaks for 1 cycle → column 0)
                S_DRAIN: begin
                    if (det_done) begin
                        write_row <= '0;
                        state     <= S_WRITE_RESULT;
                    end
                end

                // Serialize accumulator results row by row
                S_WRITE_RESULT: begin
                    res_valid <= '1;

                    if (write_row == DIM_WIDTH'(ROW) - 1 ||
                        m_offset + write_row + 1 >= M_size) begin
                        if (last_n_tile && last_m_tile) begin
                            res_last <= '1;
                            state    <= S_DONE;
                        end else if (last_n_tile) begin
                            m_offset   <= m_offset + DIM_WIDTH'(ROW);
                            n_offset   <= '0;
                            feed_count <= '0;
                            write_row  <= '0;
                            state      <= S_CLEAR;
                        end else begin
                            n_offset   <= n_offset + DIM_WIDTH'(COL);
                            feed_count <= '0;
                            write_row  <= '0;
                            state      <= S_CLEAR;
                        end
                    end else begin
                        write_row <= write_row + 1;
                    end
                end

                S_DONE: begin
                    busy  <= '0;
                    state <= S_IDLE;
                end

            endcase
        end
    end

    // =========================================================================
    // Sub-modules
    // =========================================================================
    systolic_array_core #(
        .ROW       (ROW),
        .COL       (COL),
        .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH (ACC_WIDTH)
    ) u_core (
        .clk       (clk),
        .rst_n     (rst_n),
        .clear_acc (clear_acc),
        .feed_valid(feed_valid),
        .row_active(row_active),
        .col_active(col_active),
        .a_feed    (a_feed),
        .b_feed    (b_feed),
        .acc       (acc)
    );

    systolic_done_detector #(
        .ROW      (ROW),
        .COL      (COL),
        .CTR_WIDTH(DIM_WIDTH)
    ) u_done (
        .clk    (clk),
        .rst_n  (rst_n),
        .start  (det_start),
        .tile_k (K_size),
        .done   (det_done)
    );

endmodule
