// =============================================================================
// systolic_array_driver
// =============================================================================
// Wraps systolic_array_core to handle:
//   1. Arbitrarily large A (M×K) and B (K×N) matrices by tiling along
//      **all three** dimensions: M (rows of A), N (cols of B), and K (inner).
//   2. `done` output that fires after all tiles have been processed.
//
// Tiling strategy:
//   - M is sliced into ceil(M/ROW) tiles, N into ceil(N/COL) tiles,
//     and K into ceil(K/COL) tiles (COL chosen as K-tile depth).
//   - For each (m_tile, n_tile) spatial pair the controller walks through
//     all K tiles, accumulating partial products in the core.
//   - `clear_acc` is asserted for one cycle at the start of each new
//     (m_tile, n_tile) pair so accumulators begin from zero.
//   - After the last K tile of each pair, the accumulated result is
//     captured into the corresponding slice of `result`.
//   - `result_valid` pulses once after the very last spatial tile.
//
// Port notes:
//   - a_data / b_data: flattened row-major matrices.
//       a_data[row][k_col] addressed as a_data[row * K_MAX + k_col]
//       b_data[k_row][col] addressed as b_data[k_row * N_MAX + col]
//   - M_size, N_size, K_size: runtime dimensions (must be <= M_MAX, N_MAX, K_MAX).
//   - result: full output matrix [M_MAX][N_MAX].
//   - result_valid: single-cycle pulse when result holds the final answer.
// =============================================================================

module systolic_array_driver #(
    parameter int ROW,          // Physical array rows  (== M tile size)
    parameter int COL,          // Physical array cols  (== N tile size)
    parameter int DATA_WIDTH,
    parameter int ACC_WIDTH,
    parameter int M_MAX,        // Max rows in A
    parameter int N_MAX,        // Max cols in B
    parameter int K_MAX,        // Max inner dimension
    parameter int DIM_WIDTH = 16
) (
    input  logic                                    clk,
    input  logic                                    rst_n,

    // Control
    input  logic                                    start_mul,  // pulse to begin
    input  logic [DIM_WIDTH-1:0]                    M_size,
    input  logic [DIM_WIDTH-1:0]                    N_size,
    input  logic [DIM_WIDTH-1:0]                    K_size,

    // Matrix data (registered externally, stable during operation)
    input  logic signed [DATA_WIDTH-1:0]            a_data [M_MAX][K_MAX],
    input  logic signed [DATA_WIDTH-1:0]            b_data [K_MAX][N_MAX],

    // Results
    output logic signed [ACC_WIDTH-1:0]             result [M_MAX][N_MAX],
    output logic                                    result_valid,
    output logic                                    busy
);

    // Internal signals
    typedef enum logic [2:0] {
        S_IDLE,
        S_CLEAR,   // Assert clear_acc for one cycle
        S_FEED,    // Feed tile_k rows of data
        S_DRAIN,   // Wait for done_detector
        S_DONE
    } state_t;

    state_t state;

    // Tile counters
    logic [DIM_WIDTH-1:0] m_offset;   // current M tile starting row
    logic [DIM_WIDTH-1:0] n_offset;   // current N tile starting col
    logic [DIM_WIDTH-1:0] k_offset;   // current K tile starting index
    logic [DIM_WIDTH-1:0] tile_k;     // depth of current K tile
    logic [DIM_WIDTH-1:0] feed_count; // cycles fed so far in current tile
    logic                 last_k_tile;
    logic                 last_m_tile;
    logic                 last_n_tile;

    // Core interface
    logic                               feed_valid;
    logic [ROW-1:0]                     row_active;
    logic [COL-1:0]                     col_active;
    logic signed [DATA_WIDTH-1:0]       a_feed [ROW];
    logic signed [DATA_WIDTH-1:0]       b_feed [COL];
    logic                               clear_acc;
    logic signed [ACC_WIDTH-1:0]        acc [ROW][COL];

    // Done detector
    logic det_start;
    logic det_done;

    // Compute tile_k, active masks, and tile-boundary flags
    always_comb begin
        // How many K columns remain from k_offset?
        tile_k      = (K_size - k_offset >= DIM_WIDTH'(COL))
                      ? DIM_WIDTH'(COL)
                      : (K_size - k_offset);
        last_k_tile = (k_offset + tile_k >= K_size);
        last_m_tile = (m_offset + DIM_WIDTH'(ROW) >= M_size);
        last_n_tile = (n_offset + DIM_WIDTH'(COL) >= N_size);

        // Only activate rows/cols that fall within runtime dimensions
        for (int r = 0; r < ROW; r++)
            row_active[r] = (m_offset + DIM_WIDTH'(r) < M_size);
        for (int c = 0; c < COL; c++)
            col_active[c] = (n_offset + DIM_WIDTH'(c) < N_size);
    end

    // Feed mux: drive a_feed / b_feed from matrix memories with M/N offsets
    always_comb begin
        for (int r = 0; r < ROW; r++)
            a_feed[r] = (m_offset + DIM_WIDTH'(r) < M_size)
                        ? a_data[m_offset + r][k_offset + feed_count]
                        : '0;
        for (int c = 0; c < COL; c++)
            b_feed[c] = (n_offset + DIM_WIDTH'(c) < N_size)
                        ? b_data[k_offset + feed_count][n_offset + c]
                        : '0;
    end

    // FSM
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state        <= S_IDLE;
            m_offset     <= '0;
            n_offset     <= '0;
            k_offset     <= '0;
            feed_count   <= '0;
            feed_valid   <= '0;
            clear_acc    <= '0;
            det_start    <= '0;
            result_valid <= '0;
            busy         <= '0;
        end else begin
            // Default pulses
            det_start    <= '0;
            result_valid <= '0;
            feed_valid   <= '0;
            clear_acc    <= '0;

            unique case (state)

                S_IDLE: begin
                    busy <= '0;
                    if (start_mul) begin
                        m_offset   <= '0;
                        n_offset   <= '0;
                        k_offset   <= '0;
                        feed_count <= '0;
                        busy       <= '1;
                        state      <= S_CLEAR;
                    end
                end

                // Assert clear_acc for exactly one cycle before feeding
                // (issued at the start of every new (m,n) spatial tile)
                S_CLEAR: begin
                    clear_acc  <= '1;
                    feed_count <= '0;
                    state      <= S_FEED;
                end

                // Feed tile_k cycles of data into the core
                S_FEED: begin
                    feed_valid <= '1;
                    det_start  <= (feed_count == '0); // arm detector on first beat

                    if (feed_count == tile_k - 1) begin
                        feed_count <= '0;
                        state      <= S_DRAIN;
                    end else begin
                        feed_count <= feed_count + 1;
                    end
                end

                // Wait for the done_detector
                S_DRAIN: begin
                    if (det_done) begin
                        if (last_k_tile) begin
                            // All K tiles done for this (m,n) spatial tile.
                            // Result capture happens in separate always_ff.
                            if (last_n_tile && last_m_tile) begin
                                // Very last spatial tile – we are done.
                                state <= S_DONE;
                            end else if (last_n_tile) begin
                                // Advance to next M-tile row, reset N and K.
                                m_offset   <= m_offset + DIM_WIDTH'(ROW);
                                n_offset   <= '0;
                                k_offset   <= '0;
                                feed_count <= '0;
                                state      <= S_CLEAR;
                            end else begin
                                // Advance to next N-tile column, reset K.
                                n_offset   <= n_offset + DIM_WIDTH'(COL);
                                k_offset   <= '0;
                                feed_count <= '0;
                                state      <= S_CLEAR;
                            end
                        end else begin
                            // Advance to next K tile (no clear_acc so
                            // partial sums keep accumulating).
                            k_offset   <= k_offset + DIM_WIDTH'(COL);
                            feed_count <= '0;
                            state      <= S_FEED;
                        end
                    end
                end

                S_DONE: begin
                    result_valid <= '1;
                    busy         <= '0;
                    state        <= S_IDLE;
                end

            endcase
        end
    end

    // Capture result slice when K-tiling completes for each (m,n) tile
    always_ff @(posedge clk) begin
        if (state == S_DRAIN && det_done && last_k_tile) begin
            for (int r = 0; r < ROW; r++)
                for (int c = 0; c < COL; c++)
                    if (m_offset + DIM_WIDTH'(r) < M_size &&
                        n_offset + DIM_WIDTH'(c) < N_size)
                        result[m_offset + r][n_offset + c] <= acc[r][c];
        end
    end

    // Sub-module instantiations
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
        .tile_k (tile_k),
        .done   (det_done)
    );

endmodule
