// =============================================================================
// systolic_array_controller
// =============================================================================
// Tile-level issue/drain FSM for the output-stationary systolic array.  Given
// an (M × N × K) matrix multiply request it decomposes the computation into
// ROW-high × COL-wide tiles, issues them one at a time (or with one-step
// overlap), and drains their results row-by-row to the epilogue pipeline.
//
// Tile pipeline (3-slot):
//   retire_wait   - tile currently being computed (waiting for tile_done from PE grid)
//   retire_pending - tile that has finished feeding but must wait for retire_wait
//   ready_queue   - tile that has drain-committed metadata ready but no drain slot yet
//
//   A new tile is "launched" into feed_tile and simultaneously advances
//   {next_issue_m_offset, next_issue_n_offset} to the following tile.
//   On the last K-beat (feed_last_beat), the feed_tile is promoted into
//   retire_wait (or retire_pending if retire_wait is occupied), enabling the
//   accumulator bank flip inside each PE on that same cycle.
//
// Overlap condition (core_overlap_safe):
//   When K > COL, two consecutive tiles are guaranteed to use different PE
//   accumulator banks (they alternate between bank0 and bank1 via launch_bank).
//   can_launch_follow fires on the last K-beat of the in-flight tile, injecting
//   the next tile immediately without a dead cycle.
//
// B-stationary vs row-major traversal:
//   n_major_order=1 --> advance M tiles within each N column (B-matrix reuse,
//   used for weight-stationary attention phases).
//   n_major_order=0 --> advance N tiles within each M row.
//
// drain_bank_lane_q:
//   COL-wide register, all bits set to retire_wait_tile.bank, that selects the
//   correct PE accumulator bank for the drain mux in systolic_array_driver.
//   Marked (* dont_touch *) to preserve per-column register copies for fanout.
//
// Upstream: systolic_array_driver (start_mul, feed_ready, tile_done)
// Downstream: systolic_array_driver (feed offsets, active masks, drain control)
// =============================================================================
module systolic_array_controller #(
    parameter int ROW,
    parameter int COL,
    parameter int DIM_WIDTH = 16,
    parameter int ROW_IDX_W = (ROW > 1) ? $clog2(ROW) : 1,
    parameter int COL_IDX_W = (COL > 1) ? $clog2(COL) : 1
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    soft_reset,
    input  logic                    start_mul,
    input  logic [DIM_WIDTH-1:0]    M_size,
    input  logic [DIM_WIDTH-1:0]    N_size,
    input  logic [DIM_WIDTH-1:0]    K_size,
    input  logic                    tile_done,
    input  logic                    feed_ready,
    input  logic                    n_major_order, // 1: B-stationary, advance M tiles before N tiles

    output logic [DIM_WIDTH-1:0]    feed_m_offset,
    output logic [DIM_WIDTH-1:0]    feed_n_offset,
    output logic [DIM_WIDTH-1:0]    feed_req_n_offset,
    output logic [DIM_WIDTH-1:0]    feed_count,
    output logic [ROW-1:0]          feed_row_active,
    output logic [COL-1:0]          feed_col_active,
    output logic [DIM_WIDTH-1:0]    drain_m_offset,
    output logic [DIM_WIDTH-1:0]    drain_n_offset,
    output logic [DIM_WIDTH-1:0]    write_row,
    output logic [COL-1:0]          drain_bank_lane,
    output logic [ROW_IDX_W-1:0]    done_row_index,
    output logic [COL_IDX_W-1:0]    done_col_index,
    output logic                    feed_valid,
    output logic                    feed_last,
    output logic                    clear_acc,
    output logic                    res_valid,
    output logic                    res_last,
    output logic                    busy
);

    typedef struct packed {
        logic [DIM_WIDTH-1:0] m_offset;   // row base of this tile within M
        logic [DIM_WIDTH-1:0] n_offset;   // col base of this tile within N
        logic [ROW-1:0]       row_active; // which PE rows contribute (partial last tile)
        logic [COL-1:0]       col_active; // which PE cols contribute (partial last tile)
        logic [ROW_IDX_W-1:0] last_row;   // index of the highest active PE row
        logic [COL_IDX_W-1:0] last_col;   // index of the highest active PE col
        logic                 bank;       // PE accumulator bank to read after retire
        logic                 last_tile;  // set if no further tiles follow in this multiply
    } tile_meta_t;

    logic                 clear_active;
    logic                 run_active;
    logic                 feed_active;
    logic                 b_stationary_run;      // captured n_major_order for this multiply
    logic                 next_issue_valid;       // a next tile is queued to be launched
    logic [DIM_WIDTH-1:0] next_issue_m_offset;   // M base of the queued next tile
    logic [DIM_WIDTH-1:0] next_issue_n_offset;   // N base of the queued next tile
    logic                 launch_bank;            // alternates 0<-->1 on each tile launch
    tile_meta_t           feed_tile;
    logic                 retire_wait_valid;
    tile_meta_t           retire_wait_tile;
    logic                 retire_pending_valid;
    tile_meta_t           retire_pending_tile;
    logic                 ready_queue_valid;
    tile_meta_t           ready_queue_tile;
    logic                 drain_active;
    tile_meta_t           drain_tile;

    // Combinational next-tile advance. issue_advance_* points to the tile
    // one step beyond next_issue - pre-computed so that launch_follow can
    // pipe both simultaneously without a bubble.
    logic [DIM_WIDTH-1:0] issue_advance_m_offset;
    logic [DIM_WIDTH-1:0] issue_advance_n_offset;
    logic                 issue_advance_valid;
    tile_meta_t           issue_tile;          // combinational descriptor of next_issue tile
    logic [ROW_IDX_W-1:0] retire_done_row;
    logic                 start_accept;
    logic                 retire_wait_done;
    logic                 feed_step;           // feed beat fires this cycle
    logic                 feed_last_beat;      // last K-beat of the current feed tile
    logic                 feed_retire_request; // feed tile wants retire_wait slot
    logic                 feed_retire_pending; // feed tile must go to retire_pending (slot busy)
    logic                 drain_last_row;      // draining the last row of the current drain tile
    // core_overlap_safe: K > COL guarantees consecutive tiles use opposite banks.
    logic                 core_overlap_safe;
    logic                 launch_path_available;
    // can_launch_idle:   restart from a completely idle feed path
    // can_launch_follow: overlap launch on the last beat of the current tile
    logic                 can_launch_idle;
    logic                 can_launch_follow;
    // All COL bits set to retire_wait_tile.bank, driving the per-column drain
    // mux in systolic_array_driver.  (* dont_touch *) prevents fanout collapsing.
    (* dont_touch = "true" *) logic [COL-1:0] drain_bank_lane_q;

    // Shadow "what the world looks like after this cycle's step" signals, used
    // to detect run_complete in a single always_comb block.
    logic                 feed_active_after_run;
    logic                 next_issue_valid_after_run;
    logic                 retire_wait_valid_after_run;
    logic                 retire_pending_valid_after_run;
    logic                 ready_queue_valid_after_run;
    logic                 drain_active_after_run;
    logic                 run_complete_after_step;

    // issue_advance_* computes the tile coordinates one step ahead of
    // next_issue_* so that a follow-launch can simultaneously update the
    // "queued next" pointer without introducing a stall cycle.
    always_comb begin
        issue_advance_m_offset = next_issue_m_offset;
        issue_advance_n_offset = next_issue_n_offset;
        issue_advance_valid    = next_issue_valid;

        if (next_issue_valid) begin
            if (b_stationary_run) begin
                if (next_issue_m_offset + DIM_WIDTH'(ROW) < M_size) begin
                    issue_advance_m_offset = next_issue_m_offset + DIM_WIDTH'(ROW);
                end else if (next_issue_n_offset + DIM_WIDTH'(COL) < N_size) begin
                    issue_advance_m_offset = '0;
                    issue_advance_n_offset = next_issue_n_offset + DIM_WIDTH'(COL);
                end else begin
                    issue_advance_valid = 1'b0;
                end
            end else begin
                if (next_issue_n_offset + DIM_WIDTH'(COL) < N_size) begin
                    issue_advance_n_offset = next_issue_n_offset + DIM_WIDTH'(COL);
                end else if (next_issue_m_offset + DIM_WIDTH'(ROW) < M_size) begin
                    issue_advance_m_offset = next_issue_m_offset + DIM_WIDTH'(ROW);
                    issue_advance_n_offset = '0;
                end else begin
                    issue_advance_valid = 1'b0;
                end
            end
        end
    end

    always_comb begin
        issue_tile = '0;
        issue_tile.m_offset  = next_issue_m_offset;
        issue_tile.n_offset  = next_issue_n_offset;
        issue_tile.bank      = launch_bank;
        issue_tile.last_tile = !issue_advance_valid;

        for (int r = 0; r < ROW; r++) begin
            issue_tile.row_active[r] = (next_issue_m_offset + DIM_WIDTH'(r) < M_size);
            if (issue_tile.row_active[r])
                issue_tile.last_row = ROW_IDX_W'(r);
        end

        for (int c = 0; c < COL; c++) begin
            issue_tile.col_active[c] = (next_issue_n_offset + DIM_WIDTH'(c) < N_size);
            if (issue_tile.col_active[c])
                issue_tile.last_col = COL_IDX_W'(c);
        end
    end

    // feed_req_n_offset is the N offset presented to the driver this cycle
    always_comb begin
        feed_req_n_offset = next_issue_valid ? next_issue_n_offset : feed_n_offset;
    end

    // start_accept: controller accepts a start_mul and transitions from idle to active
    assign start_accept          = start_mul && !clear_active && !run_active;
    assign feed_step             = run_active && feed_active && feed_ready; // advancing ready
    assign feed_last_beat        = feed_step && (K_size != '0) && (feed_count == K_size - 1'b1); // last beat of the tile feed
    assign feed_retire_request   = feed_active && feed_step && feed_last_beat; // need to retire this tile on the last beat
    assign feed_retire_pending   = feed_retire_request && retire_wait_valid; // retire_wait is occupied
    assign drain_last_row        = drain_active && (write_row == DIM_WIDTH'(drain_tile.last_row));
    // Two tiles can run back-to-back only when K > COL; otherwise they would
    // race to write the same accumulator bank and corrupt partial sums.
    assign core_overlap_safe     = (K_size > DIM_WIDTH'(COL));
    assign launch_path_available = !drain_active || drain_last_row || core_overlap_safe;
    assign can_launch_idle       = run_active && !feed_active && next_issue_valid
                                 && !retire_wait_valid && !retire_pending_valid
                                 && !ready_queue_valid && launch_path_available && feed_ready;
    assign can_launch_follow     = next_issue_valid && !retire_wait_valid
                                 && !retire_pending_valid && !ready_queue_valid
                                 && core_overlap_safe && launch_path_available && feed_ready;
    // In B-stationary mode the sentinel PE is at (last_row, last_col) of the
    // tile; in row-major mode only last_col matters.
    assign retire_done_row       = b_stationary_run ? retire_wait_tile.last_row : '0;
    assign retire_wait_done      = retire_wait_valid && tile_done;

    // Output assignments   ---
    assign feed_row_active = feed_tile.row_active;
    assign feed_col_active = feed_tile.col_active;
    assign done_row_index  = retire_wait_valid ? retire_done_row : '0;
    assign done_col_index  = retire_wait_valid ? retire_wait_tile.last_col : '0;
    assign feed_valid      = feed_step;
    assign feed_last       = feed_last_beat;
    assign clear_acc       = clear_active;
    assign res_valid       = busy && drain_active;
    assign res_last        = busy && drain_active && drain_last_row && drain_tile.last_tile;
    assign busy            = clear_active || run_active;
    assign drain_bank_lane = drain_bank_lane_q;

    always_comb begin
        feed_active_after_run       = feed_active;
        next_issue_valid_after_run  = next_issue_valid;
        retire_wait_valid_after_run = retire_wait_valid;
        retire_pending_valid_after_run = retire_pending_valid;
        ready_queue_valid_after_run = ready_queue_valid;
        drain_active_after_run      = drain_active;

        if (run_active) begin
            if (feed_active) begin
                if (feed_step && feed_last_beat) begin
                    if (retire_wait_valid)
                        retire_pending_valid_after_run = 1'b1;
                    else
                        retire_wait_valid_after_run = 1'b1;

                    if (can_launch_follow) begin
                        feed_active_after_run      = 1'b1;
                        next_issue_valid_after_run = issue_advance_valid;
                    end else begin
                        feed_active_after_run = 1'b0;
                    end
                end
            end else if (can_launch_idle) begin
                feed_active_after_run      = 1'b1;
                next_issue_valid_after_run = issue_advance_valid;
            end

            if (drain_active && drain_last_row)
                drain_active_after_run = 1'b0;

            // retiring wait is done, if the drain is not active and there is no reeady queue, start draining after run, else ready the queue after run
            if (retire_wait_done) begin
                if ((!drain_active || drain_last_row) && !ready_queue_valid) begin
                    drain_active_after_run = 1'b1;
                end else begin
                    ready_queue_valid_after_run = 1'b1;
                end

                if (retire_pending_valid_after_run) begin
                    retire_wait_valid_after_run = 1'b1;
                    retire_pending_valid_after_run = 1'b0;
                end else begin
                    retire_wait_valid_after_run = 1'b0;
                end
            end else if ((!drain_active || drain_last_row) && ready_queue_valid) begin
                drain_active_after_run      = 1'b1;
                ready_queue_valid_after_run = 1'b0;
            end
        end

        // run is complete when there are no active or pending tiles and no new issue is queued, and drain is not active or is draining its last row.
        run_complete_after_step = run_active
                               && !feed_active_after_run
                               && !next_issue_valid_after_run
                               && !retire_wait_valid_after_run
                               && !retire_pending_valid_after_run
                               && !ready_queue_valid_after_run
                               && !drain_active_after_run;
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            clear_active        <= 1'b0;
            run_active          <= 1'b0;
            feed_active         <= 1'b0;
            b_stationary_run    <= 1'b0;
            feed_m_offset       <= '0;
            feed_n_offset       <= '0;
            feed_count          <= '0;
            next_issue_valid    <= 1'b0;
            next_issue_m_offset <= '0;
            next_issue_n_offset <= '0;
            launch_bank         <= 1'b0;
            feed_tile           <= '0;
            retire_wait_valid   <= 1'b0;
            retire_wait_tile    <= '0;
            retire_pending_valid <= 1'b0;
            retire_pending_tile  <= '0;
            ready_queue_valid   <= 1'b0;
            ready_queue_tile    <= '0;
            drain_active        <= 1'b0;
            drain_tile          <= '0;
            drain_m_offset      <= '0;
            drain_n_offset      <= '0;
            write_row           <= '0;
            drain_bank_lane_q   <= '0;
        end else if (start_accept) begin
            clear_active        <= 1'b1;
            b_stationary_run    <= n_major_order;
            next_issue_valid    <= 1'b1;
            next_issue_m_offset <= '0;
            next_issue_n_offset <= '0;
            launch_bank         <= 1'b0;
        end else if (clear_active) begin
            clear_active <= 1'b0;
            run_active   <= 1'b1;
        end else if (run_active) begin
            if (feed_active) begin
                if (feed_step) begin
                    if (feed_last_beat) begin
                        if (retire_wait_valid) begin
                            retire_pending_valid <= 1'b1;
                            retire_pending_tile  <= feed_tile;
                        end else begin
                            retire_wait_valid <= 1'b1;
                            retire_wait_tile  <= feed_tile;
                        end

                        if (can_launch_follow) begin
                            feed_active         <= 1'b1;
                            feed_m_offset       <= next_issue_m_offset;
                            feed_n_offset       <= next_issue_n_offset;
                            feed_count          <= '0;
                            feed_tile           <= issue_tile;
                            next_issue_valid    <= issue_advance_valid;
                            next_issue_m_offset <= issue_advance_m_offset;
                            next_issue_n_offset <= issue_advance_n_offset;
                            launch_bank         <= ~launch_bank;
                        end else begin
                            feed_active <= 1'b0;
                            feed_count  <= '0;
                        end
                    end else begin
                        feed_count <= feed_count + 1'b1;
                    end
                end
            end else if (can_launch_idle) begin
                feed_active         <= 1'b1;
                feed_m_offset       <= next_issue_m_offset;
                feed_n_offset       <= next_issue_n_offset;
                feed_count          <= '0;
                feed_tile           <= issue_tile;
                next_issue_valid    <= issue_advance_valid;
                next_issue_m_offset <= issue_advance_m_offset;
                next_issue_n_offset <= issue_advance_n_offset;
                launch_bank         <= ~launch_bank;
            end

            if (drain_active) begin
                if (drain_last_row) begin
                    drain_active <= 1'b0;
                    write_row    <= '0;
                end else begin
                    write_row <= write_row + 1'b1;
                end
            end

            if (retire_wait_done) begin
                if ((!drain_active || drain_last_row) && !ready_queue_valid) begin
                    drain_active   <= 1'b1;
                    drain_tile     <= retire_wait_tile;
                    drain_m_offset <= retire_wait_tile.m_offset;
                    drain_n_offset <= retire_wait_tile.n_offset;
                    drain_bank_lane_q <= {COL{retire_wait_tile.bank}};
                    write_row      <= '0;
                end else begin
                    ready_queue_valid <= 1'b1;
                    ready_queue_tile  <= retire_wait_tile;
                end

                if (feed_retire_pending) begin
                    retire_wait_valid   <= 1'b1;
                    retire_wait_tile    <= feed_tile;
                    retire_pending_valid <= 1'b0;
                end else if (retire_pending_valid) begin
                    retire_wait_valid   <= 1'b1;
                    retire_wait_tile    <= retire_pending_tile;
                    retire_pending_valid <= 1'b0;
                end else begin
                    retire_wait_valid <= 1'b0;
                end
            end else if ((!drain_active || drain_last_row) && ready_queue_valid) begin
                drain_active      <= 1'b1;
                drain_tile        <= ready_queue_tile;
                drain_m_offset    <= ready_queue_tile.m_offset;
                drain_n_offset    <= ready_queue_tile.n_offset;
                drain_bank_lane_q <= {COL{ready_queue_tile.bank}};
                write_row         <= '0;
                ready_queue_valid <= 1'b0;
            end

            if (run_complete_after_step)
                run_active <= 1'b0;
        end
    end

endmodule