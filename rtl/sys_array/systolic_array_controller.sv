module systolic_array_controller #(
    parameter int ROW,
    parameter int COL,
    parameter int DIM_WIDTH = 16
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    start_mul,
    input  logic [DIM_WIDTH-1:0]    M_size,
    input  logic [DIM_WIDTH-1:0]    N_size,
    input  logic [DIM_WIDTH-1:0]    K_size,
    input  logic [ROW-1:0]          row_done,
    input  logic                    feed_ready,
    input  logic                    n_major_order,

    output logic [DIM_WIDTH-1:0]    feed_m_offset,
    output logic [DIM_WIDTH-1:0]    feed_n_offset,
    output logic [DIM_WIDTH-1:0]    feed_req_n_offset,
    output logic [DIM_WIDTH-1:0]    feed_count,
    output logic [DIM_WIDTH-1:0]    drain_m_offset,
    output logic [DIM_WIDTH-1:0]    drain_n_offset,
    output logic [DIM_WIDTH-1:0]    write_row,
    output logic                    drain_bank,
    output logic [COL-1:0]          done_col_active,
    output logic                    feed_valid,
    output logic                    clear_acc,
    output logic                    res_valid,
    output logic                    res_last,
    output logic                    busy
);

    logic                 run_active;
    logic                 run_active_n;
    logic                 clear_pending;
    logic                 clear_pending_n;
    logic                 feed_active;
    logic                 feed_active_n;
    logic                 next_issue_valid;
    logic                 next_issue_valid_n;
    logic [DIM_WIDTH-1:0] next_issue_m_offset;
    logic [DIM_WIDTH-1:0] next_issue_m_offset_n;
    logic [DIM_WIDTH-1:0] next_issue_n_offset;
    logic [DIM_WIDTH-1:0] next_issue_n_offset_n;
    logic                 next_launch_bank;
    logic                 next_launch_bank_n;
    logic                 retire_wait_valid;
    logic                 retire_wait_valid_n;
    logic [DIM_WIDTH-1:0] retire_wait_m_offset;
    logic [DIM_WIDTH-1:0] retire_wait_m_offset_n;
    logic [DIM_WIDTH-1:0] retire_wait_n_offset;
    logic [DIM_WIDTH-1:0] retire_wait_n_offset_n;
    logic                 retire_wait_bank;
    logic                 retire_wait_bank_n;
    logic                 retire_wait_last_tile;
    logic                 retire_wait_last_tile_n;
    logic                 ready_queue_valid;
    logic                 ready_queue_valid_n;
    logic [DIM_WIDTH-1:0] ready_queue_m_offset;
    logic [DIM_WIDTH-1:0] ready_queue_m_offset_n;
    logic [DIM_WIDTH-1:0] ready_queue_n_offset;
    logic [DIM_WIDTH-1:0] ready_queue_n_offset_n;
    logic                 ready_queue_bank;
    logic                 ready_queue_bank_n;
    logic                 ready_queue_last_tile;
    logic                 ready_queue_last_tile_n;
    logic                 drain_active;
    logic                 drain_active_n;
    logic                 drain_last_tile;
    logic                 drain_last_tile_n;
    logic [DIM_WIDTH-1:0] feed_m_offset_n;
    logic [DIM_WIDTH-1:0] feed_n_offset_n;
    logic [DIM_WIDTH-1:0] feed_count_n;
    logic [DIM_WIDTH-1:0] drain_m_offset_n;
    logic [DIM_WIDTH-1:0] drain_n_offset_n;
    logic [DIM_WIDTH-1:0] write_row_n;
    logic                 drain_bank_n;
    logic [DIM_WIDTH-1:0] issue_advance_m_offset;
    logic [DIM_WIDTH-1:0] issue_advance_n_offset;
    logic                 issue_advance_valid;
    logic [DIM_WIDTH-1:0] drain_row_limit;
    logic [DIM_WIDTH-1:0] retire_wait_row_limit;
    logic                 retire_wait_done;
    logic                 feed_last_beat;
    logic                 drain_last_row;
    logic                 launch_path_available;
    logic                 can_launch_idle;
    logic                 can_launch_follow;
    logic                 current_feed_bank;
    logic                 current_feed_last_tile;
    logic                 feed_step;

    always_comb begin
        issue_advance_m_offset = next_issue_m_offset;
        issue_advance_n_offset = next_issue_n_offset;
        issue_advance_valid    = next_issue_valid;

        if (next_issue_valid) begin
            if (n_major_order) begin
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
        feed_req_n_offset = next_issue_n_offset;

        if (!next_issue_valid) begin
            feed_req_n_offset = feed_n_offset;
        end
    end

    always_comb begin
        if (drain_m_offset + DIM_WIDTH'(ROW) < M_size)
            drain_row_limit = DIM_WIDTH'(ROW);
        else
            drain_row_limit = M_size - drain_m_offset;
    end

    always_comb begin
        if (retire_wait_m_offset + DIM_WIDTH'(ROW) < M_size)
            retire_wait_row_limit = DIM_WIDTH'(ROW);
        else
            retire_wait_row_limit = M_size - retire_wait_m_offset;
    end

    always_comb begin
        retire_wait_done = 1'b0;

        if (retire_wait_valid) begin
            if (n_major_order) begin
                for (int r = 0; r < ROW; r++) begin
                    if (retire_wait_row_limit == DIM_WIDTH'(r + 1))
                        retire_wait_done = row_done[r];
                end
            end else begin
                retire_wait_done = row_done[0];
            end
        end
    end

    assign feed_step             = feed_active && feed_ready;
    assign feed_last_beat        = feed_step && (K_size != '0) && (feed_count == K_size - 1'b1);
    assign drain_last_row        = drain_active && (write_row + 1'b1 >= drain_row_limit);
    assign launch_path_available = !drain_active || drain_last_row || (K_size >= DIM_WIDTH'(COL));
    assign can_launch_idle       = run_active && !clear_pending && !feed_active && next_issue_valid
                                 && !retire_wait_valid && !ready_queue_valid && launch_path_available
                                 && feed_ready;
    assign can_launch_follow     = next_issue_valid && !retire_wait_valid && !ready_queue_valid
                                 && launch_path_available && feed_ready;
    assign current_feed_bank     = ~next_launch_bank;
    assign current_feed_last_tile = !next_issue_valid;

    assign feed_valid = run_active && feed_step;
    assign clear_acc  = clear_pending;
    assign res_valid  = run_active && drain_active;
    assign res_last   = run_active && drain_active && drain_last_row && drain_last_tile;
    assign busy       = run_active;

    always_comb begin
        done_col_active = '0;

        if (retire_wait_valid) begin
            for (int c = 0; c < COL; c++) begin
                done_col_active[c] = (retire_wait_n_offset + DIM_WIDTH'(c) < N_size);
            end
        end
    end

    always_comb begin
        run_active_n            = run_active;
        clear_pending_n         = clear_pending;
        feed_active_n           = feed_active;
        feed_m_offset_n         = feed_m_offset;
        feed_n_offset_n         = feed_n_offset;
        feed_count_n            = feed_count;
        next_issue_valid_n      = next_issue_valid;
        next_issue_m_offset_n   = next_issue_m_offset;
        next_issue_n_offset_n   = next_issue_n_offset;
        next_launch_bank_n      = next_launch_bank;
        retire_wait_valid_n     = retire_wait_valid;
        retire_wait_m_offset_n  = retire_wait_m_offset;
        retire_wait_n_offset_n  = retire_wait_n_offset;
        retire_wait_bank_n      = retire_wait_bank;
        retire_wait_last_tile_n = retire_wait_last_tile;
        ready_queue_valid_n     = ready_queue_valid;
        ready_queue_m_offset_n  = ready_queue_m_offset;
        ready_queue_n_offset_n  = ready_queue_n_offset;
        ready_queue_bank_n      = ready_queue_bank;
        ready_queue_last_tile_n = ready_queue_last_tile;
        drain_active_n          = drain_active;
        drain_m_offset_n        = drain_m_offset;
        drain_n_offset_n        = drain_n_offset;
        write_row_n             = write_row;
        drain_bank_n            = drain_bank;
        drain_last_tile_n       = drain_last_tile;

        if (!run_active) begin
            if (start_mul) begin
                run_active_n            = 1'b1;
                clear_pending_n         = 1'b1;
                feed_active_n           = 1'b0;
                feed_m_offset_n         = '0;
                feed_n_offset_n         = '0;
                feed_count_n            = '0;
                next_issue_valid_n      = 1'b1;
                next_issue_m_offset_n   = '0;
                next_issue_n_offset_n   = '0;
                next_launch_bank_n      = 1'b0;
                retire_wait_valid_n     = 1'b0;
                retire_wait_m_offset_n  = '0;
                retire_wait_n_offset_n  = '0;
                retire_wait_bank_n      = 1'b0;
                retire_wait_last_tile_n = 1'b0;
                ready_queue_valid_n     = 1'b0;
                ready_queue_m_offset_n  = '0;
                ready_queue_n_offset_n  = '0;
                ready_queue_bank_n      = 1'b0;
                ready_queue_last_tile_n = 1'b0;
                drain_active_n          = 1'b0;
                drain_m_offset_n        = '0;
                drain_n_offset_n        = '0;
                write_row_n             = '0;
                drain_bank_n            = 1'b0;
                drain_last_tile_n       = 1'b0;
            end
        end else begin
            if (clear_pending)
                clear_pending_n = 1'b0;

            if (feed_active) begin
                if (feed_step) begin
                    if (feed_last_beat) begin
                        retire_wait_valid_n     = 1'b1;
                        retire_wait_m_offset_n  = feed_m_offset;
                        retire_wait_n_offset_n  = feed_n_offset;
                        retire_wait_bank_n      = current_feed_bank;
                        retire_wait_last_tile_n = current_feed_last_tile;

                        if (can_launch_follow) begin
                            feed_active_n         = 1'b1;
                            feed_m_offset_n       = next_issue_m_offset;
                            feed_n_offset_n       = next_issue_n_offset;
                            feed_count_n          = '0;
                            next_issue_valid_n    = issue_advance_valid;
                            next_issue_m_offset_n = issue_advance_m_offset;
                            next_issue_n_offset_n = issue_advance_n_offset;
                            next_launch_bank_n    = ~next_launch_bank;
                        end else begin
                            feed_active_n = 1'b0;
                            feed_count_n  = '0;
                        end
                    end else begin
                        feed_count_n = feed_count + 1'b1;
                    end
                end
            end else if (can_launch_idle) begin
                feed_active_n         = 1'b1;
                feed_m_offset_n       = next_issue_m_offset;
                feed_n_offset_n       = next_issue_n_offset;
                feed_count_n          = '0;
                next_issue_valid_n    = issue_advance_valid;
                next_issue_m_offset_n = issue_advance_m_offset;
                next_issue_n_offset_n = issue_advance_n_offset;
                next_launch_bank_n    = ~next_launch_bank;
            end

            if (drain_active) begin
                if (drain_last_row) begin
                    drain_active_n = 1'b0;
                    write_row_n    = '0;
                end else begin
                    write_row_n = write_row + 1'b1;
                end
            end

            if (retire_wait_valid && retire_wait_done) begin
                if ((!drain_active || drain_last_row) && !ready_queue_valid) begin
                    drain_active_n    = 1'b1;
                    drain_m_offset_n  = retire_wait_m_offset;
                    drain_n_offset_n  = retire_wait_n_offset;
                    drain_bank_n      = retire_wait_bank;
                    drain_last_tile_n = retire_wait_last_tile;
                    write_row_n       = '0;
                end else begin
                    ready_queue_valid_n     = 1'b1;
                    ready_queue_m_offset_n  = retire_wait_m_offset;
                    ready_queue_n_offset_n  = retire_wait_n_offset;
                    ready_queue_bank_n      = retire_wait_bank;
                    ready_queue_last_tile_n = retire_wait_last_tile;
                end

                retire_wait_valid_n = 1'b0;
            end else if ((!drain_active || drain_last_row) && ready_queue_valid) begin
                drain_active_n      = 1'b1;
                drain_m_offset_n    = ready_queue_m_offset;
                drain_n_offset_n    = ready_queue_n_offset;
                drain_bank_n        = ready_queue_bank;
                drain_last_tile_n   = ready_queue_last_tile;
                write_row_n         = '0;
                ready_queue_valid_n = 1'b0;
            end

            if (!clear_pending_n && !feed_active_n && !next_issue_valid_n && !retire_wait_valid_n
                && !ready_queue_valid_n && !drain_active_n) begin
                run_active_n = 1'b0;
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            run_active            <= 1'b0;
            clear_pending         <= 1'b0;
            feed_active           <= 1'b0;
            feed_m_offset         <= '0;
            feed_n_offset         <= '0;
            feed_count            <= '0;
            next_issue_valid      <= 1'b0;
            next_issue_m_offset   <= '0;
            next_issue_n_offset   <= '0;
            next_launch_bank      <= 1'b0;
            retire_wait_valid     <= 1'b0;
            retire_wait_m_offset  <= '0;
            retire_wait_n_offset  <= '0;
            retire_wait_bank      <= 1'b0;
            retire_wait_last_tile <= 1'b0;
            ready_queue_valid     <= 1'b0;
            ready_queue_m_offset  <= '0;
            ready_queue_n_offset  <= '0;
            ready_queue_bank      <= 1'b0;
            ready_queue_last_tile <= 1'b0;
            drain_active          <= 1'b0;
            drain_m_offset        <= '0;
            drain_n_offset        <= '0;
            write_row             <= '0;
            drain_bank            <= 1'b0;
            drain_last_tile       <= 1'b0;
        end else begin
            run_active            <= run_active_n;
            clear_pending         <= clear_pending_n;
            feed_active           <= feed_active_n;
            feed_m_offset         <= feed_m_offset_n;
            feed_n_offset         <= feed_n_offset_n;
            feed_count            <= feed_count_n;
            next_issue_valid      <= next_issue_valid_n;
            next_issue_m_offset   <= next_issue_m_offset_n;
            next_issue_n_offset   <= next_issue_n_offset_n;
            next_launch_bank      <= next_launch_bank_n;
            retire_wait_valid     <= retire_wait_valid_n;
            retire_wait_m_offset  <= retire_wait_m_offset_n;
            retire_wait_n_offset  <= retire_wait_n_offset_n;
            retire_wait_bank      <= retire_wait_bank_n;
            retire_wait_last_tile <= retire_wait_last_tile_n;
            ready_queue_valid     <= ready_queue_valid_n;
            ready_queue_m_offset  <= ready_queue_m_offset_n;
            ready_queue_n_offset  <= ready_queue_n_offset_n;
            ready_queue_bank      <= ready_queue_bank_n;
            ready_queue_last_tile <= ready_queue_last_tile_n;
            drain_active          <= drain_active_n;
            drain_m_offset        <= drain_m_offset_n;
            drain_n_offset        <= drain_n_offset_n;
            write_row             <= write_row_n;
            drain_bank            <= drain_bank_n;
            drain_last_tile       <= drain_last_tile_n;
        end
    end

endmodule