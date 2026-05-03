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

    output logic [2:0]              state_dbg,
    output logic [DIM_WIDTH-1:0]    m_offset,
    output logic [DIM_WIDTH-1:0]    n_offset,
    output logic [DIM_WIDTH-1:0]    feed_count,
    output logic [DIM_WIDTH-1:0]    write_row,
    output logic                    feed_valid,
    output logic                    clear_acc,
    output logic                    res_valid,
    output logic                    res_last,
    output logic                    busy
);

    typedef enum logic [2:0] {
        S_IDLE,
        S_CLEAR,
        S_FEED,
        S_DRAIN,
        S_WRITE_RESULT,
        S_DONE
    } state_t;

    state_t state;

    logic [DIM_WIDTH-1:0] drain_count;
    logic                 last_m_tile;
    logic                 last_n_tile;

    assign state_dbg = state;

    always_comb begin
        last_m_tile = (m_offset + DIM_WIDTH'(ROW) >= M_size);
        last_n_tile = (n_offset + DIM_WIDTH'(COL) >= N_size);
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state       <= S_IDLE;
            m_offset    <= '0;
            n_offset    <= '0;
            feed_count  <= '0;
            drain_count <= '0;
            write_row   <= '0;
            feed_valid  <= '0;
            clear_acc   <= '0;
            res_valid   <= '0;
            res_last    <= '0;
            busy        <= '0;
        end else begin
            res_valid  <= '0;
            res_last   <= '0;
            feed_valid <= '0;
            clear_acc  <= '0;

            unique case (state)

                S_IDLE: begin
                    busy <= '0;
                    if (start_mul) begin
                        m_offset    <= '0;
                        n_offset    <= '0;
                        feed_count  <= '0;
                        drain_count <= '0;
                        write_row   <= '0;
                        busy        <= '1;
                        state       <= S_CLEAR;
                    end
                end

                S_CLEAR: begin
                    clear_acc  <= '1;
                    feed_count <= '0;
                    state      <= S_FEED;
                end

                S_FEED: begin
                    feed_valid <= '1;

                    if (feed_valid) begin
                        if (feed_count == K_size - 1) begin
                            feed_count  <= '0;
                            drain_count <= '0;
                            state       <= S_DRAIN;
                            feed_valid  <= '0;
                        end else begin
                            feed_count <= feed_count + 1;
                        end
                    end
                end

                S_DRAIN: begin
                    if (drain_count == DIM_WIDTH'(COL) || DIM_WIDTH'(COL) == 1 && drain_count == 1) begin
                        write_row <= '0;
                        state     <= S_WRITE_RESULT;
                        res_valid <= '1;
                    end else begin
                        drain_count <= drain_count + 1;
                    end
                end

                S_WRITE_RESULT: begin
                    if (write_row == DIM_WIDTH'(ROW) - 1 || m_offset + write_row + 1 >= M_size) begin
                        if (last_n_tile && last_m_tile) begin
                            res_last <= '1;
                            state    <= S_DONE;
                        end else if (last_n_tile) begin
                            m_offset    <= m_offset + DIM_WIDTH'(ROW);
                            n_offset    <= '0;
                            feed_count  <= '0;
                            write_row   <= '0;
                            drain_count <= '0;
                            state       <= S_CLEAR;
                        end else begin
                            n_offset    <= n_offset + DIM_WIDTH'(COL);
                            feed_count  <= '0;
                            write_row   <= '0;
                            drain_count <= '0;
                            state       <= S_CLEAR;
                        end
                    end else begin
                        write_row <= write_row + 1;
                        res_valid <= '1;
                    end
                end

                S_DONE: begin
                    busy  <= '0;
                    state <= S_IDLE;
                end

            endcase
        end
    end

endmodule