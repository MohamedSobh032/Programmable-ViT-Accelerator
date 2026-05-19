module softmax_chunked_engine #(
    parameter int DATA_WIDTH = 8,
    parameter int SA_DIM = 16,
    parameter int VECTOR_DIM = 49,
    parameter int ROW_LEN_W = $clog2(VECTOR_DIM + 1),
    parameter int WINDOW_SIZE_M = 7,
    parameter int SHIFT_SIZE_S = 3,
    parameter int EXP_ADDR_WIDTH = 6,
    parameter int SIGMA_ADDR1_WIDTH = 6,
    parameter int SIGMA_ADDR2_WIDTH = 8,
    parameter int SUM_WIDTH = DATA_WIDTH + $clog2(VECTOR_DIM) + 1,
    parameter string EXP_ROM_FILE = "./rtl/softmax/lut_based/exp_lut.mem",
    parameter string SIGMA_ROM_FILE = "./rtl/softmax/lut_based/sigma_lut.mem"
) (
    input  logic                             clk,
    input  logic                             rst_n,
    input  logic                             start_mat_i,
    input  logic                             use_shift_win_i,
    input  logic                             is_last_row_win_i,
    input  logic                             is_last_col_win_i,
    input  logic                             chunk_valid_i,
    input  logic [ROW_LEN_W-1:0]             chunk_row_i,
    input  logic [ROW_LEN_W-1:0]             chunk_col_i,
    input  logic signed [DATA_WIDTH-1:0]     chunk_data_i [SA_DIM],
    input  logic signed [31:0]               input_scale_m_i,
    input  logic signed [7:0]                input_scale_shift_i,
    output logic                             chunk_ready_o,
    output logic                             busy_window_o,
    output logic                             matrix_done_o,
    output logic                             out_valid_o,
    output logic [ROW_LEN_W-1:0]             out_row_o,
    output logic [ROW_LEN_W-1:0]             out_col_o,
    output logic signed [DATA_WIDTH-1:0]     out_data_o [SA_DIM]
);

    localparam int DRAINED_ROW_COUNT_W = $clog2(VECTOR_DIM + 1);
    localparam logic signed [DATA_WIDTH-1:0] MIN_VAL = {1'b1, {(DATA_WIDTH-1){1'b0}}};

    logic signed [DATA_WIDTH-1:0] masked_chunk_data [SA_DIM];
    logic                         masked_chunk_pass [SA_DIM];
    logic signed [DATA_WIDTH-1:0] masked_chunk_max;
    logic                         capture_fire;

    logic                         row_ready [VECTOR_DIM-1:0];
    logic signed [DATA_WIDTH-1:0] context_data [SA_DIM];
    logic                         context_pass [SA_DIM];
    logic signed [DATA_WIDTH-1:0] context_row_max;
    logic [ROW_LEN_W-1:0]         context_read_row;
    logic [ROW_LEN_W-1:0]         context_read_col;

    logic                         launch_valid;
    logic [ROW_LEN_W-1:0]         launch_row;
    logic                         datapath_busy;
    logic                         datapath_done;
    logic [ROW_LEN_W-1:0]         datapath_context_row;
    logic [ROW_LEN_W-1:0]         datapath_context_col;
    logic [DRAINED_ROW_COUNT_W-1:0] drained_row_count_q;
    logic                         any_row_ready;

    assign capture_fire = chunk_valid_i && chunk_ready_o;
    assign context_read_row = datapath_busy ? datapath_context_row : launch_row;
    assign context_read_col = datapath_context_col;

    always_comb begin
        any_row_ready = 1'b0;
        for (int row = 0; row < VECTOR_DIM; row++) begin
            any_row_ready = any_row_ready || row_ready[row];
        end
    end

    assign busy_window_o = datapath_busy || launch_valid || any_row_ready;

    softmax_chunk_mask_stage #(
        .DATA_WIDTH    (DATA_WIDTH),
        .SA_DIM        (SA_DIM),
        .VECTOR_DIM    (VECTOR_DIM),
        .ROW_LEN_W     (ROW_LEN_W),
        .WINDOW_SIZE_M (WINDOW_SIZE_M),
        .SHIFT_SIZE_S  (SHIFT_SIZE_S),
        .MIN_VAL       (MIN_VAL)
    ) u_chunk_mask_stage (
        .use_shift_win_i  (use_shift_win_i),
        .is_last_row_win_i(is_last_row_win_i),
        .is_last_col_win_i(is_last_col_win_i),
        .row_i            (chunk_row_i),
        .col_i            (chunk_col_i),
        .data_i           (chunk_data_i),
        .data_o           (masked_chunk_data),
        .pass_o           (masked_chunk_pass),
        .chunk_max_o      (masked_chunk_max)
    );

    softmax_row_context_store #(
        .DATA_WIDTH (DATA_WIDTH),
        .SA_DIM     (SA_DIM),
        .VECTOR_DIM (VECTOR_DIM),
        .ROW_LEN_W  (ROW_LEN_W),
        .MIN_VAL    (MIN_VAL)
    ) u_row_context_store (
        .clk              (clk),
        .rst_n            (rst_n),
        .clear_i          (start_mat_i),
        .capture_valid_i  (capture_fire),
        .capture_row_i    (chunk_row_i),
        .capture_col_i    (chunk_col_i),
        .capture_data_i   (masked_chunk_data),
        .capture_pass_i   (masked_chunk_pass),
        .capture_chunk_max_i(masked_chunk_max),
        .capture_ready_o  (chunk_ready_o),
        .row_ready_o      (row_ready),
        .read_row_i       (context_read_row),
        .read_col_i       (context_read_col),
        .read_data_o      (context_data),
        .read_pass_o      (context_pass),
        .read_row_max_o   (context_row_max),
        .release_valid_i  (datapath_done),
        .release_row_i    (out_row_o)
    );

    softmax_row_scheduler #(
        .VECTOR_DIM (VECTOR_DIM),
        .ROW_LEN_W  (ROW_LEN_W)
    ) u_row_scheduler (
        .row_ready_i   (row_ready),
        .engine_busy_i (datapath_busy),
        .launch_valid_o(launch_valid),
        .launch_row_o  (launch_row)
    );

    softmax_chunk_datapath #(
        .DATA_WIDTH        (DATA_WIDTH),
        .SA_DIM            (SA_DIM),
        .VECTOR_DIM        (VECTOR_DIM),
        .ROW_LEN_W         (ROW_LEN_W),
        .EXP_ADDR_WIDTH    (EXP_ADDR_WIDTH),
        .SIGMA_ADDR1_WIDTH (SIGMA_ADDR1_WIDTH),
        .SIGMA_ADDR2_WIDTH (SIGMA_ADDR2_WIDTH),
        .SUM_WIDTH         (SUM_WIDTH),
        .EXP_ROM_FILE      (EXP_ROM_FILE),
        .SIGMA_ROM_FILE    (SIGMA_ROM_FILE)
    ) u_chunk_datapath (
        .clk                (clk),
        .rst_n              (rst_n),
        .start_i            (launch_valid),
        .start_row_i        (launch_row),
        .start_row_max_i    (context_row_max),
        .context_data_i     (context_data),
        .context_pass_i     (context_pass),
        .input_scale_m_i    (input_scale_m_i),
        .input_scale_shift_i(input_scale_shift_i),
        .context_row_o      (datapath_context_row),
        .context_col_o      (datapath_context_col),
        .busy_o             (datapath_busy),
        .done_o             (datapath_done),
        .out_valid_o        (out_valid_o),
        .out_row_o          (out_row_o),
        .out_col_o          (out_col_o),
        .out_data_o         (out_data_o)
    );

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            drained_row_count_q <= '0;
            matrix_done_o       <= 1'b0;
        end else if (start_mat_i) begin
            drained_row_count_q <= '0;
            matrix_done_o       <= 1'b0;
        end else begin
            matrix_done_o <= 1'b0;
            if (datapath_done) begin
                if (drained_row_count_q == DRAINED_ROW_COUNT_W'(VECTOR_DIM - 1)) begin
                    drained_row_count_q <= '0;
                    matrix_done_o       <= 1'b1;
                end else begin
                    drained_row_count_q <= drained_row_count_q + 1'b1;
                end
            end
        end
    end

endmodule

module softmax_chunk_mask_stage #(
    parameter int DATA_WIDTH = 8,
    parameter int SA_DIM = 16,
    parameter int VECTOR_DIM = 49,
    parameter int ROW_LEN_W = $clog2(VECTOR_DIM + 1),
    parameter int WINDOW_SIZE_M = 7,
    parameter int SHIFT_SIZE_S = 3,
    parameter logic signed [DATA_WIDTH-1:0] MIN_VAL = {1'b1, {(DATA_WIDTH-1){1'b0}}}
) (
    input  logic                         use_shift_win_i,
    input  logic                         is_last_row_win_i,
    input  logic                         is_last_col_win_i,
    input  logic [ROW_LEN_W-1:0]         row_i,
    input  logic [ROW_LEN_W-1:0]         col_i,
    input  logic signed [DATA_WIDTH-1:0] data_i [SA_DIM],
    output logic signed [DATA_WIDTH-1:0] data_o [SA_DIM],
    output logic                         pass_o [SA_DIM],
    output logic signed [DATA_WIDTH-1:0] chunk_max_o
);

    logic lane_active [SA_DIM];

    always_comb begin
        for (int i = 0; i < SA_DIM; i++) begin
            automatic int lane_idx;

            lane_idx = int'(col_i) + i;
            lane_active[i] = (lane_idx < VECTOR_DIM);
        end
    end

    attnmask_chunk #(
        .VECTOR_SIZE   (SA_DIM),
        .DATA_WIDTH    (DATA_WIDTH),
        .INDEX_WIDTH   (ROW_LEN_W),
        .WINDOW_SIZE_M (WINDOW_SIZE_M),
        .SHIFT_SIZE_S  (SHIFT_SIZE_S),
        .MIN_VAL       (MIN_VAL)
    ) u_attnmask_chunk (
        .use_shift_win  (use_shift_win_i),
        .is_last_row_win(is_last_row_win_i),
        .is_last_col_win(is_last_col_win_i),
        .row_idx_i      (row_i),
        .col_base_i     (col_i),
        .lane_active_i  (lane_active),
        .data_in        (data_i),
        .data_out       (data_o),
        .pass_mask_o    (pass_o)
    );

    always_comb begin
        chunk_max_o = MIN_VAL;
        for (int i = 0; i < SA_DIM; i++) begin
            if (pass_o[i] && (data_o[i] > chunk_max_o))
                chunk_max_o = data_o[i];
        end
    end

endmodule

module softmax_row_context_store #(
    parameter int DATA_WIDTH = 8,
    parameter int SA_DIM = 16,
    parameter int VECTOR_DIM = 49,
    parameter int ROW_LEN_W = $clog2(VECTOR_DIM + 1),
    parameter logic signed [DATA_WIDTH-1:0] MIN_VAL = {1'b1, {(DATA_WIDTH-1){1'b0}}}
) (
    input  logic                         clk,
    input  logic                         rst_n,
    input  logic                         clear_i,
    input  logic                         capture_valid_i,
    input  logic [ROW_LEN_W-1:0]         capture_row_i,
    input  logic [ROW_LEN_W-1:0]         capture_col_i,
    input  logic signed [DATA_WIDTH-1:0] capture_data_i [SA_DIM],
    input  logic                         capture_pass_i [SA_DIM],
    input  logic signed [DATA_WIDTH-1:0] capture_chunk_max_i,
    output logic                         capture_ready_o,
    output logic                         row_ready_o [VECTOR_DIM-1:0],
    input  logic [ROW_LEN_W-1:0]         read_row_i,
    input  logic [ROW_LEN_W-1:0]         read_col_i,
    output logic signed [DATA_WIDTH-1:0] read_data_o [SA_DIM],
    output logic                         read_pass_o [SA_DIM],
    output logic signed [DATA_WIDTH-1:0] read_row_max_o,
    input  logic                         release_valid_i,
    input  logic [ROW_LEN_W-1:0]         release_row_i
);

    localparam logic [ROW_LEN_W-1:0] LAST_COL =
        (VECTOR_DIM > SA_DIM) ? ROW_LEN_W'(VECTOR_DIM - SA_DIM) : '0;

    logic signed [DATA_WIDTH-1:0] row_data_q [VECTOR_DIM-1:0][VECTOR_DIM-1:0];
    logic                         row_pass_q [VECTOR_DIM-1:0][VECTOR_DIM-1:0];
    logic signed [DATA_WIDTH-1:0] row_max_q  [VECTOR_DIM-1:0];

    assign capture_ready_o = !row_ready_o[capture_row_i];
    assign read_row_max_o  = row_max_q[read_row_i];

    always_comb begin
        for (int i = 0; i < SA_DIM; i++) begin
            automatic int lane_idx;

            lane_idx = int'(read_col_i) + i;
            if (lane_idx < VECTOR_DIM) begin
                read_data_o[i] = row_data_q[read_row_i][lane_idx];
                read_pass_o[i] = row_pass_q[read_row_i][lane_idx];
            end else begin
                read_data_o[i] = '0;
                read_pass_o[i] = 1'b0;
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int row = 0; row < VECTOR_DIM; row++) begin
                row_ready_o[row] <= 1'b0;
                row_max_q[row]   <= MIN_VAL;
            end
        end else if (clear_i) begin
            for (int row = 0; row < VECTOR_DIM; row++) begin
                row_ready_o[row] <= 1'b0;
                row_max_q[row]   <= MIN_VAL;
            end
        end else begin
            if (release_valid_i) begin
                row_ready_o[release_row_i] <= 1'b0;
                row_max_q[release_row_i]   <= MIN_VAL;
            end

            if (capture_valid_i && capture_ready_o) begin
                automatic logic signed [DATA_WIDTH-1:0] next_row_max;

                next_row_max = row_max_q[capture_row_i];
                if (capture_chunk_max_i > next_row_max)
                    next_row_max = capture_chunk_max_i;

                for (int i = 0; i < SA_DIM; i++) begin
                    automatic int lane_idx;

                    lane_idx = int'(capture_col_i) + i;
                    if (lane_idx < VECTOR_DIM) begin
                        row_data_q[capture_row_i][lane_idx] <= capture_data_i[i];
                        row_pass_q[capture_row_i][lane_idx] <= capture_pass_i[i];
                    end
                end

                row_max_q[capture_row_i] <= next_row_max;
                if (capture_col_i >= LAST_COL)
                    row_ready_o[capture_row_i] <= 1'b1;
            end
        end
    end

endmodule

module softmax_row_scheduler #(
    parameter int VECTOR_DIM = 49,
    parameter int ROW_LEN_W = $clog2(VECTOR_DIM + 1)
) (
    input  logic                 row_ready_i [VECTOR_DIM-1:0],
    input  logic                 engine_busy_i,
    output logic                 launch_valid_o,
    output logic [ROW_LEN_W-1:0] launch_row_o
);

    always_comb begin
        launch_valid_o = 1'b0;
        launch_row_o   = '0;
        if (!engine_busy_i) begin
            for (int row = 0; row < VECTOR_DIM; row++) begin
                if (!launch_valid_o && row_ready_i[row]) begin
                    launch_valid_o = 1'b1;
                    launch_row_o   = ROW_LEN_W'(row);
                end
            end
        end
    end

endmodule

module softmax_chunk_datapath #(
    parameter int DATA_WIDTH = 8,
    parameter int SA_DIM = 16,
    parameter int VECTOR_DIM = 49,
    parameter int ROW_LEN_W = $clog2(VECTOR_DIM + 1),
    parameter int EXP_ADDR_WIDTH = 6,
    parameter int SIGMA_ADDR1_WIDTH = 6,
    parameter int SIGMA_ADDR2_WIDTH = 8,
    parameter int SUM_WIDTH = DATA_WIDTH + $clog2(VECTOR_DIM) + 1,
    parameter string EXP_ROM_FILE = "./rtl/softmax/lut_based/exp_lut.mem",
    parameter string SIGMA_ROM_FILE = "./rtl/softmax/lut_based/sigma_lut.mem"
) (
    input  logic                         clk,
    input  logic                         rst_n,
    input  logic                         start_i,
    input  logic [ROW_LEN_W-1:0]         start_row_i,
    input  logic signed [DATA_WIDTH-1:0] start_row_max_i,
    input  logic signed [DATA_WIDTH-1:0] context_data_i [SA_DIM],
    input  logic                         context_pass_i [SA_DIM],
    input  logic signed [31:0]           input_scale_m_i,
    input  logic signed [7:0]            input_scale_shift_i,
    output logic [ROW_LEN_W-1:0]         context_row_o,
    output logic [ROW_LEN_W-1:0]         context_col_o,
    output logic                         busy_o,
    output logic                         done_o,
    output logic                         out_valid_o,
    output logic [ROW_LEN_W-1:0]         out_row_o,
    output logic [ROW_LEN_W-1:0]         out_col_o,
    output logic signed [DATA_WIDTH-1:0] out_data_o [SA_DIM]
);

    localparam logic [1:0] PROC_IDLE  = 2'd0;
    localparam logic [1:0] PROC_SUM   = 2'd1;
    localparam logic [1:0] PROC_DRAIN = 2'd2;
    localparam logic [ROW_LEN_W-1:0] LAST_COL =
        (VECTOR_DIM > SA_DIM) ? ROW_LEN_W'(VECTOR_DIM - SA_DIM) : '0;
    localparam int MAX_CODE = (1 << DATA_WIDTH) - 1;

    logic [1:0]                   proc_state_q;
    logic [ROW_LEN_W-1:0]         proc_row_q;
    logic [ROW_LEN_W-1:0]         proc_col_q;
    logic signed [DATA_WIDTH-1:0] proc_row_max_q;
    logic [SUM_WIDTH-1:0]         proc_sum_q;

    logic [DATA_WIDTH-1:0]        sum_scaled_chunk [SA_DIM];
    logic [DATA_WIDTH-1:0]        sum_exp_chunk [SA_DIM];
    logic [SUM_WIDTH-1:0]         sum_chunk_sum;
    logic [DATA_WIDTH-1:0]        drain_scaled_chunk [SA_DIM];
    logic [DATA_WIDTH-1:0]        drain_sigma_chunk [SA_DIM];

    function automatic logic [DATA_WIDTH-1:0] scale_to_lut_domain(
        input int x_abs_raw
    );
        longint signed scaled;
        longint signed half;
        int signed shift_amt;
        begin
            scaled = longint'(x_abs_raw) * longint'(input_scale_m_i);
            shift_amt = int'(input_scale_shift_i);
            if (shift_amt > 0) begin
                half = 64'sd1 <<< (shift_amt - 1);
                scaled = (scaled + half) >>> shift_amt;
            end else if (shift_amt < 0) begin
                scaled = scaled <<< (-shift_amt);
            end

            if (scaled < 0)
                scale_to_lut_domain = '0;
            else if (scaled > longint'(MAX_CODE))
                scale_to_lut_domain = DATA_WIDTH'(MAX_CODE);
            else
                scale_to_lut_domain = DATA_WIDTH'(scaled);
        end
    endfunction

    assign busy_o        = (proc_state_q != PROC_IDLE);
    assign out_valid_o   = (proc_state_q == PROC_DRAIN);
    assign done_o        = (proc_state_q == PROC_DRAIN) && (proc_col_q >= LAST_COL);
    assign context_row_o = proc_row_q;
    assign context_col_o = proc_col_q;
    assign out_row_o     = proc_row_q;
    assign out_col_o     = proc_col_q;

    exp_lut #(
        .DATA_WIDTH  (DATA_WIDTH),
        .ADDR_WIDTH  (EXP_ADDR_WIDTH),
        .VECTOR_SIZE (SA_DIM),
        .ROM_FILE    (EXP_ROM_FILE)
    ) u_sum_exp (
        .in_vector  (sum_scaled_chunk),
        .out_vector (sum_exp_chunk)
    );

    sigma_lut #(
        .DATA_WIDTH  (DATA_WIDTH),
        .SUM_WIDTH   (SUM_WIDTH),
        .ADDR1_WIDTH (SIGMA_ADDR1_WIDTH),
        .ADDR2_WIDTH (SIGMA_ADDR2_WIDTH),
        .VECTOR_SIZE (SA_DIM),
        .ROM_FILE    (SIGMA_ROM_FILE)
    ) u_drain_sigma (
        .in_vector  (drain_scaled_chunk),
        .sum_in     (proc_sum_q),
        .out_vector (drain_sigma_chunk)
    );

    always_comb begin
        sum_chunk_sum = '0;
        for (int i = 0; i < SA_DIM; i++) begin
            automatic int abs_diff;

            if (context_pass_i[i]) begin
                abs_diff = int'(proc_row_max_q) - int'(context_data_i[i]);
                sum_scaled_chunk[i] = scale_to_lut_domain(abs_diff);
                sum_chunk_sum = sum_chunk_sum + SUM_WIDTH'(sum_exp_chunk[i]);
            end else begin
                sum_scaled_chunk[i] = '0;
            end
        end
    end

    always_comb begin
        for (int i = 0; i < SA_DIM; i++) begin
            automatic int abs_diff;

            if (context_pass_i[i]) begin
                abs_diff = int'(proc_row_max_q) - int'(context_data_i[i]);
                drain_scaled_chunk[i] = scale_to_lut_domain(abs_diff);
                out_data_o[i] = (proc_state_q == PROC_DRAIN) ? $signed(drain_sigma_chunk[i]) : '0;
            end else begin
                drain_scaled_chunk[i] = '0;
                out_data_o[i] = '0;
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            proc_state_q   <= PROC_IDLE;
            proc_row_q     <= '0;
            proc_col_q     <= '0;
            proc_row_max_q <= '0;
            proc_sum_q     <= '0;
        end else begin
            unique case (proc_state_q)
                PROC_IDLE: begin
                    proc_col_q <= '0;
                    proc_sum_q <= '0;
                    if (start_i) begin
                        proc_state_q   <= PROC_SUM;
                        proc_row_q     <= start_row_i;
                        proc_row_max_q <= start_row_max_i;
                    end
                end

                PROC_SUM: begin
                    proc_sum_q <= proc_sum_q + sum_chunk_sum;
                    if (proc_col_q >= LAST_COL) begin
                        proc_state_q <= PROC_DRAIN;
                        proc_col_q   <= '0;
                    end else begin
                        proc_col_q <= proc_col_q + ROW_LEN_W'(SA_DIM);
                    end
                end

                PROC_DRAIN: begin
                    if (proc_col_q >= LAST_COL) begin
                        proc_state_q <= PROC_IDLE;
                        proc_col_q   <= '0;
                    end else begin
                        proc_col_q <= proc_col_q + ROW_LEN_W'(SA_DIM);
                    end
                end

                default: begin
                    proc_state_q <= PROC_IDLE;
                end
            endcase
        end
    end

endmodule
