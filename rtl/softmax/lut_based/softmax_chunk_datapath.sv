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

    logic signed [DATA_WIDTH-1:0] scale_row_max;
    logic [DATA_WIDTH-1:0]        scaled_chunk_d [SA_DIM];
    logic                         scaled_pass_d [SA_DIM];
    logic [DATA_WIDTH-1:0]        sum_scaled_chunk_q [SA_DIM];
    logic                         sum_pass_q [SA_DIM];
    logic [DATA_WIDTH-1:0]        sum_exp_chunk [SA_DIM];
    logic [SUM_WIDTH-1:0]         sum_chunk_sum;
    logic [DATA_WIDTH-1:0]        drain_scaled_chunk_q [SA_DIM];
    logic                         drain_pass_q [SA_DIM];
    logic [DATA_WIDTH-1:0]        drain_sigma_chunk [SA_DIM];
    logic                         sum_pipe_valid_q;
    logic                         sum_pipe_last_q;
    logic                         drain_pipe_valid_q;
    logic                         drain_pipe_last_q;
    logic [ROW_LEN_W-1:0]         drain_out_col_q;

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

    function automatic logic last_col(
        input logic [ROW_LEN_W-1:0] col
    );
        begin
            last_col = (col >= LAST_COL);
        end
    endfunction

    function automatic logic [ROW_LEN_W-1:0] next_col(
        input logic [ROW_LEN_W-1:0] col
    );
        begin
            if (last_col(col))
                next_col = '0;
            else
                next_col = col + ROW_LEN_W'(SA_DIM);
        end
    endfunction

    assign busy_o        = (proc_state_q != PROC_IDLE);
    assign out_valid_o   = (proc_state_q == PROC_DRAIN) && drain_pipe_valid_q;
    assign done_o        = out_valid_o && drain_pipe_last_q;
    assign context_row_o = proc_row_q;
    assign context_col_o = proc_col_q;
    assign out_row_o     = proc_row_q;
    assign out_col_o     = drain_out_col_q;

    exp_lut #(
        .DATA_WIDTH  (DATA_WIDTH),
        .ADDR_WIDTH  (EXP_ADDR_WIDTH),
        .VECTOR_SIZE (SA_DIM),
        .ROM_FILE    (EXP_ROM_FILE)
    ) u_sum_exp (
        .in_vector  (sum_scaled_chunk_q),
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
        .in_vector  (drain_scaled_chunk_q),
        .sum_in     (proc_sum_q),
        .out_vector (drain_sigma_chunk)
    );

    assign scale_row_max = ((proc_state_q == PROC_IDLE) && start_i) ? start_row_max_i : proc_row_max_q;

    always_comb begin
        for (int i = 0; i < SA_DIM; i++) begin
            automatic int abs_diff;

            if (context_pass_i[i]) begin
                abs_diff = int'(scale_row_max) - int'(context_data_i[i]);
                scaled_chunk_d[i] = scale_to_lut_domain(abs_diff);
                scaled_pass_d[i] = 1'b1;
            end else begin
                scaled_chunk_d[i] = '0;
                scaled_pass_d[i] = 1'b0;
            end
        end
    end

    always_comb begin
        sum_chunk_sum = '0;
        for (int i = 0; i < SA_DIM; i++) begin
            if (sum_pass_q[i])
                sum_chunk_sum = sum_chunk_sum + SUM_WIDTH'(sum_exp_chunk[i]);
        end
    end

    always_comb begin
        for (int i = 0; i < SA_DIM; i++) begin
            if (out_valid_o && drain_pass_q[i])
                out_data_o[i] = $signed(drain_sigma_chunk[i]);
            else
                out_data_o[i] = '0;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            proc_state_q   <= PROC_IDLE;
            proc_row_q     <= '0;
            proc_col_q     <= '0;
            proc_row_max_q <= '0;
            proc_sum_q     <= '0;
            sum_pipe_valid_q   <= 1'b0;
            sum_pipe_last_q    <= 1'b0;
            drain_pipe_valid_q <= 1'b0;
            drain_pipe_last_q  <= 1'b0;
            drain_out_col_q    <= '0;
            for (int i = 0; i < SA_DIM; i++) begin
                sum_scaled_chunk_q[i]   <= '0;
                sum_pass_q[i]           <= 1'b0;
                drain_scaled_chunk_q[i] <= '0;
                drain_pass_q[i]         <= 1'b0;
            end
        end else begin
            unique case (proc_state_q)
                PROC_IDLE: begin
                    proc_col_q          <= '0;
                    proc_sum_q          <= '0;
                    sum_pipe_valid_q    <= 1'b0;
                    sum_pipe_last_q     <= 1'b0;
                    drain_pipe_valid_q  <= 1'b0;
                    drain_pipe_last_q   <= 1'b0;
                    drain_out_col_q     <= '0;
                    if (start_i) begin
                        proc_state_q      <= PROC_SUM;
                        proc_row_q        <= start_row_i;
                        proc_row_max_q    <= start_row_max_i;
                        proc_col_q        <= next_col('0);
                        sum_pipe_valid_q  <= 1'b1;
                        sum_pipe_last_q   <= last_col('0);
                        for (int i = 0; i < SA_DIM; i++) begin
                            sum_scaled_chunk_q[i] <= scaled_chunk_d[i];
                            sum_pass_q[i]         <= scaled_pass_d[i];
                        end
                    end
                end

                PROC_SUM: begin
                    if (sum_pipe_valid_q)
                        proc_sum_q <= proc_sum_q + sum_chunk_sum;

                    if (sum_pipe_valid_q && sum_pipe_last_q) begin
                        proc_state_q         <= PROC_DRAIN;
                        proc_col_q           <= next_col('0);
                        sum_pipe_valid_q     <= 1'b0;
                        sum_pipe_last_q      <= 1'b0;
                        drain_pipe_valid_q   <= 1'b1;
                        drain_pipe_last_q    <= last_col('0);
                        drain_out_col_q      <= '0;
                        for (int i = 0; i < SA_DIM; i++) begin
                            drain_scaled_chunk_q[i] <= scaled_chunk_d[i];
                            drain_pass_q[i]         <= scaled_pass_d[i];
                        end
                    end else begin
                        proc_col_q         <= next_col(proc_col_q);
                        sum_pipe_valid_q   <= 1'b1;
                        sum_pipe_last_q    <= last_col(proc_col_q);
                        for (int i = 0; i < SA_DIM; i++) begin
                            sum_scaled_chunk_q[i] <= scaled_chunk_d[i];
                            sum_pass_q[i]         <= scaled_pass_d[i];
                        end
                    end
                end

                PROC_DRAIN: begin
                    if (drain_pipe_valid_q && drain_pipe_last_q) begin
                        proc_state_q        <= PROC_IDLE;
                        proc_col_q          <= '0;
                        drain_pipe_valid_q  <= 1'b0;
                        drain_pipe_last_q   <= 1'b0;
                    end else begin
                        proc_col_q          <= next_col(proc_col_q);
                        drain_pipe_valid_q  <= 1'b1;
                        drain_pipe_last_q   <= last_col(proc_col_q);
                        drain_out_col_q     <= proc_col_q;
                        for (int i = 0; i < SA_DIM; i++) begin
                            drain_scaled_chunk_q[i] <= scaled_chunk_d[i];
                            drain_pass_q[i]         <= scaled_pass_d[i];
                        end
                    end
                end

                default: begin
                    proc_state_q        <= PROC_IDLE;
                    sum_pipe_valid_q    <= 1'b0;
                    drain_pipe_valid_q  <= 1'b0;
                end
            endcase
        end
    end

endmodule