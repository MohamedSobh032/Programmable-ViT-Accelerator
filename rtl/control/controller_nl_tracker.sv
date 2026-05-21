module controller_nl_tracker #(
    parameter int DIM_WIDTH      = 16,
    parameter int SA_DIM         = 16,
    parameter int LN_CHUNK_CNT_W = 8,
    parameter int SM_VECTOR_DIM  = 49
) (
    input  logic                          clk,
    input  logic                          rst_n,
    input  logic                          soft_reset,
    input  logic [3:0]                    phase_id,
    input  logic                          phase_change,
    input  logic [DIM_WIDTH-1:0]          cfg_M,
    input  logic [DIM_WIDTH-1:0]          cfg_C,
    input  logic [DIM_WIDTH-1:0]          cfg_C_mlp,
    input  logic [DIM_WIDTH-1:0]          cfg_head_dim_eff,
    input  logic [LN_CHUNK_CNT_W-1:0]     cfg_ln_num_chunks,
    input  logic                          pre_attn_ob_fill_active,
    input  logic                          ctrl_nl_valid,
    input  logic                          ctrl_ob_load_valid,
    input  logic                          nl_out_valid,
    output logic                          pre_attn_ob_fill_last,
    output logic                          nl_in_done,
    output logic                          nl_out_done,
    output logic [DIM_WIDTH-1:0]          nl_in_row,
    output logic [DIM_WIDTH-1:0]          nl_in_col,
    output logic [DIM_WIDTH-1:0]          nl_out_row,
    output logic [DIM_WIDTH-1:0]          nl_out_col
);

    import controller_core_pkg::*;

    localparam logic [DIM_WIDTH-1:0] SM_STREAM_LAST_COL = (SM_VECTOR_DIM > SA_DIM) ? DIM_WIDTH'(SM_VECTOR_DIM - SA_DIM) : '0;
    localparam logic [DIM_WIDTH-1:0] NEVER_WRAP_COL     = {DIM_WIDTH{1'b1}};

    typedef struct packed {
        logic [DIM_WIDTH-1:0] row;
        logic [DIM_WIDTH-1:0] col;
        logic                 done;
    } stream_counter_t;

    function automatic logic [DIM_WIDTH-1:0] last_col_start(input logic [DIM_WIDTH-1:0] width);
        if (width > DIM_WIDTH'(SA_DIM)) begin
            last_col_start = width - DIM_WIDTH'(SA_DIM);
        end else begin
            last_col_start = '0;
        end
    endfunction

    function automatic stream_counter_t stream_counter_advance(
        input stream_counter_t        current,
        input logic                   beat,
        input logic                   row_first,
        input logic [DIM_WIDTH-1:0]   last_row,
        input logic [DIM_WIDTH-1:0]   last_col
    );
        stream_counter_t next;
        logic at_last_row;
        logic at_last_col;
        begin
            next        = current;
            at_last_row = (current.row == last_row);
            at_last_col = (current.col >= last_col);

            if (beat && !current.done) begin
                if (at_last_row && at_last_col) begin
                    next.done = 1'b1;
                end else if (row_first) begin
                    if (at_last_row) begin
                        next.row = '0;
                        next.col = current.col + DIM_WIDTH'(SA_DIM);
                    end else begin
                        next.row = current.row + DIM_WIDTH'(1);
                    end
                end else if (at_last_col) begin
                    next.col = '0;
                    next.row = current.row + DIM_WIDTH'(1);
                end else begin
                    next.col = current.col + DIM_WIDTH'(SA_DIM);
                end
            end

            stream_counter_advance = next;
        end
    endfunction

    stream_counter_t           prefill_ctr_q;
    stream_counter_t           nl_in_ctr_q;
    stream_counter_t           nl_out_ctr_q;
    logic                      prefill_beat;
    logic                      prefill_last_beat;
    logic                      nl_in_beat;
    logic                      nl_out_beat;
    logic                      nl_in_row_first;
    logic                      nl_out_row_first;
    logic [DIM_WIDTH-1:0]      m_last_row;
    logic [DIM_WIDTH-1:0]      sa_stream_width;
    logic [DIM_WIDTH-1:0]      ln_stream_width;
    logic [DIM_WIDTH-1:0]      sa_stream_last_col;
    logic [DIM_WIDTH-1:0]      ln_stream_last_col;
    logic [DIM_WIDTH-1:0]      head_stream_last_col;
    logic [DIM_WIDTH-1:0]      nl_in_last_col;
    logic [DIM_WIDTH-1:0]      nl_out_last_col;

    assign m_last_row      = (cfg_M != '0) ? (cfg_M - DIM_WIDTH'(1)) : '0;
    assign ln_stream_width = DIM_WIDTH'(cfg_ln_num_chunks) * DIM_WIDTH'(SA_DIM);
    assign sa_stream_last_col   = last_col_start(sa_stream_width);
    assign ln_stream_last_col   = last_col_start(ln_stream_width);
    assign head_stream_last_col = last_col_start(cfg_head_dim_eff);

    always_comb begin
        unique case (phase_id)
            P_MLP_GEMM1 : sa_stream_width = cfg_C_mlp;
            P_V         : sa_stream_width = cfg_head_dim_eff;
            default     : sa_stream_width = cfg_C;
        endcase
    end

    always_comb begin
        nl_in_row_first = is_sa_direct_nl_phase(phase_id);
        nl_in_last_col  = nl_in_row_first ? sa_stream_last_col : NEVER_WRAP_COL;

        unique case (phase_id)
            P_NORM1 : nl_in_last_col = ln_stream_last_col;
            P_V     : nl_in_last_col = head_stream_last_col;
            default : begin
            end
        endcase
    end

    always_comb begin
        nl_out_row_first = is_sa_direct_nl_phase(phase_id);
        nl_out_last_col  = nl_out_row_first ? sa_stream_last_col : NEVER_WRAP_COL;

        unique case (phase_id)
            P_S     : nl_out_last_col = SM_STREAM_LAST_COL;
            P_NORM1 : nl_out_last_col = ln_stream_last_col;
            P_V     : nl_out_last_col = head_stream_last_col;
            default : begin
            end
        endcase
    end

    assign prefill_beat          = pre_attn_ob_fill_active && ctrl_ob_load_valid;
    assign prefill_last_beat     = prefill_beat
                                && !prefill_ctr_q.done
                                && (prefill_ctr_q.row == m_last_row)
                                && (prefill_ctr_q.col >= ln_stream_last_col);
    assign pre_attn_ob_fill_last = prefill_last_beat;
    assign nl_in_beat            = ctrl_nl_valid;
    assign nl_out_beat           = nl_out_valid && (uses_nl_counters(phase_id) || (phase_id == P_S));
    assign nl_in_done            = nl_in_ctr_q.done;
    assign nl_out_done           = nl_out_ctr_q.done;
    assign nl_in_row             = pre_attn_ob_fill_active ? prefill_ctr_q.row : nl_in_ctr_q.row;
    assign nl_in_col             = pre_attn_ob_fill_active ? prefill_ctr_q.col : nl_in_ctr_q.col;
    assign nl_out_row            = nl_out_ctr_q.row;
    assign nl_out_col            = nl_out_ctr_q.col;

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            prefill_ctr_q <= '0;
        end else if (phase_change || prefill_last_beat) begin
            prefill_ctr_q <= '0;
        end else begin
            prefill_ctr_q <= stream_counter_advance(
                prefill_ctr_q,
                prefill_beat,
                1'b0,
                m_last_row,
                ln_stream_last_col
            );
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            nl_in_ctr_q <= '0;
        end else if (phase_change) begin
            nl_in_ctr_q <= '0;
        end else begin
            nl_in_ctr_q <= stream_counter_advance(
                nl_in_ctr_q,
                nl_in_beat,
                nl_in_row_first,
                m_last_row,
                nl_in_last_col
            );
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            nl_out_ctr_q <= '0;
        end else if (phase_change) begin
            nl_out_ctr_q <= '0;
        end else begin
            nl_out_ctr_q <= stream_counter_advance(
                nl_out_ctr_q,
                nl_out_beat,
                nl_out_row_first,
                m_last_row,
                nl_out_last_col
            );
        end
    end

endmodule