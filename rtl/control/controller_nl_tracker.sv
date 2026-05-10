// Row/column progress tracker for NL and SA-writeback streams.
// Generates AGU-facing coordinates and completion flags for streamed beats.
module controller_nl_tracker #(
    parameter int DIM_WIDTH      = 16,
    parameter int SA_DIM         = 16,
    parameter int LN_CHUNK_CNT_W = 8,
    parameter int SM_VECTOR_DIM  = 49
) (
    input  logic                          clk,
    input  logic                          rst_n,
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

    localparam logic [DIM_WIDTH-1:0] SM_STREAM_LAST_COL =
        (SM_VECTOR_DIM > SA_DIM) ? DIM_WIDTH'(SM_VECTOR_DIM - SA_DIM) : '0;

    function automatic logic [DIM_WIDTH-1:0] last_col_start(input logic [DIM_WIDTH-1:0] width);
        if (width > DIM_WIDTH'(SA_DIM)) begin
            last_col_start = width - DIM_WIDTH'(SA_DIM);
        end else begin
            last_col_start = '0;
        end
    endfunction

    logic                      nl_in_row_wrap;
    logic                      nl_out_row_wrap;
    logic                      nl_in_beat;
    logic                      nl_out_beat;
    logic                      sa_stream_order;
    logic [DIM_WIDTH-1:0]      m_last_row;
    logic [DIM_WIDTH-1:0]      sa_stream_width;
    logic [DIM_WIDTH-1:0]      ln_stream_width;
    logic [DIM_WIDTH-1:0]      sa_stream_last_col;
    logic [DIM_WIDTH-1:0]      ln_stream_last_col;
    logic [DIM_WIDTH-1:0]      head_stream_last_col;
    logic [DIM_WIDTH-1:0]      nl_in_tile_m_base;
    logic [DIM_WIDTH-1:0]      nl_out_tile_m_base;
    logic [DIM_WIDTH-1:0]      nl_in_tile_last_row;
    logic [DIM_WIDTH-1:0]      nl_out_tile_last_row;
    logic                      nl_in_stream_last_row;
    logic                      nl_in_stream_last_col;
    logic                      nl_in_stream_last;
    logic                      nl_out_stream_last_row;
    logic                      nl_out_stream_last_col;
    logic                      nl_out_stream_last;

    assign sa_stream_order = is_sa_direct_nl_phase(phase_id);
    assign m_last_row      = (cfg_M != '0) ? (cfg_M - DIM_WIDTH'(1)) : '0;
    assign ln_stream_width = DIM_WIDTH'(cfg_ln_num_chunks) * DIM_WIDTH'(SA_DIM);
    assign sa_stream_last_col   = last_col_start(sa_stream_width);
    assign ln_stream_last_col   = last_col_start(ln_stream_width);
    assign head_stream_last_col = last_col_start(cfg_head_dim_eff);
    assign nl_in_tile_last_row  = nl_in_tile_m_base + DIM_WIDTH'(SA_DIM - 1);
    assign nl_out_tile_last_row = nl_out_tile_m_base + DIM_WIDTH'(SA_DIM - 1);

    always_comb begin
        unique case (phase_id)
            P_MLP_GEMM1 : sa_stream_width = cfg_C_mlp;
            P_V         : sa_stream_width = cfg_head_dim_eff;
            default     : sa_stream_width = cfg_C;
        endcase
    end

    assign nl_in_stream_last_row  = (nl_in_row == m_last_row)
                                 || (nl_in_row == nl_in_tile_last_row);
    assign nl_in_stream_last_col  = (nl_in_col >= sa_stream_last_col);
    assign nl_in_stream_last      = nl_in_stream_last_row
                                 && nl_in_stream_last_col
                                 && (nl_in_tile_last_row >= m_last_row);

    assign nl_out_stream_last_row = (nl_out_row == m_last_row)
                                 || (nl_out_row == nl_out_tile_last_row);
    assign nl_out_stream_last_col = (nl_out_col >= sa_stream_last_col);
    assign nl_out_stream_last     = nl_out_stream_last_row
                                 && nl_out_stream_last_col
                                 && (nl_out_tile_last_row >= m_last_row);

    always_comb begin
        unique case (phase_id)
            P_NORM1 :
                nl_in_row_wrap = (nl_in_col >= ln_stream_last_col);
            P_ATTN_SM :
                nl_in_row_wrap = (nl_in_col >= SM_STREAM_LAST_COL);
            P_V :
                nl_in_row_wrap = (nl_in_col >= head_stream_last_col);
            default :
                nl_in_row_wrap = 1'b0;
        endcase

        unique case (phase_id)
            P_S,
            P_ATTN_SM :
                nl_out_row_wrap = (nl_out_col >= SM_STREAM_LAST_COL);
            P_NORM1 :
                nl_out_row_wrap = (nl_out_col >= ln_stream_last_col);
            P_V :
                nl_out_row_wrap = (nl_out_col >= head_stream_last_col);
            default :
                nl_out_row_wrap = 1'b0;
        endcase
    end

    assign pre_attn_ob_fill_last = pre_attn_ob_fill_active
                                && ctrl_ob_load_valid
                                && nl_in_row_wrap
                                && (nl_in_row == m_last_row);
    assign nl_in_beat            = ctrl_nl_valid || ctrl_ob_load_valid;
    assign nl_out_beat           = nl_out_valid && (uses_nl_counters(phase_id) || (phase_id == P_S));

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            nl_in_row        <= '0;
            nl_in_col        <= '0;
            nl_out_row       <= '0;
            nl_out_col       <= '0;
            nl_in_tile_m_base  <= '0;
            nl_out_tile_m_base <= '0;
            nl_in_done       <= 1'b0;
            nl_out_done      <= 1'b0;
        end else if (phase_change || pre_attn_ob_fill_last) begin
            nl_in_row        <= '0;
            nl_in_col        <= '0;
            nl_out_row       <= '0;
            nl_out_col       <= '0;
            nl_in_tile_m_base  <= '0;
            nl_out_tile_m_base <= '0;
            nl_in_done       <= 1'b0;
            nl_out_done      <= 1'b0;
        end else begin
            if (nl_in_beat && !nl_in_done) begin
                if (sa_stream_order) begin
                    if (nl_in_stream_last) begin
                        nl_in_done <= 1'b1;
                    end else if (nl_in_stream_last_row) begin
                        if (nl_in_stream_last_col) begin
                            nl_in_tile_m_base <= nl_in_tile_m_base + DIM_WIDTH'(SA_DIM);
                            nl_in_row         <= nl_in_tile_m_base + DIM_WIDTH'(SA_DIM);
                            nl_in_col         <= '0;
                        end else begin
                            nl_in_row <= nl_in_tile_m_base;
                            nl_in_col <= nl_in_col + DIM_WIDTH'(SA_DIM);
                        end
                    end else begin
                        nl_in_row <= nl_in_row + DIM_WIDTH'(1);
                    end
                end else if (nl_in_row_wrap) begin
                    nl_in_col <= '0;
                    if (nl_in_row == m_last_row) begin
                        nl_in_done <= 1'b1;
                    end else begin
                        nl_in_row <= nl_in_row + 1'b1;
                    end
                end else begin
                    nl_in_col <= nl_in_col + DIM_WIDTH'(SA_DIM);
                end
            end

            if (nl_out_beat && !nl_out_done) begin
                if (sa_stream_order) begin
                    if (nl_out_stream_last) begin
                        nl_out_done <= 1'b1;
                    end else if (nl_out_stream_last_row) begin
                        if (nl_out_stream_last_col) begin
                            nl_out_tile_m_base <= nl_out_tile_m_base + DIM_WIDTH'(SA_DIM);
                            nl_out_row         <= nl_out_tile_m_base + DIM_WIDTH'(SA_DIM);
                            nl_out_col         <= '0;
                        end else begin
                            nl_out_row <= nl_out_tile_m_base;
                            nl_out_col <= nl_out_col + DIM_WIDTH'(SA_DIM);
                        end
                    end else begin
                        nl_out_row <= nl_out_row + DIM_WIDTH'(1);
                    end
                end else if (nl_out_row_wrap) begin
                    nl_out_col <= '0;
                    if (nl_out_row == m_last_row) begin
                        nl_out_done <= 1'b1;
                    end else begin
                        nl_out_row <= nl_out_row + 1'b1;
                    end
                end else begin
                    nl_out_col <= nl_out_col + DIM_WIDTH'(SA_DIM);
                end
            end
        end
    end

endmodule