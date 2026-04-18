// ============================================================================
// Controller Top — Swin Transformer Attention Sub-Block FSM
// ============================================================================
module controller_top #(
    parameter int SA_ROW       = 49,
    parameter int SA_COL       = 96,
    parameter int DATA_WIDTH   = 8,
    parameter int ACC_WIDTH    = 32,
    parameter int DIM_WIDTH    = 16,
    parameter int LN_CHUNK_SZ  = 16,
    parameter int ROW_CNT_W    = (SA_ROW <= 1) ? 1 : $clog2(SA_ROW),
    parameter int LN_MAX_CHUNKS = (SA_COL + LN_CHUNK_SZ - 1) / LN_CHUNK_SZ,
    parameter int CHUNK_CNT_W  = (LN_MAX_CHUNKS <= 1) ? 1 : $clog2(LN_MAX_CHUNKS)
) (
    input  logic                       clk,
    input  logic                       rst_n,

    // ---- External start / done ----
    input  logic                       start,
    output logic                       done,
    output logic                       busy,

    // ---- Runtime configuration from control RF ----
    input  logic [DIM_WIDTH-1:0]       cfg_m_dim,
    input  logic [DIM_WIDTH-1:0]       cfg_c_dim,
    input  logic [DIM_WIDTH-1:0]       cfg_n_dim,
    input  logic [3:0]                 cfg_window_size,
    input  logic [3:0]                 cfg_shift_size,

    // ---- Status inputs from PUs ----
    input  logic                       sa_busy,
    input  logic                       sa_res_valid,
    input  logic                       sa_res_last,
    input  logic                       ln_ready,
    input  logic                       ln_valid_out,
    input  logic                       attn_mask_ready,
    input  logic                       attn_row_valid_out,

    // ---- Control outputs ----
    output logic [3:0]                 state_out,
    output logic                       sa_start_mul,
    output logic [DIM_WIDTH-1:0]       sa_m_size,
    output logic [DIM_WIDTH-1:0]       sa_n_size,
    output logic [DIM_WIDTH-1:0]       sa_k_size,

    // Counters (to AGU)
    output logic [ROW_CNT_W-1:0]       row_cnt,
    output logic [CHUNK_CNT_W-1:0]     chunk_cnt,
    output logic [CHUNK_CNT_W-1:0]     out_chunk_cnt,
    output logic [1:0]                 proj_idx,
    output logic [ROW_CNT_W-1:0]       copy_cnt,
    output logic [ROW_CNT_W-1:0]       sm_wr_row,
    output logic                       ln_chunk_valid,
    output logic                       attn_start_mat,
    output logic                       attn_row_valid_in,

    // Derived attention config
    output logic [3:0]                 attn_window_size,
    output logic [3:0]                 attn_shift_size,
    output logic                       attn_is_last_row_win,
    output logic                       attn_is_last_col_win,

    // ==== DATAPATH INGRES ==== //
    input  logic signed [DATA_WIDTH-1:0] fmib_rd_data [SA_COL],
    input  logic signed [DATA_WIDTH-1:0] wt_rd_data [3][SA_COL],
    input  logic signed [DATA_WIDTH-1:0] bias_rd_data [SA_ROW],
    input  logic signed [DATA_WIDTH-1:0] saob_rd_data [SA_COL],

    input  logic signed [DATA_WIDTH-1:0] act_row_rd_data [4][SA_COL],
    input  logic signed [DATA_WIDTH-1:0] act_col_rd_data [3][SA_ROW],

    input  logic signed [ACC_WIDTH-1:0]  sa_res_data [SA_COL],
    input  logic signed [DATA_WIDTH-1:0] ln_data_out [LN_CHUNK_SZ],
    input  logic signed [DATA_WIDTH-1:0] attn_data_out [SA_ROW],
    input  logic [DATA_WIDTH-1:0]        sm_out_data [SA_ROW],

    // ==== DATAPATH EGRESS ==== //
    output logic signed [DATA_WIDTH-1:0] sa_a_row_data [SA_ROW],
    output logic signed [DATA_WIDTH-1:0] sa_b_col_data [SA_COL],
    output logic signed [DATA_WIDTH-1:0] saob_wr_data [SA_COL],
    output logic signed [DATA_WIDTH-1:0] act_wr_data [4][SA_COL],
    output logic signed [DATA_WIDTH-1:0] ln_chunk_in [LN_CHUNK_SZ],
    output logic signed [DATA_WIDTH-1:0] attn_data_in [SA_ROW],
    output logic signed [DATA_WIDTH-1:0] sm_in_data [SA_ROW],

    input  logic [SA_ROW-1:0]            attn_gating_mask,
    output logic                         sm_mask [SA_ROW]
);

    localparam int N_MAX = (SA_ROW < SA_COL) ? SA_ROW : SA_COL;

    // =====================================================================
    // FSM state encoding
    // =====================================================================
    localparam logic [3:0] S_IDLE       = 4'd0;
    localparam logic [3:0] S_BYPASS     = 4'd1;
    localparam logic [3:0] S_LN_FEED    = 4'd2;
    localparam logic [3:0] S_LN_COLLECT = 4'd3;
    localparam logic [3:0] S_PROJ_SETUP = 4'd4;
    localparam logic [3:0] S_PROJ_RUN   = 4'd5;
    localparam logic [3:0] S_PROJ_COPY  = 4'd6;
    localparam logic [3:0] S_QKT_SETUP  = 4'd7;
    localparam logic [3:0] S_QKT_RUN    = 4'd8;
    localparam logic [3:0] S_SM_SETUP   = 4'd9;
    localparam logic [3:0] S_SM_FEED    = 4'd10;
    localparam logic [3:0] S_SV_SETUP   = 4'd11;
    localparam logic [3:0] S_SV_RUN     = 4'd12;
    localparam logic [3:0] S_DONE       = 4'd13;

    logic [3:0] state, next_state;
    assign state_out = state;

    logic [DIM_WIDTH-1:0] m_dim_eff;
    logic [DIM_WIDTH-1:0] c_dim_eff;
    logic [DIM_WIDTH-1:0] n_dim_eff;
    logic [DIM_WIDTH-1:0] ln_chunks_tmp;
    logic [CHUNK_CNT_W-1:0] ln_chunks_eff;
    logic [CHUNK_CNT_W-1:0] ln_chunks_m1;
    logic [ROW_CNT_W-1:0] m_dim_m1;
    logic [ROW_CNT_W-1:0] n_dim_m1;

    logic [DIM_WIDTH-1:0] row_last_region_start;
    logic [DIM_WIDTH-1:0] col_last_region_start;

    always_comb begin
        m_dim_eff = cfg_m_dim;
        if (m_dim_eff == '0 || m_dim_eff > DIM_WIDTH'(SA_ROW))
            m_dim_eff = DIM_WIDTH'(SA_ROW);

        c_dim_eff = cfg_c_dim;
        if (c_dim_eff == '0 || c_dim_eff > DIM_WIDTH'(SA_COL))
            c_dim_eff = DIM_WIDTH'(SA_COL);

        n_dim_eff = cfg_n_dim;
        if (n_dim_eff == '0 || n_dim_eff > DIM_WIDTH'(N_MAX))
            n_dim_eff = DIM_WIDTH'(N_MAX);

        ln_chunks_tmp = (c_dim_eff + DIM_WIDTH'(LN_CHUNK_SZ - 1)) / DIM_WIDTH'(LN_CHUNK_SZ);
        if (ln_chunks_tmp == '0)
            ln_chunks_tmp = DIM_WIDTH'(1);
        if (ln_chunks_tmp > DIM_WIDTH'(LN_MAX_CHUNKS))
            ln_chunks_tmp = DIM_WIDTH'(LN_MAX_CHUNKS);

        ln_chunks_eff = CHUNK_CNT_W'(ln_chunks_tmp);
        ln_chunks_m1  = CHUNK_CNT_W'(ln_chunks_tmp - DIM_WIDTH'(1));
        m_dim_m1      = ROW_CNT_W'(m_dim_eff - DIM_WIDTH'(1));
        n_dim_m1      = ROW_CNT_W'(n_dim_eff - DIM_WIDTH'(1));
    end

    always_comb begin
        attn_window_size = (cfg_window_size == 4'd0) ? 4'd1 : cfg_window_size;
        if (cfg_shift_size > attn_window_size)
            attn_shift_size = attn_window_size;
        else
            attn_shift_size = cfg_shift_size;
    end

    always_comb begin
        row_last_region_start = '0;
        col_last_region_start = '0;
        if (m_dim_eff > DIM_WIDTH'(attn_window_size))
            row_last_region_start = m_dim_eff - DIM_WIDTH'(attn_window_size);
        if (n_dim_eff > DIM_WIDTH'(attn_window_size))
            col_last_region_start = n_dim_eff - DIM_WIDTH'(attn_window_size);

        attn_is_last_row_win = (m_dim_eff <= DIM_WIDTH'(attn_window_size))
                            || (DIM_WIDTH'(row_cnt) >= row_last_region_start);
        attn_is_last_col_win = (n_dim_eff <= DIM_WIDTH'(attn_window_size))
                            || (DIM_WIDTH'(sm_wr_row) >= col_last_region_start);
    end

    always_comb begin
        sa_m_size = m_dim_eff;
        sa_k_size = c_dim_eff;
        sa_n_size = c_dim_eff;
        case (state)
            S_QKT_SETUP, S_QKT_RUN: begin
                sa_n_size = n_dim_eff;
            end
            S_SV_SETUP, S_SV_RUN: begin
                sa_k_size = n_dim_eff;
            end
            default: ;
        endcase
    end

    always_comb begin
        ln_chunk_valid = (state == S_LN_FEED) && ln_ready;
        attn_row_valid_in = (state == S_SM_FEED)
                         && (DIM_WIDTH'(row_cnt) < n_dim_eff)
                         && attn_mask_ready;
    end

    // FSM NEXT STATE LOGIC
    always_comb begin
        next_state = state;
        case (state)
            S_IDLE: if (start) next_state = S_BYPASS;
            S_BYPASS: if (row_cnt == m_dim_m1) next_state = S_LN_FEED;
            S_LN_FEED: if (ln_ready && chunk_cnt == ln_chunks_m1) next_state = S_LN_COLLECT;
            S_LN_COLLECT: if (ln_valid_out && out_chunk_cnt == ln_chunks_m1)
                next_state = (row_cnt == m_dim_m1) ? S_PROJ_SETUP : S_LN_FEED;
            S_PROJ_SETUP: next_state = S_PROJ_RUN;
            S_PROJ_RUN: if (sa_res_last) next_state = S_PROJ_COPY;
            S_PROJ_COPY: if (copy_cnt == m_dim_m1)
                next_state = (proj_idx == 2'd2) ? S_QKT_SETUP : S_PROJ_SETUP;
            S_QKT_SETUP: next_state = S_QKT_RUN;
            S_QKT_RUN: if (sa_res_last) next_state = S_SM_SETUP;
            S_SM_SETUP: next_state = S_SM_FEED;
            S_SM_FEED: if (attn_row_valid_out && sm_wr_row == n_dim_m1) next_state = S_SV_SETUP;
            S_SV_SETUP: next_state = S_SV_RUN;
            S_SV_RUN: if (sa_res_last) next_state = S_DONE;
            S_DONE: next_state = S_IDLE;
            default: next_state = S_IDLE;
        endcase
    end

    // FSM SEQUENTIAL
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            done <= 1'b0;
            busy <= 1'b0;
            sa_start_mul <= 1'b0;
            attn_start_mat <= 1'b0;
            row_cnt <= '0;
            chunk_cnt <= '0;
            out_chunk_cnt <= '0;
            proj_idx <= '0;
            copy_cnt <= '0;
            sm_wr_row <= '0;
        end else begin
            sa_start_mul <= 1'b0;
            attn_start_mat <= 1'b0;
            done <= 1'b0;
            state <= next_state;
            case (state)
                S_IDLE: begin
                    busy <= 1'b0;
                    if (start) begin
                        busy <= 1'b1;
                        row_cnt <= '0;
                        chunk_cnt <= '0;
                        out_chunk_cnt <= '0;
                        proj_idx <= '0;
                        copy_cnt <= '0;
                        sm_wr_row <= '0;
                    end
                end
                S_BYPASS: if (row_cnt == m_dim_m1) begin
                    row_cnt <= '0;
                    chunk_cnt <= '0;
                    out_chunk_cnt <= '0;
                end else begin
                    row_cnt <= row_cnt + 1'b1;
                end
                S_LN_FEED: if (ln_ready) begin
                    if (chunk_cnt == ln_chunks_m1) begin
                        chunk_cnt <= '0;
                        out_chunk_cnt <= '0;
                    end else begin
                        chunk_cnt <= chunk_cnt + 1'b1;
                    end
                end
                S_LN_COLLECT: if (ln_valid_out) begin
                    if (out_chunk_cnt == ln_chunks_m1) begin
                        out_chunk_cnt <= '0;
                        chunk_cnt <= '0;
                        if (row_cnt == m_dim_m1) begin
                            row_cnt <= '0;
                            proj_idx <= '0;
                        end else begin
                            row_cnt <= row_cnt + 1'b1;
                        end
                    end else begin
                        out_chunk_cnt <= out_chunk_cnt + 1'b1;
                    end
                end
                S_PROJ_SETUP: sa_start_mul <= 1'b1;
                S_PROJ_RUN: if (sa_res_last) copy_cnt <= '0;
                S_PROJ_COPY: if (copy_cnt == m_dim_m1) begin
                    copy_cnt <= '0;
                    if (proj_idx != 2'd2) proj_idx <= proj_idx + 1'b1;
                end else begin
                    copy_cnt <= copy_cnt + 1'b1;
                end
                S_QKT_SETUP: sa_start_mul <= 1'b1;
                S_QKT_RUN: if (sa_res_last) begin
                    row_cnt <= '0;
                    sm_wr_row <= '0;
                end
                S_SM_SETUP: begin
                    attn_start_mat <= 1'b1;
                    row_cnt <= '0;
                    sm_wr_row <= '0;
                end
                S_SM_FEED: begin
                    if ((DIM_WIDTH'(row_cnt) < n_dim_eff) && attn_mask_ready)
                        row_cnt <= row_cnt + 1'b1;
                    if (attn_row_valid_out) begin
                        if (sm_wr_row != n_dim_m1)
                            sm_wr_row <= sm_wr_row + 1'b1;
                    end
                end
                S_SV_SETUP: sa_start_mul <= 1'b1;
                S_SV_RUN: ;
                S_DONE: begin
                    done <= 1'b1;
                    busy <= 1'b0;
                end
                default: ;
            endcase
        end
    end

    // =====================================================================
    // DATAPATH MUXING & ARITHMETIC
    // =====================================================================

    // Saturate helper
    localparam logic signed [ACC_WIDTH-1:0] SAT_POS_MAX = (1 <<< (DATA_WIDTH - 1)) - 1;
    localparam logic signed [ACC_WIDTH-1:0] SAT_NEG_MIN = -(1 <<< (DATA_WIDTH - 1));
    function automatic logic signed [DATA_WIDTH-1:0] saturate(input logic signed [ACC_WIDTH-1:0] val);
        if (val > SAT_POS_MAX) return SAT_POS_MAX[DATA_WIDTH-1:0];
        else if (val < SAT_NEG_MIN) return SAT_NEG_MIN[DATA_WIDTH-1:0];
        else return val[DATA_WIDTH-1:0];
    endfunction

    // ---- A-port MUX ---- //
    always_comb begin
        for (int r = 0; r < SA_ROW; r++) sa_a_row_data[r] = '0;
        case (state)
            S_PROJ_SETUP, S_PROJ_RUN:
                for (int r = 0; r < SA_ROW; r++)
                    if (DIM_WIDTH'(r) < m_dim_eff) sa_a_row_data[r] = act_col_rd_data[0][r];
            S_QKT_SETUP, S_QKT_RUN:
                for (int r = 0; r < SA_ROW; r++)
                    if (DIM_WIDTH'(r) < m_dim_eff) sa_a_row_data[r] = act_col_rd_data[1][r];
            S_SV_SETUP, S_SV_RUN:
                for (int r = 0; r < SA_ROW; r++)
                    if (DIM_WIDTH'(r) < m_dim_eff) sa_a_row_data[r] = act_col_rd_data[0][r];
            default: ;
        endcase
    end

    // ---- B-port MUX ---- //
    always_comb begin
        for (int c = 0; c < SA_COL; c++) sa_b_col_data[c] = '0;
        case (state)
            S_PROJ_SETUP, S_PROJ_RUN: begin
                for (int c = 0; c < SA_COL; c++) begin
                    if (DIM_WIDTH'(c) < c_dim_eff) begin
                        case (proj_idx)
                            2'd0: sa_b_col_data[c] = wt_rd_data[0][c];
                            2'd1: sa_b_col_data[c] = wt_rd_data[1][c];
                            2'd2: sa_b_col_data[c] = wt_rd_data[2][c];
                            default: sa_b_col_data[c] = '0;
                        endcase
                    end
                end
            end
            S_QKT_SETUP, S_QKT_RUN: begin
                for (int c = 0; c < SA_COL; c++) begin
                    if ((c < SA_ROW) && (DIM_WIDTH'(c) < n_dim_eff))
                        sa_b_col_data[c] = act_col_rd_data[2][c];
                end
            end
            S_SV_SETUP, S_SV_RUN: begin
                for (int c = 0; c < SA_COL; c++) begin
                    if (DIM_WIDTH'(c) < c_dim_eff)
                        sa_b_col_data[c] = act_row_rd_data[3][c];
                end
            end
            default: ;
        endcase
    end

    // ---- Adder + SAOB Write Data ---- //
    always_comb begin
        for (int c = 0; c < SA_COL; c++) saob_wr_data[c] = '0;
        case (state)
            S_BYPASS: begin
                for (int c = 0; c < SA_COL; c++)
                    if (DIM_WIDTH'(c) < c_dim_eff)
                        saob_wr_data[c] = fmib_rd_data[c];
            end
            S_PROJ_RUN: begin
                if (sa_res_valid || sa_res_last)
                    for (int c = 0; c < SA_COL; c++)
                        if (DIM_WIDTH'(c) < c_dim_eff)
                            saob_wr_data[c] = saturate(sa_res_data[c]);
            end
            S_QKT_RUN: begin
                if (sa_res_valid || sa_res_last) begin
                    for (int c = 0; c < SA_COL; c++) begin
                        if ((c < SA_ROW) && (DIM_WIDTH'(c) < n_dim_eff))
                            saob_wr_data[c] = saturate(sa_res_data[c] + ACC_WIDTH'(signed'(bias_rd_data[c])));
                    end
                end
            end
            S_SV_RUN: begin
                if (sa_res_valid || sa_res_last)
                    for (int c = 0; c < SA_COL; c++)
                        if (DIM_WIDTH'(c) < c_dim_eff)
                            saob_wr_data[c] = saturate(sa_res_data[c] + ACC_WIDTH'(signed'(fmib_rd_data[c])));
            end
            default: ;
        endcase
    end

    // ---- LN logic ---- //
    logic signed [DATA_WIDTH-1:0] ln_row_accum [SA_COL];
    always_comb begin
        for (int j = 0; j < LN_CHUNK_SZ; j++) begin
            int idx;
            idx = int'(chunk_cnt) * LN_CHUNK_SZ + j;
            if ((idx < SA_COL) && (DIM_WIDTH'(idx) < c_dim_eff))
                ln_chunk_in[j] = saob_rd_data[idx];
            else
                ln_chunk_in[j] = '0;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int c = 0; c < SA_COL; c++)
                ln_row_accum[c] <= '0;
        end else if (ln_valid_out) begin
            for (int j = 0; j < LN_CHUNK_SZ; j++) begin
                int idx;
                idx = int'(out_chunk_cnt) * LN_CHUNK_SZ + j;
                if ((idx < SA_COL) && (DIM_WIDTH'(idx) < c_dim_eff))
                    ln_row_accum[idx] <= ln_data_out[j];
            end
        end
    end

    // ---- Activations Write Data (act_wr_data) ---- //
    always_comb begin
        for (int s = 0; s < 4; s++)
            for (int c = 0; c < SA_COL; c++)
                act_wr_data[s][c] = '0;

        case (state)
            S_LN_COLLECT: begin
                if (ln_valid_out && (out_chunk_cnt == ln_chunks_m1)) begin
                    int base;
                    base = int'(out_chunk_cnt) * LN_CHUNK_SZ;
                    for (int c = 0; c < SA_COL; c++) begin
                        if (DIM_WIDTH'(c) < c_dim_eff) begin
                            if ((c >= base) && (c < base + LN_CHUNK_SZ))
                                act_wr_data[0][c] = ln_data_out[c - base];
                            else
                                act_wr_data[0][c] = ln_row_accum[c];
                        end
                    end
                end
            end
            S_PROJ_COPY: begin
                case (proj_idx)
                    2'd0: act_wr_data[1] = saob_rd_data;
                    2'd1: act_wr_data[2] = saob_rd_data;
                    2'd2: act_wr_data[3] = saob_rd_data;
                    default: ;
                endcase
            end
            S_SM_FEED: begin
                if (attn_row_valid_out) begin
                    for (int c = 0; c < SA_COL; c++) begin
                        if ((c < SA_ROW) && (DIM_WIDTH'(c) < n_dim_eff))
                            act_wr_data[0][c] = $signed(sm_out_data[c]);
                    end
                end
            end
            default: ;
        endcase
    end

    // ---- Attention / Softmax MUXing ---- //
    always_comb begin
        for (int i = 0; i < SA_ROW; i++) begin
            if ((i < SA_COL) && (DIM_WIDTH'(i) < n_dim_eff))
                attn_data_in[i] = saob_rd_data[i];
            else
                attn_data_in[i] = '0;

            if (DIM_WIDTH'(i) < n_dim_eff) begin
                sm_in_data[i] = attn_data_out[i];
                sm_mask[i]    = ~attn_gating_mask[i];
            end else begin
                sm_in_data[i] = '0;
                sm_mask[i]    = 1'b1;
            end
        end
    end

endmodule
