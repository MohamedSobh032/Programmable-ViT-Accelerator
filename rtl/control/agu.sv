// ============================================================================
// Address Generation Unit (AGU)
// ============================================================================
// Orchestrates all internal memory addressing. External row/col memory indices
// are removed; pointers are generated here from controller state and runtime RF.
// ============================================================================

module agu #(
    parameter int SA_ROW        = 49,
    parameter int SA_COL        = 96,
    parameter int LN_CHUNK_SZ   = 16,
    parameter int DIM_WIDTH     = 16,
    parameter int WT_BANKS      = 3,
    parameter int ACT_BANKS     = 4,
    parameter int ROW_CNT_W     = (SA_ROW <= 1) ? 1 : $clog2(SA_ROW),
    parameter int COL_CNT_W     = (SA_COL <= 1) ? 1 : $clog2(SA_COL),
    parameter int LN_MAX_CHUNKS = (SA_COL + LN_CHUNK_SZ - 1) / LN_CHUNK_SZ,
    parameter int CHUNK_CNT_W   = (LN_MAX_CHUNKS <= 1) ? 1 : $clog2(LN_MAX_CHUNKS),
    parameter int WT_ADDR_W     = $clog2(WT_BANKS * SA_COL),
    parameter int ACT_ADDR_W    = $clog2(ACT_BANKS * SA_ROW)
) (
    input logic                             clk,
    input logic                             rst_n,
    input logic                             run_start,

    // Runtime configuration
    input logic [DIM_WIDTH-1:0]            cfg_m_dim,
    input logic [DIM_WIDTH-1:0]            cfg_c_dim,
    input logic [DIM_WIDTH-1:0]            cfg_n_dim,

    // Status inputs from controller
    input logic [3:0]                      ctrl_state,
    input logic [ROW_CNT_W-1:0]            ctrl_row_cnt,
    input logic [CHUNK_CNT_W-1:0]          ctrl_out_chunk_cnt,
    input logic [1:0]                      ctrl_proj_idx,
    input logic [ROW_CNT_W-1:0]            ctrl_copy_cnt,
    input logic [ROW_CNT_W-1:0]            ctrl_sm_wr_row,

    // Internal preload / result controls
    input logic                            fmib_wr_en_i,
    input logic                            wt_wr_en_i,
    input logic [1:0]                      wt_wr_sel_i,
    input logic                            bias_wr_en_i,
    input logic                            result_rd_next,

    // Status inputs from PUs
    input logic                            sa_res_valid,
    input logic                            sa_res_last,
    input logic                            ln_valid_out,
    input logic                            attn_row_valid_out,

    // SA driver request coordinates
    input logic [DIM_WIDTH-1:0]            sa_a_row_addr,
    input logic [DIM_WIDTH-1:0]            sa_a_col_addr,
    input logic [DIM_WIDTH-1:0]            sa_b_row_addr,
    input logic [DIM_WIDTH-1:0]            sa_b_col_addr,
    input logic [DIM_WIDTH-1:0]            sa_res_row_addr,
    input logic [DIM_WIDTH-1:0]            sa_res_col_addr,

    // Preload/result pointers (AGU-owned)
    output logic [ROW_CNT_W-1:0]           fmib_wr_addr,
    output logic [WT_ADDR_W-1:0]           wt_wr_addr,
    output logic [ROW_CNT_W-1:0]           bias_wr_addr,
    output logic [ROW_CNT_W-1:0]           result_rd_addr,

    // FMIB
    output logic [ROW_CNT_W-1:0]           fmib_rd_addr,
    output logic                           fmib_rd_en,

    // Unified weights
    output logic [WT_ADDR_W-1:0]           wt_rd_addr,
    output logic                           wt_rd_en,

    // Bias
    output logic [ROW_CNT_W-1:0]           bias_rd_addr,
    output logic                           bias_rd_en,

    // SA output buffer
    output logic [ROW_CNT_W-1:0]           saob_wr_addr,
    output logic                           saob_wr_en,
    output logic [ROW_CNT_W-1:0]           saob_rd_addr,
    output logic                           saob_rd_en,

    // Unified activations
    output logic [ACT_ADDR_W-1:0]          act_wr_addr,
    output logic                           act_wr_en,
    output logic [ACT_ADDR_W-1:0]          act_rd_addr,
    output logic                           act_rd_en,
    output logic [COL_CNT_W-1:0]           act_col_rd_addr,
    output logic                           act_col_rd_en
);

    // Local state encoding mirrors controller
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

    logic [DIM_WIDTH-1:0] m_dim_eff;
    logic [DIM_WIDTH-1:0] c_dim_eff;
    logic [DIM_WIDTH-1:0] n_dim_eff;
    logic [DIM_WIDTH-1:0] ln_chunks_tmp;
    logic [ROW_CNT_W-1:0] m_dim_m1;
    logic [ROW_CNT_W-1:0] n_dim_m1;
    logic [COL_CNT_W-1:0] c_dim_m1;
    logic [CHUNK_CNT_W-1:0] ln_chunks_m1;

    always_comb begin
        m_dim_eff = cfg_m_dim;
        if (m_dim_eff == '0 || m_dim_eff > DIM_WIDTH'(SA_ROW))
            m_dim_eff = DIM_WIDTH'(SA_ROW);

        c_dim_eff = cfg_c_dim;
        if (c_dim_eff == '0 || c_dim_eff > DIM_WIDTH'(SA_COL))
            c_dim_eff = DIM_WIDTH'(SA_COL);

        n_dim_eff = cfg_n_dim;
        if (n_dim_eff == '0 || n_dim_eff > DIM_WIDTH'(SA_ROW))
            n_dim_eff = DIM_WIDTH'(SA_ROW);

        ln_chunks_tmp = (c_dim_eff + DIM_WIDTH'(LN_CHUNK_SZ - 1)) / DIM_WIDTH'(LN_CHUNK_SZ);
        if (ln_chunks_tmp == '0)
            ln_chunks_tmp = DIM_WIDTH'(1);
        if (ln_chunks_tmp > DIM_WIDTH'(LN_MAX_CHUNKS))
            ln_chunks_tmp = DIM_WIDTH'(LN_MAX_CHUNKS);

        m_dim_m1    = ROW_CNT_W'(m_dim_eff - DIM_WIDTH'(1));
        n_dim_m1    = ROW_CNT_W'(n_dim_eff - DIM_WIDTH'(1));
        c_dim_m1    = COL_CNT_W'(c_dim_eff - DIM_WIDTH'(1));
        ln_chunks_m1 = CHUNK_CNT_W'(ln_chunks_tmp - DIM_WIDTH'(1));
    end

    // ------------------------------------------------------------------
    // Internal preload/result pointers
    // ------------------------------------------------------------------
    logic [ROW_CNT_W-1:0] fmib_wr_ptr;
    logic [ROW_CNT_W-1:0] bias_wr_ptr;
    logic [ROW_CNT_W-1:0] result_rd_ptr;
    logic [COL_CNT_W-1:0] wt_wr_row_ptr [WT_BANKS];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            fmib_wr_ptr <= '0;
            bias_wr_ptr <= '0;
            result_rd_ptr <= '0;
            for (int i = 0; i < WT_BANKS; i++)
                wt_wr_row_ptr[i] <= '0;
        end else begin
            if (fmib_wr_en_i) begin
                if (fmib_wr_ptr == m_dim_m1)
                    fmib_wr_ptr <= '0;
                else
                    fmib_wr_ptr <= fmib_wr_ptr + 1'b1;
            end

            if (bias_wr_en_i) begin
                if (bias_wr_ptr == n_dim_m1)
                    bias_wr_ptr <= '0;
                else
                    bias_wr_ptr <= bias_wr_ptr + 1'b1;
            end

            if (wt_wr_en_i) begin
                unique case (wt_wr_sel_i)
                    2'd0: wt_wr_row_ptr[0] <= (wt_wr_row_ptr[0] == c_dim_m1) ? '0 : (wt_wr_row_ptr[0] + 1'b1);
                    2'd1: wt_wr_row_ptr[1] <= (wt_wr_row_ptr[1] == c_dim_m1) ? '0 : (wt_wr_row_ptr[1] + 1'b1);
                    2'd2: wt_wr_row_ptr[2] <= (wt_wr_row_ptr[2] == c_dim_m1) ? '0 : (wt_wr_row_ptr[2] + 1'b1);
                    default: ;
                endcase
            end

            if (run_start) begin
                result_rd_ptr <= '0;
            end else if (result_rd_next) begin
                if (result_rd_ptr == m_dim_m1)
                    result_rd_ptr <= '0;
                else
                    result_rd_ptr <= result_rd_ptr + 1'b1;
            end
        end
    end

    always_comb begin
        fmib_wr_addr  = fmib_wr_ptr;
        bias_wr_addr  = bias_wr_ptr;
        result_rd_addr = result_rd_ptr;

        unique case (wt_wr_sel_i)
            2'd0: wt_wr_addr = WT_ADDR_W'(wt_wr_row_ptr[0]);
            2'd1: wt_wr_addr = WT_ADDR_W'(SA_COL + wt_wr_row_ptr[1]);
            2'd2: wt_wr_addr = WT_ADDR_W'((2 * SA_COL) + wt_wr_row_ptr[2]);
            default: wt_wr_addr = WT_ADDR_W'(wt_wr_row_ptr[0]);
        endcase
    end

    // ------------------------------------------------------------------
    // FMIB logic
    // ------------------------------------------------------------------
    always_comb begin
        fmib_rd_addr = ctrl_row_cnt;
        fmib_rd_en = 1'b0;

        if (ctrl_state == S_BYPASS) begin
            fmib_rd_addr = ctrl_row_cnt;
            fmib_rd_en = 1'b1;
        end else if (ctrl_state == S_SV_RUN) begin
            fmib_rd_addr = ROW_CNT_W'(sa_res_row_addr);
            fmib_rd_en = 1'b1;
        end
    end

    // ------------------------------------------------------------------
    // Unified weights logic
    // ------------------------------------------------------------------
    always_comb begin
        wt_rd_en = 1'b0;
        wt_rd_addr = '0;

        if (ctrl_state == S_PROJ_SETUP || ctrl_state == S_PROJ_RUN) begin
            wt_rd_en = 1'b1;
            unique case (ctrl_proj_idx)
                2'd0: wt_rd_addr = WT_ADDR_W'(sa_b_row_addr);
                2'd1: wt_rd_addr = WT_ADDR_W'(SA_COL + COL_CNT_W'(sa_b_row_addr));
                2'd2: wt_rd_addr = WT_ADDR_W'((2 * SA_COL) + COL_CNT_W'(sa_b_row_addr));
                default: wt_rd_addr = WT_ADDR_W'(sa_b_row_addr);
            endcase
        end
    end

    // ------------------------------------------------------------------
    // Bias logic
    // ------------------------------------------------------------------
    always_comb begin
        bias_rd_addr = ROW_CNT_W'(sa_res_row_addr);
        bias_rd_en   = (ctrl_state == S_QKT_RUN);
    end

    // ------------------------------------------------------------------
    // SA Output Buffer logic
    // ------------------------------------------------------------------
    always_comb begin
        saob_wr_en   = 1'b0;
        saob_wr_addr = '0;

        saob_rd_addr = result_rd_ptr;
        saob_rd_en   = 1'b1;

        case (ctrl_state)
            S_BYPASS: begin
                saob_wr_en   = 1'b1;
                saob_wr_addr = ctrl_row_cnt;
            end
            S_PROJ_RUN, S_QKT_RUN, S_SV_RUN: begin
                if (sa_res_valid || sa_res_last) begin
                    saob_wr_en   = 1'b1;
                    saob_wr_addr = ROW_CNT_W'(sa_res_row_addr);
                end
            end
            default: ;
        endcase

        case (ctrl_state)
            S_LN_FEED, S_LN_COLLECT, S_SM_FEED: begin
                saob_rd_addr = ctrl_row_cnt;
                saob_rd_en   = 1'b1;
            end
            S_PROJ_COPY: begin
                saob_rd_addr = ctrl_copy_cnt;
                saob_rd_en   = 1'b1;
            end
            S_DONE, S_IDLE: begin
                saob_rd_addr = result_rd_ptr;
                saob_rd_en   = 1'b1;
            end
            default: ;
        endcase
    end

    // ------------------------------------------------------------------
    // Unified Activations Buffer logic
    // ------------------------------------------------------------------
    always_comb begin
        act_wr_addr = '0;
        act_wr_en   = 1'b0;

        act_rd_addr = '0;
        act_rd_en   = 1'b0;

        act_col_rd_addr = COL_CNT_W'(sa_a_col_addr);
        act_col_rd_en   = 1'b0;

        // Compute reads
        case (ctrl_state)
            S_PROJ_SETUP, S_PROJ_RUN: begin
                // A = act slot 0 (normalized X), col read
                act_col_rd_en = 1'b1;
            end
            S_QKT_SETUP, S_QKT_RUN: begin
                // A = act slot 1 (Q), B = act slot 2 (K) using same col index
                act_col_rd_en = 1'b1;
            end
            S_SV_SETUP, S_SV_RUN: begin
                // A = act slot 0 (scores) via col read
                // B = act slot 3 (V) via row read
                act_col_rd_en = 1'b1;
                act_rd_en     = 1'b1;
                act_rd_addr   = ACT_ADDR_W'((3 * SA_ROW) + ROW_CNT_W'(sa_b_row_addr));
            end
            default: ;
        endcase

        // Writes
        case (ctrl_state)
            S_LN_COLLECT: begin
                if (ln_valid_out && (ctrl_out_chunk_cnt == ln_chunks_m1)) begin
                    act_wr_en   = 1'b1;
                    act_wr_addr = ACT_ADDR_W'(ctrl_row_cnt);
                end
            end
            S_PROJ_COPY: begin
                act_wr_en = 1'b1;
                case (ctrl_proj_idx)
                    2'd0: act_wr_addr = ACT_ADDR_W'(SA_ROW + ctrl_copy_cnt);
                    2'd1: act_wr_addr = ACT_ADDR_W'((2 * SA_ROW) + ctrl_copy_cnt);
                    2'd2: act_wr_addr = ACT_ADDR_W'((3 * SA_ROW) + ctrl_copy_cnt);
                    default: act_wr_addr = ACT_ADDR_W'(SA_ROW + ctrl_copy_cnt);
                endcase
            end
            S_SM_FEED: begin
                if (attn_row_valid_out) begin
                    act_wr_en   = 1'b1;
                    act_wr_addr = ACT_ADDR_W'(ctrl_sm_wr_row);
                end
            end
            default: ;
        endcase
    end

endmodule
