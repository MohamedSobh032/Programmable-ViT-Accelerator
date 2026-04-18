// ============================================================================
// Processing Core — ViA Attention Datapath + Memories
// ============================================================================
// Contains all compute/datapath/memory logic. Control units are intentionally
// excluded and provided at the via_top level.
// ============================================================================

module processing_core #(
    parameter int SA_ROW       = 49,
    parameter int SA_COL       = 96,
    parameter int DATA_WIDTH   = 8,
    parameter int ACC_WIDTH    = 32,
    parameter int DIM_WIDTH    = 16,
    parameter int LN_CHUNK_SZ  = 16,
    parameter int ROW_CNT_W    = (SA_ROW <= 1) ? 1 : $clog2(SA_ROW),
    parameter int COL_CNT_W    = (SA_COL <= 1) ? 1 : $clog2(SA_COL),
    parameter int WT_BANKS     = 3,
    parameter int ACT_BANKS    = 4,
    parameter int WT_DEPTH     = WT_BANKS * SA_COL,
    parameter int ACT_DEPTH    = ACT_BANKS * SA_ROW,
    parameter int WT_ADDR_W    = $clog2(WT_DEPTH),
    parameter int ACT_ADDR_W   = $clog2(ACT_DEPTH),
    parameter int LN_MAX_CHUNKS  = (SA_COL + LN_CHUNK_SZ - 1) / LN_CHUNK_SZ,
    parameter int LN_CHUNK_CNT_W = (LN_MAX_CHUNKS <= 1) ? 1 : $clog2(LN_MAX_CHUNKS)
) (
    input  logic                             clk,
    input  logic                             rst_n,
    input  logic                             run_start,

    // Runtime configuration (from control register file)
    input  logic [DIM_WIDTH-1:0]             cfg_c_dim,

    // ==== External pre-load/config ports ====
    input  logic                             fmib_wr_en,
    input  logic signed [DATA_WIDTH-1:0]     fmib_wr_data [SA_COL],

    input  logic                             wt_wr_en,
    input  logic signed [DATA_WIDTH-1:0]     wt_wr_data [SA_COL],

    input  logic                             bias_wr_en,
    input  logic signed [DATA_WIDTH-1:0]     bias_wr_data [SA_ROW],

    input  logic                             ln_cfg_wen,
    input  logic [9:0]                       ln_cfg_addr,
    input  logic signed [DATA_WIDTH-1:0]     ln_cfg_gamma [LN_CHUNK_SZ],
    input  logic signed [DATA_WIDTH-1:0]     ln_cfg_beta  [LN_CHUNK_SZ],

    // ==== AGU-owned addressing/enables ====
    input  logic [ROW_CNT_W-1:0]             fmib_wr_addr,
    input  logic [WT_ADDR_W-1:0]             wt_wr_addr,
    input  logic [ROW_CNT_W-1:0]             bias_wr_addr,

    input  logic [ROW_CNT_W-1:0]             fmib_rd_addr,
    input  logic                             fmib_rd_en,
    input  logic [WT_ADDR_W-1:0]             wt_rd_addr,
    input  logic                             wt_rd_en,
    input  logic [ROW_CNT_W-1:0]             bias_rd_addr,
    input  logic                             bias_rd_en,

    input  logic [ROW_CNT_W-1:0]             saob_wr_addr,
    input  logic                             saob_wr_en,
    input  logic [ROW_CNT_W-1:0]             saob_rd_addr,
    input  logic                             saob_rd_en,

    input  logic [ACT_ADDR_W-1:0]            act_wr_addr,
    input  logic                             act_wr_en,
    input  logic [ACT_ADDR_W-1:0]            act_rd_addr,
    input  logic                             act_rd_en,
    input  logic [COL_CNT_W-1:0]             act_col_rd_addr,
    input  logic                             act_col_rd_en,

    // ==== Controller -> Processing Core ====
    input  logic                             ctrl_sa_start,
    input  logic [DIM_WIDTH-1:0]             ctrl_sa_m,
    input  logic [DIM_WIDTH-1:0]             ctrl_sa_n,
    input  logic [DIM_WIDTH-1:0]             ctrl_sa_k,

    input  logic                             ctrl_ln_chunk_valid,
    input  logic                             ctrl_attn_start_mat,
    input  logic                             ctrl_attn_row_valid_in,
    input  logic [3:0]                       ctrl_attn_window_size,
    input  logic [3:0]                       ctrl_attn_shift_size,
    input  logic                             ctrl_attn_is_last_row_win,
    input  logic                             ctrl_attn_is_last_col_win,

    input  logic signed [DATA_WIDTH-1:0]     sa_a_row_data [SA_ROW],
    input  logic signed [DATA_WIDTH-1:0]     sa_b_col_data [SA_COL],
    input  logic signed [DATA_WIDTH-1:0]     saob_wr_data [SA_COL],
    input  logic signed [DATA_WIDTH-1:0]     act_wr_data [4][SA_COL],
    input  logic signed [DATA_WIDTH-1:0]     ln_chunk_in [LN_CHUNK_SZ],
    input  logic signed [DATA_WIDTH-1:0]     attn_data_in [SA_ROW],
    input  logic signed [DATA_WIDTH-1:0]     sm_in_data [SA_ROW],
    input  logic                             sm_mask [SA_ROW],

    // ==== Processing Core -> Controller/AGU status ====
    output logic                             sa_busy,
    output logic                             sa_res_valid,
    output logic                             sa_res_last,
    output logic                             ln_ready,
    output logic                             ln_valid_out,
    output logic                             attn_mask_ready,
    output logic                             attn_row_valid_out,

    // SA-generated request coordinates (to AGU)
    output logic [DIM_WIDTH-1:0]             sa_a_row_addr,
    output logic [DIM_WIDTH-1:0]             sa_a_col_addr,
    output logic [DIM_WIDTH-1:0]             sa_b_row_addr,
    output logic [DIM_WIDTH-1:0]             sa_b_col_addr,
    output logic [DIM_WIDTH-1:0]             sa_res_row_addr,
    output logic [DIM_WIDTH-1:0]             sa_res_col_addr,

    // ==== Processing Core -> Controller data ====
    output logic signed [DATA_WIDTH-1:0]     fmib_rd_data [SA_COL],
    output logic signed [DATA_WIDTH-1:0]     wt_rd_data [3][SA_COL],
    output logic signed [DATA_WIDTH-1:0]     bias_rd_data [SA_ROW],
    output logic signed [DATA_WIDTH-1:0]     saob_rd_data [SA_COL],
    output logic signed [DATA_WIDTH-1:0]     act_row_rd_data [4][SA_COL],
    output logic signed [DATA_WIDTH-1:0]     act_col_rd_data [3][SA_ROW],
    output logic signed [ACC_WIDTH-1:0]      sa_res_data [SA_COL],
    output logic signed [DATA_WIDTH-1:0]     ln_data_out [LN_CHUNK_SZ],
    output logic signed [DATA_WIDTH-1:0]     attn_data_out [SA_ROW],
    output logic [DATA_WIDTH-1:0]            sm_out_data [SA_ROW],
    output logic [SA_ROW-1:0]                attn_gating_mask,

    // ==== Top-level result readout ====
    output logic signed [DATA_WIDTH-1:0]     result_rd_data [SA_COL]
);

    logic                                     sa_a_rd_en;
    logic                                     sa_b_rd_en;

    logic signed [DATA_WIDTH-1:0]             wt_unified_rd_data [SA_COL];
    logic signed [DATA_WIDTH-1:0]             act_row_unified_rd_data [SA_COL];
    logic signed [DATA_WIDTH-1:0]             act_col_unified_rd_data [ACT_DEPTH];
    logic signed [DATA_WIDTH-1:0]             act_unified_wr_data [SA_COL];

    logic [DIM_WIDTH-1:0]                     c_dim_eff;
    logic [LN_CHUNK_CNT_W-1:0]                ln_num_chunks;
    logic [15:0]                              ln_recip_c;

    // Runtime config helpers
    always_comb begin
        c_dim_eff = cfg_c_dim;
        if (c_dim_eff == '0 || c_dim_eff > DIM_WIDTH'(SA_COL))
            c_dim_eff = DIM_WIDTH'(SA_COL);

        ln_num_chunks = LN_CHUNK_CNT_W'((c_dim_eff + DIM_WIDTH'(LN_CHUNK_SZ - 1)) / DIM_WIDTH'(LN_CHUNK_SZ));
        if (ln_num_chunks == '0)
            ln_num_chunks = LN_CHUNK_CNT_W'(1);

        ln_recip_c = 16'(65536 / c_dim_eff);
    end

    // Map unified weight readback into logical Q/K/V lanes expected by controller.
    always_comb begin
        for (int w = 0; w < 3; w++)
            for (int c = 0; c < SA_COL; c++)
                wt_rd_data[w][c] = '0;

        if (wt_rd_en) begin
            if (wt_rd_addr < WT_ADDR_W'(SA_COL))
                wt_rd_data[0] = wt_unified_rd_data;
            else if (wt_rd_addr < WT_ADDR_W'(2 * SA_COL))
                wt_rd_data[1] = wt_unified_rd_data;
            else
                wt_rd_data[2] = wt_unified_rd_data;
        end
    end

    // Map unified activation writes/reads into logical slots [0..3].
    always_comb begin
        for (int c = 0; c < SA_COL; c++)
            act_unified_wr_data[c] = '0;

        if (act_wr_addr < ACT_ADDR_W'(SA_ROW))
            act_unified_wr_data = act_wr_data[0];
        else if (act_wr_addr < ACT_ADDR_W'(2 * SA_ROW))
            act_unified_wr_data = act_wr_data[1];
        else if (act_wr_addr < ACT_ADDR_W'(3 * SA_ROW))
            act_unified_wr_data = act_wr_data[2];
        else
            act_unified_wr_data = act_wr_data[3];
    end

    always_comb begin
        for (int s = 0; s < 4; s++)
            for (int c = 0; c < SA_COL; c++)
                act_row_rd_data[s][c] = '0;

        if (act_rd_en) begin
            if (act_rd_addr < ACT_ADDR_W'(SA_ROW))
                act_row_rd_data[0] = act_row_unified_rd_data;
            else if (act_rd_addr < ACT_ADDR_W'(2 * SA_ROW))
                act_row_rd_data[1] = act_row_unified_rd_data;
            else if (act_rd_addr < ACT_ADDR_W'(3 * SA_ROW))
                act_row_rd_data[2] = act_row_unified_rd_data;
            else
                act_row_rd_data[3] = act_row_unified_rd_data;
        end

        for (int s = 0; s < 3; s++)
            for (int r = 0; r < SA_ROW; r++)
                act_col_rd_data[s][r] = act_col_unified_rd_data[s * SA_ROW + r];
    end

    assign result_rd_data = saob_rd_data;

    // ---- Systolic Array ----
    systolic_array_driver #(
        .ROW(SA_ROW), .COL(SA_COL), .DATA_WIDTH(DATA_WIDTH), .ACC_WIDTH(ACC_WIDTH), .DIM_WIDTH(DIM_WIDTH)
    ) u_sa_driver (
        .clk(clk), .rst_n(rst_n),
        .start_mul(ctrl_sa_start),
        .M_size(ctrl_sa_m), .N_size(ctrl_sa_n), .K_size(ctrl_sa_k),
        .a_row_addr(sa_a_row_addr), .a_col_addr(sa_a_col_addr), .a_rd_en(sa_a_rd_en), .a_row_data(sa_a_row_data),
        .b_row_addr(sa_b_row_addr), .b_col_addr(sa_b_col_addr), .b_rd_en(sa_b_rd_en), .b_col_data(sa_b_col_data),
        .res_row_addr(sa_res_row_addr), .res_col_addr(sa_res_col_addr), .res_data(sa_res_data),
        .res_valid(sa_res_valid), .res_last(sa_res_last), .busy(sa_busy)
    );

    // ---- LayerNorm ----
    layer_norm #(
        .DATA_W(DATA_WIDTH), .CHUNK_SIZE(LN_CHUNK_SZ), .MAX_CHUNKS(LN_MAX_CHUNKS), .PARAM_DEPTH(1024)
    ) u_layer_norm (
        .clk(clk), .rst_n(rst_n),
        .num_chunks(ln_num_chunks), .recip_c(ln_recip_c), .param_base_addr(10'd0),
        .chunk_valid(ctrl_ln_chunk_valid), .ready(ln_ready), .chunk_in(ln_chunk_in),
        .valid_out(ln_valid_out), .data_out(ln_data_out),
        .cfg_wen(ln_cfg_wen), .cfg_addr(ln_cfg_addr), .cfg_gamma(ln_cfg_gamma), .cfg_beta(ln_cfg_beta)
    );

    // ---- Attention Mask ----
    attention_mask #(
        .VECTOR_SIZE(SA_ROW), .DATA_WIDTH(DATA_WIDTH), .MIN_VAL({1'b1, {(DATA_WIDTH-1){1'b0}}})
    ) u_attn_mask (
        .clk(clk), .rst_n(rst_n), .config_valid(run_start),
        .window_size_M(ctrl_attn_window_size), .shift_size_s(ctrl_attn_shift_size),
        .mask_unit_ready(attn_mask_ready), .start_mat(ctrl_attn_start_mat),
        .is_last_row_win(ctrl_attn_is_last_row_win), .is_last_col_win(ctrl_attn_is_last_col_win),
        .row_valid_in(ctrl_attn_row_valid_in), .data_in(attn_data_in), .data_out(attn_data_out),
        .gating_mask(attn_gating_mask), .row_valid_out(attn_row_valid_out)
    );

    // ---- Softmax ----
    softmax_top #(
        .VECTOR_DIM(SA_ROW), .DATA_WIDTH(DATA_WIDTH)
    ) u_softmax (
        .in_data(sm_in_data), .mask(sm_mask), .out_data(sm_out_data)
    );

    // ---- FMIB ----
    bram_dp #(
        .DEPTH(SA_ROW), .WIDTH_ELEMENTS(SA_COL), .DATA_WIDTH(DATA_WIDTH), .HAS_COL_RD(0)
    ) u_fmib (
        .clk(clk),
        .a_wr_en(1'b0), .a_addr(fmib_rd_addr), .a_wr_data('{default: '0}), .a_rd_data(fmib_rd_data),
        .b_wr_en(fmib_wr_en), .b_addr(fmib_wr_addr), .b_wr_data(fmib_wr_data), .b_rd_data(),
        .col_rd_addr('0), .col_rd_data()
    );

    // ---- Unified Weights Buffer (Q/K/V in one space) ----
    bram_dp #(
        .DEPTH(WT_DEPTH), .WIDTH_ELEMENTS(SA_COL), .DATA_WIDTH(DATA_WIDTH), .HAS_COL_RD(0)
    ) u_wt (
        .clk(clk),
        .a_wr_en(1'b0), .a_addr(wt_rd_addr), .a_wr_data('{default: '0}), .a_rd_data(wt_unified_rd_data),
        .b_wr_en(wt_wr_en), .b_addr(wt_wr_addr), .b_wr_data(wt_wr_data), .b_rd_data(),
        .col_rd_addr('0), .col_rd_data()
    );

    // ---- Position Bias ----
    bram_dp #(
        .DEPTH(SA_ROW), .WIDTH_ELEMENTS(SA_ROW), .DATA_WIDTH(DATA_WIDTH), .HAS_COL_RD(0)
    ) u_bias (
        .clk(clk),
        .a_wr_en(1'b0), .a_addr(bias_rd_addr), .a_wr_data('{default: '0}), .a_rd_data(bias_rd_data),
        .b_wr_en(bias_wr_en), .b_addr(bias_wr_addr), .b_wr_data(bias_wr_data), .b_rd_data(),
        .col_rd_addr('0), .col_rd_data()
    );

    // ---- SA Output Buffer ----
    bram_dp #(
        .DEPTH(SA_ROW), .WIDTH_ELEMENTS(SA_COL), .DATA_WIDTH(DATA_WIDTH), .HAS_COL_RD(0)
    ) u_sa_out_buf (
        .clk(clk),
        .a_wr_en(saob_wr_en), .a_addr(saob_wr_addr), .a_wr_data(saob_wr_data), .a_rd_data(),
        .b_wr_en(1'b0), .b_addr(saob_rd_addr), .b_wr_data('{default: '0}), .b_rd_data(saob_rd_data),
        .col_rd_addr('0), .col_rd_data()
    );

    // ---- Unified Activations Buffer (slots 0..3 stacked by row offset) ----
    bram_dp #(
        .DEPTH(ACT_DEPTH), .WIDTH_ELEMENTS(SA_COL), .DATA_WIDTH(DATA_WIDTH), .HAS_COL_RD(1)
    ) u_act (
        .clk(clk),
        .a_wr_en(act_wr_en), .a_addr(act_wr_addr), .a_wr_data(act_unified_wr_data), .a_rd_data(),
        .b_wr_en(1'b0), .b_addr(act_rd_addr), .b_wr_data('{default: '0}), .b_rd_data(act_row_unified_rd_data),
        .col_rd_addr(act_col_rd_en ? act_col_rd_addr : '0), .col_rd_data(act_col_unified_rd_data)
    );

    logic unused_read_enables;
    always_comb begin
        unused_read_enables = fmib_rd_en ^ bias_rd_en ^ saob_rd_en;
    end

endmodule
