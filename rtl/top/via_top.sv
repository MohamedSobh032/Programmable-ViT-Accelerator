// ============================================================================
// ViA Top — Control Shell + Processing Core Integration
// ============================================================================
// This top-level hosts control units and connects them to processing_core.
// ============================================================================

module via_top #(
    parameter int SA_ROW      = 49,
    parameter int SA_COL      = 96,
    parameter int DATA_WIDTH  = 8,
    parameter int ACC_WIDTH   = 32,
    parameter int DIM_WIDTH   = 16,
    parameter int LN_CHUNK_SZ = 16
) (
    input  logic                             clk,
    input  logic                             rst_n,

    // ==== Start / Done ====
    input  logic                             start,
    output logic                             done,
    output logic                             busy,

    // ==== Runtime control register programming ====
    input  logic                             ctrl_cfg_wen,
    input  logic [7:0]                       ctrl_cfg_addr,
    input  logic [31:0]                      ctrl_cfg_wdata,

    // ==== FMIB pre-load ====
    input  logic                             fmib_wr_en,
    input  logic signed [DATA_WIDTH-1:0]     fmib_wr_data [SA_COL],

    // ==== Weights pre-load ====
    input  logic                             wt_wr_en,
    input  logic [1:0]                       wt_wr_sel,
    input  logic signed [DATA_WIDTH-1:0]     wt_wr_data [SA_COL],

    // ==== Position Bias pre-load ====
    input  logic                             bias_wr_en,
    input  logic signed [DATA_WIDTH-1:0]     bias_wr_data [SA_ROW],

    // ==== LayerNorm parameter pre-load (loaded via weight DMA + dma_ln_dest) ====
    input  logic                                                              ln_param_wr_en,
    input  logic [$clog2((SA_COL + LN_CHUNK_SZ - 1)/LN_CHUNK_SZ)-1:0]         ln_param_wr_addr,
    input  logic [2*LN_CHUNK_SZ*DATA_WIDTH-1:0]                               ln_param_wr_data,

    // ==== Result readout (AGU-sequenced pointer) ====
    input  logic                             result_rd_next,
    output logic signed [DATA_WIDTH-1:0]     result_rd_data [SA_COL]
);

    localparam int ROW_CNT_W      = (SA_ROW <= 1) ? 1 : $clog2(SA_ROW);
    localparam int COL_CNT_W      = (SA_COL <= 1) ? 1 : $clog2(SA_COL);
    localparam int LN_MAX_CHUNKS  = (SA_COL + LN_CHUNK_SZ - 1) / LN_CHUNK_SZ;
    localparam int LN_CHUNK_CNT_W = (LN_MAX_CHUNKS <= 1) ? 1 : $clog2(LN_MAX_CHUNKS);

    localparam int WT_BANKS   = 3;
    localparam int ACT_BANKS  = 4;
    localparam int WT_DEPTH   = WT_BANKS * SA_COL;
    localparam int ACT_DEPTH  = ACT_BANKS * SA_ROW;
    localparam int WT_ADDR_W  = $clog2(WT_DEPTH);
    localparam int ACT_ADDR_W = $clog2(ACT_DEPTH);

    // Runtime configuration registers
    logic [DIM_WIDTH-1:0] cfg_m_dim;
    logic [DIM_WIDTH-1:0] cfg_c_dim;
    logic [DIM_WIDTH-1:0] cfg_n_dim;
    logic [3:0]           cfg_window_size;
    logic [3:0]           cfg_shift_size;

    // Controller <-> AGU signals
    logic [3:0]                   ctrl_state;
    logic [ROW_CNT_W-1:0]         ctrl_row_cnt;
    logic [LN_CHUNK_CNT_W-1:0]    ctrl_chunk_cnt;
    logic [LN_CHUNK_CNT_W-1:0]    ctrl_out_chunk_cnt;
    logic [1:0]                   ctrl_proj_idx;
    logic [ROW_CNT_W-1:0]         ctrl_copy_cnt;
    logic [ROW_CNT_W-1:0]         ctrl_sm_wr_row;

    // Controller -> processing_core controls
    logic                         ctrl_sa_start;
    logic [DIM_WIDTH-1:0]         ctrl_sa_m;
    logic [DIM_WIDTH-1:0]         ctrl_sa_n;
    logic [DIM_WIDTH-1:0]         ctrl_sa_k;
    logic                         ctrl_ln_chunk_valid;
    logic                         ctrl_attn_start_mat;
    logic                         ctrl_attn_row_valid_in;
    logic [3:0]                   ctrl_attn_window_size;
    logic [3:0]                   ctrl_attn_shift_size;
    logic                         ctrl_attn_is_last_row_win;
    logic                         ctrl_attn_is_last_col_win;

    // Processing core status
    logic                         sa_busy;
    logic                         sa_res_valid;
    logic                         sa_res_last;
    logic                         ln_ready;
    logic                         ln_valid_out;
    logic                         attn_mask_ready;
    logic                         attn_row_valid_out;

    // SA request coordinates from processing core -> AGU
    logic [DIM_WIDTH-1:0]         sa_a_row_addr;
    logic [DIM_WIDTH-1:0]         sa_a_col_addr;
    logic [DIM_WIDTH-1:0]         sa_b_row_addr;
    logic [DIM_WIDTH-1:0]         sa_b_col_addr;
    logic [DIM_WIDTH-1:0]         sa_res_row_addr;
    logic [DIM_WIDTH-1:0]         sa_res_col_addr;

    // AGU -> processing_core memory routing
    logic [ROW_CNT_W-1:0]         fmib_wr_addr;
    logic [WT_ADDR_W-1:0]         wt_wr_addr;
    logic [ROW_CNT_W-1:0]         bias_wr_addr;

    logic [ROW_CNT_W-1:0]         fmib_rd_addr;
    logic                         fmib_rd_en;
    logic [WT_ADDR_W-1:0]         wt_rd_addr;
    logic                         wt_rd_en;
    logic [ROW_CNT_W-1:0]         bias_rd_addr;
    logic                         bias_rd_en;

    logic [ROW_CNT_W-1:0]         saob_wr_addr;
    logic                         saob_wr_en;
    logic [ROW_CNT_W-1:0]         saob_rd_addr;
    logic                         saob_rd_en;

    logic [ACT_ADDR_W-1:0]        act_wr_addr;
    logic                         act_wr_en;
    logic [ACT_ADDR_W-1:0]        act_rd_addr;
    logic                         act_rd_en;
    logic [COL_CNT_W-1:0]         act_col_rd_addr;
    logic                         act_col_rd_en;

    // Datapath/control payload buses between controller and processing_core
    logic signed [DATA_WIDTH-1:0] fmib_rd_data [SA_COL];
    logic signed [DATA_WIDTH-1:0] wt_rd_data [3][SA_COL];
    logic signed [DATA_WIDTH-1:0] bias_rd_data [SA_ROW];
    logic signed [DATA_WIDTH-1:0] saob_rd_data [SA_COL];
    logic signed [DATA_WIDTH-1:0] act_row_rd_data [4][SA_COL];
    logic signed [DATA_WIDTH-1:0] act_col_rd_data [3][SA_ROW];

    logic signed [ACC_WIDTH-1:0]  sa_res_data [SA_COL];
    logic signed [DATA_WIDTH-1:0] ln_data_out [LN_CHUNK_SZ];
    logic signed [DATA_WIDTH-1:0] attn_data_out [SA_ROW];
    logic [DATA_WIDTH-1:0]        sm_out_data [SA_ROW];
    logic [SA_ROW-1:0]            attn_gating_mask;

    logic signed [DATA_WIDTH-1:0] sa_a_row_data [SA_ROW];
    logic signed [DATA_WIDTH-1:0] sa_b_col_data [SA_COL];
    logic signed [DATA_WIDTH-1:0] saob_wr_data [SA_COL];
    logic signed [DATA_WIDTH-1:0] act_wr_data [4][SA_COL];
    logic signed [DATA_WIDTH-1:0] ln_chunk_in [LN_CHUNK_SZ];
    logic signed [DATA_WIDTH-1:0] attn_data_in [SA_ROW];
    logic signed [DATA_WIDTH-1:0] sm_in_data [SA_ROW];
    logic                         sm_mask [SA_ROW];

    control_register_file #(
        .DIM_WIDTH(DIM_WIDTH), .CFG_ADDR_W(8), .CFG_DATA_W(32)
    ) u_ctrl_rf (
        .clk(clk), .rst_n(rst_n),
        .cfg_wen(ctrl_cfg_wen), .cfg_addr(ctrl_cfg_addr), .cfg_wdata(ctrl_cfg_wdata),
        .cfg_m_dim(cfg_m_dim), .cfg_c_dim(cfg_c_dim), .cfg_n_dim(cfg_n_dim),
        .cfg_window_size(cfg_window_size), .cfg_shift_size(cfg_shift_size)
    );

    agu #(
        .SA_ROW(SA_ROW), .SA_COL(SA_COL), .LN_CHUNK_SZ(LN_CHUNK_SZ), .DIM_WIDTH(DIM_WIDTH),
        .WT_BANKS(WT_BANKS), .ACT_BANKS(ACT_BANKS),
        .ROW_CNT_W(ROW_CNT_W), .COL_CNT_W(COL_CNT_W),
        .LN_MAX_CHUNKS(LN_MAX_CHUNKS), .CHUNK_CNT_W(LN_CHUNK_CNT_W),
        .WT_ADDR_W(WT_ADDR_W), .ACT_ADDR_W(ACT_ADDR_W)
    ) u_agu (
        .clk(clk), .rst_n(rst_n), .run_start(start),
        .cfg_m_dim(cfg_m_dim), .cfg_c_dim(cfg_c_dim), .cfg_n_dim(cfg_n_dim),

        .ctrl_state(ctrl_state),
        .ctrl_row_cnt(ctrl_row_cnt), .ctrl_out_chunk_cnt(ctrl_out_chunk_cnt),
        .ctrl_proj_idx(ctrl_proj_idx), .ctrl_copy_cnt(ctrl_copy_cnt),
        .ctrl_sm_wr_row(ctrl_sm_wr_row),

        .fmib_wr_en_i(fmib_wr_en), .wt_wr_en_i(wt_wr_en), .wt_wr_sel_i(wt_wr_sel),
        .bias_wr_en_i(bias_wr_en), .result_rd_next(result_rd_next),

        .sa_res_valid(sa_res_valid), .sa_res_last(sa_res_last),
        .ln_valid_out(ln_valid_out), .attn_row_valid_out(attn_row_valid_out),

        .sa_a_row_addr(sa_a_row_addr), .sa_a_col_addr(sa_a_col_addr),
        .sa_b_row_addr(sa_b_row_addr), .sa_b_col_addr(sa_b_col_addr),
        .sa_res_row_addr(sa_res_row_addr), .sa_res_col_addr(sa_res_col_addr),

        .fmib_wr_addr(fmib_wr_addr), .wt_wr_addr(wt_wr_addr),
        .bias_wr_addr(bias_wr_addr), .result_rd_addr(),

        .fmib_rd_addr(fmib_rd_addr), .fmib_rd_en(fmib_rd_en),
        .wt_rd_addr(wt_rd_addr), .wt_rd_en(wt_rd_en),
        .bias_rd_addr(bias_rd_addr), .bias_rd_en(bias_rd_en),
        .saob_wr_addr(saob_wr_addr), .saob_wr_en(saob_wr_en),
        .saob_rd_addr(saob_rd_addr), .saob_rd_en(saob_rd_en),
        .act_wr_addr(act_wr_addr), .act_wr_en(act_wr_en),
        .act_rd_addr(act_rd_addr), .act_rd_en(act_rd_en),
        .act_col_rd_addr(act_col_rd_addr), .act_col_rd_en(act_col_rd_en)
    );

    controller_top #(
        .SA_ROW(SA_ROW), .SA_COL(SA_COL), .DATA_WIDTH(DATA_WIDTH), .ACC_WIDTH(ACC_WIDTH),
        .DIM_WIDTH(DIM_WIDTH), .LN_CHUNK_SZ(LN_CHUNK_SZ),
        .ROW_CNT_W(ROW_CNT_W), .LN_MAX_CHUNKS(LN_MAX_CHUNKS), .CHUNK_CNT_W(LN_CHUNK_CNT_W)
    ) u_ctrl (
        .clk(clk), .rst_n(rst_n),
        .start(start), .done(done), .busy(busy),

        .cfg_m_dim(cfg_m_dim), .cfg_c_dim(cfg_c_dim), .cfg_n_dim(cfg_n_dim),
        .cfg_window_size(cfg_window_size), .cfg_shift_size(cfg_shift_size),

        .sa_busy(sa_busy), .sa_res_valid(sa_res_valid), .sa_res_last(sa_res_last),
        .ln_ready(ln_ready), .ln_valid_out(ln_valid_out),
        .attn_mask_ready(attn_mask_ready), .attn_row_valid_out(attn_row_valid_out),

        .state_out(ctrl_state), .sa_start_mul(ctrl_sa_start),
        .sa_m_size(ctrl_sa_m), .sa_n_size(ctrl_sa_n), .sa_k_size(ctrl_sa_k),

        .row_cnt(ctrl_row_cnt), .chunk_cnt(ctrl_chunk_cnt), .out_chunk_cnt(ctrl_out_chunk_cnt),
        .proj_idx(ctrl_proj_idx), .copy_cnt(ctrl_copy_cnt), .sm_wr_row(ctrl_sm_wr_row),

        .ln_chunk_valid(ctrl_ln_chunk_valid), .attn_start_mat(ctrl_attn_start_mat),
        .attn_row_valid_in(ctrl_attn_row_valid_in),

        .attn_window_size(ctrl_attn_window_size), .attn_shift_size(ctrl_attn_shift_size),
        .attn_is_last_row_win(ctrl_attn_is_last_row_win),
        .attn_is_last_col_win(ctrl_attn_is_last_col_win),

        .fmib_rd_data(fmib_rd_data), .wt_rd_data(wt_rd_data), .bias_rd_data(bias_rd_data),
        .saob_rd_data(saob_rd_data), .act_row_rd_data(act_row_rd_data), .act_col_rd_data(act_col_rd_data),
        .sa_res_data(sa_res_data), .ln_data_out(ln_data_out), .attn_data_out(attn_data_out),
        .sm_out_data(sm_out_data),

        .sa_a_row_data(sa_a_row_data), .sa_b_col_data(sa_b_col_data),
        .saob_wr_data(saob_wr_data), .act_wr_data(act_wr_data),
        .ln_chunk_in(ln_chunk_in), .attn_data_in(attn_data_in), .sm_in_data(sm_in_data),

        .attn_gating_mask(attn_gating_mask), .sm_mask(sm_mask)
    );

    processing_core #(
        .SA_ROW(SA_ROW), .SA_COL(SA_COL), .DATA_WIDTH(DATA_WIDTH), .ACC_WIDTH(ACC_WIDTH),
        .DIM_WIDTH(DIM_WIDTH), .LN_CHUNK_SZ(LN_CHUNK_SZ),
        .ROW_CNT_W(ROW_CNT_W), .COL_CNT_W(COL_CNT_W),
        .WT_BANKS(WT_BANKS), .ACT_BANKS(ACT_BANKS),
        .WT_DEPTH(WT_DEPTH), .ACT_DEPTH(ACT_DEPTH),
        .WT_ADDR_W(WT_ADDR_W), .ACT_ADDR_W(ACT_ADDR_W),
        .LN_MAX_CHUNKS(LN_MAX_CHUNKS), .LN_CHUNK_CNT_W(LN_CHUNK_CNT_W)
    ) u_processing_core (
        .clk(clk), .rst_n(rst_n), .run_start(start), .cfg_c_dim(cfg_c_dim),

        .fmib_wr_en(fmib_wr_en), .fmib_wr_data(fmib_wr_data),
        .wt_wr_en(wt_wr_en), .wt_wr_data(wt_wr_data),
        .bias_wr_en(bias_wr_en), .bias_wr_data(bias_wr_data),

        .ln_param_wr_en(ln_param_wr_en), .ln_param_wr_addr(ln_param_wr_addr),
        .ln_param_wr_data(ln_param_wr_data),

        .fmib_wr_addr(fmib_wr_addr), .wt_wr_addr(wt_wr_addr), .bias_wr_addr(bias_wr_addr),
        .fmib_rd_addr(fmib_rd_addr), .fmib_rd_en(fmib_rd_en),
        .wt_rd_addr(wt_rd_addr), .wt_rd_en(wt_rd_en),
        .bias_rd_addr(bias_rd_addr), .bias_rd_en(bias_rd_en),
        .saob_wr_addr(saob_wr_addr), .saob_wr_en(saob_wr_en),
        .saob_rd_addr(saob_rd_addr), .saob_rd_en(saob_rd_en),
        .act_wr_addr(act_wr_addr), .act_wr_en(act_wr_en),
        .act_rd_addr(act_rd_addr), .act_rd_en(act_rd_en),
        .act_col_rd_addr(act_col_rd_addr), .act_col_rd_en(act_col_rd_en),

        .ctrl_sa_start(ctrl_sa_start), .ctrl_sa_m(ctrl_sa_m), .ctrl_sa_n(ctrl_sa_n), .ctrl_sa_k(ctrl_sa_k),
        .ctrl_ln_chunk_valid(ctrl_ln_chunk_valid),
        .ctrl_attn_start_mat(ctrl_attn_start_mat), .ctrl_attn_row_valid_in(ctrl_attn_row_valid_in),
        .ctrl_attn_window_size(ctrl_attn_window_size), .ctrl_attn_shift_size(ctrl_attn_shift_size),
        .ctrl_attn_is_last_row_win(ctrl_attn_is_last_row_win),
        .ctrl_attn_is_last_col_win(ctrl_attn_is_last_col_win),

        .sa_a_row_data(sa_a_row_data), .sa_b_col_data(sa_b_col_data),
        .saob_wr_data(saob_wr_data), .act_wr_data(act_wr_data),
        .ln_chunk_in(ln_chunk_in), .attn_data_in(attn_data_in),
        .sm_in_data(sm_in_data), .sm_mask(sm_mask),

        .sa_busy(sa_busy), .sa_res_valid(sa_res_valid), .sa_res_last(sa_res_last),
        .ln_ready(ln_ready), .ln_valid_out(ln_valid_out),
        .attn_mask_ready(attn_mask_ready), .attn_row_valid_out(attn_row_valid_out),

        .sa_a_row_addr(sa_a_row_addr), .sa_a_col_addr(sa_a_col_addr),
        .sa_b_row_addr(sa_b_row_addr), .sa_b_col_addr(sa_b_col_addr),
        .sa_res_row_addr(sa_res_row_addr), .sa_res_col_addr(sa_res_col_addr),

        .fmib_rd_data(fmib_rd_data), .wt_rd_data(wt_rd_data), .bias_rd_data(bias_rd_data),
        .saob_rd_data(saob_rd_data), .act_row_rd_data(act_row_rd_data), .act_col_rd_data(act_col_rd_data),
        .sa_res_data(sa_res_data), .ln_data_out(ln_data_out), .attn_data_out(attn_data_out),
        .sm_out_data(sm_out_data), .attn_gating_mask(attn_gating_mask),

        .result_rd_data(result_rd_data)
    );

endmodule
