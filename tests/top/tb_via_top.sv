`timescale 1ns/1ps

module tb_via_top;
    localparam int DATA_WIDTH = 8;
    localparam int ACC_WIDTH  = 32;
    localparam int DIM_WIDTH  = 16;
    localparam int BIAS_WIDTH = 32;
    localparam int REQUANT_CHANNELS = 3072;
    localparam int PHASE_COUNT = 16;
    localparam int SA_DIM     = 16;
    localparam int AXI_BUS_BIT_DIM = 64;

    localparam int M_DIM        = 49;
    localparam int MAX_C_DIM        = 192;
    localparam int MAX_C_MLP_DIM    = 768;
    localparam int MAX_NUM_HEADS    = 6;
    localparam int MAX_HEAD_DIM     = 32;
    localparam int MAX_LN_NUM_CHUNKS = MAX_C_DIM / SA_DIM;
    localparam int LN_RECIP_C    = 683;

    localparam int SM_VECTOR_DIM = 49;
    localparam int SM_ROW_LEN_W  = $clog2(SM_VECTOR_DIM + 1);

    localparam int LN_MAX_CHUNKS  = 1536 / SA_DIM;
    localparam int LN_PARAM_DEPTH = 1024;
    localparam int LN_CHUNK_CNT_W = $clog2(LN_MAX_CHUNKS + 1);
    localparam int LN_PARAM_ADDR_W = $clog2(LN_MAX_CHUNKS);
    localparam int LN_PARAM_ROW_W  = SA_DIM * (DATA_WIDTH + 16);
    localparam int REQUANT_SLOT_DEPTH = SA_DIM;
    localparam int REQUANT_PARAM_ADDR_W = (REQUANT_SLOT_DEPTH > 1) ? $clog2(REQUANT_SLOT_DEPTH) : 1;
    localparam int REQUANT_ROW_W = SA_DIM * (32 + 8 + DATA_WIDTH + 1);

    localparam int MAX_C_CHUNKS     = MAX_C_DIM / SA_DIM;
    localparam int MAX_C_MLP_CHUNKS = MAX_C_MLP_DIM / SA_DIM;
    localparam int M_TILES      = (M_DIM + SA_DIM - 1) / SA_DIM;
    localparam int RPB_ROW_STRIDE = ((SM_VECTOR_DIM + SA_DIM - 1) / SA_DIM) * SA_DIM;
    localparam int RPB_ROW_WORDS = RPB_ROW_STRIDE / SA_DIM;
    localparam int RPB_HEAD_WORDS = SM_VECTOR_DIM * RPB_ROW_WORDS;
    localparam int BIAS_RPB_BASE = 128;
    localparam int BIAS_TOTAL_CHUNKS = BIAS_RPB_BASE + MAX_NUM_HEADS * RPB_HEAD_WORDS;

    localparam int FMIB_ROW_STRIDE = MAX_C_DIM;
    localparam int WT_ROW_STRIDE   = SA_DIM;
    localparam int BIAS_ROW_STRIDE = RPB_ROW_STRIDE;
    localparam int OB_ROW_STRIDE   = MAX_C_MLP_DIM;
    localparam int AB_ROW_STRIDE   = MAX_C_MLP_DIM;

    localparam int FMIB_DEPTH = M_TILES * SA_DIM * MAX_C_CHUNKS;
    localparam int WT_DEPTH   = 2 * MAX_C_MLP_DIM;
    localparam int BIAS_DEPTH = 1 << $clog2(BIAS_TOTAL_CHUNKS);
    localparam int OB_ROW_WORDS = OB_ROW_STRIDE / SA_DIM;
    localparam int OB_ATTN_WORDS = M_DIM * OB_ROW_WORDS;
    localparam int OB_DEPTH   = M_DIM * MAX_C_MLP_CHUNKS + OB_ATTN_WORDS;
    localparam int OB_ATTN_BASE = M_DIM * MAX_C_MLP_CHUNKS;
    localparam int AB_SLOT_WORDS = M_DIM * MAX_C_MLP_CHUNKS;
    localparam int AB_DEPTH   = 4 * AB_SLOT_WORDS;

    localparam int FMIB_ADDR_W = $clog2(FMIB_DEPTH);
    localparam int WT_ADDR_W   = $clog2(WT_DEPTH);
    localparam int BIAS_COORD_W = (BIAS_ROW_STRIDE > 1) ? $clog2(BIAS_ROW_STRIDE) : 1;
    localparam int BIAS_ADDR_W = ($clog2(BIAS_DEPTH) > BIAS_COORD_W) ? $clog2(BIAS_DEPTH) : BIAS_COORD_W;
    localparam int OB_ADDR_W   = $clog2(OB_DEPTH);
    localparam int AB_ADDR_W   = $clog2(AB_DEPTH);

    localparam int BIAS_Q_BASE  = 0;
    localparam int BIAS_K_BASE  = MAX_C_CHUNKS;
    localparam int BIAS_V_BASE  = 2 * MAX_C_CHUNKS;
    localparam int BIAS_PROJ_BASE = 3 * MAX_C_CHUNKS;
    localparam int BIAS_M1_BASE = 4 * MAX_C_CHUNKS;
    localparam int BIAS_M2_BASE = 4 * MAX_C_CHUNKS + MAX_C_MLP_CHUNKS;

    localparam int AB_Q_BASE   = 0;
    localparam int AB_K_BASE   = 1 * AB_SLOT_WORDS;
    localparam int AB_V_BASE   = 2 * AB_SLOT_WORDS;
    localparam int AB_REUSE_BASE = 3 * AB_SLOT_WORDS;
    localparam int AB_S_BASE   = AB_REUSE_BASE;
    localparam int AB_Z_BASE   = AB_REUSE_BASE;
    localparam int AB_N1_BASE  = AB_REUSE_BASE;
    localparam int AB_H_BASE   = AB_Q_BASE;
    localparam int AB_OUT_BASE = AB_REUSE_BASE;
    localparam int MAX_WRITEBACK_BEATS = M_DIM * MAX_C_CHUNKS;

    localparam int XFER_CYCLES_PER_LINE = ((SA_DIM * DATA_WIDTH) + AXI_BUS_BIT_DIM - 1) / AXI_BUS_BIT_DIM;
    localparam int XFER_CYCLES_PER_BIAS_LINE = ((SA_DIM * BIAS_WIDTH) + AXI_BUS_BIT_DIM - 1) / AXI_BUS_BIT_DIM;
    localparam int LN_XFER_CYCLES_PER_ROW = (LN_PARAM_ROW_W + AXI_BUS_BIT_DIM - 1) / AXI_BUS_BIT_DIM;

    localparam logic [2:0] XFER_FMIB = 3'b000;
    localparam logic [2:0] XFER_WT   = 3'b001;
    localparam logic [2:0] XFER_BIAS = 3'b010;
    localparam logic [2:0] XFER_LN   = 3'b011;
    localparam logic [2:0] XFER_WRITE = 3'b100;
    localparam logic [2:0] XFER_REQUANT = 3'b101;

    localparam string VEC_DIR_DEFAULT = "software_verifications/top/full_swin_vectors/s0_b0/w000";

    string vec_dir;
    string shared_vec_dir;
    int dbg_norm1_fd;
    int dbg_norm1_in_fd;
    int dbg_norm2_in_fd;
    int dbg_q_fd;
    int dbg_k_fd;
    int dbg_v_fd;
    int dbg_softmax_fd;
    int dbg_softmax_dispatch_fd;
    int dbg_softmax_am_fd;
    int dbg_softmax_mask_fd;
    int dbg_softmax_scaled_fd;
    int dbg_softmax_centered_fd;
    int dbg_softmax_max_fd;
    int dbg_softmax_sum_fd;
    int dbg_softmax_capture_fd;
    int dbg_scores_fd;
    int dbg_scores_base_fd;
    int dbg_scores_corr_fd;
    int dbg_z_fd;
    int dbg_proj_linear_fd;
    int dbg_proj_resid_fd;
    int dbg_norm2_fd;
    int dbg_mlp1_fd;
    int dbg_mlp_act_fd;
    int dbg_mlp2_linear_fd;
    int dbg_final_fd;
    int dbg_score_chunk_count;
    int dbg_ctrl_s_count;
    int dbg_q_src_count;
    int dbg_q_out_count;
    int dbg_score_src_count;
    int dbg_score_raw_count;
    int dbg_score_requant_count;
    int dbg_score_post_count;
    int dbg_z_src_count;
    int dbg_z_real_count;
    int dbg_z_raw_count;
    int dbg_z_post_count;
    int dbg_z_wr_count = 0;
    int dbg_pv_in_count = 0;
    int dbg_pv_pipe_count = 0;
    bit dbg_z_vec_done = 1'b0;
    int dbg_mlp1_post_count;
    int dbg_mlp1_raw_count;
    int dbg_mlp1_feed_count;
    int dbg_mlp1_core_feed_count;
    int dbg_norm1_wr_count;
    int dbg_norm2_wr_count;
    int dbg_norm2_in_count;
    int dbg_mlp2_post_count;
    int dbg_proj_post_count;
    int dbg_proj_core_feed_count;
    int dbg_proj_abrd_count = 0;

    logic clk;
    logic rst_n;
    initial clk = 1'b0;
    always #5 clk = ~clk;

    int cycle_count;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) cycle_count <= 0;
        else        cycle_count <= cycle_count + 1;
    end

    logic start;
    logic busy;
    logic done;

    logic [DIM_WIDTH-1:0] cfg_M;
    logic [DIM_WIDTH-1:0] cfg_C;
    logic [DIM_WIDTH-1:0] cfg_C_mlp;
    logic [DIM_WIDTH-1:0] cfg_num_heads;
    logic [DIM_WIDTH-1:0] cfg_head_dim;
    logic                 cfg_use_relu;
    logic                 cfg_residual_enable [0:1];
    logic signed [31:0]   cfg_residual_a_multiplier [0:1];
    logic [7:0]           cfg_residual_a_shift [0:1];
    logic signed [DATA_WIDTH-1:0] cfg_residual_a_zero_point [0:1];
    logic signed [31:0]   cfg_residual_b_multiplier [0:1];
    logic [7:0]           cfg_residual_b_shift [0:1];
    logic signed [DATA_WIDTH-1:0] cfg_residual_b_zero_point [0:1];
    logic signed [DATA_WIDTH-1:0] cfg_residual_out_zero_point [0:1];
    logic [LN_CHUNK_CNT_W-1:0] cfg_ln_num_chunks;
    logic signed [7:0]    cfg_ln1_z_x;
    logic signed [7:0]    cfg_ln1_z_y;
    logic        [4:0]    cfg_ln1_n_gamma;
    logic signed [7:0]    cfg_ln2_z_x;
    logic signed [7:0]    cfg_ln2_z_y;
    logic        [4:0]    cfg_ln2_n_gamma;
    logic                 cfg_am_use_shift_win;
    logic                 cfg_am_is_last_row_win;
    logic                 cfg_am_is_last_col_win;
    logic signed [31:0]   cfg_softmax_input_scale_m;
    logic signed [7:0]    cfg_softmax_input_scale_shift;

    logic fmib_wr_en;
    logic [FMIB_ADDR_W-1:0] fmib_wr_row_addr;
    logic [FMIB_ADDR_W-1:0] fmib_wr_col_addr;
    logic signed [DATA_WIDTH-1:0] fmib_wr_data [SA_DIM];

    logic wt_wr_en;
    logic [WT_ADDR_W-1:0] wt_wr_row_addr;
    logic [WT_ADDR_W-1:0] wt_wr_col_addr;
    logic signed [DATA_WIDTH-1:0] wt_wr_data [SA_DIM];

    logic bias_wr_en;
    logic [BIAS_ADDR_W-1:0] bias_wr_row_addr;
    logic [BIAS_ADDR_W-1:0] bias_wr_col_addr;
    logic signed [BIAS_WIDTH-1:0] bias_wr_data [SA_DIM];

    logic ln_param_wr_en;
    logic [LN_PARAM_ADDR_W-1:0] ln_param_wr_addr;
    logic [LN_PARAM_ROW_W-1:0] ln_param_wr_data;
    logic requant_param_wr_en;
    logic requant_param_wr_slot;
    logic [REQUANT_PARAM_ADDR_W-1:0] requant_param_wr_addr;
    logic [REQUANT_ROW_W-1:0] requant_param_wr_data;

    logic [AB_ADDR_W-1:0] ab_rd_row;
    logic [AB_ADDR_W-1:0] ab_rd_col;
    logic signed [DATA_WIDTH-1:0] ab_rd_data [SA_DIM];

    logic xfer_start;
    logic [2:0] xfer_type;
    logic xfer_done;
    logic xfer_busy;
    logic [3:0] ctrl_mem_target_phase;
    logic [DIM_WIDTH-1:0] ctrl_mem_wt_tile_col;
    logic [DIM_WIDTH-1:0] ctrl_mem_requant_row_base;
    logic ctrl_mem_requant_wr_slot;
    logic [DIM_WIDTH-1:0] ctrl_active_head_id;

    via_top #(
        .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH(ACC_WIDTH),
        .DIM_WIDTH(DIM_WIDTH),
        .BIAS_WIDTH(BIAS_WIDTH),
        .REQUANT_CHANNELS(REQUANT_CHANNELS),
        .SA_DIM(SA_DIM),
        .LN_MAX_CHUNKS(LN_MAX_CHUNKS),
        .LN_PARAM_DEPTH(LN_PARAM_DEPTH),
        .LN_CHUNK_CNT_W(LN_CHUNK_CNT_W),
        .SM_VECTOR_DIM(SM_VECTOR_DIM),
        .SM_ROW_LEN_W(SM_ROW_LEN_W),
        .FMIB_DEPTH(FMIB_DEPTH),
        .WT_DEPTH(WT_DEPTH),
        .BIAS_DEPTH(BIAS_DEPTH),
        .OB_DEPTH(OB_DEPTH),
        .AB_DEPTH(AB_DEPTH),
        .FMIB_ADDR_W(FMIB_ADDR_W),
        .WT_ADDR_W(WT_ADDR_W),
        .BIAS_ADDR_W(BIAS_ADDR_W),
        .OB_ADDR_W(OB_ADDR_W),
        .AB_ADDR_W(AB_ADDR_W),
        .LN_PARAM_ADDR_W(LN_PARAM_ADDR_W),
        .LN_PARAM_ROW_W(LN_PARAM_ROW_W),
        .FMIB_ROW_STRIDE(FMIB_ROW_STRIDE),
        .WT_ROW_STRIDE(WT_ROW_STRIDE),
        .BIAS_ROW_STRIDE(BIAS_ROW_STRIDE),
        .OB_ROW_STRIDE(OB_ROW_STRIDE),
        .AB_ROW_STRIDE(AB_ROW_STRIDE),
        .BIAS_Q_BASE(BIAS_Q_BASE),
        .BIAS_K_BASE(BIAS_K_BASE),
        .BIAS_V_BASE(BIAS_V_BASE),
        .BIAS_PROJ_BASE(BIAS_PROJ_BASE),
        .BIAS_M1_BASE(BIAS_M1_BASE),
        .BIAS_M2_BASE(BIAS_M2_BASE),
        .BIAS_RPB_BASE(BIAS_RPB_BASE),
        .OB_ATTN_BASE(OB_ATTN_BASE),
        .AB_Q_BASE(AB_Q_BASE),
        .AB_K_BASE(AB_K_BASE),
        .AB_V_BASE(AB_V_BASE),
        .AB_S_BASE(AB_S_BASE),
        .AB_Z_BASE(AB_Z_BASE),
        .AB_N1_BASE(AB_N1_BASE),
        .AB_H_BASE(AB_H_BASE),
        .AB_OUT_BASE(AB_OUT_BASE)
    ) dut (
        .clk(clk),
        .rst_n(rst_n),
        .start(start),
        .busy(busy),
        .done(done),
        .cfg_M(cfg_M),
        .cfg_C(cfg_C),
        .cfg_C_mlp(cfg_C_mlp),
        .cfg_num_heads(cfg_num_heads),
        .cfg_head_dim(cfg_head_dim),
        .cfg_use_relu(cfg_use_relu),
        .cfg_residual_enable(cfg_residual_enable),
        .cfg_residual_a_multiplier(cfg_residual_a_multiplier),
        .cfg_residual_a_shift(cfg_residual_a_shift),
        .cfg_residual_a_zero_point(cfg_residual_a_zero_point),
        .cfg_residual_b_multiplier(cfg_residual_b_multiplier),
        .cfg_residual_b_shift(cfg_residual_b_shift),
        .cfg_residual_b_zero_point(cfg_residual_b_zero_point),
        .cfg_residual_out_zero_point(cfg_residual_out_zero_point),
        .cfg_ln_num_chunks(cfg_ln_num_chunks),
        .cfg_ln1_z_x(cfg_ln1_z_x),
        .cfg_ln1_z_y(cfg_ln1_z_y),
        .cfg_ln1_n_gamma(cfg_ln1_n_gamma),
        .cfg_ln2_z_x(cfg_ln2_z_x),
        .cfg_ln2_z_y(cfg_ln2_z_y),
        .cfg_ln2_n_gamma(cfg_ln2_n_gamma),
        .cfg_am_use_shift_win(cfg_am_use_shift_win),
        .cfg_am_is_last_row_win(cfg_am_is_last_row_win),
        .cfg_am_is_last_col_win(cfg_am_is_last_col_win),
        .cfg_softmax_input_scale_m(cfg_softmax_input_scale_m),
        .cfg_softmax_input_scale_shift(cfg_softmax_input_scale_shift),
        .fmib_wr_en(fmib_wr_en),
        .fmib_wr_row_addr(fmib_wr_row_addr),
        .fmib_wr_col_addr(fmib_wr_col_addr),
        .fmib_wr_data(fmib_wr_data),
        .wt_wr_en(wt_wr_en),
        .wt_wr_row_addr(wt_wr_row_addr),
        .wt_wr_col_addr(wt_wr_col_addr),
        .wt_wr_data(wt_wr_data),
        .bias_wr_en(bias_wr_en),
        .bias_wr_row_addr(bias_wr_row_addr),
        .bias_wr_col_addr(bias_wr_col_addr),
        .bias_wr_data(bias_wr_data),
        .ln_param_wr_en(ln_param_wr_en),
        .ln_param_wr_addr(ln_param_wr_addr),
        .ln_param_wr_data(ln_param_wr_data),
        .requant_param_wr_en(requant_param_wr_en),
        .requant_param_wr_slot(requant_param_wr_slot),
        .requant_param_wr_addr(requant_param_wr_addr),
        .requant_param_wr_data(requant_param_wr_data),
        .ab_rd_row(ab_rd_row),
        .ab_rd_col(ab_rd_col),
        .ab_rd_data(ab_rd_data),
        .xfer_start(xfer_start),
        .xfer_type(xfer_type),
        .xfer_done(xfer_done),
        .xfer_busy(xfer_busy),
        .ctrl_mem_target_phase(ctrl_mem_target_phase),
        .ctrl_mem_wt_tile_col(ctrl_mem_wt_tile_col),
        .ctrl_mem_requant_row_base(ctrl_mem_requant_row_base),
        .ctrl_mem_requant_wr_slot(ctrl_mem_requant_wr_slot),
        .ctrl_active_head_id(ctrl_active_head_id)
    );

    logic [31:0] cfg_words [0:63];
    logic [7:0] mem_fmib_x [0:M_TILES*MAX_C_DIM*SA_DIM-1];
    logic [7:0] mem_w_q [0:MAX_C_DIM*MAX_C_DIM-1];
    logic [7:0] mem_w_k [0:MAX_C_DIM*MAX_C_DIM-1];
    logic [7:0] mem_w_v [0:MAX_C_DIM*MAX_C_DIM-1];
    logic [7:0] mem_w_o [0:MAX_C_DIM*MAX_C_DIM-1];
    logic [7:0] mem_w_m1 [0:MAX_C_DIM*MAX_C_MLP_DIM-1];
    logic [7:0] mem_w_m2 [0:MAX_C_MLP_DIM*MAX_C_DIM-1];
    logic [31:0] mem_b_q [0:MAX_C_CHUNKS*SA_DIM-1];
    logic [31:0] mem_b_k [0:MAX_C_CHUNKS*SA_DIM-1];
    logic [31:0] mem_b_v [0:MAX_C_CHUNKS*SA_DIM-1];
    logic [31:0] mem_b_o [0:MAX_C_CHUNKS*SA_DIM-1];
    logic [31:0] mem_b_m1 [0:MAX_C_MLP_CHUNKS*SA_DIM-1];
    logic [31:0] mem_b_m2 [0:MAX_C_CHUNKS*SA_DIM-1];
    logic [31:0] mem_b_rpb [0:MAX_NUM_HEADS*SM_VECTOR_DIM*RPB_ROW_STRIDE-1];
    logic [31:0] mem_requant_multiplier [0:PHASE_COUNT*REQUANT_CHANNELS-1];
    logic [7:0] mem_requant_shift [0:PHASE_COUNT*REQUANT_CHANNELS-1];
    logic [7:0] mem_requant_zero_point [0:PHASE_COUNT*REQUANT_CHANNELS-1];
    logic [0:0] mem_requant_use_dyadic [0:PHASE_COUNT*REQUANT_CHANNELS-1];
    logic [0:0] mem_residual_enable [0:1];
    logic [31:0] mem_residual_a_multiplier [0:1];
    logic [7:0] mem_residual_a_shift [0:1];
    logic [7:0] mem_residual_a_zero_point [0:1];
    logic [31:0] mem_residual_b_multiplier [0:1];
    logic [7:0] mem_residual_b_shift [0:1];
    logic [7:0] mem_residual_b_zero_point [0:1];
    logic [7:0] mem_residual_out_zero_point [0:1];
    logic [LN_PARAM_ROW_W-1:0] mem_ln1 [0:MAX_LN_NUM_CHUNKS-1];
    logic [LN_PARAM_ROW_W-1:0] mem_ln2 [0:MAX_LN_NUM_CHUNKS-1];
    logic [7:0] mem_expect [0:M_DIM*MAX_C_DIM-1];

    int wt_xfer_idx;
    int bias_xfer_idx;
    int ln_xfer_idx;
    int fmib_xfer_idx;
    int write_xfer_count;
    int err_cnt;
    int chk_cnt;
    int unknown_cnt;
    int value_err_cnt;
    int row_err_cnt [0:M_DIM-1];
    int col_err_cnt [0:MAX_C_DIM-1];

    function automatic string phase_name(input logic [3:0] phase);
        case (phase)
            4'd0:    phase_name = "IDLE";
            4'd1:    phase_name = "QKV_Q";
            4'd2:    phase_name = "QKV_K";
            4'd3:    phase_name = "QKV_V";
            4'd4:    phase_name = "S";
            4'd5:    phase_name = "ATTN_SM";
            4'd6:    phase_name = "V";
            4'd7:    phase_name = "PROJ";
            4'd8:    phase_name = "NORM1";
            4'd9:    phase_name = "MLP_GEMM1";
            4'd10:   phase_name = "MLP_ACT";
            4'd11:   phase_name = "MLP_GEMM2";
            4'd12:   phase_name = "NORM2";
            4'd13:   phase_name = "DONE";
            4'd14:   phase_name = "FMIB_LOAD";
            4'd15:   phase_name = "WRITEBACK";
            default: phase_name = "UNKNOWN";
        endcase
    endfunction

    task automatic dump_timeout_status();
        $display("[%0t] WATCHDOG DEBUG: phase=%0d (%s) next=%0d (%s) head_id=%0d head_col=%0d",
                 $time,
                 dut.phase_id,
                 phase_name(dut.phase_id),
                 dut.u_controller.next_state,
                 phase_name(dut.u_controller.next_state),
                 dut.active_head_id,
                 dut.active_head_col);
        $display("[%0t] WATCHDOG DEBUG: mem_state=%0d sa_busy=%0b sa_res_valid=%0b sa_res_last=%0b nl_busy=%0b nl_out_valid=%0b xfer_start=%0b xfer_busy=%0b xfer_done=%0b",
                 $time,
                 dut.u_controller.mem_state,
                 dut.sa_busy,
                 dut.sa_res_valid,
                 dut.sa_res_last,
                 dut.nl_busy,
                 dut.nl_out_valid,
                 dut.xfer_start,
                 dut.xfer_busy,
                 dut.xfer_done);
        $display("[%0t] WATCHDOG DEBUG: ctrl_sa_start=%0b ctrl_sa_m=%0d ctrl_sa_n=%0d ctrl_sa_k=%0d ctrl_nl_valid=%0b ctrl_nl_mode=%0d",
                 $time,
                 dut.ctrl_sa_start,
                 dut.ctrl_sa_m,
                 dut.ctrl_sa_n,
                 dut.ctrl_sa_k,
                 dut.ctrl_nl_valid,
                 dut.ctrl_nl_mode);
        $display("[%0t] WATCHDOG DEBUG: sa_phase_done=%0b nl_in_done=%0b nl_out_done=%0b nl_in_row=%0d nl_in_col=%0d nl_out_row=%0d nl_out_col=%0d",
                 $time,
                 dut.u_controller.sa_phase_done,
                 dut.u_controller.nl_in_done,
                 dut.u_controller.nl_out_done,
                 dut.ctrl_nl_in_row,
                 dut.ctrl_nl_in_col,
                 dut.ctrl_nl_out_row,
                 dut.ctrl_nl_out_col);
        $display("[%0t] WATCHDOG DEBUG: svb_count=%0d svb_row_ready=%0b sm_stream_active=%0b sm_stream_chunk=%0d am_row_valid_out=%0b",
                 $time,
                 dut.u_processing_core.u_nl_block.svb_count,
                 dut.u_processing_core.u_nl_block.svb_row_ready,
                 dut.u_processing_core.u_nl_block.sm_stream_active,
                 dut.u_processing_core.u_nl_block.sm_stream_chunk,
                 dut.u_processing_core.u_nl_block.am_row_valid_out);
    endtask

    function automatic logic signed [7:0] wt_byte(input int sel, input int index);
        case (sel)
            0: wt_byte = $signed(mem_w_q[index]);
            1: wt_byte = $signed(mem_w_k[index]);
            2: wt_byte = $signed(mem_w_v[index]);
            3: wt_byte = $signed(mem_w_o[index]);
            4: wt_byte = $signed(mem_w_m1[index]);
            5: wt_byte = $signed(mem_w_m2[index]);
            default: wt_byte = '0;
        endcase
    endfunction

    function automatic logic signed [31:0] bias_word(input int sel, input int index);
        case (sel)
            0: bias_word = $signed(mem_b_q[index]);
            1: bias_word = $signed(mem_b_k[index]);
            2: bias_word = $signed(mem_b_v[index]);
            3: bias_word = $signed(mem_b_o[index]);
            4: bias_word = $signed(mem_b_m1[index]);
            5: bias_word = $signed(mem_b_m2[index]);
            default: bias_word = '0;
        endcase
    endfunction

    function automatic int vec_c_dim();
        vec_c_dim = int'(cfg_words[3]);
    endfunction

    function automatic int vec_c_mlp_dim();
        vec_c_mlp_dim = int'(cfg_words[4]);
    endfunction

    function automatic int vec_num_heads();
        vec_num_heads = int'(cfg_words[5]);
    endfunction

    function automatic int vec_head_dim();
        vec_head_dim = int'(cfg_words[6]);
    endfunction

    function automatic int vec_ln_num_chunks();
        vec_ln_num_chunks = int'(cfg_words[17]);
    endfunction

    function automatic int vec_c_chunks();
        vec_c_chunks = (vec_c_dim() + SA_DIM - 1) / SA_DIM;
    endfunction

    function automatic int vec_c_mlp_chunks();
        vec_c_mlp_chunks = (vec_c_mlp_dim() + SA_DIM - 1) / SA_DIM;
    endfunction

    function automatic int vec_writeback_beats();
        vec_writeback_beats = M_DIM * vec_c_chunks();
    endfunction

    task automatic clear_drivers();
        start = 1'b0;
        cfg_M = '0;
        cfg_C = '0;
        cfg_C_mlp = '0;
        cfg_num_heads = '0;
        cfg_head_dim = '0;
        cfg_use_relu = 1'b0;
        cfg_ln_num_chunks = '0;
        cfg_ln1_z_x = '0;
        cfg_ln1_z_y = '0;
        cfg_ln1_n_gamma = '0;
        cfg_ln2_z_x = '0;
        cfg_ln2_z_y = '0;
        cfg_ln2_n_gamma = '0;
        cfg_am_use_shift_win = 1'b0;
        cfg_am_is_last_row_win = 1'b0;
        cfg_am_is_last_col_win = 1'b0;
        fmib_wr_en = 1'b0;
        fmib_wr_row_addr = '0;
        fmib_wr_col_addr = '0;
        wt_wr_en = 1'b0;
        wt_wr_row_addr = '0;
        wt_wr_col_addr = '0;
        bias_wr_en = 1'b0;
        bias_wr_row_addr = '0;
        bias_wr_col_addr = '0;
        ln_param_wr_en = 1'b0;
        ln_param_wr_addr = '0;
        ln_param_wr_data = '0;
        requant_param_wr_en = 1'b0;
        requant_param_wr_slot = 1'b0;
        requant_param_wr_addr = '0;
        requant_param_wr_data = '0;
        ab_rd_row = '0;
        ab_rd_col = '0;
        for (int lane = 0; lane < SA_DIM; lane++) begin
            fmib_wr_data[lane] = '0;
            wt_wr_data[lane] = '0;
            bias_wr_data[lane] = '0;
        end
        for (int slot = 0; slot < 2; slot++) begin
            cfg_residual_enable[slot] = 1'b0;
            cfg_residual_a_multiplier[slot] = '0;
            cfg_residual_a_shift[slot] = '0;
            cfg_residual_a_zero_point[slot] = '0;
            cfg_residual_b_multiplier[slot] = '0;
            cfg_residual_b_shift[slot] = '0;
            cfg_residual_b_zero_point[slot] = '0;
            cfg_residual_out_zero_point[slot] = '0;
        end
    endtask

    task automatic maybe_load_gelu_lut(input string lut_path);
        int fd;

        fd = $fopen(lut_path, "r");
        if (fd == 0) begin
            $display("[%0t] GELU LUT not found at %s; keeping current ROM", $time, lut_path);
            return;
        end

        $fclose(fd);
        $readmemh(lut_path, dut.u_processing_core.u_nl_block.u_gelu.u_gelu_lut_based.rom_data);
        $display("[%0t] Loaded GELU LUT from %s", $time, lut_path);
    endtask

    task automatic load_vector_files();
        int shared_probe_fd;

        if (!$value$plusargs("VEC_DIR=%s", vec_dir))
            vec_dir = VEC_DIR_DEFAULT;

        shared_vec_dir = vec_dir;
        shared_probe_fd = $fopen({shared_vec_dir, "/w_q.mem"}, "r");
        if (shared_probe_fd == 0)
            shared_vec_dir = $sformatf("%s/..", vec_dir);
        else
            $fclose(shared_probe_fd);

        $display("[%0t] Loading via_top vectors window=%s shared=%s", $time, vec_dir, shared_vec_dir);
        $readmemh({vec_dir, "/config_words.mem"}, cfg_words);
        $readmemh({vec_dir, "/fmib_x_col.mem"}, mem_fmib_x);
        $readmemh({shared_vec_dir, "/w_q.mem"}, mem_w_q);
        $readmemh({shared_vec_dir, "/w_k.mem"}, mem_w_k);
        $readmemh({shared_vec_dir, "/w_v.mem"}, mem_w_v);
        $readmemh({shared_vec_dir, "/w_o.mem"}, mem_w_o);
        $readmemh({shared_vec_dir, "/w_m1.mem"}, mem_w_m1);
        $readmemh({shared_vec_dir, "/w_m2.mem"}, mem_w_m2);
        $readmemh({shared_vec_dir, "/b_q.mem"}, mem_b_q);
        $readmemh({shared_vec_dir, "/b_k.mem"}, mem_b_k);
        $readmemh({shared_vec_dir, "/b_v.mem"}, mem_b_v);
        $readmemh({shared_vec_dir, "/b_o.mem"}, mem_b_o);
        $readmemh({shared_vec_dir, "/b_m1.mem"}, mem_b_m1);
        $readmemh({shared_vec_dir, "/b_m2.mem"}, mem_b_m2);
        $readmemh({vec_dir, "/b_rpb.mem"}, mem_b_rpb);
        $readmemh({shared_vec_dir, "/requant_multiplier.mem"}, mem_requant_multiplier);
        $readmemh({shared_vec_dir, "/requant_shift.mem"}, mem_requant_shift);
        $readmemh({shared_vec_dir, "/requant_zero_point.mem"}, mem_requant_zero_point);
        $readmemh({shared_vec_dir, "/requant_use_dyadic.mem"}, mem_requant_use_dyadic);
        $readmemh({shared_vec_dir, "/residual_enable.mem"}, mem_residual_enable);
        $readmemh({shared_vec_dir, "/residual_a_multiplier.mem"}, mem_residual_a_multiplier);
        $readmemh({shared_vec_dir, "/residual_a_shift.mem"}, mem_residual_a_shift);
        $readmemh({shared_vec_dir, "/residual_a_zero_point.mem"}, mem_residual_a_zero_point);
        $readmemh({shared_vec_dir, "/residual_b_multiplier.mem"}, mem_residual_b_multiplier);
        $readmemh({shared_vec_dir, "/residual_b_shift.mem"}, mem_residual_b_shift);
        $readmemh({shared_vec_dir, "/residual_b_zero_point.mem"}, mem_residual_b_zero_point);
        $readmemh({shared_vec_dir, "/residual_out_zero_point.mem"}, mem_residual_out_zero_point);
        $readmemh({shared_vec_dir, "/ln1_params.mem"}, mem_ln1);
        $readmemh({shared_vec_dir, "/ln2_params.mem"}, mem_ln2);
        $readmemh({vec_dir, "/expected_final.mem"}, mem_expect);
        maybe_load_gelu_lut({shared_vec_dir, "/gelu_lut.mem"});

        dbg_norm1_fd      = $fopen({vec_dir, "/actual_norm1.mem"}, "w");
        dbg_norm1_in_fd   = $fopen({vec_dir, "/actual_norm1_input.mem"}, "w");
        dbg_norm2_in_fd   = $fopen({vec_dir, "/actual_norm2_input.mem"}, "w");
        dbg_q_fd          = $fopen({vec_dir, "/actual_q.mem"}, "w");
        dbg_k_fd          = $fopen({vec_dir, "/actual_k.mem"}, "w");
        dbg_v_fd          = $fopen({vec_dir, "/actual_v.mem"}, "w");
        dbg_softmax_fd    = $fopen({vec_dir, "/actual_softmax.mem"}, "w");
        dbg_softmax_dispatch_fd = $fopen({vec_dir, "/actual_softmax_dispatch.mem"}, "w");
        dbg_softmax_am_fd = $fopen({vec_dir, "/actual_softmax_am.mem"}, "w");
        dbg_softmax_mask_fd = $fopen({vec_dir, "/actual_softmax_mask.mem"}, "w");
        dbg_softmax_scaled_fd = $fopen({vec_dir, "/actual_softmax_scaled.mem"}, "w");
        dbg_softmax_centered_fd = $fopen({vec_dir, "/actual_softmax_centered.mem"}, "w");
        dbg_softmax_max_fd = $fopen({vec_dir, "/actual_softmax_max.mem"}, "w");
        dbg_softmax_sum_fd = $fopen({vec_dir, "/actual_softmax_sum.mem"}, "w");
        dbg_softmax_capture_fd = $fopen({vec_dir, "/actual_softmax_capture.mem"}, "w");
        dbg_scores_fd     = $fopen({vec_dir, "/actual_scores.mem"}, "w");
        dbg_scores_base_fd = $fopen({vec_dir, "/actual_scores_base.mem"}, "w");
        dbg_scores_corr_fd = $fopen({vec_dir, "/actual_scores_corr.mem"}, "w");
        dbg_z_fd          = $fopen({vec_dir, "/actual_z.mem"}, "w");
        dbg_proj_linear_fd = $fopen({vec_dir, "/actual_proj_linear.mem"}, "w");
        dbg_proj_resid_fd = $fopen({vec_dir, "/actual_proj_ln_input.mem"}, "w");
        dbg_norm2_fd      = $fopen({vec_dir, "/actual_norm2.mem"}, "w");
        dbg_mlp1_fd       = $fopen({vec_dir, "/actual_mlp1.mem"}, "w");
        dbg_mlp_act_fd    = $fopen({vec_dir, "/actual_mlp_act.mem"}, "w");
        dbg_mlp2_linear_fd = $fopen({vec_dir, "/actual_mlp2_linear.mem"}, "w");
        dbg_final_fd      = $fopen({vec_dir, "/actual_stream_final.mem"}, "w");
    endtask

    task automatic dump_debug_lane(input int fd, input logic signed [DATA_WIDTH-1:0] value);
        if (fd)
            $fdisplay(fd, "%02h", value);
    endtask

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dbg_score_chunk_count <= 0;
            dbg_ctrl_s_count <= 0;
        end else begin
            if (dbg_ctrl_s_count < 10 &&
                (dut.ctrl_sa_start ||
                 (dut.xfer_done && dut.ctrl_mem_target_phase == 4'd4) ||
                 (dut.u_controller.requant_load_done && dut.ctrl_mem_target_phase == 4'd4) ||
                 (dut.u_controller.bias_load_done && dut.ctrl_mem_target_phase == 4'd4))) begin
                $display("[DBG] CTRL_S #%0d: state=%0d next=%0d sa_start=%0b bias_done=%0b rq_done=%0b xfer_start=%0b xfer_done=%0b xfer_busy=%0b mem_phase=%0d mem_state=%0d cycle=%0d",
                         dbg_ctrl_s_count,
                         dut.u_controller.state,
                         dut.u_controller.next_state,
                         dut.ctrl_sa_start,
                         dut.u_controller.bias_load_done,
                         dut.u_controller.requant_load_done,
                         dut.xfer_start,
                         dut.xfer_done,
                         dut.xfer_busy,
                         dut.ctrl_mem_target_phase,
                         dut.u_controller.u_dma_sequencer.mem_state,
                         cycle_count);
                dbg_ctrl_s_count <= dbg_ctrl_s_count + 1;
            end

            if (bias_wr_en && dut.agu_wr_bias_base == BIAS_ADDR_W'(BIAS_RPB_BASE) &&
                bias_wr_col_addr == '0 && (bias_wr_row_addr == BIAS_ADDR_W'(2) || bias_wr_row_addr == BIAS_ADDR_W'(3))) begin
                $display("[DBG] RPB_WR row=%0d col=%0d data0=%0d data15=%0d cycle=%0d",
                         bias_wr_row_addr,
                         bias_wr_col_addr,
                         bias_wr_data[0],
                         bias_wr_data[15],
                         cycle_count);
            end

            if (dut.u_processing_core.ctrl_nl_valid_aligned &&
                dut.u_processing_core.ctrl_phase_id == 4'd1 &&
                dbg_q_src_count < 1) begin
                $display("[DBG] Q_SRC nl_src0=%0d hold0=%0d post0=%0d valid_q=%0b aligned=%0b use_twa=%0b direct=%0b row=%0d col=%0d cycle=%0d",
                         dut.u_processing_core.nl_src_data[0],
                         dut.u_processing_core.nl_direct_data_q[0],
                         dut.u_processing_core.post_requant_data[0],
                         dut.u_processing_core.ctrl_nl_valid_q,
                         dut.u_processing_core.ctrl_nl_valid_aligned,
                         dut.u_processing_core.nl_use_twa_q,
                         dut.u_processing_core.nl_direct_q,
                         dut.u_processing_core.nl_row_q,
                         dut.u_processing_core.nl_col_q,
                         cycle_count);
                dbg_q_src_count <= dbg_q_src_count + 1;
            end

            if (dut.u_processing_core.ctrl_nl_valid_aligned &&
                dut.u_processing_core.ctrl_phase_id == 4'd4 &&
                dut.u_processing_core.ob_result_col_q == '0 &&
                (dut.u_processing_core.ob_result_row_q == '0 ||
                 dut.u_processing_core.ob_result_row_q == 1 ||
                 dut.u_processing_core.ob_result_row_q == 16 ||
                 dut.u_processing_core.ob_result_row_q == 17) &&
                dbg_score_src_count < 4) begin
                $display("[DBG] SCORE_SRC#%0d row=%0d col=%0d post0=%0d twa0=%0d bias_post0=%0d bias_now0=%0d phase_post=%0d use_twa=%0b direct=%0b sm_rd_a=%0b sm_wr=%0b valid_q=%0b cycle=%0d",
                         dbg_score_src_count,
                         dut.u_processing_core.ob_result_row_q,
                         dut.u_processing_core.ob_result_col_q,
                         dut.u_processing_core.post_requant_data[0],
                         dut.u_processing_core.post_pipe_twa_data_q[0],
                         dut.u_processing_core.post_pipe_bias_data_q[0],
                         dut.u_processing_core.bias_rd_data[0],
                         dut.u_processing_core.post_pipe_phase_q,
                         dut.u_processing_core.nl_use_twa_q,
                         dut.u_processing_core.nl_direct_q,
                         dut.ctrl_sm_buf_read_a,
                         dut.ctrl_sm_buf_write,
                         dut.u_processing_core.ctrl_nl_valid_q,
                         cycle_count);
                dbg_score_src_count <= dbg_score_src_count + 1;
            end

            if (dut.u_processing_core.sa_res_valid_raw &&
                dut.u_processing_core.ctrl_phase_id == 4'd6 &&
                (dut.u_processing_core.sa_res_col_addr == '0 || dut.u_processing_core.sa_res_col_addr == 16) &&
                (dut.u_processing_core.sa_res_row_addr == '0 || dut.u_processing_core.sa_res_row_addr == 1 || dut.u_processing_core.sa_res_row_addr == 2) &&
                dbg_z_raw_count < 6) begin
                $display("[DBG] Z_RAW#%0d head=%0d row=%0d col=%0d acc0=%0d cycle=%0d",
                         dbg_z_raw_count,
                         dut.active_head_id,
                         dut.u_processing_core.sa_res_row_addr,
                         dut.u_processing_core.sa_res_col_addr,
                         dut.u_processing_core.sa_res_data[0],
                         cycle_count);
                dbg_z_raw_count <= dbg_z_raw_count + 1;
            end

            if (dut.u_processing_core.sa_res_valid_raw &&
                dut.u_processing_core.ctrl_phase_id == 4'd4 &&
                dut.u_processing_core.sa_res_col_addr == '0 &&
                (dut.u_processing_core.sa_res_row_addr == '0 ||
                 dut.u_processing_core.sa_res_row_addr == 1 ||
                 dut.u_processing_core.sa_res_row_addr == 16 ||
                 dut.u_processing_core.sa_res_row_addr == 17) &&
                dbg_score_raw_count < 4) begin
                $display("[DBG] SCORE_RAW#%0d row=%0d col=%0d data0=%0d cycle=%0d",
                         dbg_score_raw_count,
                         dut.u_processing_core.sa_res_row_addr,
                         dut.u_processing_core.sa_res_col_addr,
                         dut.u_processing_core.sa_res_data[0],
                         cycle_count);
                dbg_score_raw_count <= dbg_score_raw_count + 1;
            end

            if (dut.u_processing_core.twa_requant_valid &&
                (dut.u_processing_core.requant_phase_q == 4'd4 ||
                 dut.u_processing_core.requant_phase_qq == 4'd4) &&
                dut.u_processing_core.requant_ob_col_qq == '0 &&
                (dut.u_processing_core.requant_ob_row_q == '0 ||
                 dut.u_processing_core.requant_ob_row_q == 1 ||
                 dut.u_processing_core.requant_ob_row_q == 16 ||
                 dut.u_processing_core.requant_ob_row_q == 17 ||
                 dut.u_processing_core.requant_ob_row_qq == '0 ||
                 dut.u_processing_core.requant_ob_row_qq == 1 ||
                 dut.u_processing_core.requant_ob_row_qq == 16 ||
                 dut.u_processing_core.requant_ob_row_qq == 17) &&
                dbg_score_requant_count < 6) begin
                $display("[DBG] SCORE_REQUANT#%0d phase_q=%0d phase_qq=%0d row_q=%0d row_qq=%0d col_qq=%0d data0=%0d cycle=%0d",
                         dbg_score_requant_count,
                         dut.u_processing_core.requant_phase_q,
                         dut.u_processing_core.requant_phase_qq,
                         dut.u_processing_core.requant_ob_row_q,
                         dut.u_processing_core.requant_ob_row_qq,
                         dut.u_processing_core.requant_ob_col_qq,
                         dut.u_processing_core.twa_requant_data[0],
                         cycle_count);
                dbg_score_requant_count <= dbg_score_requant_count + 1;
            end

            if (dut.u_processing_core.sa_res_valid &&
                dut.u_processing_core.post_pipe_phase_q == 4'd6 &&
                dut.u_processing_core.ob_result_row_q == '0 &&
                (dut.u_processing_core.ob_result_col_q == '0 ||
                 dut.u_processing_core.ob_result_col_q == 16) &&
                dbg_z_post_count < 6) begin
                $display("[DBG] Z_POST#%0d head=%0d row=%0d col=%0d ab_col=%0d data0=%0d cycle=%0d",
                         dbg_z_post_count,
                         dut.active_head_id,
                         dut.u_processing_core.ob_result_row_q,
                         dut.u_processing_core.ob_result_col_q,
                         dut.agu_wr_ab_col,
                         dut.u_processing_core.post_requant_data[0],
                         cycle_count);
                dbg_z_post_count <= dbg_z_post_count + 1;
            end

            if (dut.u_processing_core.sa_res_valid &&
                !dbg_z_vec_done &&
                dut.active_head_id == '0 &&
                dut.u_processing_core.post_pipe_phase_q == 4'd6 &&
                dut.u_processing_core.ob_result_row_q == '0 &&
                dut.u_processing_core.ob_result_col_q == '0) begin
                $display("[DBG] Z_VEC row=0 col=0 d=%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
                         dut.u_processing_core.post_requant_data[0],
                         dut.u_processing_core.post_requant_data[1],
                         dut.u_processing_core.post_requant_data[2],
                         dut.u_processing_core.post_requant_data[3],
                         dut.u_processing_core.post_requant_data[4],
                         dut.u_processing_core.post_requant_data[5],
                         dut.u_processing_core.post_requant_data[6],
                         dut.u_processing_core.post_requant_data[7]);
                dbg_z_vec_done <= 1'b1;
            end

            if (dut.u_processing_core.sa_res_valid &&
                dut.u_processing_core.post_pipe_phase_q == 4'd9 &&
                dut.u_processing_core.ob_result_row_q == '0 &&
                (dut.u_processing_core.ob_result_col_q == '0 ||
                 dut.u_processing_core.ob_result_col_q == 16 ||
                 dut.u_processing_core.ob_result_col_q == 32 ||
                 dut.u_processing_core.ob_result_col_q == 48) &&
                dbg_mlp1_post_count < 4) begin
                $display("[DBG] MLP1_POST#%0d row=%0d col=%0d data0=%0d cycle=%0d",
                         dbg_mlp1_post_count,
                         dut.u_processing_core.ob_result_row_q,
                         dut.u_processing_core.ob_result_col_q,
                         dut.u_processing_core.post_requant_data[0],
                         cycle_count);
                dbg_mlp1_post_count <= dbg_mlp1_post_count + 1;
            end

            if (dut.u_processing_core.sa_pipe_valid_q &&
                dut.u_processing_core.ctrl_phase_id_q == 4'd9 &&
                dut.u_processing_core.sa_res_row_addr_q == '0 &&
                (dut.u_processing_core.sa_res_col_addr_q == '0 ||
                 dut.u_processing_core.sa_res_col_addr_q == 16 ||
                 dut.u_processing_core.sa_res_col_addr_q == 32 ||
                 dut.u_processing_core.sa_res_col_addr_q == 48) &&
                dbg_mlp1_raw_count < 4) begin
                $display("[DBG] MLP1_RAW#%0d row=%0d col=%0d sa0=%0d bias0=%0d twa0=%0d cycle=%0d",
                         dbg_mlp1_raw_count,
                         dut.u_processing_core.sa_res_row_addr_q,
                         dut.u_processing_core.sa_res_col_addr_q,
                         dut.u_processing_core.sa_res_data_q[0],
                         dut.u_processing_core.bias_rd_data[0],
                         dut.u_processing_core.twa_res_data[0],
                         cycle_count);
                dbg_mlp1_raw_count <= dbg_mlp1_raw_count + 1;
            end

            if (dut.u_processing_core.ctrl_phase_id == 4'd9 &&
                dut.u_processing_core.sa_feed_valid &&
                dut.u_processing_core.sa_a_row_addr == '0 &&
                dut.u_processing_core.sa_b_row_addr == '0 &&
                dbg_mlp1_feed_count < 6) begin
                $display("[DBG] MLP1_FEED#%0d a_row=%0d a_col=%0d a0=%0d b_row=%0d b_col=%0d b0=%0d cycle=%0d",
                         dbg_mlp1_feed_count,
                         dut.u_processing_core.sa_a_row_addr,
                         dut.u_processing_core.sa_a_col_addr,
                         dut.u_processing_core.ab_rd_b_data[0],
                         dut.u_processing_core.sa_b_row_addr,
                         dut.u_processing_core.sa_b_col_addr,
                         dut.u_processing_core.wt_row_rd_data[0],
                         cycle_count);
                dbg_mlp1_feed_count <= dbg_mlp1_feed_count + 1;
            end

            if (dut.u_processing_core.ctrl_phase_id == 4'd9 &&
                dut.u_processing_core.u_sa_driver.feed_valid_q &&
                dut.u_processing_core.u_sa_driver.b_col_addr == '0 &&
                dbg_mlp1_core_feed_count < 20) begin
                $display("[DBG] MLP1_CORE#%0d a0=%0d b0=%0d cycle=%0d",
                         dbg_mlp1_core_feed_count,
                         dut.u_processing_core.u_sa_driver.a_feed[0],
                         dut.u_processing_core.u_sa_driver.b_feed[0],
                         cycle_count);
                dbg_mlp1_core_feed_count <= dbg_mlp1_core_feed_count + 1;
            end

            if (dut.u_processing_core.ab_wr_en &&
                dut.u_processing_core.ctrl_phase_id == 4'd8 &&
                !dut.ctrl_norm_stage_is_mlp &&
                dut.agu_wr_ab_row == '0 &&
                (dut.agu_wr_ab_col == '0 ||
                 dut.agu_wr_ab_col == 16 ||
                 dut.agu_wr_ab_col == 32 ||
                 dut.agu_wr_ab_col == 48) &&
                dbg_norm1_wr_count < 4) begin
                $display("[DBG] NORM1_WR#%0d row=%0d col=%0d data0=%0d cycle=%0d",
                         dbg_norm1_wr_count,
                         dut.agu_wr_ab_row,
                         dut.agu_wr_ab_col,
                         dut.u_processing_core.nl_out_data[0],
                         cycle_count);
                dbg_norm1_wr_count <= dbg_norm1_wr_count + 1;
            end

            if (dut.u_processing_core.ctrl_phase_id == 4'd7 &&
                dut.u_processing_core.u_sa_driver.feed_valid_q &&
                dut.u_processing_core.u_sa_driver.b_col_addr == '0 &&
                dbg_proj_core_feed_count < 40) begin
                $display("[DBG] PROJ_CORE#%0d a0=%0d b0=%0d cycle=%0d",
                         dbg_proj_core_feed_count,
                         dut.u_processing_core.u_sa_driver.a_feed[0],
                         dut.u_processing_core.u_sa_driver.b_feed[0],
                         cycle_count);
                dbg_proj_core_feed_count <= dbg_proj_core_feed_count + 1;
            end

            if (dut.u_processing_core.ctrl_phase_id == 4'd7 &&
                dut.u_processing_core.u_sa_driver.feed_valid_q &&
                dut.u_processing_core.u_sa_driver.b_col_addr == '0 &&
                dbg_proj_abrd_count < 40) begin
                $display("[DBG] PROJ_ABRD#%0d sa_row=%0d sa_col=%0d ab_row=%0d ab_col=%0d ab0=%0d a0=%0d cycle=%0d",
                         dbg_proj_abrd_count,
                         dut.u_processing_core.sa_a_row_addr,
                         dut.u_processing_core.sa_a_col_addr,
                         dut.u_processing_core.ab_rd_a_row_addr,
                         dut.u_processing_core.ab_rd_a_col_addr,
                         dut.u_processing_core.ab_rd_a_data[0],
                         dut.u_processing_core.u_sa_driver.a_feed[0],
                         cycle_count);
                dbg_proj_abrd_count <= dbg_proj_abrd_count + 1;
            end

            if (dut.u_processing_core.ab_wr_en &&
                dut.u_processing_core.ctrl_phase_id == 4'd8 &&
                dut.ctrl_norm_stage_is_mlp &&
                dut.agu_wr_ab_row == '0 &&
                (dut.agu_wr_ab_col == '0 ||
                 dut.agu_wr_ab_col == 16 ||
                 dut.agu_wr_ab_col == 32 ||
                 dut.agu_wr_ab_col == 48) &&
                dbg_norm2_wr_count < 4) begin
                $display("[DBG] NORM2_WR#%0d row=%0d col=%0d data0=%0d cycle=%0d",
                         dbg_norm2_wr_count,
                         dut.agu_wr_ab_row,
                         dut.agu_wr_ab_col,
                         dut.u_processing_core.nl_out_data[0],
                         cycle_count);
                dbg_norm2_wr_count <= dbg_norm2_wr_count + 1;
            end

            if (dut.u_processing_core.ctrl_nl_valid_aligned &&
                dut.u_processing_core.ctrl_phase_id == 4'd8 &&
                dut.ctrl_norm_stage_is_mlp &&
                dut.u_processing_core.ctrl_nl_row_aligned == '0 &&
                (dut.u_processing_core.ctrl_nl_col_aligned == '0 ||
                 dut.u_processing_core.ctrl_nl_col_aligned == 16 ||
                 dut.u_processing_core.ctrl_nl_col_aligned == 32 ||
                 dut.u_processing_core.ctrl_nl_col_aligned == 48) &&
                dbg_norm2_in_count < 4) begin
                $display("[DBG] NORM2_IN#%0d row=%0d col=%0d data0=%0d cycle=%0d",
                         dbg_norm2_in_count,
                         dut.u_processing_core.ctrl_nl_row_aligned,
                         dut.u_processing_core.ctrl_nl_col_aligned,
                         dut.u_processing_core.nl_src_data[0],
                         cycle_count);
                dbg_norm2_in_count <= dbg_norm2_in_count + 1;
            end

            if (dut.u_processing_core.sa_res_valid &&
                dut.u_processing_core.post_pipe_phase_q == 4'd7 &&
                dut.u_processing_core.ob_result_row_q == '0 &&
                (dut.u_processing_core.ob_result_col_q == '0 ||
                 dut.u_processing_core.ob_result_col_q == 16 ||
                 dut.u_processing_core.ob_result_col_q == 32 ||
                 dut.u_processing_core.ob_result_col_q == 48) &&
                dbg_proj_post_count < 4) begin
                $display("[DBG] PROJ_POST#%0d row=%0d col=%0d linear0=%0d final0=%0d ra_q0=%0d ra_qq0=%0d ra_qqq0=%0d cycle=%0d",
                         dbg_proj_post_count,
                         dut.u_processing_core.ob_result_row_q,
                         dut.u_processing_core.ob_result_col_q,
                         dut.u_processing_core.post_pipe_twa_data_q[0],
                         dut.u_processing_core.post_requant_data[0],
                         dut.u_processing_core.residual_a_data_q[0],
                         dut.u_processing_core.residual_a_data_qq[0],
                         dut.u_processing_core.residual_a_data_qqq[0],
                         cycle_count);
                dbg_proj_post_count <= dbg_proj_post_count + 1;
            end

            if (dut.u_processing_core.sa_res_valid &&
                dut.u_processing_core.post_pipe_phase_q == 4'd11 &&
                dut.u_processing_core.ob_result_row_q == '0 &&
                (dut.u_processing_core.ob_result_col_q == '0 ||
                 dut.u_processing_core.ob_result_col_q == 16 ||
                 dut.u_processing_core.ob_result_col_q == 32 ||
                 dut.u_processing_core.ob_result_col_q == 48) &&
                dbg_mlp2_post_count < 4) begin
                $display("[DBG] MLP2_POST#%0d row=%0d col=%0d linear0=%0d final0=%0d ra_q0=%0d ra_qq0=%0d ra_qqq0=%0d cycle=%0d",
                         dbg_mlp2_post_count,
                         dut.u_processing_core.ob_result_row_q,
                         dut.u_processing_core.ob_result_col_q,
                         dut.u_processing_core.post_pipe_twa_data_q[0],
                         dut.u_processing_core.post_requant_data[0],
                         dut.u_processing_core.residual_a_data_q[0],
                         dut.u_processing_core.residual_a_data_qq[0],
                         dut.u_processing_core.residual_a_data_qqq[0],
                         cycle_count);
                dbg_mlp2_post_count <= dbg_mlp2_post_count + 1;
            end

            if (dut.u_processing_core.sa_res_valid &&
                dut.u_processing_core.post_pipe_phase_q == 4'd4 &&
                dut.u_processing_core.ob_result_col_q == '0 &&
                (dut.u_processing_core.ob_result_row_q == '0 ||
                 dut.u_processing_core.ob_result_row_q == 1 ||
                 dut.u_processing_core.ob_result_row_q == 16 ||
                 dut.u_processing_core.ob_result_row_q == 17) &&
                dbg_score_post_count < 4) begin
                $display("[DBG] SCORE_POST#%0d row=%0d col=%0d data0=%0d bias_q0=%0d bias_qq0=%0d bias_qqq0=%0d bias_post0=%0d bias_now0=%0d cycle=%0d",
                         dbg_score_post_count,
                         dut.u_processing_core.ob_result_row_q,
                         dut.u_processing_core.ob_result_col_q,
                         dut.u_processing_core.post_requant_data[0],
                         dut.u_processing_core.post_bias_data_q[0],
                         dut.u_processing_core.post_bias_data_qq[0],
                         dut.u_processing_core.post_bias_data_qqq[0],
                         dut.u_processing_core.post_pipe_bias_data_q[0],
                         dut.u_processing_core.bias_rd_data[0],
                         cycle_count);
                dbg_score_post_count <= dbg_score_post_count + 1;
            end

            if (dut.u_processing_core.ab_wr_en) begin
                if (dut.u_processing_core.ctrl_phase_id == 4'd6 &&
                    !dut.ctrl_sm_buf_write &&
                    dbg_z_wr_count < 8) begin
                    $display("[DBG] Z_WR#%0d wr_row=%0d wr_col=%0d out0=%0d cycle=%0d",
                             dbg_z_wr_count,
                             dut.agu_wr_ab_row,
                             dut.agu_wr_ab_col,
                             dut.u_processing_core.nl_out_data[0],
                             cycle_count);
                    dbg_z_wr_count <= dbg_z_wr_count + 1;
                end
                if (dut.u_processing_core.ctrl_phase_id == 4'd6 && dbg_z_src_count < 2) begin
                    $display("[DBG] Z_OUT#%0d data0=%0d mode=%0d sm_state=%0d sm_stream=%0b cycle=%0d",
                             dbg_z_src_count,
                             dut.u_processing_core.nl_out_data[0],
                             dut.ctrl_nl_mode,
                             dut.u_processing_core.u_nl_block.softmax_state_q,
                             dut.u_processing_core.u_nl_block.sm_stream_active,
                             cycle_count);
                    dbg_z_src_count <= dbg_z_src_count + 1;
                end
                if (dut.u_processing_core.ctrl_phase_id == 4'd6 &&
                    !dut.ctrl_sm_buf_write &&
                    dut.u_processing_core.ctrl_nl_valid_q &&
                    dbg_z_real_count < 4) begin
                    $display("[DBG] Z_REAL#%0d row=%0d col=%0d src0=%0d post0=%0d obb0=%0d use_twa=%0b ob_post=%0b agu_row=%0d agu_col=%0d obb_row=%0d obb_col=%0d cycle=%0d",
                             dbg_z_real_count,
                             dut.u_processing_core.ob_result_row_q,
                             dut.u_processing_core.ob_result_col_q,
                             dut.u_processing_core.nl_src_data[0],
                             dut.u_processing_core.post_requant_data[0],
                             dut.u_processing_core.ob_rd_b_data[0],
                             dut.u_processing_core.nl_use_twa_q,
                             dut.u_processing_core.ob_post_read_b_q,
                             dut.agu_rd_ob_row_addr,
                             dut.agu_rd_ob_col_addr,
                             dut.u_processing_core.ob_rd_b_row_addr_sel,
                             dut.u_processing_core.ob_rd_b_col_addr_sel,
                             cycle_count);
                    dbg_z_real_count <= dbg_z_real_count + 1;
                end
                if (dut.u_processing_core.ctrl_phase_id == 4'd1 && dbg_q_out_count < 1) begin
                    $display("[DBG] Q_OUT nl_out0=%0d valid=%0b ab_wr=%0b cycle=%0d",
                             dut.u_processing_core.nl_out_data[0],
                             dut.u_processing_core.nl_out_valid_raw,
                             dut.u_processing_core.ab_wr_en,
                             cycle_count);
                    dbg_q_out_count <= dbg_q_out_count + 1;
                end
                for (int lane = 0; lane < SA_DIM; lane++) begin
                    unique case (dut.u_processing_core.ctrl_phase_id)
                        4'd1:  dump_debug_lane(dbg_q_fd, dut.u_processing_core.nl_out_data[lane]);
                        4'd2:  dump_debug_lane(dbg_k_fd, dut.u_processing_core.nl_out_data[lane]);
                        4'd3:  dump_debug_lane(dbg_v_fd, dut.u_processing_core.nl_out_data[lane]);
                        4'd6:  dump_debug_lane(dbg_z_fd, dut.u_processing_core.nl_out_data[lane]);
                        4'd8: begin
                            if (dut.ctrl_norm_stage_is_mlp)
                                dump_debug_lane(dbg_norm2_fd, dut.u_processing_core.nl_out_data[lane]);
                            else
                                dump_debug_lane(dbg_norm1_fd, dut.u_processing_core.nl_out_data[lane]);
                        end
                        4'd9:  dump_debug_lane(dbg_mlp_act_fd, dut.u_processing_core.nl_out_data[lane]);
                        4'd11: dump_debug_lane(dbg_final_fd, dut.u_processing_core.nl_out_data[lane]);
                        default: ;
                    endcase
                end
            end

            if (dut.u_processing_core.ctrl_phase_id == 4'd6 &&
                dut.ctrl_nl_valid &&
                dbg_pv_in_count < 8) begin
                $display("[DBG] PV_IN#%0d in_row=%0d in_col=%0d sm_wr=%0b sa_last=%0b sa_busy=%0b cycle=%0d",
                         dbg_pv_in_count,
                         dut.ctrl_nl_in_row,
                         dut.ctrl_nl_in_col,
                         dut.ctrl_sm_buf_write,
                         dut.u_processing_core.sa_res_last,
                         dut.u_processing_core.sa_busy,
                         cycle_count);
                dbg_pv_in_count <= dbg_pv_in_count + 1;
            end

            if (dut.u_processing_core.ctrl_phase_id == 4'd6 &&
                (dut.ctrl_nl_valid ||
                 dut.u_processing_core.ctrl_nl_valid_q ||
                 dut.u_processing_core.u_nl_block.nl_pipe_valid_q ||
                 dut.u_processing_core.nl_out_valid_raw) &&
                dbg_pv_pipe_count < 8) begin
                $display("[DBG] PV_PIPE#%0d cv=%0b cvq=%0b obp=%0b obb0=%0d src0=%0d npv=%0b np0=%0d nov=%0b no0=%0d cycle=%0d",
                         dbg_pv_pipe_count,
                         dut.ctrl_nl_valid,
                         dut.u_processing_core.ctrl_nl_valid_q,
                         dut.u_processing_core.ob_post_read_b,
                         dut.u_processing_core.ob_rd_b_data[0],
                         dut.u_processing_core.nl_src_data[0],
                         dut.u_processing_core.u_nl_block.nl_pipe_valid_q,
                         dut.u_processing_core.u_nl_block.nl_pipe_data_q[0],
                         dut.u_processing_core.nl_out_valid_raw,
                         dut.u_processing_core.nl_out_data[0],
                         cycle_count);
                dbg_pv_pipe_count <= dbg_pv_pipe_count + 1;
            end

            if (dut.u_processing_core.ctrl_nl_valid_aligned &&
                dut.u_processing_core.ctrl_phase_id == 4'd8 &&
                !dut.ctrl_norm_stage_is_mlp) begin
                for (int lane = 0; lane < SA_DIM; lane++)
                    dump_debug_lane(dbg_norm1_in_fd, dut.u_processing_core.nl_src_data[lane]);
            end

            if (dut.u_processing_core.ctrl_nl_valid_aligned &&
                dut.u_processing_core.ctrl_phase_id == 4'd8 &&
                dut.ctrl_norm_stage_is_mlp) begin
                for (int lane = 0; lane < SA_DIM; lane++)
                    dump_debug_lane(dbg_norm2_in_fd, dut.u_processing_core.nl_src_data[lane]);
            end

            if (dut.u_processing_core.ctrl_nl_valid_aligned &&
                dut.u_processing_core.ctrl_phase_id == 4'd9) begin
                for (int lane = 0; lane < SA_DIM; lane++)
                    dump_debug_lane(dbg_mlp1_fd, dut.u_processing_core.nl_src_data[lane]);
            end

            if (dut.u_processing_core.ctrl_nl_valid_aligned &&
                dut.u_processing_core.ctrl_phase_id == 4'd4) begin
                for (int lane = 0; lane < SA_DIM; lane++) begin
                    dump_debug_lane(dbg_scores_base_fd, dut.u_processing_core.twa_requant_data[lane]);
                    dump_debug_lane(dbg_scores_corr_fd, dut.u_processing_core.post_requant_bias_q[lane][7:0]);
                    dump_debug_lane(dbg_scores_fd, dut.u_processing_core.nl_src_data[lane]);
                end
            end

            if (dut.u_processing_core.twa_requant_valid &&
                dut.u_processing_core.requant_phase_id_q == 4'd4 &&
                dbg_score_chunk_count < 4) begin
                $display("[DBG] SCORE_CHUNK#%0d raw_row=%0d raw_col=%0d q_row=%0d q_col=%0d bias_sel_row=%0d bias_base=%0d rd_addr0=%0d rd_bank0=%0d rd_bankq0=%0d bank2_addr=%0d bank2_rdq=%0d bank2_mem72=%0d bias_now[0]=%0d bias_now[15]=%0d bias_q[0]=%0d bias_q[15]=%0d base[0]=%0d base[15]=%0d score[0]=%0d score[15]=%0d",
                         dbg_score_chunk_count,
                         dut.u_processing_core.sa_res_row_addr,
                         dut.u_processing_core.sa_res_col_addr,
                         dut.u_processing_core.sa_res_row_addr_q,
                         dut.u_processing_core.sa_res_col_addr_q,
                         dut.u_processing_core.bias_rd_row_addr_sel,
                         dut.agu_rd_bias_base,
                         dut.u_processing_core.u_bias_buf.u_bram_sp.rd_addr[0],
                         dut.u_processing_core.u_bias_buf.u_bram_sp.rd_bank[0],
                         dut.u_processing_core.u_bias_buf.u_bram_sp.rd_bank_q[0],
                         dut.u_processing_core.u_bias_buf.u_bram_sp.g_bank[2].bank_rd_addr_sel,
                         dut.u_processing_core.u_bias_buf.u_bram_sp.g_bank[2].rd_q,
                         dut.u_processing_core.u_bias_buf.u_bram_sp.g_bank[2].mem[72],
                         dut.u_processing_core.bias_rd_data[0],
                         dut.u_processing_core.bias_rd_data[15],
                         dut.u_processing_core.post_requant_bias_q[0],
                         dut.u_processing_core.post_requant_bias_q[15],
                         dut.u_processing_core.twa_requant_data[0],
                         dut.u_processing_core.twa_requant_data[15],
                         dut.u_processing_core.nl_src_data[0],
                         dut.u_processing_core.nl_src_data[15]);
                dbg_score_chunk_count <= dbg_score_chunk_count + 1;
            end

            if (dut.u_processing_core.sm_score_wr_en) begin
                for (int lane = 0; lane < SA_DIM; lane++)
                    dump_debug_lane(dbg_softmax_fd, dut.u_processing_core.nl_out_data[lane]);
            end

            if (dut.u_processing_core.u_nl_block.am_row_valid_in) begin
                for (int elem = 0; elem < SM_VECTOR_DIM; elem++)
                    dump_debug_lane(dbg_softmax_dispatch_fd, dut.u_processing_core.u_nl_block.svb_dispatch_data[elem]);
            end

            if (dut.u_processing_core.u_nl_block.am_row_valid_out) begin
                for (int elem = 0; elem < SM_VECTOR_DIM; elem++) begin
                    dump_debug_lane(dbg_softmax_am_fd, dut.u_processing_core.u_nl_block.am_data_out[elem]);
                    dump_debug_lane(dbg_softmax_centered_fd, dut.u_processing_core.u_nl_block.u_softmax.softmax_in_vec[elem]);
                    if (dbg_softmax_scaled_fd)
                        $fdisplay(dbg_softmax_scaled_fd, "%02h", dut.u_processing_core.u_nl_block.u_softmax.softmax_in_vec_u[elem]);
                    if (dbg_softmax_mask_fd)
                        $fdisplay(dbg_softmax_mask_fd, "%01h", dut.u_processing_core.u_nl_block.sm_mask_in[elem]);
                end
                if (dbg_softmax_sum_fd)
                    $fdisplay(dbg_softmax_sum_fd, "%04h", dut.u_processing_core.u_nl_block.u_softmax.exp_sum);
                dump_debug_lane(dbg_softmax_max_fd, dut.u_processing_core.u_nl_block.u_softmax.i_softmax_input_vectors.out_max);
            end

            if (dut.u_processing_core.u_nl_block.softmax_state_q == 3'd3) begin
                for (int elem = 0; elem < SM_VECTOR_DIM; elem++)
                    if (dbg_softmax_capture_fd)
                        $fdisplay(dbg_softmax_capture_fd, "%02h", dut.u_processing_core.u_nl_block.sm_out_unsigned[elem]);
                if (dbg_softmax_capture_fd)
                    $fdisplay(dbg_softmax_capture_fd, "am0=%02h max=%02h centered0=%02h scaled0=%02h",
                              dut.u_processing_core.u_nl_block.sm_eval_data[0],
                              dut.u_processing_core.u_nl_block.u_softmax.i_softmax_input_vectors.out_max,
                              dut.u_processing_core.u_nl_block.u_softmax.softmax_in_vec[0],
                              dut.u_processing_core.u_nl_block.u_softmax.softmax_in_vec_u[0]);
            end

            if (dut.u_processing_core.ob_wr_en && dut.u_processing_core.requant_phase_id_q == 4'd7) begin
                for (int lane = 0; lane < SA_DIM; lane++) begin
                    dump_debug_lane(dbg_proj_linear_fd, dut.u_processing_core.twa_requant_data[lane]);
                    dump_debug_lane(dbg_proj_resid_fd, dut.u_processing_core.ob_wr_data[lane]);
                end
            end

            if (dut.u_processing_core.ob_wr_en && dut.u_processing_core.requant_phase_id_q == 4'd11) begin
                for (int lane = 0; lane < SA_DIM; lane++)
                    dump_debug_lane(dbg_mlp2_linear_fd, dut.u_processing_core.twa_requant_data[lane]);
            end

        end
    end

    task automatic program_config();
        int cfg_c;
        int cfg_c_mlp;
        int cfg_heads;
        int cfg_head_dim_local;
        int cfg_ln_chunks_expected;

        $display("[%0t] Applying runtime config inputs", $time);

        @(negedge clk);
        cfg_M = DIM_WIDTH'(cfg_words[2]);
        cfg_C = DIM_WIDTH'(cfg_words[3]);
        cfg_C_mlp = DIM_WIDTH'(cfg_words[4]);
        cfg_num_heads = DIM_WIDTH'(cfg_words[5]);
        cfg_head_dim = DIM_WIDTH'(cfg_words[6]);
        cfg_use_relu = cfg_words[7][0];
        for (int slot = 0; slot < 2; slot++) begin
            cfg_residual_enable[slot] = mem_residual_enable[slot][0];
            cfg_residual_a_multiplier[slot] = $signed(mem_residual_a_multiplier[slot]);
            cfg_residual_a_shift[slot] = mem_residual_a_shift[slot];
            cfg_residual_a_zero_point[slot] = $signed(mem_residual_a_zero_point[slot]);
            cfg_residual_b_multiplier[slot] = $signed(mem_residual_b_multiplier[slot]);
            cfg_residual_b_shift[slot] = mem_residual_b_shift[slot];
            cfg_residual_b_zero_point[slot] = $signed(mem_residual_b_zero_point[slot]);
            cfg_residual_out_zero_point[slot] = $signed(mem_residual_out_zero_point[slot]);
        end
        cfg_ln_num_chunks = LN_CHUNK_CNT_W'(cfg_words[17]);
        cfg_ln1_z_x     = cfg_words[18][7:0];
        cfg_ln1_z_y     = cfg_words[18][15:8];
        cfg_ln1_n_gamma = cfg_words[18][20:16];
        cfg_ln2_z_x     = cfg_words[48][7:0];
        cfg_ln2_z_y     = cfg_words[48][15:8];
        cfg_ln2_n_gamma = cfg_words[48][20:16];
        cfg_am_use_shift_win = cfg_words[38][0];
        cfg_am_is_last_row_win = cfg_words[23][0];
        cfg_am_is_last_col_win = cfg_words[24][0];
        cfg_softmax_input_scale_m = $signed(cfg_words[39]);
        cfg_softmax_input_scale_shift = $signed(cfg_words[40][7:0]);

        cfg_c = int'(cfg_words[3]);
        cfg_c_mlp = int'(cfg_words[4]);
        cfg_heads = int'(cfg_words[5]);
        cfg_head_dim_local = int'(cfg_words[6]);
        cfg_ln_chunks_expected = (cfg_c + SA_DIM - 1) / SA_DIM;

        if (cfg_words[2] != M_DIM ||
            cfg_c > MAX_C_DIM || cfg_c_mlp > MAX_C_MLP_DIM ||
            cfg_heads > MAX_NUM_HEADS || cfg_head_dim_local > MAX_HEAD_DIM ||
            int'(cfg_words[17]) > MAX_LN_NUM_CHUNKS ||
            (cfg_c % SA_DIM) != 0 || (cfg_c_mlp % SA_DIM) != 0 ||
            int'(cfg_words[17]) != cfg_ln_chunks_expected) begin
            $display("[%0t] ERROR: config_words.mem exceeds tb_via_top bench capacities", $time);
            $finish;
        end
    endtask

    task automatic idle_dma_bus(input int cycles);
        for (int cyc = 0; cyc < cycles; cyc++) begin
            @(negedge clk);
            fmib_wr_en = 1'b0;
            wt_wr_en = 1'b0;
            bias_wr_en = 1'b0;
            ln_param_wr_en = 1'b0;
            requant_param_wr_en = 1'b0;
        end
    endtask

    function automatic int requant_phase_channels(input int phase);
        case (phase)
            4:  requant_phase_channels = M_DIM;
            6:  requant_phase_channels = vec_head_dim();
            9:  requant_phase_channels = vec_c_mlp_dim();
            default: requant_phase_channels = vec_c_dim();
        endcase
    endfunction

    task automatic load_requant_params(input logic slot, input int phase, input int row_base);
        int channels;
        int rows;
        int window_rows;
        int idx;

        channels = requant_phase_channels(phase);
        rows = (channels + SA_DIM - 1) / SA_DIM;
        if (row_base >= rows) begin
            $fatal(1, "[%0t] Mock DMA REQUANT out-of-range row_base=%0d phase=%0d rows=%0d",
                   $time, row_base, phase, rows);
        end
        window_rows = rows - row_base;
        if (window_rows > SA_DIM)
            window_rows = SA_DIM;

        $display("[%0t] Mock DMA REQUANT phase=%0d slot=%0d row_base=%0d window_rows=%0d channels=%0d",
                 $time, phase, slot, row_base, window_rows, channels);
        for (int row = 0; row < window_rows; row++) begin
            logic [REQUANT_ROW_W-1:0] packed_row;

            packed_row = '0;
            for (int lane = 0; lane < SA_DIM; lane++) begin
                int channel;
                channel = (row_base + row) * SA_DIM + lane;
                idx = phase * REQUANT_CHANNELS + ((channel < channels) ? channel : ((channels > 0) ? (channels - 1) : 0));
                packed_row[lane*32 +: 32] = mem_requant_multiplier[idx];
                packed_row[SA_DIM*32 + lane*8 +: 8] = mem_requant_shift[idx];
                packed_row[SA_DIM*(32 + 8) + lane*DATA_WIDTH +: DATA_WIDTH] = mem_requant_zero_point[idx];
                packed_row[SA_DIM*(32 + 8 + DATA_WIDTH) + lane] = mem_requant_use_dyadic[idx][0];
            end

            idle_dma_bus(0);
            @(negedge clk);
            requant_param_wr_en = 1'b1;
            requant_param_wr_slot = slot;
            requant_param_wr_addr = REQUANT_PARAM_ADDR_W'(row);
            requant_param_wr_data = packed_row;
        end

        @(negedge clk);
        requant_param_wr_en = 1'b0;
        requant_param_wr_slot = '0;
        requant_param_wr_addr = '0;
        requant_param_wr_data = '0;
    endtask

    task automatic load_fmib_window();
        int c_dim;

        c_dim = vec_c_dim();
        $display("[%0t] Mock DMA FMIB window (%0d M-tiles x %0d C)",
                 $time, M_TILES, c_dim);
        for (int mt = 0; mt < M_TILES; mt++) begin
            for (int col = 0; col < c_dim; col++) begin
                idle_dma_bus(XFER_CYCLES_PER_LINE - 1);
                @(negedge clk);
                fmib_wr_en = 1'b1;
                fmib_wr_row_addr = FMIB_ADDR_W'(mt * SA_DIM);
                fmib_wr_col_addr = FMIB_ADDR_W'(col);
                for (int lane = 0; lane < SA_DIM; lane++)
                    fmib_wr_data[lane] = $signed(mem_fmib_x[(mt*c_dim + col)*SA_DIM + lane]);
            end
        end
        @(negedge clk);
        fmib_wr_en = 1'b0;
        fmib_wr_row_addr = '0;
        fmib_wr_col_addr = '0;
        for (int lane = 0; lane < SA_DIM; lane++)
            fmib_wr_data[lane] = '0;
    endtask

    task automatic service_fmib_xfer();
        case (fmib_xfer_idx)
            0: load_fmib_window();
            default: begin
                $display("[%0t] ERROR: unexpected FMIB xfer index %0d", $time, fmib_xfer_idx);
                $finish;
            end
        endcase
        fmib_xfer_idx++;
    endtask

    task automatic load_weight_tile(input int sel, input int rows, input int cols, input string name, input int tile_col);
        $display("[%0t] Mock DMA WT[%0d] %-5s tile_col=%0d rows=%0d cols=%0d", $time, sel, name, tile_col, rows, cols);
        for (int row = 0; row < rows; row++) begin
            idle_dma_bus(XFER_CYCLES_PER_LINE - 1);
            @(negedge clk);
            wt_wr_en = 1'b1;
            wt_wr_row_addr = WT_ADDR_W'(row);
            wt_wr_col_addr = '0;
            for (int lane = 0; lane < SA_DIM; lane++) begin
                int col;
                col = tile_col + lane;
                wt_wr_data[lane] = (col < cols) ? wt_byte(sel, row*cols + col) : '0;
            end
        end
        @(negedge clk);
        wt_wr_en = 1'b0;
        wt_wr_row_addr = '0;
        wt_wr_col_addr = '0;
        for (int lane = 0; lane < SA_DIM; lane++)
            wt_wr_data[lane] = '0;
    endtask

    task automatic load_bias_vector(input int sel, input int length, input string name);
        int chunks;
        chunks = (length + SA_DIM - 1) / SA_DIM;
        $display("[%0t] Mock DMA BIAS[%0d] %-5s length=%0d", $time, sel, name, length);
        for (int chunk = 0; chunk < chunks; chunk++) begin
            idle_dma_bus(XFER_CYCLES_PER_BIAS_LINE - 1);
            @(negedge clk);
            bias_wr_en = 1'b1;
            bias_wr_row_addr = '0;
            bias_wr_col_addr = BIAS_ADDR_W'(chunk * SA_DIM);
            for (int lane = 0; lane < SA_DIM; lane++) begin
                int col;
                col = chunk * SA_DIM + lane;
                bias_wr_data[lane] = (col < length) ? bias_word(sel, col) : '0;
            end
        end
        @(negedge clk);
        bias_wr_en = 1'b0;
        bias_wr_row_addr = '0;
        bias_wr_col_addr = '0;
        for (int lane = 0; lane < SA_DIM; lane++)
            bias_wr_data[lane] = '0;
    endtask

    task automatic load_rpb_matrix(input int head_id);
        $display("[%0t] Mock DMA BIAS RPB head=%0d rows=%0d stride=%0d", $time, head_id, SM_VECTOR_DIM, RPB_ROW_STRIDE);
        for (int row = 0; row < SM_VECTOR_DIM; row++) begin
            for (int chunk = 0; chunk < RPB_ROW_WORDS; chunk++) begin
                idle_dma_bus(XFER_CYCLES_PER_BIAS_LINE - 1);
                @(negedge clk);
                bias_wr_en = 1'b1;
                bias_wr_row_addr = BIAS_ADDR_W'(row);
                bias_wr_col_addr = BIAS_ADDR_W'(chunk * SA_DIM);
                for (int lane = 0; lane < SA_DIM; lane++) begin
                    int col;
                    int idx;
                    col = chunk * SA_DIM + lane;
                    idx = head_id * SM_VECTOR_DIM * RPB_ROW_STRIDE + row * RPB_ROW_STRIDE + col;
                    bias_wr_data[lane] = (col < SM_VECTOR_DIM) ? $signed(mem_b_rpb[idx]) : '0;
                end
            end
        end
        if (head_id == 0) begin
            $display("[DBG] RPB_STORE head0 lane0 rows0..3 = %0d %0d %0d %0d",
                     dut.u_processing_core.u_bias_buf.u_bram_sp.g_bank[0].mem[BIAS_RPB_BASE],
                     dut.u_processing_core.u_bias_buf.u_bram_sp.g_bank[1].mem[BIAS_RPB_BASE + 4],
                     dut.u_processing_core.u_bias_buf.u_bram_sp.g_bank[2].mem[BIAS_RPB_BASE + 8],
                     dut.u_processing_core.u_bias_buf.u_bram_sp.g_bank[3].mem[BIAS_RPB_BASE + 12]);
        end
        @(negedge clk);
        bias_wr_en = 1'b0;
        bias_wr_row_addr = '0;
        bias_wr_col_addr = '0;
        for (int lane = 0; lane < SA_DIM; lane++)
            bias_wr_data[lane] = '0;
    endtask

    task automatic load_ln_params(input int sel, input string name);
        int ln_chunks;

        ln_chunks = vec_ln_num_chunks();
        $display("[%0t] Mock DMA LN[%0d] %-5s chunks=%0d", $time, sel, name, ln_chunks);
        for (int chunk = 0; chunk < ln_chunks; chunk++) begin
            idle_dma_bus(LN_XFER_CYCLES_PER_ROW - 1);
            @(negedge clk);
            ln_param_wr_en = 1'b1;
            ln_param_wr_addr = LN_PARAM_ADDR_W'(chunk);
            ln_param_wr_data = (sel == 0) ? mem_ln1[chunk] : mem_ln2[chunk];
        end
        @(negedge clk);
        ln_param_wr_en = 1'b0;
        ln_param_wr_addr = '0;
        ln_param_wr_data = '0;
    endtask

    task automatic service_weight_xfer();
        case (ctrl_mem_target_phase)
            4'd1:  load_weight_tile(0, vec_c_dim(),     vec_c_dim(),     "Q",    int'(ctrl_mem_wt_tile_col));
            4'd2:  load_weight_tile(1, vec_c_dim(),     vec_c_dim(),     "K",    int'(ctrl_mem_wt_tile_col));
            4'd3:  load_weight_tile(2, vec_c_dim(),     vec_c_dim(),     "V",    int'(ctrl_mem_wt_tile_col));
            4'd7:  load_weight_tile(3, vec_c_dim(),     vec_c_dim(),     "O",    int'(ctrl_mem_wt_tile_col));
            4'd9:  load_weight_tile(4, vec_c_dim(),     vec_c_mlp_dim(), "MLP1", int'(ctrl_mem_wt_tile_col));
            4'd11: load_weight_tile(5, vec_c_mlp_dim(), vec_c_dim(),     "MLP2", int'(ctrl_mem_wt_tile_col));
            default: begin
                $display("[%0t] ERROR: unexpected WT target phase %0d tile_col=%0d", $time, ctrl_mem_target_phase, ctrl_mem_wt_tile_col);
                $finish;
            end
        endcase
        wt_xfer_idx++;
    endtask

    task automatic service_bias_xfer();
        case (ctrl_mem_target_phase)
            4'd1:  load_bias_vector(0, vec_c_dim(), "Q");
            4'd2:  load_bias_vector(1, vec_c_dim(), "K");
            4'd3:  load_bias_vector(2, vec_c_dim(), "V");
            4'd4:  load_rpb_matrix(int'(ctrl_active_head_id));
            4'd7:  load_bias_vector(3, vec_c_dim(), "O");
            4'd9:  load_bias_vector(4, vec_c_mlp_dim(), "MLP1");
            4'd11: load_bias_vector(5, vec_c_dim(), "MLP2");
            default: begin
                $display("[%0t] ERROR: unexpected BIAS target phase %0d index %0d", $time, ctrl_mem_target_phase, bias_xfer_idx);
                $finish;
            end
        endcase
        bias_xfer_idx++;
    endtask

    task automatic service_ln_xfer();
        case (ln_xfer_idx)
            0: load_ln_params(0, "NORM1");
            1: load_ln_params(1, "NORM2");
            default: begin
                $display("[%0t] ERROR: unexpected LN xfer index %0d", $time, ln_xfer_idx);
                $finish;
            end
        endcase
        ln_xfer_idx++;
    endtask

    task automatic service_requant_xfer();
        load_requant_params(ctrl_mem_requant_wr_slot, int'(ctrl_mem_target_phase), int'(ctrl_mem_requant_row_base));
    endtask

    task automatic service_write_xfer();
        $display("[%0t] Mock DMA WRITEBACK from AB_OUT", $time);
        idle_dma_bus(vec_writeback_beats() * XFER_CYCLES_PER_LINE);
        write_xfer_count++;
    endtask

    task automatic finish_xfer();
        @(negedge clk);
        xfer_busy = 1'b0;
        xfer_done = 1'b1;
        @(negedge clk);
        xfer_done = 1'b0;
    endtask

    task automatic service_xfer(input logic [2:0] req_type);
        xfer_busy = 1'b1;
        case (req_type)
            XFER_FMIB: service_fmib_xfer();
            XFER_WT:   service_weight_xfer();
            XFER_BIAS: service_bias_xfer();
            XFER_LN:   service_ln_xfer();
            XFER_WRITE: service_write_xfer();
            XFER_REQUANT: service_requant_xfer();
            default: begin
                $display("[%0t] ERROR: unsupported xfer_type=%03b", $time, req_type);
                $finish;
            end
        endcase
        finish_xfer();
    endtask

    initial begin : mock_memory_responder
        xfer_busy = 1'b0;
        xfer_done = 1'b0;
        fmib_xfer_idx = 0;
        wt_xfer_idx = 0;
        bias_xfer_idx = 0;
        ln_xfer_idx = 0;
        write_xfer_count = 0;
        wait (rst_n === 1'b1);
        forever begin
            @(posedge clk);
            if (xfer_start && !xfer_busy)
                service_xfer(xfer_type);
        end
    end

    task automatic launch_and_wait_done();
        int start_cycle;
        int end_cycle;
        $display("[%0t] Starting via_top", $time);
        @(negedge clk);
        start = 1'b1;
        start_cycle = cycle_count;
        @(negedge clk);
        start = 1'b0;

        fork
            begin : wait_done_block
                wait (done === 1'b1);
                end_cycle = cycle_count;
                $display("[%0t] via_top done after %0d cycles", $time, end_cycle - start_cycle);
            end
            begin : watchdog_block
                repeat (2_000_000) @(posedge clk);
                $display("[%0t] ERROR: via_top watchdog timeout", $time);
                dump_timeout_status();
                $finish;
            end
        join_any
        disable fork;
        repeat (8) @(posedge clk);
    endtask

    task automatic readback_and_check();
        int c_dim;
        int c_chunks;
        int actual_fd;

        c_dim = vec_c_dim();
        c_chunks = vec_c_chunks();
        err_cnt = 0;
        chk_cnt = 0;
        unknown_cnt = 0;
        value_err_cnt = 0;
        for (int row = 0; row < M_DIM; row++)
            row_err_cnt[row] = 0;
        for (int col = 0; col < c_dim; col++)
            col_err_cnt[col] = 0;

        actual_fd = $fopen({vec_dir, "/actual_final.mem"}, "w");
        $display("[%0t] Reading AB OUT slot through via_top Port C", $time);
        for (int row = 0; row < M_DIM; row++) begin
            for (int chunk = 0; chunk < c_chunks; chunk++) begin
                @(negedge clk);
                ab_rd_row = AB_ADDR_W'(row);
                ab_rd_col = AB_ADDR_W'(chunk * SA_DIM);
                @(posedge clk);
                @(posedge clk);
                for (int lane = 0; lane < SA_DIM; lane++) begin
                    int col;
                    logic signed [7:0] got;
                    logic signed [7:0] exp;
                    col = chunk * SA_DIM + lane;
                    if (col >= c_dim)
                        continue;
                    got = ab_rd_data[lane];
                    exp = $signed(mem_expect[row*c_dim + col]);
                    if (actual_fd)
                        $fdisplay(actual_fd, "%02h", got);
                    chk_cnt++;
                    if ($isunknown(got) || got !== exp) begin
                        row_err_cnt[row]++;
                        col_err_cnt[col]++;
                        if ($isunknown(got))
                            unknown_cnt++;
                        else
                            value_err_cnt++;
                        if (err_cnt < 64)
                            $display("[%0t] MISMATCH row=%0d col=%0d got=%0d exp=%0d raw=%b",
                                     $time, row, col, $signed(got), $signed(exp), got);
                        err_cnt++;
                    end
                end
            end
        end
        if (actual_fd)
            $fclose(actual_fd);
        $display("[%0t] Readback complete: %0d/%0d mismatches (unknown=%0d value=%0d)",
                 $time, err_cnt, chk_cnt, unknown_cnt, value_err_cnt);
        for (int row = 0; row < M_DIM; row++) begin
            if (row_err_cnt[row] != 0)
                $display("  ROW_ERR row=%0d count=%0d", row, row_err_cnt[row]);
        end
        for (int col = 0; col < c_dim; col++) begin
            if (col_err_cnt[col] != 0)
                $display("  COL_ERR col=%0d count=%0d", col, col_err_cnt[col]);
        end
    endtask

    initial begin
        if ($test$plusargs("DUMP")) begin
            $dumpfile("tb_via_top.vcd");
            $dumpvars(0, tb_via_top);
        end

        load_vector_files();
        $display("[%0t] TB PARAMS: WT_DEPTH=%0d WT_ADDR_W=%0d DUT_WT_ADDR_W=%0d CORE_WT_ADDR_W=%0d BIAS_ADDR_W=%0d DUT_BIAS_ADDR_W=%0d CORE_BIAS_ADDR_W=%0d OB_DEPTH=%0d OB_ADDR_W=%0d DUT_OB_ADDR_W=%0d CORE_OB_ADDR_W=%0d AB_DEPTH=%0d AB_ADDR_W=%0d DUT_AB_ADDR_W=%0d CORE_AB_ADDR_W=%0d AB_SLOT_WORDS=%0d ROW_STRIDES fmib/wt/bias/ob/ab=%0d/%0d/%0d/%0d/%0d CORE=%0d/%0d/%0d/%0d/%0d",
                 $time,
                 WT_DEPTH,
                 WT_ADDR_W,
                 dut.WT_ADDR_W,
                 dut.u_processing_core.WT_ADDR_W,
                 BIAS_ADDR_W,
                 dut.BIAS_ADDR_W,
                 dut.u_processing_core.BIAS_ADDR_W,
                 OB_DEPTH,
                 OB_ADDR_W,
                 dut.OB_ADDR_W,
                 dut.u_processing_core.OB_ADDR_W,
                 AB_DEPTH,
                 AB_ADDR_W,
                 dut.AB_ADDR_W,
                 dut.u_processing_core.AB_ADDR_W,
                 AB_SLOT_WORDS,
                 FMIB_ROW_STRIDE,
                 WT_ROW_STRIDE,
                 BIAS_ROW_STRIDE,
                 OB_ROW_STRIDE,
                 AB_ROW_STRIDE,
                 dut.u_processing_core.FMIB_ROW_STRIDE,
                 dut.u_processing_core.WT_ROW_STRIDE,
                 dut.u_processing_core.BIAS_ROW_STRIDE,
                 dut.u_processing_core.OB_ROW_STRIDE,
                 dut.u_processing_core.AB_ROW_STRIDE);
        $display("[%0t] AXI model: bus_bits=%0d xfer_cycles_per_line=%0d ln_row_cycles=%0d",
                 $time,
                 AXI_BUS_BIT_DIM,
                 XFER_CYCLES_PER_LINE,
                 LN_XFER_CYCLES_PER_ROW);
        clear_drivers();
        rst_n = 1'b0;
        repeat (10) @(posedge clk);
        rst_n = 1'b1;
        repeat (5) @(posedge clk);

        program_config();
        repeat (4) @(posedge clk);

        launch_and_wait_done();
        if (write_xfer_count != 1) begin
            $display("[%0t] ERROR: expected exactly 1 controller writeback xfer, saw %0d",
                     $time, write_xfer_count);
            $finish;
        end
        readback_and_check();

        if (err_cnt == 0)
            $display("\n*** VIA_TOP TEST PASSED *** (%0d checks)\n", chk_cnt);
        else
            $display("\n*** VIA_TOP TEST FAILED *** (%0d/%0d mismatches)\n", err_cnt, chk_cnt);

        $finish;
    end

endmodule
