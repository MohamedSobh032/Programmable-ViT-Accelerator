`timescale 1ns/1ps

module tb_via_top;
    localparam int DATA_WIDTH = 8;
    localparam int ACC_WIDTH  = 32;
    localparam int DIM_WIDTH  = 16;
    localparam int SA_DIM     = 16;

    localparam int M_DIM        = 49;
    localparam int C_DIM        = 96;
    localparam int C_MLP_DIM    = 384;
    localparam int NUM_HEADS    = 3;
    localparam int HEAD_DIM     = 32;
    localparam int LN_NUM_CHUNKS = C_DIM / SA_DIM;
    localparam int LN_RECIP_C    = 683;

    localparam int SM_VECTOR_DIM = 49;
    localparam int SM_ROW_LEN_W  = $clog2(SM_VECTOR_DIM + 1);

    localparam int LN_MAX_CHUNKS  = 96;
    localparam int LN_PARAM_DEPTH = 1024;
    localparam int LN_CHUNK_CNT_W = $clog2(LN_MAX_CHUNKS + 1);
    localparam int LN_PARAM_ADDR_W = $clog2(LN_MAX_CHUNKS);
    localparam int LN_PARAM_ROW_W  = 2 * SA_DIM * DATA_WIDTH;

    localparam int C_CHUNKS     = C_DIM / SA_DIM;
    localparam int C_MLP_CHUNKS = C_MLP_DIM / SA_DIM;
    localparam int M_TILES      = (M_DIM + SA_DIM - 1) / SA_DIM;

    localparam int FMIB_ROW_STRIDE = C_DIM;
    localparam int WT_ROW_STRIDE   = C_MLP_DIM;
    localparam int BIAS_ROW_STRIDE = C_MLP_DIM;
    localparam int OB_ROW_STRIDE   = C_MLP_DIM;
    localparam int AB_ROW_STRIDE   = C_MLP_DIM;

    localparam int FMIB_DEPTH = M_TILES * SA_DIM * C_CHUNKS;
    localparam int WT_DEPTH   = C_MLP_DIM * C_MLP_CHUNKS;
    localparam int BIAS_DEPTH = 64;
    localparam int OB_DEPTH   = M_DIM * C_MLP_CHUNKS;
    localparam int AB_SLOT_WORDS = M_DIM * C_MLP_CHUNKS;
    localparam int AB_DEPTH   = 8 * AB_SLOT_WORDS;

    localparam int FMIB_ADDR_W = $clog2(FMIB_DEPTH);
    localparam int WT_ADDR_W   = $clog2(WT_DEPTH);
    localparam int BIAS_COORD_W = (BIAS_ROW_STRIDE > 1) ? $clog2(BIAS_ROW_STRIDE) : 1;
    localparam int BIAS_ADDR_W = ($clog2(BIAS_DEPTH) > BIAS_COORD_W) ? $clog2(BIAS_DEPTH) : BIAS_COORD_W;
    localparam int OB_ADDR_W   = $clog2(OB_DEPTH);
    localparam int AB_ADDR_W   = $clog2(AB_DEPTH);

    localparam int BIAS_Q_BASE  = 0;
    localparam int BIAS_K_BASE  = C_CHUNKS;
    localparam int BIAS_V_BASE  = 2 * C_CHUNKS;
    localparam int BIAS_M1_BASE = 3 * C_CHUNKS;
    localparam int BIAS_M2_BASE = 3 * C_CHUNKS + C_MLP_CHUNKS;

    localparam int AB_Q_BASE   = 0;
    localparam int AB_K_BASE   = 1 * AB_SLOT_WORDS;
    localparam int AB_V_BASE   = 2 * AB_SLOT_WORDS;
    localparam int AB_S_BASE   = 3 * AB_SLOT_WORDS;
    localparam int AB_Z_BASE   = 4 * AB_SLOT_WORDS;
    localparam int AB_N1_BASE  = 5 * AB_SLOT_WORDS;
    localparam int AB_H_BASE   = 6 * AB_SLOT_WORDS;
    localparam int AB_OUT_BASE = 7 * AB_SLOT_WORDS;

    localparam logic [2:0] XFER_FMIB = 3'b000;
    localparam logic [2:0] XFER_WT   = 3'b001;
    localparam logic [2:0] XFER_BIAS = 3'b010;
    localparam logic [2:0] XFER_LN   = 3'b011;
    localparam logic [2:0] XFER_WRITE = 3'b100;

    localparam string VEC_DIR_DEFAULT = "software_verifications/top/via_top_vectors";

    string vec_dir;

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
    logic [7:0]           cfg_requant_shift;
    logic signed [15:0]   cfg_gelu_q_scale;
    logic [LN_CHUNK_CNT_W-1:0] cfg_ln_num_chunks;
    logic [15:0]          cfg_ln_recip_c;
    logic                 cfg_am_use_shift_win;
    logic                 cfg_am_is_last_row_win;
    logic                 cfg_am_is_last_col_win;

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
    logic signed [DATA_WIDTH-1:0] bias_wr_data [SA_DIM];

    logic ln_param_wr_en;
    logic [LN_PARAM_ADDR_W-1:0] ln_param_wr_addr;
    logic [LN_PARAM_ROW_W-1:0] ln_param_wr_data;

    logic [AB_ADDR_W-1:0] ab_rd_row;
    logic [AB_ADDR_W-1:0] ab_rd_col;
    logic signed [DATA_WIDTH-1:0] ab_rd_data [SA_DIM];

    logic xfer_start;
    logic [2:0] xfer_type;
    logic xfer_done;
    logic xfer_busy;
    logic [3:0] ctrl_mem_target_phase;

    via_top #(
        .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH(ACC_WIDTH),
        .DIM_WIDTH(DIM_WIDTH),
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
        .BIAS_M1_BASE(BIAS_M1_BASE),
        .BIAS_M2_BASE(BIAS_M2_BASE),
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
        .cfg_requant_shift(cfg_requant_shift),
        .cfg_gelu_q_scale(cfg_gelu_q_scale),
        .cfg_ln_num_chunks(cfg_ln_num_chunks),
        .cfg_ln_recip_c(cfg_ln_recip_c),
        .cfg_am_use_shift_win(cfg_am_use_shift_win),
        .cfg_am_is_last_row_win(cfg_am_is_last_row_win),
        .cfg_am_is_last_col_win(cfg_am_is_last_col_win),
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
        .ab_rd_row(ab_rd_row),
        .ab_rd_col(ab_rd_col),
        .ab_rd_data(ab_rd_data),
        .xfer_start(xfer_start),
        .xfer_type(xfer_type),
        .xfer_done(xfer_done),
        .xfer_busy(xfer_busy),
        .ctrl_mem_target_phase(ctrl_mem_target_phase)
    );

    logic [31:0] cfg_words [0:31];
    logic [7:0] mem_fmib_x [0:M_TILES*C_DIM*SA_DIM-1];
    logic [7:0] mem_w_q [0:C_DIM*C_DIM-1];
    logic [7:0] mem_w_k [0:C_DIM*C_DIM-1];
    logic [7:0] mem_w_v [0:C_DIM*C_DIM-1];
    logic [7:0] mem_w_o [0:C_DIM*C_DIM-1];
    logic [7:0] mem_w_m1 [0:C_DIM*C_MLP_DIM-1];
    logic [7:0] mem_w_m2 [0:C_MLP_DIM*C_DIM-1];
    logic [7:0] mem_b_q [0:C_DIM-1];
    logic [7:0] mem_b_k [0:C_DIM-1];
    logic [7:0] mem_b_v [0:C_DIM-1];
    logic [7:0] mem_b_m1 [0:C_MLP_DIM-1];
    logic [7:0] mem_b_m2 [0:C_DIM-1];
    logic [LN_PARAM_ROW_W-1:0] mem_ln1 [0:LN_NUM_CHUNKS-1];
    logic [LN_PARAM_ROW_W-1:0] mem_ln2 [0:LN_NUM_CHUNKS-1];
    logic [7:0] mem_expect [0:M_DIM*C_DIM-1];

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
    int col_err_cnt [0:C_DIM-1];
    int norm2_x_prints;
    int norm2_src_x_prints;
    int mlp2_ob_x_prints;
    int mlp2_term_x_prints;
    int mlp2_feed_x_prints;
    int mlp_act_out_x_prints;
    int mlp_act_src_x_prints;

    logic [DIM_WIDTH-1:0] mlp2_feed_a_row_q;
    logic [DIM_WIDTH-1:0] mlp2_feed_a_col_q;
    logic [DIM_WIDTH-1:0] mlp2_feed_b_row_q;
    logic [DIM_WIDTH-1:0] mlp2_feed_b_col_q;

    logic mlp2_sa_x;
    logic mlp2_bias_x;
    logic mlp2_res2_x;
    logic mlp2_act_x;
    logic mlp2_wt_x;

    always_comb begin
        mlp2_sa_x   = 1'b0;
        mlp2_bias_x = 1'b0;
        mlp2_res2_x = 1'b0;
        mlp2_act_x  = 1'b0;
        mlp2_wt_x   = 1'b0;
        for (int lane = 0; lane < SA_DIM; lane++) begin
            mlp2_sa_x   |= $isunknown(dut.u_processing_core.sa_res_data_q[lane]);
            mlp2_bias_x |= $isunknown(dut.u_processing_core.bias_rd_data[lane]);
            mlp2_res2_x |= $isunknown(dut.u_processing_core.ab_rd_b_data[lane]);
            mlp2_act_x  |= $isunknown(dut.u_processing_core.ab_rd_a_data[lane]);
            mlp2_wt_x   |= $isunknown(dut.u_processing_core.wt_row_rd_data[lane]);
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            norm2_x_prints     <= 0;
            norm2_src_x_prints <= 0;
            mlp2_ob_x_prints   <= 0;
            mlp2_term_x_prints <= 0;
            mlp2_feed_x_prints <= 0;
            mlp_act_out_x_prints <= 0;
            mlp_act_src_x_prints <= 0;
            mlp2_feed_a_row_q <= '0;
            mlp2_feed_a_col_q <= '0;
            mlp2_feed_b_row_q <= '0;
            mlp2_feed_b_col_q <= '0;
        end else begin
            if (dut.phase_id == 4'd11 && dut.u_processing_core.u_sa_driver.feed_valid) begin
                mlp2_feed_a_row_q <= dut.u_processing_core.sa_a_row_addr;
                mlp2_feed_a_col_q <= dut.u_processing_core.sa_a_col_addr;
                mlp2_feed_b_row_q <= dut.u_processing_core.sa_b_row_addr;
                mlp2_feed_b_col_q <= dut.u_processing_core.sa_b_col_addr;
            end

            if (dut.phase_id == 4'd11 && dut.u_processing_core.u_sa_driver.feed_valid_q && mlp2_feed_x_prints < 16) begin
                for (int lane = 0; lane < SA_DIM; lane++) begin
                    if ($isunknown(dut.u_processing_core.u_sa_driver.a_feed[lane]) ||
                        $isunknown(dut.u_processing_core.u_sa_driver.b_feed[lane])) begin
                        $display("[%0t] MLP2 FEED X a_row=%0d a_col=%0d b_row=%0d b_col=%0d lane=%0d a=%b b=%b",
                                 $time,
                                 mlp2_feed_a_row_q,
                                 mlp2_feed_a_col_q,
                                 mlp2_feed_b_row_q,
                                 mlp2_feed_b_col_q,
                                 lane,
                                 dut.u_processing_core.u_sa_driver.a_feed[lane],
                                 dut.u_processing_core.u_sa_driver.b_feed[lane]);
                        mlp2_feed_x_prints <= mlp2_feed_x_prints + 1;
                    end
                end
            end

            if (dut.phase_id == 4'd10 && dut.u_processing_core.ctrl_nl_valid_q && mlp_act_src_x_prints < 16) begin
                for (int lane = 0; lane < SA_DIM; lane++) begin
                    if ($isunknown(dut.u_processing_core.ob_rd_data[lane])) begin
                        $display("[%0t] MLP_ACT SRC X row=%0d col=%0d lane=%0d raw=%b",
                                 $time,
                                 dut.ctrl_nl_in_row,
                                 dut.ctrl_nl_in_col,
                                 lane,
                                 dut.u_processing_core.ob_rd_data[lane]);
                        mlp_act_src_x_prints <= mlp_act_src_x_prints + 1;
                    end
                end
            end

            if (dut.phase_id == 4'd10 && dut.nl_out_valid && mlp_act_out_x_prints < 16) begin
                for (int lane = 0; lane < SA_DIM; lane++) begin
                    if ($isunknown(dut.u_processing_core.nl_out_data[lane])) begin
                        $display("[%0t] MLP_ACT OUT X row=%0d col=%0d lane=%0d raw=%b",
                                 $time,
                                 dut.ctrl_nl_out_row,
                                 dut.ctrl_nl_out_col,
                                 lane,
                                 dut.u_processing_core.nl_out_data[lane]);
                        mlp_act_out_x_prints <= mlp_act_out_x_prints + 1;
                    end
                end
            end

            if (dut.phase_id == 4'd11 && dut.sa_res_valid && mlp2_term_x_prints < 16 &&
                (mlp2_sa_x || mlp2_bias_x || mlp2_res2_x)) begin
                $display("[%0t] MLP2 TERM X row=%0d col=%0d sa=%0b bias=%0b res2=%0b actA=%0b wt=%0b sa0=%b bias0=%b res20=%b actA0=%b wt0=%b",
                         $time,
                         dut.u_processing_core.sa_res_row_addr_q,
                         dut.u_processing_core.sa_res_col_addr_q,
                         mlp2_sa_x,
                         mlp2_bias_x,
                         mlp2_res2_x,
                         mlp2_act_x,
                         mlp2_wt_x,
                         dut.u_processing_core.sa_res_data_q[0],
                         dut.u_processing_core.bias_rd_data[0],
                         dut.u_processing_core.ab_rd_b_data[0],
                         dut.u_processing_core.ab_rd_a_data[0],
                         dut.u_processing_core.wt_row_rd_data[0]);
                mlp2_term_x_prints <= mlp2_term_x_prints + 1;
            end

            if (dut.phase_id == 4'd12 && dut.u_processing_core.ctrl_nl_valid_q) begin
                for (int lane = 0; lane < SA_DIM; lane++) begin
                    if ($isunknown(dut.u_processing_core.ob_rd_data[lane]) && norm2_src_x_prints < 8) begin
                        $display("[%0t] NORM2 SRC X row=%0d col=%0d lane=%0d raw=%b",
                                 $time, dut.ctrl_nl_in_row, dut.ctrl_nl_in_col, lane,
                                 dut.u_processing_core.ob_rd_data[lane]);
                        norm2_src_x_prints <= norm2_src_x_prints + 1;
                    end
                end
            end

            if (dut.phase_id == 4'd12 && dut.nl_out_valid) begin
                for (int lane = 0; lane < SA_DIM; lane++) begin
                    if ($isunknown(dut.u_processing_core.nl_out_data[lane]) && norm2_x_prints < 8) begin
                        $display("[%0t] NORM2 OUT X row=%0d col=%0d lane=%0d raw=%b",
                                 $time, dut.ctrl_nl_out_row, dut.ctrl_nl_out_col, lane,
                                 dut.u_processing_core.nl_out_data[lane]);
                        norm2_x_prints <= norm2_x_prints + 1;
                    end
                end
            end

            if (dut.phase_id == 4'd11 && dut.sa_res_valid) begin
                for (int lane = 0; lane < SA_DIM; lane++) begin
                    if ($isunknown(dut.u_processing_core.ob_wr_data[lane]) && mlp2_ob_x_prints < 8) begin
                        $display("[%0t] MLP2 OB X row=%0d col=%0d lane=%0d raw=%b",
                                 $time,
                                 dut.u_processing_core.sa_res_row_addr_q,
                                 dut.u_processing_core.sa_res_col_addr_q,
                                 lane,
                                 dut.u_processing_core.ob_wr_data[lane]);
                        mlp2_ob_x_prints <= mlp2_ob_x_prints + 1;
                    end
                end
            end
        end
    end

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
        $display("[%0t] WATCHDOG DEBUG: ctrl_sa_start=%0b ctrl_sa_m=%0d ctrl_sa_n=%0d ctrl_sa_k=%0d ctrl_nl_valid=%0b ctrl_nl_mode=%0d nl_phase_done_dbg=%0b",
                 $time,
                 dut.ctrl_sa_start,
                 dut.ctrl_sa_m,
                 dut.ctrl_sa_n,
                 dut.ctrl_sa_k,
                 dut.ctrl_nl_valid,
                 dut.ctrl_nl_mode,
                 dut.nl_phase_done_dbg);
        $display("[%0t] WATCHDOG DEBUG: sa_phase_done=%0b nl_in_done=%0b nl_out_done=%0b nl_in_row=%0d nl_in_col=%0d nl_out_row=%0d nl_out_col=%0d",
                 $time,
                 dut.u_controller.sa_phase_done,
                 dut.u_controller.nl_in_done,
                 dut.u_controller.nl_out_done,
                 dut.ctrl_nl_in_row,
                 dut.ctrl_nl_in_col,
                 dut.ctrl_nl_out_row,
                 dut.ctrl_nl_out_col);
        $display("[%0t] WATCHDOG DEBUG: sa_driver_state=%0d m_offset=%0d n_offset=%0d feed_count=%0d drain_count=%0d write_row=%0d",
                 $time,
                 dut.u_processing_core.u_sa_driver.state,
                 dut.u_processing_core.u_sa_driver.m_offset,
                 dut.u_processing_core.u_sa_driver.n_offset,
                 dut.u_processing_core.u_sa_driver.feed_count,
                 dut.u_processing_core.u_sa_driver.drain_count,
                 dut.u_processing_core.u_sa_driver.write_row);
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

    function automatic logic signed [7:0] bias_byte(input int sel, input int index);
        case (sel)
            0: bias_byte = $signed(mem_b_q[index]);
            1: bias_byte = $signed(mem_b_k[index]);
            2: bias_byte = $signed(mem_b_v[index]);
            3: bias_byte = $signed(mem_b_m1[index]);
            4: bias_byte = $signed(mem_b_m2[index]);
            default: bias_byte = '0;
        endcase
    endfunction

    task automatic clear_drivers();
        start = 1'b0;
        cfg_M = '0;
        cfg_C = '0;
        cfg_C_mlp = '0;
        cfg_num_heads = '0;
        cfg_head_dim = '0;
        cfg_use_relu = 1'b0;
        cfg_requant_shift = '0;
        cfg_gelu_q_scale = '0;
        cfg_ln_num_chunks = '0;
        cfg_ln_recip_c = '0;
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
        ab_rd_row = '0;
        ab_rd_col = '0;
        for (int lane = 0; lane < SA_DIM; lane++) begin
            fmib_wr_data[lane] = '0;
            wt_wr_data[lane] = '0;
            bias_wr_data[lane] = '0;
        end
    endtask

    task automatic load_vector_files();
        if (!$value$plusargs("VEC_DIR=%s", vec_dir))
            vec_dir = VEC_DIR_DEFAULT;

        $display("[%0t] Loading via_top vectors from %s", $time, vec_dir);
        $readmemh({vec_dir, "/config_words.mem"}, cfg_words);
        $readmemh({vec_dir, "/fmib_x_col.mem"}, mem_fmib_x);
        $readmemh({vec_dir, "/w_q.mem"}, mem_w_q);
        $readmemh({vec_dir, "/w_k.mem"}, mem_w_k);
        $readmemh({vec_dir, "/w_v.mem"}, mem_w_v);
        $readmemh({vec_dir, "/w_o.mem"}, mem_w_o);
        $readmemh({vec_dir, "/w_m1.mem"}, mem_w_m1);
        $readmemh({vec_dir, "/w_m2.mem"}, mem_w_m2);
        $readmemh({vec_dir, "/b_q.mem"}, mem_b_q);
        $readmemh({vec_dir, "/b_k.mem"}, mem_b_k);
        $readmemh({vec_dir, "/b_v.mem"}, mem_b_v);
        $readmemh({vec_dir, "/b_m1.mem"}, mem_b_m1);
        $readmemh({vec_dir, "/b_m2.mem"}, mem_b_m2);
        $readmemh({vec_dir, "/ln1_params.mem"}, mem_ln1);
        $readmemh({vec_dir, "/ln2_params.mem"}, mem_ln2);
        $readmemh({vec_dir, "/expected_final.mem"}, mem_expect);
    endtask

    task automatic program_config();
        $display("[%0t] Applying runtime config inputs", $time);

        @(negedge clk);
        cfg_M = DIM_WIDTH'(cfg_words[2]);
        cfg_C = DIM_WIDTH'(cfg_words[3]);
        cfg_C_mlp = DIM_WIDTH'(cfg_words[4]);
        cfg_num_heads = DIM_WIDTH'(cfg_words[5]);
        cfg_head_dim = DIM_WIDTH'(cfg_words[6]);
        cfg_use_relu = cfg_words[7][0];
        cfg_requant_shift = cfg_words[8][7:0];
        cfg_gelu_q_scale = $signed(cfg_words[9][15:0]);
        cfg_ln_num_chunks = LN_CHUNK_CNT_W'(cfg_words[17]);
        cfg_ln_recip_c = cfg_words[18][15:0];
        cfg_am_use_shift_win = 1'b1;
        cfg_am_is_last_row_win = cfg_words[23][0];
        cfg_am_is_last_col_win = cfg_words[24][0];

        if (cfg_words[2] != M_DIM || cfg_words[3] != C_DIM || cfg_words[4] != C_MLP_DIM ||
            cfg_words[5] != NUM_HEADS || cfg_words[6] != HEAD_DIM || cfg_words[17] != LN_NUM_CHUNKS) begin
            $display("[%0t] ERROR: config_words.mem does not match tb_via_top localparams", $time);
            $finish;
        end
    endtask

    task automatic load_fmib_window();
        $display("[%0t] Mock DMA FMIB window (%0d M-tiles x %0d C)",
                 $time, M_TILES, C_DIM);
        for (int mt = 0; mt < M_TILES; mt++) begin
            for (int col = 0; col < C_DIM; col++) begin
                @(negedge clk);
                fmib_wr_en = 1'b1;
                fmib_wr_row_addr = FMIB_ADDR_W'(mt * SA_DIM);
                fmib_wr_col_addr = FMIB_ADDR_W'(col);
                for (int lane = 0; lane < SA_DIM; lane++)
                    fmib_wr_data[lane] = $signed(mem_fmib_x[(mt*C_DIM + col)*SA_DIM + lane]);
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

    task automatic load_weight_matrix(input int sel, input int rows, input int cols, input string name);
        int chunks;
        chunks = (cols + SA_DIM - 1) / SA_DIM;
        $display("[%0t] Mock DMA WT[%0d] %-5s rows=%0d cols=%0d", $time, sel, name, rows, cols);
        for (int row = 0; row < rows; row++) begin
            for (int chunk = 0; chunk < chunks; chunk++) begin
                @(negedge clk);
                wt_wr_en = 1'b1;
                wt_wr_row_addr = WT_ADDR_W'(row);
                wt_wr_col_addr = WT_ADDR_W'(chunk * SA_DIM);
                for (int lane = 0; lane < SA_DIM; lane++) begin
                    int col;
                    col = chunk * SA_DIM + lane;
                    wt_wr_data[lane] = (col < cols) ? wt_byte(sel, row*cols + col) : '0;
                end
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
            @(negedge clk);
            bias_wr_en = 1'b1;
            bias_wr_row_addr = '0;
            bias_wr_col_addr = BIAS_ADDR_W'(chunk * SA_DIM);
            for (int lane = 0; lane < SA_DIM; lane++) begin
                int col;
                col = chunk * SA_DIM + lane;
                bias_wr_data[lane] = (col < length) ? bias_byte(sel, col) : '0;
            end
        end
        @(negedge clk);
        bias_wr_en = 1'b0;
        bias_wr_row_addr = '0;
        bias_wr_col_addr = '0;
        for (int lane = 0; lane < SA_DIM; lane++)
            bias_wr_data[lane] = '0;
    endtask

    task automatic load_ln_params(input int sel, input string name);
        $display("[%0t] Mock DMA LN[%0d] %-5s chunks=%0d", $time, sel, name, LN_NUM_CHUNKS);
        for (int chunk = 0; chunk < LN_NUM_CHUNKS; chunk++) begin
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
        case (wt_xfer_idx)
            0: load_weight_matrix(0, C_DIM, C_DIM, "Q");
            1: load_weight_matrix(1, C_DIM, C_DIM, "K");
            2: load_weight_matrix(2, C_DIM, C_DIM, "V");
            3: load_weight_matrix(3, C_DIM, C_DIM, "O");
            4: load_weight_matrix(4, C_DIM, C_MLP_DIM, "MLP1");
            5: load_weight_matrix(5, C_MLP_DIM, C_DIM, "MLP2");
            default: begin
                $display("[%0t] ERROR: unexpected WT xfer index %0d", $time, wt_xfer_idx);
                $finish;
            end
        endcase
        wt_xfer_idx++;
    endtask

    task automatic service_bias_xfer();
        case (bias_xfer_idx)
            0: load_bias_vector(0, C_DIM, "Q");
            1: load_bias_vector(1, C_DIM, "K");
            2: load_bias_vector(2, C_DIM, "V");
            3: load_bias_vector(3, C_MLP_DIM, "MLP1");
            4: load_bias_vector(4, C_DIM, "MLP2");
            default: begin
                $display("[%0t] ERROR: unexpected BIAS xfer index %0d", $time, bias_xfer_idx);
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

    task automatic service_write_xfer();
        $display("[%0t] Mock DMA WRITEBACK from AB_OUT", $time);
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
        err_cnt = 0;
        chk_cnt = 0;
        unknown_cnt = 0;
        value_err_cnt = 0;
        for (int row = 0; row < M_DIM; row++)
            row_err_cnt[row] = 0;
        for (int col = 0; col < C_DIM; col++)
            col_err_cnt[col] = 0;

        $display("[%0t] Reading AB OUT slot through via_top Port C", $time);
        for (int row = 0; row < M_DIM; row++) begin
            for (int chunk = 0; chunk < C_CHUNKS; chunk++) begin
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
                    got = ab_rd_data[lane];
                    exp = $signed(mem_expect[row*C_DIM + col]);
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
        $display("[%0t] Readback complete: %0d/%0d mismatches (unknown=%0d value=%0d)",
                 $time, err_cnt, chk_cnt, unknown_cnt, value_err_cnt);
        for (int row = 0; row < M_DIM; row++) begin
            if (row_err_cnt[row] != 0)
                $display("  ROW_ERR row=%0d count=%0d", row, row_err_cnt[row]);
        end
        for (int col = 0; col < C_DIM; col++) begin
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
