package pc_datapath_pkg;

    parameter int PC_DIM_WIDTH = 16;
    parameter int PC_LN_CHUNK_CNT_W = 7;

    typedef enum logic [2:0] {
        SRC_FMIB,
        SRC_WT,
        SRC_AB_A,
        SRC_AB_B,
        SRC_OB_A,
        SRC_OB_B,
        SRC_POST_SA
    } pc_src_e;

    typedef enum logic [2:0] {
        NL_OP_PASS,
        NL_OP_LAYER_NORM,
        NL_OP_RELU,
        NL_OP_GELU,
        NL_OP_SOFTMAX
    } nl_op_e;

    typedef struct packed {
        logic [PC_DIM_WIDTH-1:0] row;
        logic [PC_DIM_WIDTH-1:0] col;
    } pc_meta_t;

    typedef struct packed {
        logic use_shift_win;
        logic is_last_row_win;
        logic is_last_col_win;
        logic signed [31:0] input_scale_m;
        logic signed [7:0] input_scale_shift;
    } softmax_cfg_t;

    typedef struct packed {
        logic [PC_LN_CHUNK_CNT_W-1:0] ln_num_chunks;
        logic signed [7:0] ln_z_x;
        logic signed [7:0] ln_z_y;
        logic [4:0] ln_n_gamma;
    } layer_norm_cfg_t;

endpackage
