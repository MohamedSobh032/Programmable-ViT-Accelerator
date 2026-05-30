package pc_datapath_pkg;

    parameter int PC_DATA_WIDTH = 8;
    parameter int PC_ACC_WIDTH = 32;
    parameter int PC_DIM_WIDTH = 16;
    parameter int PC_SA_DIM = 16;
    parameter int PC_LN_CHUNK_CNT_W = 7;
    parameter int PC_ADDR_W = 16;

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

    typedef enum logic [1:0] {
        SI_SRC_FMIB_WT = 2'b00,
        SI_SRC_AB_WT   = 2'b01,
        SI_SRC_AB_AB   = 2'b10
    } si_mode_e;

    typedef enum logic [1:0] {
        TWA_MODE_ACC_ONLY = 2'b00,
        TWA_MODE_BIAS     = 2'b01,
        TWA_MODE_RESIDUAL = 2'b10,
        TWA_MODE_BIAS_RES = 2'b11
    } twa_mode_e;

    typedef enum logic [2:0] {
        BUFFER_FMIB,
        BUFFER_WT,
        BUFFER_BIAS,
        BUFFER_OB,
        BUFFER_AB,
        BUFFER_LN_PARAM,
        BUFFER_REQUANT
    } buffer_id_e;

    typedef enum logic [1:0] {
        PORT_A,
        PORT_B,
        PORT_HOST,
        PORT_WRITE
    } port_id_e;

    typedef enum logic [2:0] {
        WB_DST_NONE,
        WB_DST_OB,
        WB_DST_AB,
        WB_DST_FMIB,
        WB_DST_NL,
        WB_DST_HOST
    } wb_dst_e;

    typedef struct packed {
        logic [PC_DIM_WIDTH-1:0] row;
        logic [PC_DIM_WIDTH-1:0] col;
    } pc_meta_t;

    typedef struct packed {
        pc_meta_t meta;
        logic signed [PC_SA_DIM-1:0][PC_ACC_WIDTH-1:0] data;
    } matmul_accum_pkt_t;

    typedef struct packed {
        pc_meta_t meta;
        logic signed [PC_SA_DIM-1:0][PC_DATA_WIDTH-1:0] data;
    } vec_i8_pkt_t;

    typedef struct packed {
        logic start;
        logic [PC_DIM_WIDTH-1:0] m;
        logic [PC_DIM_WIDTH-1:0] n;
        logic [PC_DIM_WIDTH-1:0] k;
        pc_src_e a_src;
        pc_src_e b_src;
        logic a_unsigned;
        logic n_major_order;
    } matmul_cmd_t;

    typedef struct packed {
        buffer_id_e buffer;
        port_id_e port;
        logic write;
        logic mode;
        logic use_h_layout;
        logic [PC_ADDR_W-1:0] base;
        logic [PC_ADDR_W-1:0] row;
        logic [PC_ADDR_W-1:0] col;
        pc_meta_t meta;
    } buffer_req_t;

    typedef struct packed {
        pc_meta_t meta;
        logic signed [PC_SA_DIM-1:0][PC_DATA_WIDTH-1:0] data;
    } buffer_rd_rsp_t;

    typedef buffer_req_t buffer_rd_req_t;
    typedef buffer_req_t buffer_wr_req_t;

    typedef struct packed {
        logic [PC_ADDR_W-1:0] row;
        logic [PC_ADDR_W-1:0] col;
        pc_meta_t meta;
    } sideband_rd_req_t;

    typedef struct packed {
        pc_meta_t meta;
        logic signed [PC_SA_DIM-1:0][31:0] data;
    } sideband_rd_rsp_t;

    typedef struct packed {
        logic slot;
        logic [PC_ADDR_W-1:0] row;
        pc_meta_t meta;
    } quant_param_req_t;

    typedef struct packed {
        pc_meta_t meta;
        logic signed [PC_SA_DIM-1:0][31:0] multiplier;
        logic [PC_SA_DIM-1:0][7:0] shift;
        logic signed [PC_SA_DIM-1:0][PC_DATA_WIDTH-1:0] zero_point;
        logic [PC_SA_DIM-1:0] use_dyadic;
    } quant_param_rsp_t;

    typedef struct packed {
        logic [1:0] valid;
        logic [PC_DIM_WIDTH-1:0] slot0_col;
        logic [PC_DIM_WIDTH-1:0] slot1_col;
    } wt_slot_status_t;

    typedef struct packed {
        logic active;
        logic slot;
        logic [PC_DIM_WIDTH-1:0] col;
    } wt_slot_req_t;

    typedef struct packed {
        logic [1:0] enable;
        logic signed [1:0][31:0] a_multiplier;
        logic [1:0][7:0] a_shift;
        logic signed [1:0][PC_DATA_WIDTH-1:0] a_zero_point;
        logic signed [1:0][31:0] b_multiplier;
        logic [1:0][7:0] b_shift;
        logic signed [1:0][PC_DATA_WIDTH-1:0] b_zero_point;
        logic signed [1:0][PC_DATA_WIDTH-1:0] out_zero_point;
    } residual_cfg_t;

    typedef struct packed {
        logic [PC_ADDR_W-1:0] addr;
        pc_meta_t meta;
    } ln_param_rd_req_t;

    typedef struct packed {
        pc_meta_t meta;
        logic signed [PC_SA_DIM-1:0][PC_DATA_WIDTH-1:0] gamma;
        logic signed [PC_SA_DIM-1:0][15:0] beta;
    } ln_param_rd_rsp_t;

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
