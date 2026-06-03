// =============================================================================
// pc_datapath_pkg
// =============================================================================
// Shared package for processing_core datapath type definitions.
//
// Types:
//   pc_src_e       - 3-bit enum selecting the source buffer for each SA/NL input:
//                    SRC_FMIB, SRC_WT, SRC_AB_A/B, SRC_OB_A/B, SRC_POST_SA
//
//   nl_op_e        - 3-bit enum for non-linear operations dispatched to NLB:
//                    NL_OP_PASS, NL_OP_LAYER_NORM, NL_OP_RELU, NL_OP_GELU,
//                    NL_OP_SOFTMAX
//
//   pc_meta_t      - Packed struct carrying (row, col) coordinates through the
//                    NL output pipeline so the AB write address is self-contained.
//
//   softmax_cfg_t  - Packed struct with runtime softmax parameters:
//                    use_shift_win, is_last_row_win, is_last_col_win,
//                    input_scale_m (Q31 multiplier), input_scale_shift.
//
//   layer_norm_cfg_t- Packed struct with runtime layer norm parameters:
//                    ln_num_chunks, ln_z_x (input zero-point),
//                    ln_z_y (output zero-point), ln_n_gamma (requant shift).
//
// All types are used by processing_core, non_linear_block, and their
// sub-modules (layer_norm, softmax_chunked_engine, etc.).
// =============================================================================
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
