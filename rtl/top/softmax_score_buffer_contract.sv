module softmax_score_buffer_contract #(
    parameter int DATA_WIDTH = 8,
    parameter int SA_DIM = 16,
    parameter int AB_ADDR_W = 10,
    parameter int AB_ROW_STRIDE = SA_DIM,
    parameter int SM_VECTOR_DIM = 49,
    parameter int SM_ROW_LEN_W = $clog2(SM_VECTOR_DIM + 1)
) (
    input  logic                         clk,
    input  logic                         rst_n,
    input  logic                         soft_reset,
    input  logic                         start_mat_i,
    input  logic [3:0]                   phase_id_i,
    input  logic                         base_feed_valid_i,
    input  logic                         ctrl_sm_buf_read_a_i,
    input  logic [AB_ADDR_W-1:0]         score_rd_base_default_i,
    input  logic [AB_ADDR_W-1:0]         score_rd_col_default_i,
    input  logic [AB_ADDR_W-1:0]         sa_a_col_addr_i,
    input  logic [AB_ADDR_W-1:0]         normal_wr_base_i,
    input  logic [AB_ADDR_W-1:0]         normal_wr_row_i,
    input  logic [AB_ADDR_W-1:0]         normal_wr_col_i,
    input  logic                         nl_out_valid_i,
    input  logic                         score_active_i,
    input  logic                         score_out_valid_i,
    input  logic [SM_ROW_LEN_W-1:0]      score_out_row_i,
    input  logic [SM_ROW_LEN_W-1:0]      score_out_col_i,
    output logic                         sa_feed_valid_o,
    output logic                         nl_out_valid_o,
    output logic                         ab_wr_en_o,
    output logic [AB_ADDR_W-1:0]         ab_wr_base_o,
    output logic [AB_ADDR_W-1:0]         ab_wr_row_o,
    output logic [AB_ADDR_W-1:0]         ab_wr_col_o,
    output logic [AB_ADDR_W-1:0]         ab_rd_a_base_o,
    output logic [AB_ADDR_W-1:0]         ab_rd_a_col_o,
    output logic                         sm_buf_first_tile_ready_o,
    output logic                         sm_buf_full_o
);

    localparam logic [3:0] P_S = 4'd4;
    localparam int SM_SCORE_ROW_WORDS = (SM_VECTOR_DIM + SA_DIM - 1) / SA_DIM;
    localparam int SM_SCORE_COL_SPAN  = SM_SCORE_ROW_WORDS * SA_DIM;
    localparam int SM_SCORE_COL_BASE  = (AB_ROW_STRIDE > SM_SCORE_COL_SPAN) ? (AB_ROW_STRIDE - SM_SCORE_COL_SPAN) : 0;
    localparam logic [SM_ROW_LEN_W-1:0] SM_LAST_COL =
        (SM_VECTOR_DIM > SA_DIM) ? SM_ROW_LEN_W'(SM_VECTOR_DIM - SA_DIM) : '0;

    logic [AB_ADDR_W-1:0] score_base_q;
    logic [AB_ADDR_W-1:0] score_base_active;
    logic                 score_write_beat;

    assign score_write_beat = score_out_valid_i && !soft_reset;
    assign score_base_active = (phase_id_i == P_S) ? normal_wr_base_i : score_base_q;
    assign sa_feed_valid_o  = !soft_reset && base_feed_valid_i && !((phase_id_i == P_S) && score_active_i);
    assign nl_out_valid_o   = !soft_reset && nl_out_valid_i && !score_write_beat;
    assign ab_wr_en_o       = !soft_reset && (score_write_beat || (nl_out_valid_i && !score_write_beat));

    always_comb begin
        ab_rd_a_base_o = score_rd_base_default_i;
        ab_rd_a_col_o  = score_rd_col_default_i;

        if (ctrl_sm_buf_read_a_i) begin
            ab_rd_a_base_o = score_base_q;
            ab_rd_a_col_o  = AB_ADDR_W'(SM_SCORE_COL_BASE) + sa_a_col_addr_i;
        end
    end

    always_comb begin
        if (score_write_beat) begin
            ab_wr_base_o = score_base_active;
            ab_wr_row_o  = AB_ADDR_W'(score_out_row_i);
            ab_wr_col_o  = AB_ADDR_W'(SM_SCORE_COL_BASE) + AB_ADDR_W'(score_out_col_i);
        end else begin
            ab_wr_base_o = normal_wr_base_i;
            ab_wr_row_o  = normal_wr_row_i;
            ab_wr_col_o  = normal_wr_col_i;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            score_base_q              <= '0;
            sm_buf_first_tile_ready_o <= 1'b0;
            sm_buf_full_o             <= 1'b0;
        end else begin
            if (start_mat_i) begin
                sm_buf_first_tile_ready_o <= 1'b0;
                sm_buf_full_o             <= 1'b0;
            end

            if (phase_id_i == P_S)
                score_base_q <= normal_wr_base_i;

            if (score_write_beat
             && (score_out_col_i >= SM_LAST_COL)
             && (score_out_row_i >= SM_ROW_LEN_W'(SM_VECTOR_DIM - 1))) begin
                sm_buf_first_tile_ready_o <= 1'b1;
                sm_buf_full_o             <= 1'b1;
            end
        end
    end

endmodule