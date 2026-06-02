timeunit 1ns;
timeprecision 1ps;

module tb_attnmask_chunk_smoke;
    localparam int SA_DIM = 16;
    localparam int DATA_WIDTH = 8;
    localparam int VECTOR_DIM = 49;
    localparam int ROW_LEN_W = $clog2(VECTOR_DIM + 1);

    logic use_shift_win;
    logic is_last_row_win;
    logic is_last_col_win;
    logic [ROW_LEN_W-1:0] row_idx;
    logic [ROW_LEN_W-1:0] col_base;
    logic lane_active [SA_DIM];
    logic signed [DATA_WIDTH-1:0] data_in [SA_DIM];
    logic signed [DATA_WIDTH-1:0] data_out [SA_DIM];
    logic pass_mask [SA_DIM];

    attnmask_chunk #(
        .VECTOR_SIZE(SA_DIM),
        .DATA_WIDTH(DATA_WIDTH),
        .INDEX_WIDTH(ROW_LEN_W),
        .WINDOW_SIZE_M(7),
        .SHIFT_SIZE_S(3)
    ) dut (
        .use_shift_win(use_shift_win),
        .is_last_row_win(is_last_row_win),
        .is_last_col_win(is_last_col_win),
        .query_idx_i(row_idx),
        .col_base_i(col_base),
        .lane_active_i(lane_active),
        .data_in(data_in),
        .data_out(data_out),
        .pass_mask_o(pass_mask)
    );

    initial begin
        use_shift_win = 1'b1;
        is_last_row_win = 1'b0;
        is_last_col_win = 1'b1;
        row_idx = '0;
        col_base = '0;
        for (int lane = 0; lane < SA_DIM; lane++) begin
            lane_active[lane] = (lane < VECTOR_DIM);
            data_in[lane] = DATA_WIDTH'(lane);
        end
        #1;
        if (pass_mask[2] !== 1'b1 || data_out[2] !== 8'sd2) begin
            $fatal(1, "attnmask_chunk row0 col2 expected pass=1 data=2 got pass=%0d data=%0d", pass_mask[2], data_out[2]);
        end
        if (pass_mask[4] !== 1'b0 || data_out[4] !== -8'sd128) begin
            $fatal(1, "attnmask_chunk row0 col4 expected pass=0 data=-128 got pass=%0d data=%0d", pass_mask[4], data_out[4]);
        end
        $display("attnmask_chunk smoke PASS");
        $finish;
    end
endmodule
