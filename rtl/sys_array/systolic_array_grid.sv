module systolic_array_grid #(
    parameter int ROW,
    parameter int COL,
    parameter int DATA_WIDTH,
    parameter int ACC_WIDTH,
    parameter int DIM_WIDTH = 16
) (
    input  logic                         clk,
    input  logic                         rst_n,
    input  logic                         clear_acc,
    input  logic                         a_unsigned,
    input  logic [DIM_WIDTH-1:0]         K_size,
    input  logic [COL-1:0]               done_col_active,
    input  logic signed [DATA_WIDTH-1:0] a_in      [ROW],
    input  logic signed [DATA_WIDTH-1:0] b_in      [COL],
    input  logic [ROW-1:0]               a_valid_in,
    input  logic [ROW-1:0]               a_last_in,
    input  logic [COL-1:0]               b_valid_in,
    output logic signed [ACC_WIDTH-1:0]  acc_bank0 [ROW][COL],
    output logic signed [ACC_WIDTH-1:0]  acc_bank1 [ROW][COL],
    output logic [ROW-1:0]               row_done
);

    logic signed [DATA_WIDTH-1:0] a_bus   [ROW][COL+1];
    logic signed [DATA_WIDTH-1:0] b_bus   [ROW+1][COL];
    logic                         a_vld   [ROW][COL+1];
    logic                         a_last  [ROW][COL+1];
    logic                         b_vld   [ROW+1][COL];
    logic                         pe_done [ROW][COL];

    genvar gr;
    genvar gc;

    generate
        for (gr = 0; gr < ROW; gr++) begin : GEN_A_BOUNDARY
            assign a_bus[gr][0] = a_in[gr];
            assign a_vld[gr][0] = a_valid_in[gr];
            assign a_last[gr][0] = a_last_in[gr];
        end

        for (gc = 0; gc < COL; gc++) begin : GEN_B_BOUNDARY
            assign b_bus[0][gc] = b_in[gc];
            assign b_vld[0][gc] = b_valid_in[gc];
        end

        for (gr = 0; gr < ROW; gr++) begin : GEN_ROW
            always_comb begin
                row_done[gr] = 1'b0;

                // Partial N tiles only drive the leading active columns, so
                // completion must track the last active PE rather than COL-1.
                for (int c = 0; c < COL; c++) begin
                    if (done_col_active[c])
                        row_done[gr] = pe_done[gr][c];
                end
            end

            for (gc = 0; gc < COL; gc++) begin : GEN_COL
                systolic_pe #(
                    .DATA_WIDTH (DATA_WIDTH),
                    .ACC_WIDTH  (ACC_WIDTH)
                ) u_pe (
                    .clk         (clk),
                    .rst_n       (rst_n),
                    .clear_acc   (clear_acc),
                    .a_unsigned  (a_unsigned),
                    .a_in        (a_bus[gr][gc]),
                    .b_in        (b_bus[gr][gc]),
                    .a_valid_in  (a_vld[gr][gc]),
                    .tile_last_in(a_last[gr][gc]),
                    .b_valid_in  (b_vld[gr][gc]),
                    .a_out       (a_bus[gr][gc+1]),
                    .b_out       (b_bus[gr+1][gc]),
                    .a_valid_out (a_vld[gr][gc+1]),
                    .tile_last_out(a_last[gr][gc+1]),
                    .b_valid_out (b_vld[gr+1][gc]),
                    .acc_bank0   (acc_bank0[gr][gc]),
                    .acc_bank1   (acc_bank1[gr][gc]),
                    .tile_done   (pe_done[gr][gc])
                );
            end
        end
    endgenerate

endmodule
