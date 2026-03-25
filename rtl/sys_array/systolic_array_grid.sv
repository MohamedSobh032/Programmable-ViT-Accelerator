module systolic_array_grid #(
    parameter int ROW,
    parameter int COL,
    parameter int DATA_WIDTH,
    parameter int ACC_WIDTH
) (
    input  logic                                        clk,
    input  logic                                        rst_n,
    input  logic                                        clear_acc,
    input  logic signed [DATA_WIDTH-1:0]                a_in  [ROW],
    input  logic signed [DATA_WIDTH-1:0]                b_in  [COL],
    input  logic [ROW-1:0]                              a_valid_in,
    input  logic [COL-1:0]                              b_valid_in,
    output logic signed [ACC_WIDTH-1:0]                 acc   [ROW][COL]
);

    logic signed [DATA_WIDTH-1:0] a_bus [ROW][COL+1];
    logic signed [DATA_WIDTH-1:0] b_bus [ROW+1][COL];
    logic                         a_vld [ROW][COL+1];
    logic                         b_vld [ROW+1][COL];

    genvar gr;
    genvar gc;

    generate
        for (gr = 0; gr < ROW; gr++) begin : GEN_A_BOUNDARY
            assign a_bus[gr][0] = a_in[gr];
            assign a_vld[gr][0] = a_valid_in[gr];
        end

        for (gc = 0; gc < COL; gc++) begin : GEN_B_BOUNDARY
            assign b_bus[0][gc] = b_in[gc];
            assign b_vld[0][gc] = b_valid_in[gc];
        end

        for (gr = 0; gr < ROW; gr++) begin : GEN_ROW
            for (gc = 0; gc < COL; gc++) begin : GEN_COL
                systolic_pe #(
                    .DATA_WIDTH(DATA_WIDTH),
                    .ACC_WIDTH(ACC_WIDTH)
                ) u_pe (
                    .clk        (clk),
                    .rst_n      (rst_n),
                    .clear_acc  (clear_acc),
                    .a_in       (a_bus[gr][gc]),
                    .b_in       (b_bus[gr][gc]),
                    .a_valid_in (a_vld[gr][gc]),
                    .b_valid_in (b_vld[gr][gc]),
                    .a_out      (a_bus[gr][gc+1]),
                    .b_out      (b_bus[gr+1][gc]),
                    .a_valid_out(a_vld[gr][gc+1]),
                    .b_valid_out(b_vld[gr+1][gc]),
                    .acc_out    (acc[gr][gc])
                );
            end
        end
    endgenerate

endmodule
