// =============================================================================
// systolic_array_grid
// =============================================================================
// ROW × COL mesh of systolic_pe instances connected by horizontal A-buses and
// vertical B-buses to form the classic output-stationary array topology.
//
// Data flow:
//   • A vectors (activations / Q / Z) enter from the left boundary and flow
//     right, one column per clock.  Each row shares a single A operand.
//   • B vectors (weights / K-transposed / V) enter from the top boundary and
//     flow downward.  Each column shares a single B operand.
//   • Accumulated products (acc_bank0, acc_bank1) are drained column-by-column
//     by systolic_array_driver once a tile is committed.
//
// clear_acc fanout mitigation:
//   A registered copy of clear_acc (clear_acc_pe_q[r][c]) is created with a
//   dont_touch attribute to prevent Vivado from collapsing the fanout tree.
//   Each PE sees its own dedicated register, keeping hold-time margins uniform
//   across the full grid even at high DIM values.
//
// tile_done routing:
//   The controller designates one "sentinel" PE at (done_row_index, done_col_index),
//   usually the bottom-right active PE in the current tile.  tile_done from that
//   PE is the completion signal consumed by systolic_array_controller.
//
// Upstream: systolic_array_core (skewed inputs, validity, clear)
// Downstream: systolic_array_driver (acc_bank0/1 drain, tile_done)
// =============================================================================
module systolic_array_grid #(
    parameter int ROW,
    parameter int COL,
    parameter int DATA_WIDTH,
    parameter int ACC_WIDTH,
    parameter int DIM_WIDTH = 16,
    parameter int ROW_IDX_W = (ROW > 1) ? $clog2(ROW) : 1,
    parameter int COL_IDX_W = (COL > 1) ? $clog2(COL) : 1
) (
    input  logic                         clk,
    input  logic                         rst_n,
    input  logic                         clear_acc,
    input  logic [ROW_IDX_W-1:0]         done_row_index,
    input  logic [COL_IDX_W-1:0]         done_col_index,
    input  logic signed [DATA_WIDTH:0]   a_in      [ROW],
    input  logic signed [DATA_WIDTH-1:0] b_in      [COL],
    input  logic [ROW-1:0]               a_valid_in,
    input  logic [ROW-1:0]               a_last_in,
    input  logic [COL-1:0]               b_valid_in,
    output logic signed [ACC_WIDTH-1:0]  acc_bank0 [ROW][COL],
    output logic signed [ACC_WIDTH-1:0]  acc_bank1 [ROW][COL],
    output logic                         tile_done
);

    logic signed [DATA_WIDTH:0]   a_bus   [ROW][COL+1];
    logic signed [DATA_WIDTH-1:0] b_bus   [ROW+1][COL];
    logic                         a_vld   [ROW][COL+1];
    logic                         a_last  [ROW][COL+1];
    logic                         b_vld   [ROW+1][COL];
    logic                         pe_done [ROW][COL];
    // Per-PE registered clear_acc: prevents Vivado from merging the shared
    // clear_acc wire into a high-fanout tree, which would create STA closure
    // issues across a large PE grid.
    (* dont_touch = "true" *) logic clear_acc_pe_q [ROW][COL];

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            for (int r = 0; r < ROW; r++) begin
                for (int c = 0; c < COL; c++) begin
                    clear_acc_pe_q[r][c] <= 1'b0;
                end
            end
        end else begin
            for (int r = 0; r < ROW; r++) begin
                for (int c = 0; c < COL; c++) begin
                    clear_acc_pe_q[r][c] <= clear_acc;
                end
            end
        end
    end

    genvar gr;
    genvar gc;

    generate
        // Wire left-edge A inputs and top-edge B inputs from the boundary arrays.
        for (gr = 0; gr < ROW; gr++) begin : GEN_A_BOUNDARY
            assign a_bus[gr][0] = a_in[gr];
            assign a_vld[gr][0] = a_valid_in[gr];
            assign a_last[gr][0] = a_last_in[gr];
        end

        for (gc = 0; gc < COL; gc++) begin : GEN_B_BOUNDARY
            assign b_bus[0][gc] = b_in[gc];
            assign b_vld[0][gc] = b_valid_in[gc];
        end

        // Route the sentinel PE done flag to the grid output.
        assign tile_done = pe_done[done_row_index][done_col_index];

        for (gr = 0; gr < ROW; gr++) begin : GEN_ROW
            for (gc = 0; gc < COL; gc++) begin : GEN_COL
                systolic_pe #(
                    .DATA_WIDTH (DATA_WIDTH),
                    .ACC_WIDTH  (ACC_WIDTH)
                ) u_pe (
                    .clk         (clk),
                    .clear_acc   (clear_acc_pe_q[gr][gc]),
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
