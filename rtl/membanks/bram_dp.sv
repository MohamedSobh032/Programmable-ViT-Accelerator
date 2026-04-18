// ============================================================================
// Dual-Port BRAM Wrapper (Standardized for 2D Unpacked Arrays)
// ============================================================================
// Both ports support independent, simultaneous read and write.
//
// Parameterized DEPTH, WIDTH_ELEMENTS, and DATA_WIDTH. 
// Uses Unpacked arrays natively for seamless mapping into Systolic PUs.
// Contains an optional col_rd logic to simulate orthogonal matrix reads.
// ============================================================================

module bram_dp #(
    parameter int DEPTH  = 4096,
    parameter int WIDTH_ELEMENTS = 128,
    parameter int DATA_WIDTH = 8,
    parameter int ADDR_W = $clog2(DEPTH),
    parameter bit HAS_COL_RD = 0
) (
    input  logic              clk,

    // Port A — Read + Write
    input  logic              a_wr_en,
    input  logic [ADDR_W-1:0] a_addr,
    input  logic signed [DATA_WIDTH-1:0] a_wr_data [WIDTH_ELEMENTS],
    output logic signed [DATA_WIDTH-1:0] a_rd_data [WIDTH_ELEMENTS],

    // Port B — Read + Write
    input  logic              b_wr_en,
    input  logic [ADDR_W-1:0] b_addr,
    input  logic signed [DATA_WIDTH-1:0] b_wr_data [WIDTH_ELEMENTS],
    output logic signed [DATA_WIDTH-1:0] b_rd_data [WIDTH_ELEMENTS],

    // Optional Column Read Port (Combinational)
    input  logic [$clog2(WIDTH_ELEMENTS)-1:0] col_rd_addr,
    output logic signed [DATA_WIDTH-1:0]      col_rd_data [DEPTH]
);

    // Memory array
    (* ram_style = "block" *) logic signed [DATA_WIDTH-1:0] mem [DEPTH][WIDTH_ELEMENTS];

    // Port A
    always_ff @(posedge clk) begin
        if (a_wr_en)
            mem[a_addr] <= a_wr_data;
    end
    assign a_rd_data = mem[a_addr];

    // Port B
    always_ff @(posedge clk) begin
        if (b_wr_en)
            mem[b_addr] <= b_wr_data;
    end
    assign b_rd_data = mem[b_addr];

    // Optional combinational column read (for Systolic Array A-port)
    generate
        if (HAS_COL_RD) begin : gen_col_rd
            always_comb begin
                for (int r = 0; r < DEPTH; r++)
                    col_rd_data[r] = mem[r][col_rd_addr];
            end
        end else begin : gen_no_col_rd
            always_comb begin
                for (int r = 0; r < DEPTH; r++)
                    col_rd_data[r] = '0;
            end
        end
    endgenerate

endmodule
