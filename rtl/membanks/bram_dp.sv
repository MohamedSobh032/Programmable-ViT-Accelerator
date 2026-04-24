module bram_dp #(
    parameter int DEPTH,
    parameter int WIDTH_ELEMENTS,
    parameter int DATA_WIDTH,
    parameter int ADDR_W = $clog2(DEPTH)
) (
    input  logic                         clk,
    input  logic                         rst_n,

    input  logic                         wr_en,
    input  logic        [ADDR_W-1:0]     wr_addr,
    input  logic signed [DATA_WIDTH-1:0] wr_data [WIDTH_ELEMENTS],

    input  logic        [ADDR_W-1:0]     a_rd_addr,
    output logic signed [DATA_WIDTH-1:0] a_rd_data [WIDTH_ELEMENTS],

    input  logic        [ADDR_W-1:0]     b_rd_addr,
    output logic signed [DATA_WIDTH-1:0] b_rd_data [WIDTH_ELEMENTS]
);

    // Memory array
    (* ram_style = "block" *) logic signed [DATA_WIDTH-1:0] mem [DEPTH][WIDTH_ELEMENTS];

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            for (int i = 0; i < DEPTH; i++)
                for (int j = 0; j < WIDTH_ELEMENTS; j++)
                    mem[i][j] <= '0;
        end else if (wr_en) begin
            mem[wr_addr] <= wr_data;
        end
        // Synchronous reads (matches FPGA Block RAM behaviour)
        a_rd_data <= mem[a_rd_addr];
        b_rd_data <= mem[b_rd_addr];
    end

endmodule