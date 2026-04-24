module bram_sp #(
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

    input  logic        [ADDR_W-1:0]     rd_addr,
    output logic signed [DATA_WIDTH-1:0] rd_data [WIDTH_ELEMENTS]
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
        // Synchronous read (matches FPGA Block RAM behaviour)
        rd_data <= mem[rd_addr];
    end

endmodule
