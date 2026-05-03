module bram_sp #(
    parameter int DEPTH,
    parameter int WIDTH_ELEMENTS,
    parameter int DATA_WIDTH,
    parameter int ADDR_W     = $clog2(DEPTH),
    parameter int BANK_SEL_W = $clog2(WIDTH_ELEMENTS)
) (
    input  logic                         clk,
    input  logic                         wr_en,
    input  logic        [ADDR_W-1:0]     wr_addr [WIDTH_ELEMENTS],
    input  logic        [BANK_SEL_W-1:0] wr_bank [WIDTH_ELEMENTS],
    input  logic signed [DATA_WIDTH-1:0] wr_data [WIDTH_ELEMENTS],
    input  logic        [ADDR_W-1:0]     rd_addr [WIDTH_ELEMENTS],
    input  logic        [BANK_SEL_W-1:0] rd_bank [WIDTH_ELEMENTS],
    output logic signed [DATA_WIDTH-1:0] rd_data [WIDTH_ELEMENTS]
);

    logic [BANK_SEL_W-1:0] rd_bank_q [WIDTH_ELEMENTS];
    logic signed [DATA_WIDTH-1:0] bank_rd_flat [WIDTH_ELEMENTS];

    for (genvar bank = 0; bank < WIDTH_ELEMENTS; bank++) begin : g_bank
        (* ram_style = "block" *) logic signed [DATA_WIDTH-1:0] mem [DEPTH];
        localparam logic [BANK_SEL_W-1:0] BANK_ID = BANK_SEL_W'(bank);

        logic                         bank_wr_hit;
        logic        [ADDR_W-1:0]     bank_wr_addr;
        logic signed [DATA_WIDTH-1:0] bank_wr_data;
        always_comb begin
            bank_wr_hit  = 1'b0;
            bank_wr_addr = '0;
            bank_wr_data = '0;
            for (int lane = 0; lane < WIDTH_ELEMENTS; lane++) begin
                if (wr_bank[lane] == BANK_ID) begin
                    bank_wr_hit  = 1'b1;
                    bank_wr_addr = wr_addr[lane];
                    bank_wr_data = wr_data[lane];
                end
            end
        end

        logic [ADDR_W-1:0] bank_rd_addr_sel;
        always_comb begin
            bank_rd_addr_sel = rd_addr[0];
            for (int lane = 0; lane < WIDTH_ELEMENTS; lane++)
                if (rd_bank[lane] == BANK_ID)
                    bank_rd_addr_sel = rd_addr[lane];
        end

        logic signed [DATA_WIDTH-1:0] rd_q;
        always_ff @(posedge clk) begin
            if (wr_en && bank_wr_hit)
                mem[bank_wr_addr] <= bank_wr_data;
        end
        always_ff @(posedge clk) begin
            rd_q <= mem[bank_rd_addr_sel];
        end

        assign bank_rd_flat[bank] = rd_q;
    end

    always_ff @(posedge clk) begin
        for (int lane = 0; lane < WIDTH_ELEMENTS; lane++)
            rd_bank_q[lane] <= rd_bank[lane];
    end

    always_comb begin
        for (int lane = 0; lane < WIDTH_ELEMENTS; lane++)
            rd_data[lane] = bank_rd_flat[rd_bank_q[lane]];
    end

endmodule