// bram_tp — Triple-Read-Port Skewed-Banked BRAM
// 1W+3R via two memory copies: Copy 1 (TDP) W+R_a+R_b, Copy 2 (SDP) W+R_c.
module bram_tp #(
    parameter int DEPTH,
    parameter int WIDTH_ELEMENTS,
    parameter int DATA_WIDTH,
    parameter int ADDR_W = $clog2(DEPTH),
    parameter int BANK_SEL_W = (WIDTH_ELEMENTS > 1) ? $clog2(WIDTH_ELEMENTS) : 1
) (
    input  logic                         clk,
    input  logic                         wr_en,
    input  logic        [ADDR_W-1:0]     wr_addr [WIDTH_ELEMENTS],
    input  logic        [BANK_SEL_W-1:0] wr_bank [WIDTH_ELEMENTS],
    input  logic signed [DATA_WIDTH-1:0] wr_data [WIDTH_ELEMENTS],
    input  logic        [ADDR_W-1:0]     a_rd_addr [WIDTH_ELEMENTS],
    input  logic        [BANK_SEL_W-1:0] a_rd_bank [WIDTH_ELEMENTS],
    output logic signed [DATA_WIDTH-1:0] a_rd_data [WIDTH_ELEMENTS],
    input  logic        [ADDR_W-1:0]     b_rd_addr [WIDTH_ELEMENTS],
    input  logic        [BANK_SEL_W-1:0] b_rd_bank [WIDTH_ELEMENTS],
    output logic signed [DATA_WIDTH-1:0] b_rd_data [WIDTH_ELEMENTS],
    input  logic        [ADDR_W-1:0]     c_rd_addr [WIDTH_ELEMENTS],
    input  logic        [BANK_SEL_W-1:0] c_rd_bank [WIDTH_ELEMENTS],
    output logic signed [DATA_WIDTH-1:0] c_rd_data [WIDTH_ELEMENTS]
);

    logic [BANK_SEL_W-1:0] a_rd_bank_q [WIDTH_ELEMENTS];
    logic [BANK_SEL_W-1:0] b_rd_bank_q [WIDTH_ELEMENTS];
    logic [BANK_SEL_W-1:0] c_rd_bank_q [WIDTH_ELEMENTS];
    logic signed [DATA_WIDTH-1:0] bank_a_rd_flat [WIDTH_ELEMENTS];
    logic signed [DATA_WIDTH-1:0] bank_b_rd_flat [WIDTH_ELEMENTS];
    logic signed [DATA_WIDTH-1:0] bank_c_rd_flat [WIDTH_ELEMENTS];

    for (genvar bank = 0; bank < WIDTH_ELEMENTS; bank++) begin : g_bank
        localparam logic [BANK_SEL_W-1:0] BANK_ID = BANK_SEL_W'(bank);

        // ---- Write pre-MUX ----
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

        // ---- Read pre-MUXes ----
        logic [ADDR_W-1:0] rd_a_sel, rd_b_sel, rd_c_sel;
        always_comb begin
            rd_a_sel = a_rd_addr[0];
            for (int lane = 0; lane < WIDTH_ELEMENTS; lane++)
                if (a_rd_bank[lane] == BANK_ID) rd_a_sel = a_rd_addr[lane];
        end
        always_comb begin
            rd_b_sel = b_rd_addr[0];
            for (int lane = 0; lane < WIDTH_ELEMENTS; lane++)
                if (b_rd_bank[lane] == BANK_ID) rd_b_sel = b_rd_addr[lane];
        end
        always_comb begin
            rd_c_sel = c_rd_addr[0];
            for (int lane = 0; lane < WIDTH_ELEMENTS; lane++)
                if (c_rd_bank[lane] == BANK_ID) rd_c_sel = c_rd_addr[lane];
        end

        // ---- Copy 1 (TDP): Port A = write + read_a, Port B = read_b ----
        (* ram_style = "block" *) logic signed [DATA_WIDTH-1:0] mem_ab [DEPTH];
        logic [ADDR_W-1:0] port_a_addr;
        assign port_a_addr = (wr_en && bank_wr_hit) ? bank_wr_addr : rd_a_sel;

        logic signed [DATA_WIDTH-1:0] a_rd_q, b_rd_q;
        always_ff @(posedge clk) begin
            if (wr_en && bank_wr_hit)
                mem_ab[port_a_addr] <= bank_wr_data;
            a_rd_q <= mem_ab[port_a_addr];
        end
        always_ff @(posedge clk) begin
            b_rd_q <= mem_ab[rd_b_sel];
        end

        // ---- Copy 2 (SDP): Port A = write, Port B = read_c ----
        (* ram_style = "block" *) logic signed [DATA_WIDTH-1:0] mem_c [DEPTH];
        logic signed [DATA_WIDTH-1:0] c_rd_q;
        always_ff @(posedge clk) begin
            if (wr_en && bank_wr_hit)
                mem_c[bank_wr_addr] <= bank_wr_data;
        end
        always_ff @(posedge clk) begin
            c_rd_q <= mem_c[rd_c_sel];
        end

        assign bank_a_rd_flat[bank] = a_rd_q;
        assign bank_b_rd_flat[bank] = b_rd_q;
        assign bank_c_rd_flat[bank] = c_rd_q;
    end

    always_ff @(posedge clk) begin
        for (int lane = 0; lane < WIDTH_ELEMENTS; lane++) begin
            a_rd_bank_q[lane] <= a_rd_bank[lane];
            b_rd_bank_q[lane] <= b_rd_bank[lane];
            c_rd_bank_q[lane] <= c_rd_bank[lane];
        end
    end

    always_comb begin
        for (int lane = 0; lane < WIDTH_ELEMENTS; lane++) begin
            a_rd_data[lane] = bank_a_rd_flat[a_rd_bank_q[lane]];
            b_rd_data[lane] = bank_b_rd_flat[b_rd_bank_q[lane]];
            c_rd_data[lane] = bank_c_rd_flat[c_rd_bank_q[lane]];
        end
    end

endmodule