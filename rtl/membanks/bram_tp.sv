// bram_tp — Triple-Read-Port Skewed-Banked BRAM
// ----------------------------------------------------------------------------
// One write port + three independent combinational read ports (A, B, C).
// The wrapper supplies per-lane bank selects and bank-local addresses from the
// diagonal mapping AGU.
// ============================================================================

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

    logic signed [DATA_WIDTH-1:0] bank_a_rd_data [WIDTH_ELEMENTS][WIDTH_ELEMENTS];
    logic signed [DATA_WIDTH-1:0] bank_b_rd_data [WIDTH_ELEMENTS][WIDTH_ELEMENTS];
    logic signed [DATA_WIDTH-1:0] bank_c_rd_data [WIDTH_ELEMENTS][WIDTH_ELEMENTS];
    logic [BANK_SEL_W-1:0]        a_rd_bank_q   [WIDTH_ELEMENTS];
    logic [BANK_SEL_W-1:0]        b_rd_bank_q   [WIDTH_ELEMENTS];
    logic [BANK_SEL_W-1:0]        c_rd_bank_q   [WIDTH_ELEMENTS];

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

        always_ff @(posedge clk) begin
            if (wr_en && bank_wr_hit) begin
                mem[bank_wr_addr] <= bank_wr_data;
            end
        end

        always_ff @(posedge clk) begin
            for (int lane = 0; lane < WIDTH_ELEMENTS; lane++) begin
                bank_a_rd_data[bank][lane] <= mem[a_rd_addr[lane]];
                bank_b_rd_data[bank][lane] <= mem[b_rd_addr[lane]];
                bank_c_rd_data[bank][lane] <= mem[c_rd_addr[lane]];
            end
        end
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
            a_rd_data[lane] = bank_a_rd_data[a_rd_bank_q[lane]][lane];
            b_rd_data[lane] = bank_b_rd_data[b_rd_bank_q[lane]][lane];
            c_rd_data[lane] = bank_c_rd_data[c_rd_bank_q[lane]][lane];
        end
    end

endmodule