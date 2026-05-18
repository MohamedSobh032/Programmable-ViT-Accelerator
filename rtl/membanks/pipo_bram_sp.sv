module pipo_bram_sp #(
    parameter int SLOT_DEPTH,
    parameter int WIDTH_ELEMENTS,
    parameter int DATA_WIDTH,
    parameter int ADDR_WIDTH = (SLOT_DEPTH > 1) ? $clog2(SLOT_DEPTH) : 1
) (
    input  logic                            clk,

    // DMA fills one explicit slot while the SA reads the other.
    input  logic                            wr_en,
    input  logic                            wr_slot,
    input  logic [ADDR_WIDTH-1:0]           wr_row_addr,
    input  logic signed [DATA_WIDTH-1:0]    wr_data [WIDTH_ELEMENTS],

    input  logic                            rd_slot,
    input  logic [ADDR_WIDTH-1:0]           rd_row_addr,
    output logic signed [DATA_WIDTH-1:0]    rd_data [WIDTH_ELEMENTS]
);

    logic rd_slot_q;

    always_ff @(posedge clk) begin
        rd_slot_q <= rd_slot;
    end

    for (genvar bank = 0; bank < WIDTH_ELEMENTS; bank++) begin : g_bank
        // Each slot is a dedicated row-major SP RAM. The controller selects
        // the active slot directly, so there is no base-address decode.
        (* ram_style = "block" *) logic signed [DATA_WIDTH-1:0] slot0_mem [SLOT_DEPTH];
        (* ram_style = "block" *) logic signed [DATA_WIDTH-1:0] slot1_mem [SLOT_DEPTH];
`ifndef SYNTHESIS
        logic signed [DATA_WIDTH-1:0] mem [2 * SLOT_DEPTH];
`endif

        logic [ADDR_WIDTH-1:0] slot0_addr;
        logic [ADDR_WIDTH-1:0] slot1_addr;
        logic signed [DATA_WIDTH-1:0] slot0_rd_q;
        logic signed [DATA_WIDTH-1:0] slot1_rd_q;

        assign slot0_addr = (wr_en && !wr_slot) ? wr_row_addr : rd_row_addr;
        assign slot1_addr = (wr_en &&  wr_slot) ? wr_row_addr : rd_row_addr;

        always_ff @(posedge clk) begin
            if (wr_en && !wr_slot) begin
                slot0_mem[slot0_addr] <= wr_data[bank];
`ifndef SYNTHESIS
                mem[slot0_addr] <= wr_data[bank];
`endif
            end
            slot0_rd_q <= slot0_mem[slot0_addr];
        end

        always_ff @(posedge clk) begin
            if (wr_en && wr_slot) begin
                slot1_mem[slot1_addr] <= wr_data[bank];
`ifndef SYNTHESIS
                mem[SLOT_DEPTH + slot1_addr] <= wr_data[bank];
`endif
            end
            slot1_rd_q <= slot1_mem[slot1_addr];
        end

        assign rd_data[bank] = rd_slot_q ? slot1_rd_q : slot0_rd_q;
    end
    
endmodule