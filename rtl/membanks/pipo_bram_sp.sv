// =============================================================================
// pipo_bram_sp
// =============================================================================
// Ping-pong single-port BRAM (2 slots) for weight and requant double-buffering.
// One slot is actively written by the DMA engine while the other is being read
// by the systolic array feed path.  Slot selection is explicit: the DMA writes
// to wr_slot and the SA reads from rd_slot.
//
// Physical organisation:
//   WIDTH_ELEMENTS banks, each with two independent SLOT_DEPTH-deep arrays
//   (slot0_mem, slot1_mem).  The rd_slot selection is registered (rd_slot_q)
//   to match the one-cycle synchronous BRAM read latency so the output data
//   correctly identifies which bank it came from.
//
// Simulation visibility:
//   A combined `mem[2*SLOT_DEPTH]` flat array shadows the two slot arrays in
//   simulation-only (`ifdef SIMULATION) for easy waveform inspection.  It is
//   not synthesised.
//
// Upstream: buffer_subsystem (DMA preload path)
// Downstream: matrix_multiply_unit (weight PIPO) / processing_core (requant PIPO)
// =============================================================================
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

        // Simulation-only flat array for easy waveform viewing. Not synthesised.
`ifndef SYNTHESIS
        logic signed [DATA_WIDTH-1:0] mem [2 * SLOT_DEPTH];
`endif

        logic signed [DATA_WIDTH-1:0] slot0_rd_q;
        logic signed [DATA_WIDTH-1:0] slot1_rd_q;

        always_ff @(posedge clk) begin
            // write_slot == 0 then write to slot0_mem, else write to slot1_mem. e3mlha b !
            if (wr_en && !wr_slot) begin
                slot0_mem[wr_row_addr] <= wr_data[bank];
`ifndef SYNTHESIS
                mem[wr_row_addr] <= wr_data[bank];
`endif
            end
            slot0_rd_q <= slot0_mem[rd_row_addr];
        end

        always_ff @(posedge clk) begin
            if (wr_en && wr_slot) begin
                slot1_mem[wr_row_addr] <= wr_data[bank];
`ifndef SYNTHESIS
                mem[SLOT_DEPTH + wr_row_addr] <= wr_data[bank];
`endif
            end
            slot1_rd_q <= slot1_mem[rd_row_addr];
        end

        assign rd_data[bank] = rd_slot_q ? slot1_rd_q : slot0_rd_q;
    end
    
endmodule
