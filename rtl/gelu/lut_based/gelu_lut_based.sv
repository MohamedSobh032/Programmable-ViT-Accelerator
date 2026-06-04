// =============================================================================
// gelu_lut_based
// =============================================================================
// Lookup-table based GELU for VECTOR_SIZE parallel INT8 lanes.  Each element
// is mapped through a RAM-based LUT whose contents are loaded at runtime from
// DRAM via the DMA engine, enabling per-model exact GELU approximations.
//
// LUT indexing:
//   The INT8 input is reinterpreted as unsigned (by adding ADDR_BIAS = 0x80),
//   then the top LUT_ADDR_W = DATA_WIDTH - 2 bits select the LUT row.
//   The bottom 2 bits are discarded (coarser granularity; 64 entries per sign).
//
// Bank organisation:
//   The LUT is partitioned into LOAD_ELEMS = LOAD_BUS_W / DATA_WIDTH banks,
//   each ROW_DEPTH = 2^(LUT_ADDR_W - log2(LOAD_ELEMS)) deep.
//   DMA writes LOAD_ELEMS entries per beat; the beat index selects the row.
//   All VECTOR_SIZE lanes share the same bank structure with independent
//   distributed-RAM instances per (lane, bank) pair.
//   (* ram_style = "distributed" *) keeps the LUT in LUT-RAM for low latency.
//
// Latency: combinational (single-cycle LUT read, no registers in this module).
//   gelu_vector adds one registered output stage on top.
//
// Upstream: gelu_vector (provides data_in; DMA path provides write port)
// Downstream: gelu_vector (output register stage)
// =============================================================================
module gelu_lut_based #(
    parameter int DATA_WIDTH  = 8,
    parameter int VECTOR_SIZE = 16,
    parameter int LOAD_BUS_W  = 64
) (
    input  logic                         clk,
    input  logic signed [DATA_WIDTH-1:0] in_vector  [VECTOR_SIZE-1:0],
    input  logic                         gelu_lut_wr_en,
    input  logic        [DATA_WIDTH-1:0] gelu_lut_wr_beat_idx,
    input  logic        [LOAD_BUS_W-1:0] gelu_lut_wr_data,
    output logic signed [DATA_WIDTH-1:0] out_vector [VECTOR_SIZE-1:0]
);

    // INDEX_SHIFT is because in the golden modelling bn2sm 3la 256 w bndrb f 64, y3ny mel akher shift right b 2 bits
    localparam int LUT_INDEX_SHIFT = 2;
    localparam int LUT_ADDR_W = DATA_WIDTH - LUT_INDEX_SHIFT;

    // Bank organisation parameters
    localparam int LOAD_ELEMS = LOAD_BUS_W / DATA_WIDTH;
    localparam int BANK_SEL_BITS = (LOAD_ELEMS > 1) ? $clog2(LOAD_ELEMS) : 0;
    localparam int BANK_SEL_W = (BANK_SEL_BITS > 0) ? BANK_SEL_BITS : 1;
    localparam int ROW_ADDR_W = LUT_ADDR_W - BANK_SEL_BITS;
    localparam int ROW_DEPTH = 1 << ROW_ADDR_W;
    localparam logic [DATA_WIDTH-1:0] ADDR_BIAS = {1'b1, {(DATA_WIDTH-1){1'b0}}};

    genvar lane_idx;
    genvar bank_idx;
    generate
        for (lane_idx = 0; lane_idx < VECTOR_SIZE; lane_idx = lane_idx + 1) begin : g_lane_lut
            logic [DATA_WIDTH-1:0] biased_index;
            logic [LUT_ADDR_W-1:0] lut_index;
            logic [BANK_SEL_W-1:0] read_bank;
            logic [ROW_ADDR_W-1:0] read_row;
            logic [DATA_WIDTH-1:0] bank_rd_data [0:LOAD_ELEMS-1];

            // Compute LUT index for this lane's input element
            assign biased_index = $unsigned(in_vector[lane_idx]) + ADDR_BIAS;
            assign lut_index = biased_index[DATA_WIDTH-1:LUT_INDEX_SHIFT];
            assign read_row = lut_index[LUT_ADDR_W-1:BANK_SEL_BITS];

            // sanity if condition bas 3shan mydrb4.
            if (BANK_SEL_BITS > 0) begin : g_read_bank_select
                assign read_bank = lut_index[BANK_SEL_BITS-1:0];
            end else begin : g_single_bank_select
                assign read_bank = '0;
            end

            // for each bank in the LUT, instantiate a distributed RAM and connect read/write ports
            for (bank_idx = 0; bank_idx < LOAD_ELEMS; bank_idx = bank_idx + 1) begin : g_bank
                (* ram_style = "distributed" *)
                logic [DATA_WIDTH-1:0] bank_mem [0:ROW_DEPTH-1];

                // Write port, byt8yr every block.
                always @(posedge clk) begin
                    if (gelu_lut_wr_en && (int'(gelu_lut_wr_beat_idx) < ROW_DEPTH))
                        bank_mem[gelu_lut_wr_beat_idx[ROW_ADDR_W-1:0]] <= gelu_lut_wr_data[bank_idx * DATA_WIDTH +: DATA_WIDTH];
                end

                assign bank_rd_data[bank_idx] = bank_mem[read_row];
            end

            // read port
            always_comb begin
                out_vector[lane_idx] = '0;
                for (int bank_sel = 0; bank_sel < LOAD_ELEMS; bank_sel++) begin
                    if (read_bank == BANK_SEL_W'(bank_sel))
                        out_vector[lane_idx] = $signed(bank_rd_data[bank_sel]);
                end
            end
        end
    endgenerate

endmodule