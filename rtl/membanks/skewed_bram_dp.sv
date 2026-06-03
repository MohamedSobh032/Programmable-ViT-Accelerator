// =============================================================================
// skewed_bram_dp
// =============================================================================
// Bank-interleaved dual-port BRAM supporting two access modes (ROW and COL)
// on each of its three logical ports (write, read-A, read-B).  Used as the
// underlying physical memory for FMIB and (optionally) the activation buffer.
//
// Bank structure:
//   WIDTH_ELEMENTS physical BRAMs, each DEPTH-deep.  Element i of any
//   WIDTH_ELEMENTS-wide row lives in bank i, but the row within that bank
//   depends on the (base, row, col) coordinates and the current mode.
//
// Skew / lane-rotate addressing:
//   bank_offset = base + row + col (mod WIDTH_ELEMENTS).
//   For bank b, lane_idx = b − offset (modular subtraction wraps at
//   WIDTH_ELEMENTS).  This rotation allows any alignment-arbitrary slice of a
//   row to be read in a single cycle: e.g. elements [col .. col+WIDTH-1] map
//   to consecutive physical banks without any multiplexing overhead.
//
// MODE_ROW vs MODE_COL:
//   MODE_ROW (0): address computed as row × ROW_WORDS + (col + lane_idx) / WIDTH_ELEMENTS.
//                 Used for row-major activation reads (SA A-input, AB readback).
//   MODE_COL (1): address computed with per-lane row stride to support
//                 column-major writes.  Used by FMIB DMA preload (weights arrive
//                 column-by-column from the DMA engine).
//
// Port-A arbitration:
//   Port A is shared between write and read-A.  Write takes priority: when
//   wr_en is asserted, port_a_addr uses wr_addr_bank and the read-A output
//   forwards the written data.  rd_a_offset_q tracks the effective offset so
//   the post-read rotation (rd_a_data lane mux) is correct.
//
// Read-B port:
//   Port B is independent; rd_b_offset_q ensures the lane-rotation mux on
//   rd_b_data correctly maps the bank order to the requested element order.
//
// Upstream: processing_core (DMA preload write; FMIB read by SA input selector)
// Downstream: systolic_input_selector (FMIB row), host readback (AB read-B)
// =============================================================================
module skewed_bram_dp #(
    parameter int DEPTH,
    parameter int WIDTH_ELEMENTS,
    parameter int DATA_WIDTH,
    parameter int ADDR_WIDTH = $clog2(DEPTH),
    parameter int ROW_STRIDE = WIDTH_ELEMENTS,
    parameter bit WRITE_COL_MAJOR = 1'b0,
    parameter int BANK_SEL_W = (WIDTH_ELEMENTS > 1) ? $clog2(WIDTH_ELEMENTS) : 1
) (
    input  logic                            clk,

    // Fixed write port. Layout is chosen at compile time so FMIB can keep
    // its column-write transpose and AB can stay row-major without a live
    // wr_mode mux on the datapath.
    input  logic                            wr_en,
    input  logic                            wr_mode,
    input  logic [ADDR_WIDTH-1:0]           base_wr_addr,
    input  logic [ADDR_WIDTH-1:0]           row_wr_addr,
    input  logic [ADDR_WIDTH-1:0]           col_wr_addr,
    input  logic signed [DATA_WIDTH-1:0]    wr_data [WIDTH_ELEMENTS],

    // Read port A: SA input A.
    input  logic                            rd_a_mode,
    input  logic [ADDR_WIDTH-1:0]           base_rd_a_addr,
    input  logic [ADDR_WIDTH-1:0]           row_rd_a_addr,
    input  logic [ADDR_WIDTH-1:0]           col_rd_a_addr,
    output logic signed [DATA_WIDTH-1:0]    rd_a_data [WIDTH_ELEMENTS],

    // Read port B: SA input B or host readback.
    input  logic                            rd_b_mode,
    input  logic [ADDR_WIDTH-1:0]           base_rd_b_addr,
    input  logic [ADDR_WIDTH-1:0]           row_rd_b_addr,
    input  logic [ADDR_WIDTH-1:0]           col_rd_b_addr,
    output logic signed [DATA_WIDTH-1:0]    rd_b_data [WIDTH_ELEMENTS]
);

    localparam logic MODE_ROW = 1'b0;
    localparam logic MODE_COL = 1'b1;
    localparam int WORD_SHIFT = (WIDTH_ELEMENTS > 1) ? $clog2(WIDTH_ELEMENTS) : 0;
    localparam int ROW_WORDS  = (ROW_STRIDE + WIDTH_ELEMENTS - 1) / WIDTH_ELEMENTS;
    localparam int ELEM_ADDR_W = 2 * ADDR_WIDTH + 1;

    // Bank offset: the modular rotation base for lane assignment.
    // Adding base + row + col keeps element 0 of each vector in bank
    // ((base + row + col) mod WIDTH_ELEMENTS) so that arbitrary column-aligned
    // reads map one element per bank without collisions.
    logic [BANK_SEL_W-1:0] wr_offset;
    logic [BANK_SEL_W-1:0] rd_a_offset;
    logic [BANK_SEL_W-1:0] rd_b_offset;
    // Registered offsets delayed one cycle to match BRAM read latency.
    logic [BANK_SEL_W-1:0] rd_a_offset_q;
    logic [BANK_SEL_W-1:0] rd_b_offset_q;
    logic signed [DATA_WIDTH-1:0] bank_a_rd_flat [WIDTH_ELEMENTS];
    logic signed [DATA_WIDTH-1:0] bank_b_rd_flat [WIDTH_ELEMENTS];

    // bank_offset: offset = base + row + col (truncated to BANK_SEL_W bits)
    function automatic logic [BANK_SEL_W-1:0] bank_offset(
        input logic [ADDR_WIDTH-1:0] base_addr,
        input logic [ADDR_WIDTH-1:0] row_addr,
        input logic [ADDR_WIDTH-1:0] col_addr
    );
        bank_offset = BANK_SEL_W'(base_addr) + BANK_SEL_W'(row_addr) + BANK_SEL_W'(col_addr);
    endfunction

    function automatic logic [ELEM_ADDR_W-1:0] mul_const_words(
        input logic [ELEM_ADDR_W-1:0] value,
        input int                     words
    );
        automatic logic [ELEM_ADDR_W-1:0] acc;
        begin
            acc = '0;
            for (int bit_idx = 0; bit_idx < ELEM_ADDR_W; bit_idx++) begin
                if (((words >> bit_idx) & 1) != 0)
                    acc = acc + (value << bit_idx);
            end
            mul_const_words = acc;
        end
    endfunction

    function automatic logic [ADDR_WIDTH-1:0] lane_word_addr(
        input logic                    mode,
        input logic [ADDR_WIDTH-1:0]   base_addr,
        input logic [ELEM_ADDR_W-1:0]  row_word_base,
        input logic [ADDR_WIDTH-1:0]   col_addr,
        input logic [ELEM_ADDR_W-1:0]  col_word_addr,
        input logic [BANK_SEL_W-1:0]   lane_idx,
        input logic [ELEM_ADDR_W-1:0]  lane_row_stride
    );
        automatic logic [ELEM_ADDR_W-1:0] lane_word_base;

        if (mode == MODE_COL) begin
            lane_word_base = row_word_base + lane_row_stride + col_word_addr;
        end else begin
            lane_word_base = row_word_base + ((ELEM_ADDR_W'(col_addr) + ELEM_ADDR_W'(lane_idx)) >> WORD_SHIFT);
        end

        lane_word_addr = ADDR_WIDTH'(ELEM_ADDR_W'(base_addr) + lane_word_base);
    endfunction

    assign wr_offset   = bank_offset(base_wr_addr, row_wr_addr, col_wr_addr);
    assign rd_a_offset = bank_offset(base_rd_a_addr, row_rd_a_addr, col_rd_a_addr);
    assign rd_b_offset = bank_offset(base_rd_b_addr, row_rd_b_addr, col_rd_b_addr);

    logic [ELEM_ADDR_W-1:0] wr_row_word_base;
    logic [ELEM_ADDR_W-1:0] rd_a_row_word_base;
    logic [ELEM_ADDR_W-1:0] rd_b_row_word_base;
    logic [ELEM_ADDR_W-1:0] wr_col_word_addr;
    logic [ELEM_ADDR_W-1:0] rd_a_col_word_addr;
    logic [ELEM_ADDR_W-1:0] rd_b_col_word_addr;

    always_comb begin
        wr_row_word_base   = mul_const_words(ELEM_ADDR_W'(row_wr_addr),   ROW_WORDS);
        rd_a_row_word_base = mul_const_words(ELEM_ADDR_W'(row_rd_a_addr), ROW_WORDS);
        rd_b_row_word_base = mul_const_words(ELEM_ADDR_W'(row_rd_b_addr), ROW_WORDS);

        wr_col_word_addr   = ELEM_ADDR_W'(col_wr_addr)   >> WORD_SHIFT;
        rd_a_col_word_addr = ELEM_ADDR_W'(col_rd_a_addr) >> WORD_SHIFT;
        rd_b_col_word_addr = ELEM_ADDR_W'(col_rd_b_addr) >> WORD_SHIFT;
    end

    for (genvar bank = 0; bank < WIDTH_ELEMENTS; bank++) begin : g_bank
        (* ram_style = "block" *) logic signed [DATA_WIDTH-1:0] mem [DEPTH];
        localparam logic [BANK_SEL_W-1:0] BANK_ID = BANK_SEL_W'(bank);

        logic [BANK_SEL_W-1:0] wr_lane_idx;
        logic [BANK_SEL_W-1:0] rd_a_lane_idx;
        logic [BANK_SEL_W-1:0] rd_b_lane_idx;
        logic [ELEM_ADDR_W-1:0] wr_lane_stride;
        logic [ELEM_ADDR_W-1:0] rd_a_lane_stride;
        logic [ELEM_ADDR_W-1:0] rd_b_lane_stride;
        logic [ADDR_WIDTH-1:0] wr_addr_bank;
        logic [ADDR_WIDTH-1:0] rd_a_addr_bank;
        logic [ADDR_WIDTH-1:0] rd_b_addr_bank;
        logic [ADDR_WIDTH-1:0] port_a_addr;
        logic signed [DATA_WIDTH-1:0] a_rd_q;
        logic signed [DATA_WIDTH-1:0] b_rd_q;

        always_comb begin
            wr_lane_idx   = BANK_ID - wr_offset;
            rd_a_lane_idx = BANK_ID - rd_a_offset;
            rd_b_lane_idx = BANK_ID - rd_b_offset;

            wr_lane_stride   = mul_const_words(ELEM_ADDR_W'(wr_lane_idx),   ROW_WORDS);
            rd_a_lane_stride = mul_const_words(ELEM_ADDR_W'(rd_a_lane_idx), ROW_WORDS);
            rd_b_lane_stride = mul_const_words(ELEM_ADDR_W'(rd_b_lane_idx), ROW_WORDS);

            wr_addr_bank = lane_word_addr(
                wr_mode,
                base_wr_addr,
                wr_row_word_base,
                col_wr_addr,
                wr_col_word_addr,
                wr_lane_idx,
                wr_lane_stride
            );
            rd_a_addr_bank = lane_word_addr(
                rd_a_mode,
                base_rd_a_addr,
                rd_a_row_word_base,
                col_rd_a_addr,
                rd_a_col_word_addr,
                rd_a_lane_idx,
                rd_a_lane_stride
            );
            rd_b_addr_bank = lane_word_addr(
                rd_b_mode,
                base_rd_b_addr,
                rd_b_row_word_base,
                col_rd_b_addr,
                rd_b_col_word_addr,
                rd_b_lane_idx,
                rd_b_lane_stride
            );
            port_a_addr = wr_en ? wr_addr_bank : rd_a_addr_bank;
        end

        always_ff @(posedge clk) begin
            if (wr_en)
                mem[port_a_addr] <= wr_data[wr_lane_idx];
            a_rd_q <= mem[port_a_addr];
        end

        always_ff @(posedge clk) begin
            b_rd_q <= mem[rd_b_addr_bank];
        end

        assign bank_a_rd_flat[bank] = a_rd_q;
        assign bank_b_rd_flat[bank] = b_rd_q;
    end
    

    always_ff @(posedge clk) begin
        rd_a_offset_q <= wr_en ? wr_offset : rd_a_offset;
        rd_b_offset_q <= rd_b_offset;
    end

    always_comb begin
        for (int lane = 0; lane < WIDTH_ELEMENTS; lane++) begin
            rd_a_data[lane] = bank_a_rd_flat[BANK_SEL_W'(lane) + rd_a_offset_q];
            rd_b_data[lane] = bank_b_rd_flat[BANK_SEL_W'(lane) + rd_b_offset_q];
        end
    end

endmodule