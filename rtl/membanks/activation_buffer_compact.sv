// =============================================================================
// activation_buffer_compact
// =============================================================================
// Triple-port (1 write + 2 read) banked activation buffer supporting two
// physical address layouts: C-layout (attention channel dimension) and
// H-layout (MLP hidden dimension), selected independently per port.
//
// Bank organisation:
//   WIDTH_ELEMENTS physical SP BRAMs.  Element e of any WIDTH_ELEMENTS-wide
//   word lives in bank (e mod WIDTH_ELEMENTS).  Rotating the bank selection
//   by col_offset allows arbitrary SA_DIM-aligned column reads in a single
//   cycle with no inter-bank arbitration.
//
// Layout selection (*_use_h_layout):
//   C-layout: ROW_WORDS = ceil(C_ROW_STRIDE / WIDTH_ELEMENTS)
//             Used for Q/K/V/S/Z/PROJ data stored in channel order.
//   H-layout: ROW_WORDS = ceil(H_ROW_STRIDE / WIDTH_ELEMENTS)
//             Used for MLP hidden activations (wider row stride).
//   Both layouts coexist in the same physical BRAM address space, segmented
//   by the base address provided to each access.
//
// Port-A arbitration:
//   Write takes priority over read-A; both share the physical BRAM Port-A.
//   When a write and read-A collide on the same address the write data is
//   forwarded.  rd_a_offset_q tracks which offset was active so the output
//   rotation is correct even on forwarded cycles.
//
// Lane-rotate addressing:
//   wr_lane_idx = BANK_ID − wr_offset (modular subtraction, BANK_SEL_W bits).
//   This rotation maps element 0 of the requested column to bank (base+row+col)
//   so that any aligned WIDTH_ELEMENTS-wide slice can be accessed in one cycle.
//
// Upstream: matmul_epilogue_pipeline (writes SA outputs to Q/K/V/S/Z/MLP slots)
//           non_linear_block (writes softmax output back to S_prob slot)
// Downstream: systolic_input_selector (read-A = SA A input, read-B = SA B input)
//             agu_core manages base addresses per slot per phase
// =============================================================================
module activation_buffer_compact #(
    parameter int DEPTH,
    parameter int WIDTH_ELEMENTS,
    parameter int DATA_WIDTH,
    parameter int ADDR_WIDTH = $clog2(DEPTH),
    parameter int C_ROW_STRIDE = WIDTH_ELEMENTS,
    parameter int H_ROW_STRIDE = C_ROW_STRIDE,
    parameter int BANK_SEL_W = (WIDTH_ELEMENTS > 1) ? $clog2(WIDTH_ELEMENTS) : 1
) (
    input  logic                            clk,

    input  logic                            wr_en,
    input  logic                            wr_mode,
    input  logic                            wr_use_h_layout,
    input  logic [ADDR_WIDTH-1:0]           base_wr_addr,
    input  logic [ADDR_WIDTH-1:0]           row_wr_addr,
    input  logic [ADDR_WIDTH-1:0]           col_wr_addr,
    input  logic signed [DATA_WIDTH-1:0]    wr_data [WIDTH_ELEMENTS],

    input  logic                            rd_a_mode,
    input  logic                            rd_a_use_h_layout,
    input  logic [ADDR_WIDTH-1:0]           base_rd_a_addr,
    input  logic [ADDR_WIDTH-1:0]           row_rd_a_addr,
    input  logic [ADDR_WIDTH-1:0]           col_rd_a_addr,
    output logic signed [DATA_WIDTH-1:0]    rd_a_data [WIDTH_ELEMENTS],

    input  logic                            rd_b_mode,
    input  logic                            rd_b_use_h_layout,
    input  logic [ADDR_WIDTH-1:0]           base_rd_b_addr,
    input  logic [ADDR_WIDTH-1:0]           row_rd_b_addr,
    input  logic [ADDR_WIDTH-1:0]           col_rd_b_addr,
    output logic signed [DATA_WIDTH-1:0]    rd_b_data [WIDTH_ELEMENTS]
);

    localparam logic MODE_ROW = 1'b0;
    localparam logic MODE_COL = 1'b1;
    localparam int WORD_SHIFT = (WIDTH_ELEMENTS > 1) ? $clog2(WIDTH_ELEMENTS) : 0;
    localparam int C_ROW_WORDS = (C_ROW_STRIDE + WIDTH_ELEMENTS - 1) / WIDTH_ELEMENTS;
    localparam int H_ROW_WORDS = (H_ROW_STRIDE + WIDTH_ELEMENTS - 1) / WIDTH_ELEMENTS;
    localparam int ELEM_ADDR_W = 2 * ADDR_WIDTH + 1;

    logic [BANK_SEL_W-1:0] wr_offset;
    logic [BANK_SEL_W-1:0] rd_a_offset;
    logic [BANK_SEL_W-1:0] rd_b_offset;
    logic [BANK_SEL_W-1:0] rd_a_offset_q;
    logic [BANK_SEL_W-1:0] rd_b_offset_q;
    logic signed [DATA_WIDTH-1:0] bank_a_rd_flat [WIDTH_ELEMENTS];
    logic signed [DATA_WIDTH-1:0] bank_b_rd_flat [WIDTH_ELEMENTS];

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
        input logic [ELEM_ADDR_W-1:0]  row_base_addr,
        input logic [ADDR_WIDTH-1:0]   col_addr,
        input logic [ELEM_ADDR_W-1:0]  col_word_addr,
        input logic [BANK_SEL_W-1:0]   lane_idx,
        input logic [ELEM_ADDR_W-1:0]  lane_row_stride
    );
        automatic logic [ELEM_ADDR_W-1:0] lane_word_base;
        begin
            if (mode == MODE_COL) begin
                lane_word_base = row_base_addr + lane_row_stride + col_word_addr;
            end else begin
                lane_word_base = row_base_addr + ((ELEM_ADDR_W'(col_addr) + ELEM_ADDR_W'(lane_idx)) >> WORD_SHIFT);
            end

            lane_word_addr = ADDR_WIDTH'(lane_word_base);
        end
    endfunction

    // COMPUte the bank offset for each port aalone.
    assign wr_offset   = bank_offset(base_wr_addr, row_wr_addr, col_wr_addr);
    assign rd_a_offset = bank_offset(base_rd_a_addr, row_rd_a_addr, col_rd_a_addr);
    assign rd_b_offset = bank_offset(base_rd_b_addr, row_rd_b_addr, col_rd_b_addr);

    logic [ELEM_ADDR_W-1:0] wr_row_base_c;
    logic [ELEM_ADDR_W-1:0] wr_row_base_h;
    logic [ELEM_ADDR_W-1:0] rd_a_row_base_c;
    logic [ELEM_ADDR_W-1:0] rd_a_row_base_h;
    logic [ELEM_ADDR_W-1:0] rd_b_row_base_c;
    logic [ELEM_ADDR_W-1:0] rd_b_row_base_h;
    logic [ELEM_ADDR_W-1:0] wr_row_base;
    logic [ELEM_ADDR_W-1:0] rd_a_row_base;
    logic [ELEM_ADDR_W-1:0] rd_b_row_base;
    logic [ELEM_ADDR_W-1:0] wr_col_word_addr;
    logic [ELEM_ADDR_W-1:0] rd_a_col_word_addr;
    logic [ELEM_ADDR_W-1:0] rd_b_col_word_addr;

    always_comb begin
        // base addresses computation: base + row * words_per_row.
        wr_row_base_c   = ELEM_ADDR_W'(base_wr_addr)   + mul_const_words(ELEM_ADDR_W'(row_wr_addr),   C_ROW_WORDS);
        wr_row_base_h   = ELEM_ADDR_W'(base_wr_addr)   + mul_const_words(ELEM_ADDR_W'(row_wr_addr),   H_ROW_WORDS);
        rd_a_row_base_c = ELEM_ADDR_W'(base_rd_a_addr) + mul_const_words(ELEM_ADDR_W'(row_rd_a_addr), C_ROW_WORDS);
        rd_a_row_base_h = ELEM_ADDR_W'(base_rd_a_addr) + mul_const_words(ELEM_ADDR_W'(row_rd_a_addr), H_ROW_WORDS);
        rd_b_row_base_c = ELEM_ADDR_W'(base_rd_b_addr) + mul_const_words(ELEM_ADDR_W'(row_rd_b_addr), C_ROW_WORDS);
        rd_b_row_base_h = ELEM_ADDR_W'(base_rd_b_addr) + mul_const_words(ELEM_ADDR_W'(row_rd_b_addr), H_ROW_WORDS);

        // select between C and H layout based on per-port configuration bit.
        wr_row_base     = wr_use_h_layout   ? wr_row_base_h   : wr_row_base_c;
        rd_a_row_base   = rd_a_use_h_layout ? rd_a_row_base_h : rd_a_row_base_c;
        rd_b_row_base   = rd_b_use_h_layout ? rd_b_row_base_h : rd_b_row_base_c;

        // column addresses is the same for both layouts.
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
        logic [ELEM_ADDR_W-1:0] wr_lane_stride_c;
        logic [ELEM_ADDR_W-1:0] wr_lane_stride_h;
        logic [ELEM_ADDR_W-1:0] rd_a_lane_stride_c;
        logic [ELEM_ADDR_W-1:0] rd_a_lane_stride_h;
        logic [ELEM_ADDR_W-1:0] rd_b_lane_stride_c;
        logic [ELEM_ADDR_W-1:0] rd_b_lane_stride_h;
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

            // compact layout, by computing the lane stride on runtime, instead of other implementation ely f ba2eit el banks (striding sabet as a global param)
            wr_lane_stride_c   = mul_const_words(ELEM_ADDR_W'(wr_lane_idx),   C_ROW_WORDS);
            wr_lane_stride_h   = mul_const_words(ELEM_ADDR_W'(wr_lane_idx),   H_ROW_WORDS);
            rd_a_lane_stride_c = mul_const_words(ELEM_ADDR_W'(rd_a_lane_idx), C_ROW_WORDS);
            rd_a_lane_stride_h = mul_const_words(ELEM_ADDR_W'(rd_a_lane_idx), H_ROW_WORDS);
            rd_b_lane_stride_c = mul_const_words(ELEM_ADDR_W'(rd_b_lane_idx), C_ROW_WORDS);
            rd_b_lane_stride_h = mul_const_words(ELEM_ADDR_W'(rd_b_lane_idx), H_ROW_WORDS);

            // select lane stride based on layout
            wr_lane_stride     = wr_use_h_layout   ? wr_lane_stride_h   : wr_lane_stride_c;
            rd_a_lane_stride   = rd_a_use_h_layout ? rd_a_lane_stride_h : rd_a_lane_stride_c;
            rd_b_lane_stride   = rd_b_use_h_layout ? rd_b_lane_stride_h : rd_b_lane_stride_c;

            // compute the bank-specific address for each port based on base, row, column, lane index, and layout
            wr_addr_bank   = lane_word_addr(wr_mode, wr_row_base, col_wr_addr, wr_col_word_addr, wr_lane_idx, wr_lane_stride);
            rd_a_addr_bank = lane_word_addr(rd_a_mode, rd_a_row_base, col_rd_a_addr, rd_a_col_word_addr, rd_a_lane_idx, rd_a_lane_stride);
            rd_b_addr_bank = lane_word_addr(rd_b_mode, rd_b_row_base, col_rd_b_addr, rd_b_col_word_addr, rd_b_lane_idx, rd_b_lane_stride);
            port_a_addr    = wr_en ? wr_addr_bank : rd_a_addr_bank;
        end

        // write has priority over read.
        always_ff @(posedge clk) begin
            if (wr_en)
                mem[port_a_addr] <= wr_data[wr_lane_idx];
            a_rd_q <= mem[port_a_addr];
        end

        // read-B is always from the BRAM and does not get forwarded.
        always_ff @(posedge clk) begin
            b_rd_q <= mem[rd_b_addr_bank];
        end

        // collect the read data from each bank into a flat array for the output rotation logic.
        assign bank_a_rd_flat[bank] = a_rd_q;
        assign bank_b_rd_flat[bank] = b_rd_q;
    end

    always_ff @(posedge clk) begin
        rd_a_offset_q <= wr_en ? wr_offset : rd_a_offset;
        rd_b_offset_q <= rd_b_offset;
    end

    // rotate the flat bank outputs based on the active offsets to produce the final read data for ports A and B.
    always_comb begin
        for (int lane = 0; lane < WIDTH_ELEMENTS; lane++) begin
            rd_a_data[lane] = bank_a_rd_flat[BANK_SEL_W'(lane) + rd_a_offset_q];
            rd_b_data[lane] = bank_b_rd_flat[BANK_SEL_W'(lane) + rd_b_offset_q];
        end
    end

endmodule