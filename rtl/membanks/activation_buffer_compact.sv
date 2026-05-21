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

    assign wr_offset   = bank_offset(base_wr_addr, row_wr_addr, col_wr_addr);
    assign rd_a_offset = bank_offset(base_rd_a_addr, row_rd_a_addr, col_rd_a_addr);
    assign rd_b_offset = bank_offset(base_rd_b_addr, row_rd_b_addr, col_rd_b_addr);

    logic [ELEM_ADDR_W-1:0] wr_row_base_c;
    logic [ELEM_ADDR_W-1:0] wr_row_base_h;
    logic [ELEM_ADDR_W-1:0] rd_a_row_base_c;
    logic [ELEM_ADDR_W-1:0] rd_a_row_base_h;
    logic [ELEM_ADDR_W-1:0] rd_b_row_base_c;
    logic [ELEM_ADDR_W-1:0] rd_b_row_base_h;
    logic [ELEM_ADDR_W-1:0] wr_col_word_addr;
    logic [ELEM_ADDR_W-1:0] rd_a_col_word_addr;
    logic [ELEM_ADDR_W-1:0] rd_b_col_word_addr;

    always_comb begin
        wr_row_base_c   = ELEM_ADDR_W'(base_wr_addr)   + mul_const_words(ELEM_ADDR_W'(row_wr_addr),   C_ROW_WORDS);
        wr_row_base_h   = ELEM_ADDR_W'(base_wr_addr)   + mul_const_words(ELEM_ADDR_W'(row_wr_addr),   H_ROW_WORDS);
        rd_a_row_base_c = ELEM_ADDR_W'(base_rd_a_addr) + mul_const_words(ELEM_ADDR_W'(row_rd_a_addr), C_ROW_WORDS);
        rd_a_row_base_h = ELEM_ADDR_W'(base_rd_a_addr) + mul_const_words(ELEM_ADDR_W'(row_rd_a_addr), H_ROW_WORDS);
        rd_b_row_base_c = ELEM_ADDR_W'(base_rd_b_addr) + mul_const_words(ELEM_ADDR_W'(row_rd_b_addr), C_ROW_WORDS);
        rd_b_row_base_h = ELEM_ADDR_W'(base_rd_b_addr) + mul_const_words(ELEM_ADDR_W'(row_rd_b_addr), H_ROW_WORDS);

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

            wr_lane_stride_c   = mul_const_words(ELEM_ADDR_W'(wr_lane_idx),   C_ROW_WORDS);
            wr_lane_stride_h   = mul_const_words(ELEM_ADDR_W'(wr_lane_idx),   H_ROW_WORDS);
            rd_a_lane_stride_c = mul_const_words(ELEM_ADDR_W'(rd_a_lane_idx), C_ROW_WORDS);
            rd_a_lane_stride_h = mul_const_words(ELEM_ADDR_W'(rd_a_lane_idx), H_ROW_WORDS);
            rd_b_lane_stride_c = mul_const_words(ELEM_ADDR_W'(rd_b_lane_idx), C_ROW_WORDS);
            rd_b_lane_stride_h = mul_const_words(ELEM_ADDR_W'(rd_b_lane_idx), H_ROW_WORDS);

            if (wr_use_h_layout) begin
                wr_addr_bank = lane_word_addr(
                    wr_mode,
                    wr_row_base_h,
                    col_wr_addr,
                    wr_col_word_addr,
                    wr_lane_idx,
                    wr_lane_stride_h
                );
            end else begin
                wr_addr_bank = lane_word_addr(
                    wr_mode,
                    wr_row_base_c,
                    col_wr_addr,
                    wr_col_word_addr,
                    wr_lane_idx,
                    wr_lane_stride_c
                );
            end

            if (rd_a_use_h_layout) begin
                rd_a_addr_bank = lane_word_addr(
                    rd_a_mode,
                    rd_a_row_base_h,
                    col_rd_a_addr,
                    rd_a_col_word_addr,
                    rd_a_lane_idx,
                    rd_a_lane_stride_h
                );
            end else begin
                rd_a_addr_bank = lane_word_addr(
                    rd_a_mode,
                    rd_a_row_base_c,
                    col_rd_a_addr,
                    rd_a_col_word_addr,
                    rd_a_lane_idx,
                    rd_a_lane_stride_c
                );
            end

            if (rd_b_use_h_layout) begin
                rd_b_addr_bank = lane_word_addr(
                    rd_b_mode,
                    rd_b_row_base_h,
                    col_rd_b_addr,
                    rd_b_col_word_addr,
                    rd_b_lane_idx,
                    rd_b_lane_stride_h
                );
            end else begin
                rd_b_addr_bank = lane_word_addr(
                    rd_b_mode,
                    rd_b_row_base_c,
                    col_rd_b_addr,
                    rd_b_col_word_addr,
                    rd_b_lane_idx,
                    rd_b_lane_stride_c
                );
            end

            port_a_addr    = wr_en ? wr_addr_bank : rd_a_addr_bank;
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