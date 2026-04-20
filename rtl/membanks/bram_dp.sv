// True dual-port BRAM with SYNCHRONOUS reads (Xilinx UltraScale+ block-RAM
// inferable). Optional 3rd synchronous COLUMN read port (col_rd_*) gated by
// HAS_COL_RD; when enabled, the memory is duplicated so the col port lives
// on its own block RAM (UltraScale+ BRAM has only 2 ports).
//
// Read latency: 1 clock from addr to data (all three ports).
module bram_dp #(
    parameter int DEPTH,
    parameter int WIDTH_ELEMENTS,
    parameter int DATA_WIDTH,
    parameter int HAS_COL_RD = 0,
    parameter int ADDR_W     = $clog2(DEPTH),
    parameter int COL_W      = (WIDTH_ELEMENTS <= 1) ? 1 : $clog2(WIDTH_ELEMENTS)
) (
    input  logic                         clk,

    // ---- Port A ----
    input  logic                         a_wr_en,
    input  logic        [ADDR_W-1:0]     a_addr,
    input  logic signed [DATA_WIDTH-1:0] a_wr_data [WIDTH_ELEMENTS],
    output logic signed [DATA_WIDTH-1:0] a_rd_data [WIDTH_ELEMENTS],

    // ---- Port B ----
    input  logic                         b_wr_en,
    input  logic        [ADDR_W-1:0]     b_addr,
    input  logic signed [DATA_WIDTH-1:0] b_wr_data [WIDTH_ELEMENTS],
    output logic signed [DATA_WIDTH-1:0] b_rd_data [WIDTH_ELEMENTS],

    // ---- Optional COLUMN read port (only used when HAS_COL_RD != 0).
    //      col_rd_addr selects a column index (0..WIDTH_ELEMENTS-1).
    //      col_rd_data returns one element from every row at that column. ----
    input  logic        [COL_W-1:0]      col_rd_addr,
    output logic signed [DATA_WIDTH-1:0] col_rd_data [DEPTH]
);

    // Primary memory (handles ports A & B).
    (* ram_style = "block" *) logic signed [DATA_WIDTH-1:0] mem [DEPTH][WIDTH_ELEMENTS];

    // Port A: synchronous write + synchronous read (read-first behaviour).
    always_ff @(posedge clk) begin
        if (a_wr_en) mem[a_addr] <= a_wr_data;
        a_rd_data <= mem[a_addr];
    end

    // Port B: synchronous write + synchronous read.
    always_ff @(posedge clk) begin
        if (b_wr_en) mem[b_addr] <= b_wr_data;
        b_rd_data <= mem[b_addr];
    end

    generate
        if (HAS_COL_RD != 0) begin : g_col_rd
            // Duplicated memory dedicated to the column read port. Both
            // write ports mirror into this copy so contents stay coherent.
            (* ram_style = "block" *) logic signed [DATA_WIDTH-1:0] mem_col [DEPTH][WIDTH_ELEMENTS];

            always_ff @(posedge clk) begin
                if (a_wr_en) mem_col[a_addr] <= a_wr_data;
                if (b_wr_en) mem_col[b_addr] <= b_wr_data;
            end

            // Synchronous column read: register one element from every row
            // at the selected column index.
            genvar r;
            for (r = 0; r < DEPTH; r++) begin : g_col
                always_ff @(posedge clk) begin
                    col_rd_data[r] <= mem_col[r][col_rd_addr];
                end
            end
        end else begin : g_no_col_rd
            genvar k;
            for (k = 0; k < DEPTH; k++) begin : g_tie
                assign col_rd_data[k] = '0;
            end
        end
    endgenerate

endmodule
