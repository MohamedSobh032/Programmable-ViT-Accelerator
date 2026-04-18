// ============================================================================
// processing_core_temp
// ----------------------------------------------------------------------------
// Temporary divide-and-conquer integration target.
// Iteration 3:
//   - Systolic array driver/core
//   - FMIB memory_bank + Weights memory_bank (linearizer-based read addressing)
//   - Systolic input selector (combinational)
//
// Buffers use a two-path addressing model:
//   - Writes: flat physical address (preload / AGU-directed fill)
//   - Reads:  AGU base address + SA row/col offsets → linearized via memory_bank
//             FMIB: physical = agu_fmib_base + sa_a_row_addr * FMIB_ROW_STRIDE + sa_a_col_addr
//             WT:   physical = agu_wt_base   + sa_b_row_addr * WT_ROW_STRIDE   + sa_b_col_addr
//
// Memory layout (row-major):
//   FMIB — column-major per M tile, ROW_STRIDE=SA_DIM by default: address
//          (m_offset * SA_DIM + k) holds column k of A across SA_DIM rows
//          starting at m_offset. Valid as long as K_MAX <= SA_DIM*SA_DIM;
//          override FMIB_ROW_STRIDE for larger K.
//   WT   — row-major, ROW_STRIDE=N_MAX (override via WT_ROW_STRIDE): address
//          (k * WT_ROW_STRIDE + n_offset) holds the SA_DIM-wide N-slice of
//          row k of B starting at column n_offset.
//
// SA output is still exposed directly (no output buffer yet).
// ============================================================================

module processing_core_temp #(
    // generic params
    parameter int DATA_WIDTH,
    parameter int ACC_WIDTH,
    parameter int DIM_WIDTH,

    // SA configuration params (assumed square for simplicity, but can be decoupled in the future)
    parameter int SA_DIM,

    // memory configuration params
    // FMIB_DEPTH >= M_MAX * SA_DIM  (one slot per M-tile * K-step)
    // WT_DEPTH   >= K_MAX * SA_DIM  (one slot per K-step, SA_DIM-aligned)
    parameter int FMIB_DEPTH,
    parameter int WT_DEPTH,
    parameter int FMIB_ADDR_W = $clog2(FMIB_DEPTH),
    parameter int WT_ADDR_W   = $clog2(WT_DEPTH),
    // Logical row strides (in element units) used by the buffer linearizers.
    //   FMIB: read addr = (m_offset, k) → phys = m_offset*FMIB_ROW_STRIDE + k.
    //         Default SA_DIM keeps the legacy block-only layout (works while
    //         K_MAX <= SA_DIM*SA_DIM); override with K_MAX-aligned stride to
    //         scale beyond that.
    //   WT  : read addr = (k, n_offset) → phys = k*WT_ROW_STRIDE + n_offset.
    //         Must equal the maximum N (or N rounded up to SA_DIM) so that
    //         multiple N-tiles for the same K-row do not collide on the same
    //         physical slot.
    parameter int FMIB_ROW_STRIDE = SA_DIM,
    parameter int WT_ROW_STRIDE   = SA_DIM
) (
    input  logic                             clk,
    input  logic                             rst_n,

    // Controller-style SA command interface
    input  logic                             ctrl_sa_start,
    input  logic [DIM_WIDTH-1:0]             ctrl_sa_m,
    input  logic [DIM_WIDTH-1:0]             ctrl_sa_n,
    input  logic [DIM_WIDTH-1:0]             ctrl_sa_k,
    input  logic [1:0]                       ctrl_si_mode,

    // AGU-provided base addresses for buffer reads (simulates full AGU in production)
    input  logic [FMIB_ADDR_W-1:0]           agu_fmib_base,
    input  logic [WT_ADDR_W-1:0]             agu_wt_base,

    // Preload/config ports for buffers (linearized write: base + row*WIDTH_ELEMENTS + col)
    input  logic                             fmib_wr_en,
    input  logic [FMIB_ADDR_W-1:0]           fmib_wr_base_addr,
    input  logic [FMIB_ADDR_W-1:0]           fmib_wr_row_addr,
    input  logic [FMIB_ADDR_W-1:0]           fmib_wr_col_addr,
    input  logic signed [DATA_WIDTH-1:0]     fmib_wr_data [SA_DIM],

    input  logic                             wt_wr_en,
    input  logic [WT_ADDR_W-1:0]             wt_wr_base_addr,
    input  logic [WT_ADDR_W-1:0]             wt_wr_row_addr,
    input  logic [WT_ADDR_W-1:0]             wt_wr_col_addr,
    input  logic signed [DATA_WIDTH-1:0]     wt_wr_data [SA_DIM],

    input  logic signed [DATA_WIDTH-1:0]     activation_input [SA_DIM*2],

    // SA result stream
    output logic                             sa_busy,
    output logic                             sa_res_valid,
    output logic                             sa_res_last,
    output logic [DIM_WIDTH-1:0]             sa_res_row_addr,
    output logic [DIM_WIDTH-1:0]             sa_res_col_addr,
    output logic signed [ACC_WIDTH-1:0]      sa_res_data [SA_DIM]
);

    // ---- Internal signals ----
    logic signed [DATA_WIDTH-1:0]  fmib_row_rd_data [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  wt_row_rd_data   [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  sa_a_mux_data    [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  sa_b_mux_data    [SA_DIM];
    logic        [DIM_WIDTH-1:0]   sa_a_row_addr;
    logic        [DIM_WIDTH-1:0]   sa_a_col_addr;
    logic        [DIM_WIDTH-1:0]   sa_b_row_addr;
    logic        [DIM_WIDTH-1:0]   sa_b_col_addr;
    logic                          sa_a_rd_en;
    logic                          sa_b_rd_en;

    // Buffer read data feeds directly into SI selector inputs

    // ---- FMIB Buffer ----
    // Read:  physical = agu_fmib_base + sa_a_row_addr * SA_DIM + sa_a_col_addr
    // Write: physical = fmib_wr_base_addr + fmib_wr_row_addr * SA_DIM + fmib_wr_col_addr
    bram_sp_top #(
        .DEPTH          (FMIB_DEPTH),
        .WIDTH_ELEMENTS (SA_DIM),
        .DATA_WIDTH     (DATA_WIDTH),
        .ROW_STRIDE     (FMIB_ROW_STRIDE)
    ) u_fmib (
        .clk          (clk),
        .rst_n        (rst_n),
        .wr_en        (fmib_wr_en),
        .base_wr_addr (fmib_wr_base_addr),
        .row_wr_addr  (fmib_wr_row_addr),
        .col_wr_addr  (fmib_wr_col_addr),
        .wr_data      (fmib_wr_data),
        .base_rd_addr (FMIB_ADDR_W'(agu_fmib_base)),
        .row_rd_addr  (FMIB_ADDR_W'(sa_a_row_addr)),
        .col_rd_addr  (FMIB_ADDR_W'(sa_a_col_addr)),
        .rd_data      (fmib_row_rd_data)
    );

    // ---- Weights Buffer ----
    // Read:  physical = agu_wt_base + sa_b_row_addr * SA_DIM + sa_b_col_addr
    // Write: physical = wt_wr_base_addr + wt_wr_row_addr * SA_DIM + wt_wr_col_addr
    bram_sp_top #(
        .DEPTH          (WT_DEPTH),
        .WIDTH_ELEMENTS (SA_DIM),
        .ROW_STRIDE     (WT_ROW_STRIDE),
        .DATA_WIDTH     (DATA_WIDTH)
    ) u_wt (
        .clk          (clk),
        .rst_n        (rst_n),
        .wr_en        (wt_wr_en),
        .base_wr_addr (wt_wr_base_addr),
        .row_wr_addr  (wt_wr_row_addr),
        .col_wr_addr  (wt_wr_col_addr),
        .wr_data      (wt_wr_data),
        .base_rd_addr (WT_ADDR_W'(agu_wt_base)),
        .row_rd_addr  (WT_ADDR_W'(sa_b_row_addr)),
        .col_rd_addr  (WT_ADDR_W'(sa_b_col_addr)),
        .rd_data      (wt_row_rd_data)
    );

    // ---- Systolic Input Selector ----
    systolic_input_selector #(
        .SA_DIM(SA_DIM), .DATA_WIDTH(DATA_WIDTH)
    ) u_si_sel (
        .mode(ctrl_si_mode),
        .fmib_input(fmib_row_rd_data), .weights_input(wt_row_rd_data),
        .activation_input(activation_input),
        .a_out(sa_a_mux_data), .b_out(sa_b_mux_data)
    );

    // ---- Systolic Array ----
    systolic_array_driver #(
        .ROW(SA_DIM), .COL(SA_DIM), .DATA_WIDTH(DATA_WIDTH), .ACC_WIDTH(ACC_WIDTH), .DIM_WIDTH(DIM_WIDTH)
    ) u_sa_driver (
        .clk(clk), .rst_n(rst_n),
        .start_mul(ctrl_sa_start),
        .M_size(ctrl_sa_m), .N_size(ctrl_sa_n), .K_size(ctrl_sa_k),
        .a_row_addr(sa_a_row_addr), .a_col_addr(sa_a_col_addr), .a_rd_en(sa_a_rd_en), .a_row_data(sa_a_mux_data),
        .b_row_addr(sa_b_row_addr), .b_col_addr(sa_b_col_addr), .b_rd_en(sa_b_rd_en), .b_col_data(sa_b_mux_data),
        .res_row_addr(sa_res_row_addr), .res_col_addr(sa_res_col_addr), .res_data(sa_res_data),
        .res_valid(sa_res_valid), .res_last(sa_res_last), .busy(sa_busy)
    );

endmodule
