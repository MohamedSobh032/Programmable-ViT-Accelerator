// ============================================================================
// processing_core_temp
// ----------------------------------------------------------------------------
// Iteration 5: add SA output buffer (bram_sp_top) at the end of the
// processing chain.  twa_res_data is written into the buffer on every valid
// SA beat (synchronous BRAM write, driven by sa_res_valid).  The buffer is
// exposed to the caller through a combinational read-port interface.
//
// FMIB (bram_dp_top):
//   Port A  — SA-input path: preload writes + SA-driver reads.
//             ROW_STRIDE = FMIB_ROW_STRIDE (default SA_DIM, column-major
//             per M-tile layout).
//   Port B  — residual-1 path: read-only at addresses driven by
//             (agu_fmib_resid_base, sa_res_row_addr, sa_res_col_addr).
//             No separate write; residual-1 IS the A-matrix data already
//             stored by Port A.  Same ROW_STRIDE as Port A.
//
// two_way_adder connections:
//   sa_output  ← sa_res_data (SA accumulator output)
//   bias       ← bias_in     (external, AGU-synchronised)
//   residual_1 ← FMIB Port B read (same physical memory as SA input)
//   residual_2 ← activation_input[0:SA_DIM-1]
//
// All paths are combinational → twa_res_data is valid the same cycle as
// sa_res_valid.
// ============================================================================

module processing_core_temp #(
    parameter int DATA_WIDTH,
    parameter int ACC_WIDTH,
    parameter int DIM_WIDTH,

    parameter int SA_DIM,

    parameter int FMIB_DEPTH,
    parameter int WT_DEPTH,
    parameter int OB_DEPTH,
    parameter int FMIB_ADDR_W = $clog2(FMIB_DEPTH),
    parameter int WT_ADDR_W   = $clog2(WT_DEPTH),
    parameter int OB_ADDR_W   = $clog2(OB_DEPTH),

    // Row stride for FMIB Port A (SA-input, column-major-per-M-tile layout).
    // Port B uses the same stride — it reads the same physical memory.
    parameter int FMIB_ROW_STRIDE = SA_DIM,
    parameter int WT_ROW_STRIDE   = SA_DIM,
    parameter int OB_ROW_STRIDE = SA_DIM
) (
    input  logic                             clk,
    input  logic                             rst_n,

    // ---- Controller-style command interface ----
    input  logic                             ctrl_sa_start,
    input  logic [DIM_WIDTH-1:0]             ctrl_sa_m,
    input  logic [DIM_WIDTH-1:0]             ctrl_sa_n,
    input  logic [DIM_WIDTH-1:0]             ctrl_sa_k,
    input  logic [1:0]                       ctrl_si_mode,
    input  logic [1:0]                       ctrl_twa_mode,

    // ---- AGU base addresses ----
    input  logic [FMIB_ADDR_W-1:0]           agu_fmib_base,        // SA-input read (Port A)
    input  logic [WT_ADDR_W-1:0]             agu_wt_base,
    input  logic [FMIB_ADDR_W-1:0]           agu_fmib_resid_base,  // residual-1 read (Port B)

    // ---- FMIB preload (Port A write) ----
    input  logic                             fmib_wr_en,
    input  logic [FMIB_ADDR_W-1:0]           fmib_wr_base_addr,
    input  logic [FMIB_ADDR_W-1:0]           fmib_wr_row_addr,
    input  logic [FMIB_ADDR_W-1:0]           fmib_wr_col_addr,
    input  logic signed [DATA_WIDTH-1:0]     fmib_wr_data [SA_DIM],

    // ---- Weights buffer preload ----
    input  logic                             wt_wr_en,
    input  logic [WT_ADDR_W-1:0]             wt_wr_base_addr,
    input  logic [WT_ADDR_W-1:0]             wt_wr_row_addr,
    input  logic [WT_ADDR_W-1:0]             wt_wr_col_addr,
    input  logic signed [DATA_WIDTH-1:0]     wt_wr_data [SA_DIM],

    // ---- Activation / bias inputs ----
    // activation_input[0:SA_DIM-1] is used as residual_2 inside the core.
    // activation_input[SA_DIM:SA_DIM*2-1] feeds the systolic input selector.
    input  logic signed [DATA_WIDTH-1:0]     activation_input [SA_DIM*2],
    input  logic signed [DATA_WIDTH-1:0]     bias_in          [SA_DIM],

    // ---- Raw SA status (kept for scheduling / downstream synchronisation) ----
    output logic                             sa_busy,
    output logic                             sa_res_valid,
    output logic                             sa_res_last,

    // ---- Two-way adder result (kept for debug visibility) ----
    output logic signed [ACC_WIDTH-1:0]      twa_res_data     [SA_DIM],

    // ---- SA Output Buffer read port ----
    // Combinational read: drive ob_rd_* and sample ob_rd_data the same cycle.
    input  logic [OB_ADDR_W-1:0]             ob_rd_base_addr,
    input  logic [OB_ADDR_W-1:0]             ob_rd_row_addr,
    input  logic [OB_ADDR_W-1:0]             ob_rd_col_addr,
    output logic signed [ACC_WIDTH-1:0]      ob_rd_data       [SA_DIM]
);

    // ---- Internal signals ----
    logic signed [DATA_WIDTH-1:0]  fmib_row_rd_data   [SA_DIM]; // Port A read → SI selector
    logic signed [DATA_WIDTH-1:0]  fmib_resid_rd_data [SA_DIM]; // Port B read → residual_1
    logic signed [DATA_WIDTH-1:0]  wt_row_rd_data     [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  sa_a_mux_data      [SA_DIM];
    logic signed [DATA_WIDTH-1:0]  sa_b_mux_data      [SA_DIM];
    logic        [DIM_WIDTH-1:0]   sa_a_row_addr;
    logic        [DIM_WIDTH-1:0]   sa_a_col_addr;
    logic        [DIM_WIDTH-1:0]   sa_b_row_addr;
    logic        [DIM_WIDTH-1:0]   sa_b_col_addr;
    logic                          sa_a_rd_en;
    // SA result coordinates — internal only (demoted from output ports in iter-5)
    logic        [DIM_WIDTH-1:0]   sa_res_row_addr;
    logic        [DIM_WIDTH-1:0]   sa_res_col_addr;
    logic signed [ACC_WIDTH-1:0]   sa_res_data [SA_DIM];
    logic                          sa_b_rd_en;

    // Slice activation_input[0:SA_DIM-1] as residual_2.
    logic signed [DATA_WIDTH-1:0]  residual_2 [SA_DIM];
    always_comb begin
        for (int i = 0; i < SA_DIM; i++)
            residual_2[i] = activation_input[i];
    end

    // ---- FMIB Buffer (Dual-Port: 1 write + 2 reads) ----
    bram_dp_top #(
        .DEPTH          (FMIB_DEPTH),
        .WIDTH_ELEMENTS (SA_DIM),
        .DATA_WIDTH     (DATA_WIDTH),
        .ROW_STRIDE     (FMIB_ROW_STRIDE)
    ) u_fmib (
        .clk             (clk),
        .rst_n           (rst_n),
        // Write (preload)
        .wr_en           (fmib_wr_en),
        .base_wr_addr    (fmib_wr_base_addr),
        .row_wr_addr     (fmib_wr_row_addr),
        .col_wr_addr     (fmib_wr_col_addr),
        .wr_data         (fmib_wr_data),
        // Read A — SA-input
        .base_rd_a_addr  (FMIB_ADDR_W'(agu_fmib_base)),
        .row_rd_a_addr   (FMIB_ADDR_W'(sa_a_row_addr)),
        .col_rd_a_addr   (FMIB_ADDR_W'(sa_a_col_addr)),
        .rd_a_data       (fmib_row_rd_data),
        // Read B — residual-1
        .base_rd_b_addr  (agu_fmib_resid_base),
        .row_rd_b_addr   (FMIB_ADDR_W'(sa_res_row_addr)),
        .col_rd_b_addr   (FMIB_ADDR_W'(sa_res_col_addr)),
        .rd_b_data       (fmib_resid_rd_data)
    );

    // ---- Weights Buffer (Single-Port) ----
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
        .mode             (ctrl_si_mode),
        .fmib_input       (fmib_row_rd_data),
        .weights_input    (wt_row_rd_data),
        .activation_input (activation_input),
        .a_out            (sa_a_mux_data),
        .b_out            (sa_b_mux_data)
    );

    // ---- Systolic Array ----
    systolic_array_driver #(
        .ROW(SA_DIM), .COL(SA_DIM), .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH(ACC_WIDTH), .DIM_WIDTH(DIM_WIDTH)
    ) u_sa_driver (
        .clk          (clk),
        .rst_n        (rst_n),
        .start_mul    (ctrl_sa_start),
        .M_size       (ctrl_sa_m),
        .N_size       (ctrl_sa_n),
        .K_size       (ctrl_sa_k),
        .a_row_addr   (sa_a_row_addr),
        .a_col_addr   (sa_a_col_addr),
        .a_rd_en      (sa_a_rd_en),
        .a_row_data   (sa_a_mux_data),
        .b_row_addr   (sa_b_row_addr),
        .b_col_addr   (sa_b_col_addr),
        .b_rd_en      (sa_b_rd_en),
        .b_col_data   (sa_b_mux_data),
        .res_row_addr (sa_res_row_addr),
        .res_col_addr (sa_res_col_addr),
        .res_data     (sa_res_data),
        .res_valid    (sa_res_valid),
        .res_last     (sa_res_last),
        .busy         (sa_busy)
    );

    // ---- Two-way adder ----
    // Combinational; valid the same cycle as sa_res_valid because both
    // FMIB Port B read and two_way_adder are fully combinational.
    two_way_adder #(
        .SA_DIM    (SA_DIM),
        .ACC_WIDTH (ACC_WIDTH),
        .BIAS_WIDTH(DATA_WIDTH),
        .RES_WIDTH (DATA_WIDTH)
    ) u_two_way_adder (
        .mode      (ctrl_twa_mode),
        .sa_output (sa_res_data),
        .bias      (bias_in),
        .residual_1(fmib_resid_rd_data),
        .residual_2(residual_2),
        .result    (twa_res_data)
    );

    // ---- SA Output Buffer ----
    // twa_res_data is combinational and stable whenever sa_res_valid is high
    // (both derive from registered SA accumulator outputs).  The BRAM write
    // captures twa_res_data on the rising edge gated by sa_res_valid, so no
    // additional pipeline register is needed.
    bram_sp_top #(
        .DEPTH          (OB_DEPTH),
        .WIDTH_ELEMENTS (SA_DIM),
        .DATA_WIDTH     (ACC_WIDTH),
        .ADDR_WIDTH     (OB_ADDR_W),
        .ROW_STRIDE     (OB_ROW_STRIDE)
    ) u_sa_ob (
        .clk          (clk),
        .rst_n        (rst_n),
        // Write — one beat per valid result row
        .wr_en        (sa_res_valid),
        .base_wr_addr ('0),
        .row_wr_addr  (OB_ADDR_W'(sa_res_row_addr)),
        .col_wr_addr  (OB_ADDR_W'(sa_res_col_addr)),
        .wr_data      (twa_res_data),
        // Read — exposed combinationally to caller
        .base_rd_addr (ob_rd_base_addr),
        .row_rd_addr  (ob_rd_row_addr),
        .col_rd_addr  (ob_rd_col_addr),
        .rd_data      (ob_rd_data)
    );

endmodule
