// =============================================================================
// requant_param_buf
// =============================================================================
// Ping-pong (2-slot) parameter store for the per-channel requantization
// coefficients consumed by requantizer_vector in matmul_epilogue_pipeline.
//
// Each slot holds SLOT_DEPTH rows; each row carries SA_DIM packed tuples:
//   [lane*32 +: 32]                      --> INT32 multiplier  (dyadic M)
//   [SHIFT_BASE + lane*8 +: 8]           --> UINT8 right-shift (dyadic S)
//   [ZP_BASE + lane*DATA_WIDTH +: DW]    --> INT8 zero-point   (dyadic Z)
//   [DYADIC_BASE + lane]                 --> 1-bit use_dyadic flag
//
// Slot selection:
//   wr_slot / rd_slot index the physical address as
//   phys_addr = (slot ? SLOT_DEPTH : 0) + row_addr.
//   This allows controller_dma_sequencer to prefetch one slot while the
//   requantizer_vector drains the other without arbitration.
//
// Implementation choice - distributed RAM:
//   Block-RAM inference was avoided because write-read port semantics (TDP
//   RAMB36 WRITE_FIRST) caused post-synth functional simulation divergence from
//   RTL.  At SLOT_DEPTH=SA_DIM the memory is small (32×392 bits) so LUT-RAM
//   cost is negligible.  Initialized to zero so unloaded entries produce
//   defined (zero-multiply passthrough) outputs in simulation.
//
// Upstream: buffer_subsystem (DMA load of requant params)
// Downstream: matmul_epilogue_pipeline (per-lane requantizer_vector control)
// =============================================================================

module requant_param_buf #(
    parameter int SA_DIM          = 16,
    parameter int DATA_WIDTH      = 8,
    parameter int REQUANT_CHANNELS = 384,
    parameter int SLOT_COUNT      = 2,
    parameter int SLOT_DEPTH      = SA_DIM,
    parameter int ADDR_W          = (SLOT_DEPTH > 1) ? $clog2(SLOT_DEPTH) : 1,
    parameter int ROW_W           = SA_DIM * (32 + 8 + DATA_WIDTH + 1)
) (
    input  logic                              clk,

    input  logic                              wr_en,
    input  logic                              wr_slot,
    input  logic [ADDR_W-1:0]                 wr_addr,
    input  logic [ROW_W-1:0]                  wr_data,

    input  logic                              rd_slot,
    input  logic [ADDR_W-1:0]                 rd_addr,
    output logic signed [31:0]                rd_multiplier [SA_DIM],
    output logic [7:0]                        rd_shift [SA_DIM],
    output logic signed [DATA_WIDTH-1:0]      rd_zero_point [SA_DIM],
    output logic                              rd_use_dyadic [SA_DIM]
);

    localparam int DEPTH        = SLOT_COUNT * SLOT_DEPTH;
    localparam int DEPTH_W      = (DEPTH > 1) ? $clog2(DEPTH) : 1;
    localparam int SHIFT_BASE   = SA_DIM * 32;
    localparam int ZP_BASE      = SHIFT_BASE + SA_DIM * 8;
    localparam int DYADIC_BASE  = ZP_BASE + SA_DIM * DATA_WIDTH;

    // NOTE: Use distributed RAM. The original block-RAM inference produced a
    // TDP RAMB36 with WRITE_MODE conflicts that caused cross-port read-during-
    // write divergence between behavioral (XSim) and post-synth functional sim.
    // Distributed RAM gives well-defined asynchronous-read semantics matching
    // RTL and is sized (32 rows x 392 bits) such that LUT-RAM resource cost is
    // negligible. Also initialize to 0 so reads of un-loaded entries are well-
    // defined in BOTH behavioral and post-synth sim (otherwise behavioral RTL
    // returns X for unwritten entries while synthesis primes BRAM/LUT-RAM to
    // 0 by default; the mismatch can mask real bugs).
    (* ram_style = "distributed" *) logic [ROW_W-1:0] mem [0:DEPTH-1] = '{default:'0};

    logic [ROW_W-1:0]   rd_row_q;
    logic [DEPTH_W-1:0] wr_index;
    logic [DEPTH_W-1:0] rd_index;

    always_comb begin
        wr_index = DEPTH_W'((wr_slot ? SLOT_DEPTH : 0) + int'(wr_addr));
        rd_index = DEPTH_W'((rd_slot ? SLOT_DEPTH : 0) + int'(rd_addr));
    end

    always_ff @(posedge clk) begin
        if (wr_en)
            mem[wr_index] <= wr_data;
        rd_row_q <= mem[rd_index];
    end

    always_comb begin
        for (int lane = 0; lane < SA_DIM; lane++) begin
            rd_multiplier[lane] = rd_row_q[lane*32 +: 32];
            rd_shift[lane] = rd_row_q[SHIFT_BASE + lane*8 +: 8];
            rd_zero_point[lane] = rd_row_q[ZP_BASE + lane*DATA_WIDTH +: DATA_WIDTH];
            rd_use_dyadic[lane] = rd_row_q[DYADIC_BASE + lane];
        end
    end

endmodule