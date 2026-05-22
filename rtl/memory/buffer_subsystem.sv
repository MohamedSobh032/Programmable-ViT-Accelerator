// ============================================================================
// buffer_subsystem
// ============================================================================
// Width-reshape bridge between the DMA domain (128-bit AXI words from
// mem_controller) and the compute domain (SA_DIM-wide INT8 row arrays in
// processing_core's linearised BRAMs).
//
// ── MRU Unpacker (DMA → Compute) ───────────────────────────────────────────
//
//   The MRU delivers 128-bit beats sequentially. Each processing_core BRAM
//   row is SA_DIM × 8 bits wide. When SA_DIM > 16, a single row spans
//   multiple AXI beats:  BEATS_PER_ROW = (SA_DIM * 8) / 128.
//
//   The unpacker accumulates BEATS_PER_ROW beats in a shift buffer, then
//   commits the assembled row to the correct processing_core BRAM via the
//   (row, col) write interface. The base address is supplied externally by
//   the AGU and wired directly to the processing_core write port — this
//   block only owns row/col counting. If BEATS_PER_ROW = 1 (e.g.
//   SA_DIM=16), each beat is committed immediately with no buffering.
//
//   Routing by xfer_type:
//     000 → FMIB  (fmib_wr_*)
//     001 → WT    (wt_wr_*)
//     010 → BIAS  (bias_wr_*)
//     011 → LN param buffer (BEATS_PER_ROW γ-beats then BEATS_PER_ROW β-beats
//                            assembled into one (γ ‖ β) row)
//     101 → requant parameter buffer (packed multiplier/shift/zp/dyadic rows)
//
// ── MWU Packer (Compute → DMA) ─────────────────────────────────────────────
//
//   The MWU reads 128-bit beats from the chip. The packer reads a full
//   SA_DIM-wide row from the Activation Buffer (AB Port C via ab_out_data),
//   then slices it into the specific 128-bit beat the MWU is requesting.
//   A 1-cycle pipeline register (bir_q) aligns the beat-slice MUX with the
//   synchronous BRAM read latency inside processing_core.
//
// ── LN Param Assembly ──────────────────────────────────────────────────────
//
//   When xfer_type=011, BEATS_PER_ROW γ-beats are assembled into a γ chunk,
//   then BEATS_PER_ROW β-beats into a β chunk; on the final β-beat
//   ln_param_wr_en pulses with the concatenated (β ‖ γ) row.
//
// ── AGU/controller coexistence ─────────────────────────────────────────────
//
//   This block drives the same preload pins the AGU/controller normally
//   drives. For integration testing, the AGU/controller is held idle so
//   there is no contention. A future production wiring should add a
//   mux/arbiter between AGU writes and DMA writes.
// ============================================================================

module buffer_subsystem #(
    parameter int SA_DIM       = 16,
    parameter int DATA_WIDTH   = 8,
    parameter int BIAS_WIDTH   = 32,
    parameter int AXI_DATA_W   = 128,
    parameter int BUF_ADDR_W   = 12,

    // Buffer depths & address widths (must match processing_core params)
    parameter int FMIB_DEPTH   = 4096,
    parameter int WT_DEPTH     = 4096,
    parameter int BIAS_DEPTH   = 64,
    parameter int AB_DEPTH     = 8192,
    parameter int FMIB_ADDR_W  = $clog2(FMIB_DEPTH),
    parameter int WT_ADDR_W    = $clog2(WT_DEPTH),
    parameter int BIAS_ADDR_W  = $clog2(BIAS_DEPTH),
    parameter int AB_ADDR_W    = $clog2(AB_DEPTH),

    // Derived packing constants
    parameter int ELEMS_PER_BEAT  = AXI_DATA_W / DATA_WIDTH,              // 16
    parameter int BEATS_PER_ROW   = (SA_DIM * DATA_WIDTH) / AXI_DATA_W,   // e.g. 1 for SA_DIM=16
    parameter int BIAS_ELEMS_PER_BEAT = AXI_DATA_W / BIAS_WIDTH,
    parameter int BIAS_BEATS_PER_ROW  = (SA_DIM * BIAS_WIDTH + AXI_DATA_W - 1) / AXI_DATA_W,
        parameter int MAX_UNPACK_BEATS    = (BIAS_BEATS_PER_ROW > BEATS_PER_ROW)
                                                                            ? ((BIAS_BEATS_PER_ROW > ((SA_DIM * (32 + 8 + DATA_WIDTH + 1) + AXI_DATA_W - 1) / AXI_DATA_W))
                                                                                ? BIAS_BEATS_PER_ROW : ((SA_DIM * (32 + 8 + DATA_WIDTH + 1) + AXI_DATA_W - 1) / AXI_DATA_W))
                                                                            : ((BEATS_PER_ROW > ((SA_DIM * (32 + 8 + DATA_WIDTH + 1) + AXI_DATA_W - 1) / AXI_DATA_W))
                                                                                ? BEATS_PER_ROW : ((SA_DIM * (32 + 8 + DATA_WIDTH + 1) + AXI_DATA_W - 1) / AXI_DATA_W)),

    // LN parameter buffer (C2: signed INT8 M_gamma + signed INT16 b_int)
    parameter int LN_MAX_CHUNKS    = 96,
    parameter int LN_PARAM_ADDR_W  = $clog2(LN_MAX_CHUNKS),
    parameter int LN_GAMMA_W       = 8,
    parameter int LN_BETA_W        = 16,
    parameter int LN_GAMMA_BITS    = SA_DIM * LN_GAMMA_W,                 // 128
    parameter int LN_BETA_BITS     = SA_DIM * LN_BETA_W,                  // 256
    parameter int LN_PARAM_ROW_W   = LN_GAMMA_BITS + LN_BETA_BITS,        // 384
    parameter int LN_BEATS_GAMMA   = (LN_GAMMA_BITS + AXI_DATA_W - 1) / AXI_DATA_W,
    parameter int LN_BEATS_BETA    = (LN_BETA_BITS  + AXI_DATA_W - 1) / AXI_DATA_W,
    parameter int LN_BEAT_CNT_W    = $clog2((LN_BEATS_BETA > LN_BEATS_GAMMA ?
                                             LN_BEATS_BETA : LN_BEATS_GAMMA) + 1),

    // Requant parameter buffer row assembly
    parameter int REQUANT_CHANNELS   = 384,
    parameter int REQUANT_SLOT_DEPTH = SA_DIM,
    parameter int REQUANT_ROW_W      = SA_DIM * (32 + 8 + DATA_WIDTH + 1),
    parameter int REQUANT_PAD_W      = ((REQUANT_ROW_W + AXI_DATA_W - 1) / AXI_DATA_W) * AXI_DATA_W,
    parameter int REQUANT_BEATS_PER_ROW = (REQUANT_ROW_W + AXI_DATA_W - 1) / AXI_DATA_W,
    parameter int REQUANT_PARAM_ADDR_W = (REQUANT_SLOT_DEPTH > 1)
                                      ? $clog2(REQUANT_SLOT_DEPTH) : 1,
    parameter int REQUANT_BEAT_CNT_W = $clog2(REQUANT_BEATS_PER_ROW + 1),

    // Runtime M-dimension width (element-space)
    parameter int DIM_W = 16
    , parameter int SM_VECTOR_DIM = 49
) (
    input  logic                              clk,
    input  logic                              rst_n,
    input  logic                              soft_reset,

    // Runtime config
    input  logic [DIM_W-1:0]                  cfg_m_dim,
    input  logic [DIM_W-1:0]                  cfg_c_dim,
    input  logic [DIM_W-1:0]                  cfg_c_mlp_dim,

    // ── Strap from mem_controller ────────────────────────────────────────
    input  logic                              unpack_start,  // MRU xfer begins (DMA→compute)
    input  logic                              pack_start,    // MWU xfer begins (compute→DMA)
    input  logic [2:0]                        unpack_type,   // 000/001/010/011 selector
    input  logic [3:0]                        unpack_target_phase, // controller P_* phase id (live)
    input  logic [DIM_W-1:0]                  unpack_wt_tile_col,
    input  logic                              unpack_requant_slot,

    // ── DMA side: from mem_controller ────────────────────────────────────
    input  logic                              buf_act_a_wr_en,
    input  logic [AXI_DATA_W-1:0]             buf_act_a_wr_data,

    input  logic                              buf_wt_a_wr_en,
    input  logic [AXI_DATA_W-1:0]             buf_wt_a_wr_data,

    input  logic                              buf_bias_a_wr_en,
    input  logic [AXI_DATA_W-1:0]             buf_bias_a_wr_data,

    // MWU read-back interface. Step strobes track the MWU rd_ptr updates;
    // the AGU owns base addressing.
    input  logic [BUF_ADDR_W-1:0]             mwu_beat_idx,
    input  logic                              mwu_rd_advance,
    input  logic                              mwu_rd_rewind,
    output logic [AXI_DATA_W-1:0]             buf_out_b_rd_data,

    // ── Compute side: to processing_core preload write ports ─────────────

    // FMIB preload (xfer_type=000) — base wired externally by AGU
    output logic                              fmib_wr_en,
    output logic [FMIB_ADDR_W-1:0]            fmib_wr_row_addr,
    output logic [FMIB_ADDR_W-1:0]            fmib_wr_col_addr,
    output logic signed [DATA_WIDTH-1:0]      fmib_wr_data [SA_DIM],

    // WT preload (xfer_type=001) — base wired externally by AGU
    output logic                              wt_wr_en,
    output logic [WT_ADDR_W-1:0]              wt_wr_row_addr,
    output logic [WT_ADDR_W-1:0]              wt_wr_col_addr,
    output logic signed [DATA_WIDTH-1:0]      wt_wr_data [SA_DIM],

    // BIAS preload (xfer_type=010) — base wired externally by AGU
    output logic                              bias_wr_en,
    output logic [BIAS_ADDR_W-1:0]            bias_wr_row_addr,
    output logic [BIAS_ADDR_W-1:0]            bias_wr_col_addr,
    output logic signed [BIAS_WIDTH-1:0]      bias_wr_data [SA_DIM],

    // AB readback (MWU packer source — xfer_type=100). Base wired
    // externally by AGU; this block only emits the row/col counter.
    output logic [AB_ADDR_W-1:0]              ab_rd_row_c,
    output logic [AB_ADDR_W-1:0]              ab_rd_col_c,
    input  logic signed [DATA_WIDTH-1:0]      ab_out_data [SA_DIM],

    // ── LN parameter buffer write port (assembled from γ + β beats) ─────
    // The buffer row is (β chunk ‖ γ chunk) = LN_PARAM_ROW_W = 384 bits,
    // independent of AXI width. γ is INT8, β is INT16 (C2 layout).
    output logic                              ln_param_wr_en,
    output logic [LN_PARAM_ADDR_W-1:0]        ln_param_wr_addr,
    output logic [LN_PARAM_ROW_W-1:0]         ln_param_wr_data,

    // Requant parameter buffer write port (assembled from packed rows)
    output logic                              requant_param_wr_en,
    output logic                              requant_param_wr_slot,
    output logic [REQUANT_PARAM_ADDR_W-1:0]   requant_param_wr_addr,
    output logic [REQUANT_ROW_W-1:0]          requant_param_wr_data,

    // GELU LUT preload (packed AXI beats forwarded to local LUT storage)
    output logic                              gelu_lut_wr_en,
    output logic [DATA_WIDTH-1:0]             gelu_lut_wr_beat_idx,
    output logic [AXI_DATA_W-1:0]             gelu_lut_wr_data,

    // Status (informational)
    output logic                              unpack_busy,
    output logic                              pack_busy
);

    // =====================================================================
    // ──────────────────────  MRU UNPACKER  ───────────────────────────────
    // Accumulates BEATS_PER_ROW 128-b beats into one SA_DIM-wide row, then
    // pulses the corresponding processing_core preload write enable.
    //
    // Zero-latency commit: when the last beat of a row arrives, the write
    // enable fires on the SAME cycle. Previous beats are sourced from
    // beat_buf; the last beat is taken directly from dma_beat_data.
    // =====================================================================

    logic [2:0]                        unpack_type_r;    // latched destination
    logic [$clog2(MAX_UNPACK_BEATS > 1 ? MAX_UNPACK_BEATS : 2)-1:0] beat_in_row;
    logic [FMIB_ADDR_W-1:0]           row_count;        // rows committed so far (widest addr)
    logic [AXI_DATA_W-1:0]            beat_buf [MAX_UNPACK_BEATS];
    logic [$clog2(MAX_UNPACK_BEATS + 1)-1:0] unpack_beats_per_row;

    // Active DMA-side beat for the latched channel (only one fires at a time).
    logic                              dma_beat_valid;
    logic [AXI_DATA_W-1:0]            dma_beat_data;

    always_comb begin
        dma_beat_valid = 1'b0;
        dma_beat_data  = '0;
        unique case (unpack_type_r)
            3'b000:  begin dma_beat_valid = buf_act_a_wr_en;  dma_beat_data = buf_act_a_wr_data;  end
            3'b001:  begin dma_beat_valid = buf_wt_a_wr_en;   dma_beat_data = buf_wt_a_wr_data;   end
            3'b010:  begin dma_beat_valid = buf_bias_a_wr_en;  dma_beat_data = buf_bias_a_wr_data;  end
            3'b011:  begin dma_beat_valid = buf_wt_a_wr_en;   dma_beat_data = buf_wt_a_wr_data;   end // LN uses WT channel
            3'b101:  begin dma_beat_valid = buf_wt_a_wr_en;   dma_beat_data = buf_wt_a_wr_data;   end // requant uses WT channel
            3'b110:  begin dma_beat_valid = buf_wt_a_wr_en;   dma_beat_data = buf_wt_a_wr_data;   end // GELU LUT uses WT channel
            default: begin dma_beat_valid = 1'b0;              dma_beat_data = '0; end
        endcase
    end

    // ─── Combinational commit detection ─────────────────────────────────
    // commit_row fires on the SAME cycle as the last beat arrives: no
    // registered delay. Row count and beat index are still registered.
    logic                              commit_row;
    logic [FMIB_ADDR_W-1:0]           commit_row_idx;
    logic [2:0]                        commit_type;

    assign unpack_beats_per_row = (unpack_type_r == 3'b010)
                                ? $clog2(MAX_UNPACK_BEATS + 1)'(BIAS_BEATS_PER_ROW)
                                : (unpack_type_r == 3'b110)
                                ? $clog2(MAX_UNPACK_BEATS + 1)'(1)
                                : (unpack_type_r == 3'b101)
                                ? $clog2(MAX_UNPACK_BEATS + 1)'(REQUANT_BEATS_PER_ROW)
                                : $clog2(MAX_UNPACK_BEATS + 1)'(BEATS_PER_ROW);
    assign commit_row     = dma_beat_valid && unpack_busy
                            && (unpack_type_r != 3'b011)
                            && (unpack_type_r != 3'b101)
                            && (unpack_type_r != 3'b110)
                            && (beat_in_row == unpack_beats_per_row - 1'b1);
    assign commit_type    = unpack_type_r;
    assign commit_row_idx = row_count;
    assign gelu_lut_wr_en = dma_beat_valid && unpack_busy && (unpack_type_r == 3'b110);
    assign gelu_lut_wr_beat_idx = DATA_WIDTH'(row_count);
    assign gelu_lut_wr_data = dma_beat_data;

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            unpack_type_r  <= 3'b000;
            beat_in_row    <= '0;
            row_count      <= '0;
            unpack_busy    <= 1'b0;
            for (int b = 0; b < MAX_UNPACK_BEATS; b++)
                beat_buf[b] <= '0;
        end else begin
            if (unpack_start) begin
                unpack_type_r <= unpack_type;
                beat_in_row   <= '0;
                row_count     <= '0;
                unpack_busy   <= 1'b1;
            end else if (dma_beat_valid && unpack_busy && unpack_type_r != 3'b011 && unpack_type_r != 3'b101) begin
                beat_buf[beat_in_row] <= dma_beat_data;

                if (beat_in_row == unpack_beats_per_row - 1'b1) begin
                    beat_in_row <= '0;
                    row_count   <= row_count + 1'b1;
                end else begin
                    beat_in_row <= beat_in_row + 1'b1;
                end
            end
        end
    end

    // unpack_busy clearing: drop on next unpack_start (simple heuristic;
    // TB-driven so no harm if it stays high until next transfer).

    // ─── Convert active beats → SA_DIM-wide INT8 row ────────────────────
    // For the commit cycle: beats 0..N-2 come from beat_buf (already stored
    // on previous cycles), beat N-1 (the last) comes directly from
    // dma_beat_data to avoid the 1-cycle register delay.
    function automatic void assemble_row(
        input  logic [AXI_DATA_W-1:0] beats [MAX_UNPACK_BEATS],
        output logic signed [DATA_WIDTH-1:0] row_out [SA_DIM]
    );
        for (int b = 0; b < BEATS_PER_ROW; b++)
            for (int e = 0; e < ELEMS_PER_BEAT; e++)
                if (b * ELEMS_PER_BEAT + e < SA_DIM)
                    row_out[b * ELEMS_PER_BEAT + e] =
                        beats[b][e * DATA_WIDTH +: DATA_WIDTH];
    endfunction

    function automatic void assemble_bias_row(
        input  logic [AXI_DATA_W-1:0] beats [MAX_UNPACK_BEATS],
        output logic signed [BIAS_WIDTH-1:0] row_out [SA_DIM]
    );
        for (int b = 0; b < BIAS_BEATS_PER_ROW; b++)
            for (int e = 0; e < BIAS_ELEMS_PER_BEAT; e++)
                if (b * BIAS_ELEMS_PER_BEAT + e < SA_DIM)
                    row_out[b * BIAS_ELEMS_PER_BEAT + e] =
                        beats[b][e * BIAS_WIDTH +: BIAS_WIDTH];
    endfunction

    logic signed [DATA_WIDTH-1:0] commit_row_elems_raw [SA_DIM];
    logic signed [DATA_WIDTH-1:0] commit_row_elems     [SA_DIM];
    logic signed [BIAS_WIDTH-1:0] bias_row_elems_raw [SA_DIM];
    logic signed [BIAS_WIDTH-1:0] bias_row_elems     [SA_DIM];

    // Per-channel element-space row/col counters (declared early; updated
    // in the always_ff below). Needed up here so the tail-lane mask can
    // read the current axis offset for the active commit_type.
    logic [FMIB_ADDR_W-1:0] fmib_row_q, fmib_col_q;
    logic [WT_ADDR_W-1:0]   wt_row_q,   wt_col_q;
    logic [BIAS_ADDR_W-1:0] bias_row_q, bias_col_q;

    // Forward-declared so the tail-lane masking (further below in source
    // order, but evaluated combinationally) can pick the correct wrap
    // dimension per channel. Driven by the unpack_phase_q latch logic.
    localparam logic [3:0] PH_S         = 4'd4;
    localparam logic [3:0] PH_MLP_GEMM1 = 4'd9;
    logic [3:0]            unpack_phase_q;
    logic [DIM_W-1:0]      wt_tile_col_q;
    logic                  unpack_requant_slot_q;
    logic [DIM_W-1:0]      wt_n_out;
    logic [DIM_W-1:0]      bias_n_out;
    assign wt_n_out   = (unpack_phase_q == PH_MLP_GEMM1) ? cfg_c_mlp_dim : cfg_c_dim;
    assign bias_n_out = (unpack_phase_q == PH_MLP_GEMM1) ? cfg_c_mlp_dim
                      : (unpack_phase_q == PH_S)         ? DIM_W'(SM_VECTOR_DIM)
                                                         : cfg_c_dim;

    always_comb begin
        // Build the beat array: stored beats + live last beat
        automatic logic [AXI_DATA_W-1:0] merged [MAX_UNPACK_BEATS];
        for (int b = 0; b < MAX_UNPACK_BEATS; b++) begin
            if (b == unpack_beats_per_row - 1'b1)
                merged[b] = dma_beat_data;    // last beat: bypass accumulator
            else
                merged[b] = beat_buf[b];      // previous beats: from accumulator
        end
        assemble_row(merged, commit_row_elems_raw);
        assemble_bias_row(merged, bias_row_elems_raw);
    end

    // ─── Tail-lane masking ──────────────────────────────────────────────
    // When cfg_m_dim is not a multiple of SA_DIM, the final beat along the
    // vector axis carries fewer than SA_DIM valid elements. The DMA
    // producer pads each beat to a full AXI word but the upper lanes are
    // garbage. Zero those lanes here so downstream BRAMs (and ultimately
    // the systolic array via row_active/col_active masking) see clean
    // input. The vector axis depends on commit_type:
    //   FMIB  (MODE_COL): vector spans rows  → use fmib_row_q
    //   WT    (MODE_ROW): vector spans cols  → use wt_col_q
    //   BIAS  (MODE_ROW): vector spans cols  → use bias_col_q
    // The wrap dimension depends on the channel:
    //   FMIB  (MODE_COL): rows  → cfg_m_dim
    //   WT    (MODE_ROW): cols  → wt_n_out   (cfg_c_dim or cfg_c_mlp_dim)
    //   BIAS  (MODE_ROW): cols  → bias_n_out (cfg_c_dim or cfg_c_mlp_dim)
    // wt_n_out / bias_n_out are declared further below; SV permits forward
    // reference within the same module.
    logic [DIM_W-1:0] commit_axis_off;
    logic [DIM_W-1:0] commit_wrap_dim;
    logic [DIM_W:0]   commit_valid_lanes;
    always_comb begin
        unique case (commit_type)
            3'b000:  begin commit_axis_off = DIM_W'(fmib_row_q); commit_wrap_dim = cfg_m_dim;    end
            3'b001:  begin commit_axis_off = wt_tile_col_q;       commit_wrap_dim = wt_n_out;     end
            3'b010:  begin commit_axis_off = DIM_W'(bias_col_q); commit_wrap_dim = bias_n_out;   end
            default: begin commit_axis_off = '0;                 commit_wrap_dim = cfg_m_dim;    end
        endcase

        // valid_lanes = clamp(commit_wrap_dim - axis_off, 0, SA_DIM)
        if (commit_axis_off >= commit_wrap_dim)
            commit_valid_lanes = '0;
        else if ((commit_wrap_dim - commit_axis_off) >= DIM_W'(SA_DIM))
            commit_valid_lanes = (DIM_W+1)'(SA_DIM);
        else
            commit_valid_lanes = (DIM_W+1)'(commit_wrap_dim - commit_axis_off);

        for (int e = 0; e < SA_DIM; e++) begin
            commit_row_elems[e] = (e < commit_valid_lanes)
                                    ? commit_row_elems_raw[e]
                                    : '0;
            bias_row_elems[e] = (e < commit_valid_lanes)
                              ? bias_row_elems_raw[e]
                              : '0;
        end
    end

    // ─── Drive processing_core preload pins from commit ─────────────────
    // Each commit writes one full SA_DIM-wide row. The skewed_bank_agu
    // inside bram_*_top expects element-space (row, col). One beat covers
    // SA_DIM elements along one axis (the "vector" axis):
    //   MODE_ROW (WT, BIAS): vector spans SA_DIM cols at fixed row.
    //                       After each beat, col += SA_DIM.
    //                       When col reaches cfg_m_dim, wrap to 0 and row++.
    //   MODE_COL (FMIB):     vector spans SA_DIM rows at fixed col.
    //                       After each beat, row += SA_DIM.
    //                       When row reaches cfg_m_dim, wrap to 0 and col++.
    // The base address is wired externally by the AGU.

    // ─── Per-transfer N_out (column-dimension) latch ──────────────────────
    // For WT and BIAS unpack the column wrap dimension depends on the
    // controller phase that triggered the DMA (some weights are C×C, some
    // are C×C_mlp, etc.). We latch the live phase id at unpack_start and
    // derive the right N_out for the rest of the transfer.
    //
    //   FMIB: column dimension is cfg_c_dim, but FMIB walks rows (MODE_COL)
    //         so the row-wrap is cfg_m_dim regardless of phase.
    //   WT:   N_out = cfg_c_mlp_dim for P_MLP_GEMM1, else cfg_c_dim.
    //   BIAS: N_out = cfg_c_mlp_dim for P_MLP_GEMM1, else cfg_c_dim.
    //         Since the AGU always reads bias at row=0, BIAS never wraps
    //         the row counter — col simply increments to N_out and stops.
    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            unpack_phase_q  <= '0;
            wt_tile_col_q   <= '0;
            unpack_requant_slot_q <= 1'b0;
        end else if (unpack_start) begin
            unpack_phase_q  <= unpack_target_phase;
            wt_tile_col_q   <= unpack_wt_tile_col;
            unpack_requant_slot_q <= unpack_requant_slot;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            fmib_row_q <= '0; fmib_col_q <= '0;
            wt_row_q   <= '0; wt_col_q   <= '0;
            bias_row_q <= '0; bias_col_q <= '0;
        end else begin
            if (unpack_start) begin
                unique case (unpack_type)
                    3'b000: begin fmib_row_q <= '0; fmib_col_q <= '0; end
                    3'b001: begin wt_row_q   <= '0; wt_col_q   <= '0; end
                    3'b010: begin bias_row_q <= '0; bias_col_q <= '0; end
                    default: ;
                endcase
            end else if (commit_row) begin
                // The wrap conditions use `>=` so non-multiple wrap dim
                // still wraps cleanly. The LHS comparison is left at full
                // width (no narrow cast) so the `+ SA_DIM` carry never
                // gets truncated to the address-width modulus — that
                // truncation would make the wrap silently miss when
                // (col_q + SA_DIM) overflows the address width (e.g.
                // BIAS_ADDR_W=6 with col_q=48: 48+16=64 ≡ 0 mod 64).
                unique case (commit_type)
                    3'b000: begin // FMIB — MODE_COL: row += SA_DIM, wrap on M_DIM
                        if ((fmib_row_q + SA_DIM) >= cfg_m_dim) begin
                            fmib_row_q <= '0;
                            fmib_col_q <= fmib_col_q + 1'b1;
                        end else begin
                            fmib_row_q <= fmib_row_q + SA_DIM;
                        end
                    end
                    3'b001: begin // WT tile — one SA_DIM-wide column tile, row-major within the tile
                        wt_row_q <= wt_row_q + 1'b1;
                        wt_col_q <= '0;
                    end
                    3'b010: begin // BIAS — linear vectors or 2-D RPB correction rows
                        if ((bias_col_q + SA_DIM) >= bias_n_out) begin
                            bias_col_q <= '0;
                            if (unpack_phase_q == PH_S)
                                bias_row_q <= bias_row_q + 1'b1;
                        end else begin
                            bias_col_q <= bias_col_q + SA_DIM;
                        end
                    end
                    default: ;
                endcase
            end
        end
    end

    always_comb begin
        // Default: all writes disabled
        fmib_wr_en        = 1'b0;
        fmib_wr_row_addr  = fmib_row_q;
        fmib_wr_col_addr  = fmib_col_q;
        for (int c = 0; c < SA_DIM; c++)
            fmib_wr_data[c] = '0;

        wt_wr_en        = 1'b0;
        wt_wr_row_addr  = wt_row_q;
        wt_wr_col_addr  = '0;
        for (int c = 0; c < SA_DIM; c++)
            wt_wr_data[c] = '0;

        bias_wr_en        = 1'b0;
        bias_wr_row_addr  = bias_row_q;
        bias_wr_col_addr  = bias_col_q;
        for (int c = 0; c < SA_DIM; c++)
            bias_wr_data[c] = '0;

        if (commit_row) begin
            unique case (commit_type)
                3'b000: begin  // → FMIB (MODE_COL)
                    fmib_wr_en        = 1'b1;
                    fmib_wr_data      = commit_row_elems;
                end
                3'b001: begin  // → WT (MODE_ROW)
                    wt_wr_en        = 1'b1;
                    wt_wr_data      = commit_row_elems;
                end
                3'b010: begin  // → BIAS (MODE_ROW)
                    bias_wr_en        = 1'b1;
                    bias_wr_data      = bias_row_elems;
                end
                default: ;
            endcase
        end
    end

    // =====================================================================
    // ─────────────────────────  LN PARAM ASSEMBLER  ─────────────────────
    // C2 layout per LN_MAX_CHUNKS row:
    //     bits[127:0]   = 16× INT8  signed M_gamma   (γ chunk = 128 b)
    //     bits[383:128] = 16× INT16 signed b_int     (β chunk = 256 b)
    //
    // The DMA streams γ first then β over the WT channel. Beat counts:
    //     γ beats  = LN_BEATS_GAMMA = ceil(128 / AXI_DATA_W)
    //     β beats  = LN_BEATS_BETA  = ceil(256 / AXI_DATA_W)
    //   ZCU104 (AXI=128): 1 + 2 = 3 beats / row
    //   Zedboard (AXI=64): 2 + 4 = 6 beats / row
    //
    // Element 0 lives in the LSBs of each chunk. Beat slot s covers
    // [s*AXI_DATA_W +: AXI_DATA_W] within its chunk.
    // =====================================================================

    logic [LN_BEAT_CNT_W-1:0]        ln_beat_in_chunk;
    logic                            ln_chunk_phase;    // 0=γ, 1=β
    logic [LN_PARAM_ADDR_W-1:0]      ln_chunk_idx;
    logic [LN_GAMMA_BITS-1:0]        ln_gamma_buf;
    logic [LN_BETA_BITS-1:0]         ln_beta_buf;
    logic [REQUANT_BEAT_CNT_W-1:0]   requant_beat_in_row;
    logic [REQUANT_PARAM_ADDR_W-1:0] requant_row_idx;
    logic [REQUANT_PAD_W-1:0]        requant_row_buf;

    // Combinational view of the chunk after this beat is shifted in (used
    // on the final beat so the write enable aligns with the data).
    logic [LN_GAMMA_BITS-1:0]        ln_gamma_next;
    logic [LN_BETA_BITS-1:0]         ln_beta_next;
    logic [REQUANT_PAD_W-1:0]        requant_row_next;
    always_comb begin
        ln_gamma_next = ln_gamma_buf;
        ln_beta_next  = ln_beta_buf;
        if (ln_chunk_phase == 1'b0) begin
            // γ phase: insert beat into γ buffer at slot ln_beat_in_chunk
            for (int s = 0; s < LN_BEATS_GAMMA; s++) begin
                if (s == ln_beat_in_chunk) begin
                    ln_gamma_next[s*AXI_DATA_W +: AXI_DATA_W] =
                        AXI_DATA_W'(dma_beat_data);
                end
            end
        end else begin
            for (int s = 0; s < LN_BEATS_BETA; s++) begin
                if (s == ln_beat_in_chunk) begin
                    ln_beta_next[s*AXI_DATA_W +: AXI_DATA_W] =
                        AXI_DATA_W'(dma_beat_data);
                end
            end
        end
    end

    always_comb begin
        requant_row_next = requant_row_buf;
        for (int s = 0; s < REQUANT_BEATS_PER_ROW; s++) begin
            if (s == requant_beat_in_row)
                requant_row_next[s*AXI_DATA_W +: AXI_DATA_W] = AXI_DATA_W'(dma_beat_data);
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            ln_param_wr_en    <= 1'b0;
            ln_param_wr_addr  <= '0;
            ln_param_wr_data  <= '0;
            requant_param_wr_en   <= 1'b0;
            requant_param_wr_slot <= 1'b0;
            requant_param_wr_addr <= '0;
            requant_param_wr_data <= '0;
            ln_beat_in_chunk  <= '0;
            ln_chunk_phase    <= 1'b0;
            ln_chunk_idx      <= '0;
            ln_gamma_buf      <= '0;
            ln_beta_buf       <= '0;
            requant_beat_in_row <= '0;
            requant_row_idx     <= '0;
            requant_row_buf     <= '0;
        end else begin
            ln_param_wr_en <= 1'b0;
            requant_param_wr_en <= 1'b0;

            if (unpack_start) begin
                ln_beat_in_chunk <= '0;
                ln_chunk_phase   <= 1'b0;
                ln_chunk_idx     <= '0;
                ln_gamma_buf     <= '0;
                ln_beta_buf      <= '0;
                requant_beat_in_row <= '0;
                requant_row_idx     <= '0;
                requant_row_buf     <= '0;
            end else if (dma_beat_valid && unpack_busy &&
                         unpack_type_r == 3'b011) begin
                if (ln_chunk_phase == 1'b0) begin
                    // ── collecting γ chunk ──
                    ln_gamma_buf <= ln_gamma_next;
                    if (ln_beat_in_chunk == LN_BEAT_CNT_W'(LN_BEATS_GAMMA - 1)) begin
                        ln_beat_in_chunk <= '0;
                        ln_chunk_phase   <= 1'b1;
                    end else begin
                        ln_beat_in_chunk <= ln_beat_in_chunk + 1'b1;
                    end
                end else begin
                    // ── collecting β chunk ──
                    ln_beta_buf <= ln_beta_next;
                    if (ln_beat_in_chunk == LN_BEAT_CNT_W'(LN_BEATS_BETA - 1)) begin
                        ln_param_wr_en   <= 1'b1;
                        ln_param_wr_addr <= ln_chunk_idx;
                        ln_param_wr_data <= {ln_beta_next, ln_gamma_buf};
                        ln_chunk_idx     <= ln_chunk_idx + 1'b1;
                        ln_chunk_phase   <= 1'b0;
                        ln_beat_in_chunk <= '0;
                    end else begin
                        ln_beat_in_chunk <= ln_beat_in_chunk + 1'b1;
                    end
                end
            end else if (dma_beat_valid && unpack_busy && unpack_type_r == 3'b101) begin
                requant_row_buf <= requant_row_next;
                if (requant_beat_in_row == REQUANT_BEAT_CNT_W'(REQUANT_BEATS_PER_ROW - 1)) begin
                    requant_param_wr_en   <= 1'b1;
                    requant_param_wr_slot <= unpack_requant_slot_q;
                    requant_param_wr_addr <= requant_row_idx;
                    requant_param_wr_data <= requant_row_next[REQUANT_ROW_W-1:0];
                    requant_row_idx       <= requant_row_idx + 1'b1;
                    requant_beat_in_row   <= '0;
                end else begin
                    requant_beat_in_row <= requant_beat_in_row + 1'b1;
                end
            end
        end
    end

    // =====================================================================
    // ──────────────────────────  MWU PACKER  ────────────────────────────
    // mem_controller's MWU walks mwu_beat_idx in 128-b word units and
    // is designed for a SYNCHRONOUS BRAM (1-cycle latency from address to
    // data). The MWU's S_PF state already absorbs that 1-cycle latency.
    //
    // The on-chip AB BRAM is currently COMBINATIONAL, however, so we
    // register the Port-C row address (and the in-row beat index) here to
    // inject exactly that 1-cycle of latency into the readback path. From
    // the MWU's perspective the path now looks synchronous.
    //
    // ─────────────────────────────────────────────────────────────────
    //  Resulting alignment with sync BRAM:
    //    T   : MWU drives mwu_beat_idx=base; packer drives row=0
    //          combinationally; sync BRAM samples it.
    //    T+1 : BRAM presents row 0; MWU's S_PF captures into data_reg
    //          and bumps rd_ptr; packer now drives row=1.
    //    T+2 : BRAM presents row 1; S_W_BEAT ships row 0 from data_reg
    //          and captures row 1.
    // =====================================================================

    logic                            pack_base_loaded;

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            pack_busy        <= 1'b0;
            pack_base_loaded <= 1'b0;
        end else begin
            if (pack_start) begin
                pack_busy        <= 1'b1;
                pack_base_loaded <= 1'b0;
            end else if (pack_busy && !pack_base_loaded) begin
                // Wait one cycle for MWU start to reset rd_ptr to beat zero.
                pack_base_loaded <= 1'b1;
            end
        end
    end

    localparam int PACK_BEAT_W = $clog2(BEATS_PER_ROW > 1 ? BEATS_PER_ROW : 2);
    localparam bit SA_DIM_IS_POW2 = ((SA_DIM & (SA_DIM - 1)) == 0);
    localparam int SA_DIM_SHIFT = SA_DIM_IS_POW2 ? $clog2(SA_DIM) : 0;

    logic [DIM_W-1:0]                   chunks_per_row_q;
    logic [AB_ADDR_W-1:0]               pack_row_q;
    logic [AB_ADDR_W-1:0]               pack_row_next_q;
    logic [AB_ADDR_W-1:0]               pack_chunk_q;
    logic                               pack_chunk_last_q;
    logic [PACK_BEAT_W-1:0]             pack_beat_q;
    logic [AB_ADDR_W-1:0]               pack_col_q;
    logic [AB_ADDR_W-1:0]               pack_row_inc;
    logic [AB_ADDR_W-1:0]               pack_chunk_inc;
    logic                               pack_chunk_last_inc;
    logic [PACK_BEAT_W-1:0]             pack_beat_inc;
    logic [AB_ADDR_W-1:0]               pack_row_dec;
    logic [AB_ADDR_W-1:0]               pack_chunk_dec;
    logic                               pack_chunk_last_dec;
    logic [PACK_BEAT_W-1:0]             pack_beat_dec;
    logic                               pack_step_advance;
    logic                               pack_step_rewind;

    logic [AXI_DATA_W-1:0]              comb_beat_slice;

    function automatic logic [DIM_W-1:0] pack_chunks_for_cdim(
        input logic [DIM_W-1:0] c_dim
    );
        automatic logic [DIM_W:0] padded_c;
        automatic logic [DIM_W-1:0] chunk_count;
        begin
            padded_c = (DIM_W+1)'(c_dim) + (DIM_W+1)'(SA_DIM - 1);
            if (SA_DIM_IS_POW2)
                chunk_count = DIM_W'(padded_c >> SA_DIM_SHIFT);
            else
                chunk_count = DIM_W'(padded_c / (DIM_W+1)'(SA_DIM));

            pack_chunks_for_cdim = (chunk_count == '0) ? DIM_W'(1) : chunk_count;
        end
    endfunction

    function automatic logic [AB_ADDR_W-1:0] pack_col_for_chunk(
        input logic [AB_ADDR_W-1:0] chunk
    );
        begin
            if (SA_DIM_IS_POW2)
                pack_col_for_chunk = AB_ADDR_W'(chunk << SA_DIM_SHIFT);
            else
                pack_col_for_chunk = AB_ADDR_W'(chunk * AB_ADDR_W'(SA_DIM));
        end
    endfunction

    assign pack_step_advance = pack_busy && pack_base_loaded && mwu_rd_advance;
    assign pack_step_rewind  = pack_busy && pack_base_loaded && mwu_rd_rewind;

    always_comb begin
        pack_row_inc   = pack_row_q;
        pack_chunk_inc = pack_chunk_q;
        pack_chunk_last_inc = pack_chunk_last_q;
        pack_beat_inc  = pack_beat_q;

        if (pack_beat_q == PACK_BEAT_W'(BEATS_PER_ROW - 1)) begin
            pack_beat_inc = '0;
            if (pack_chunk_last_q) begin
                pack_chunk_inc = '0;
                pack_chunk_last_inc = (chunks_per_row_q == DIM_W'(1));
                pack_row_inc   = pack_row_next_q;
            end else begin
                pack_chunk_inc = pack_chunk_q + 1'b1;
                pack_chunk_last_inc = ((DIM_W'(pack_chunk_q) + DIM_W'(2)) >= chunks_per_row_q);
            end
        end else begin
            pack_beat_inc = pack_beat_q + 1'b1;
        end

        pack_row_dec   = pack_row_q;
        pack_chunk_dec = pack_chunk_q;
        pack_chunk_last_dec = pack_chunk_last_q;
        pack_beat_dec  = pack_beat_q;

        if (pack_beat_q != '0) begin
            pack_beat_dec = pack_beat_q - 1'b1;
        end else begin
            pack_beat_dec = PACK_BEAT_W'(BEATS_PER_ROW - 1);
            if (pack_chunk_q != '0) begin
                pack_chunk_dec = pack_chunk_q - 1'b1;
                pack_chunk_last_dec = 1'b0;
            end else if (pack_row_q != '0) begin
                pack_row_dec   = pack_row_q - 1'b1;
                pack_chunk_dec = AB_ADDR_W'(chunks_per_row_q - DIM_W'(1));
                pack_chunk_last_dec = 1'b1;
            end else begin
                pack_beat_dec = '0;
            end
        end

    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            chunks_per_row_q <= DIM_W'(1);
            pack_row_q       <= '0;
            pack_row_next_q  <= AB_ADDR_W'(1);
            pack_chunk_q     <= '0;
            pack_chunk_last_q <= 1'b1;
            pack_beat_q      <= '0;
            pack_col_q       <= '0;
        end else begin
            if (pack_start) begin
                chunks_per_row_q <= pack_chunks_for_cdim(cfg_c_dim);
                pack_row_q       <= '0;
                pack_row_next_q  <= AB_ADDR_W'(1);
                pack_chunk_q     <= '0;
                pack_chunk_last_q <= (pack_chunks_for_cdim(cfg_c_dim) == DIM_W'(1));
                pack_beat_q      <= '0;
                pack_col_q       <= '0;
            end else if (pack_step_advance) begin
                pack_row_q       <= pack_row_inc;
                pack_row_next_q  <= pack_row_inc + 1'b1;
                pack_chunk_q     <= pack_chunk_inc;
                pack_chunk_last_q <= pack_chunk_last_inc;
                pack_beat_q      <= pack_beat_inc;
                pack_col_q       <= pack_col_for_chunk(pack_chunk_inc);
            end else if (pack_step_rewind) begin
                pack_row_q       <= pack_row_dec;
                pack_row_next_q  <= pack_row_dec + 1'b1;
                pack_chunk_q     <= pack_chunk_dec;
                pack_chunk_last_q <= pack_chunk_last_dec;
                pack_beat_q      <= pack_beat_dec;
                pack_col_q       <= pack_col_for_chunk(pack_chunk_dec);
            end
        end
    end

    // Drive processing_core's AB Port C (row, col) counters. The base address
    // is wired externally from the AGU. col advances by SA_DIM per chunk so
    // the diagonal-bank AGU lands on the correct in-row tile.
    assign ab_rd_row_c = pack_row_q;
    assign ab_rd_col_c = pack_col_q;

    // Slice the SA_DIM-byte BRAM row into the requested AXI-beat slice.
    // The AB BRAM is SYNCHRONOUS: ab_out_data presented in cycle T+1 was
    // sampled with the row/col addresses from cycle T. The MWU bumps
    // rd_ptr in S_AW_SEND so that by S_PF the live `bir` is one ahead of
    // the data we're slicing. Register `bir` so the slice index matches
    // the BRAM-read cycle. For BEATS_PER_ROW=1 (AXI=128) `bir` is always
    // 0 and this register is a no-op — both modes work.
    logic [PACK_BEAT_W-1:0] bir_q;
    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) bir_q <= '0;
        else        bir_q <= pack_beat_q;
    end

    always_comb begin
        comb_beat_slice = '0;
        for (int e = 0; e < ELEMS_PER_BEAT; e++) begin
            automatic int elem_idx = bir_q * ELEMS_PER_BEAT + e;
            if (elem_idx < SA_DIM)
                comb_beat_slice[e * DATA_WIDTH +: DATA_WIDTH] =
                    ab_out_data[elem_idx];
        end
    end

    assign buf_out_b_rd_data = comb_beat_slice;

endmodule
