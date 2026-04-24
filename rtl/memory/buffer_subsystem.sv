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
//   (base, row, col) write interface. If BEATS_PER_ROW = 1 (e.g. SA_DIM=16),
//   each beat is committed immediately with no buffering.
//
//   Routing by xfer_type:
//     000 → FMIB  (fmib_wr_*)
//     001 → WT    (wt_wr_*)
//     010 → BIAS  (bias_wr_*)
//     011 → LN param buffer (2-beat assembly into γ+β chunks)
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
//   When xfer_type=011, consecutive pairs of 128-bit beats are assembled
//   into 256-bit LN parameter rows (γ chunk + β chunk). On the second beat,
//   ln_param_wr_en pulses with the concatenated data.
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

    // LN parameter buffer
    parameter int LN_MAX_CHUNKS   = 96,
    parameter int LN_PARAM_ADDR_W = $clog2(LN_MAX_CHUNKS)
) (
    input  logic                              clk,
    input  logic                              rst_n,

    // ── Strap from mem_controller ────────────────────────────────────────
    input  logic                              unpack_start,  // MRU xfer begins (DMA→compute)
    input  logic                              pack_start,    // MWU xfer begins (compute→DMA)
    input  logic [2:0]                        unpack_type,   // 000/001/010/011 selector

    // Logical row base addresses inside processing_core's BRAMs.
    // Caller sets these on the same cycle as the strap pulse.
    input  logic [FMIB_ADDR_W-1:0]            pack_fmib_base,
    input  logic [WT_ADDR_W-1:0]              pack_wt_base,
    input  logic [BIAS_ADDR_W-1:0]            pack_bias_base,
    input  logic [AB_ADDR_W-1:0]              pack_ab_base,

    // ── DMA side: from mem_controller ────────────────────────────────────
    input  logic                              buf_act_a_wr_en,
    input  logic [BUF_ADDR_W-1:0]             buf_act_a_addr,
    input  logic [AXI_DATA_W-1:0]             buf_act_a_wr_data,

    input  logic                              buf_wt_a_wr_en,
    input  logic [BUF_ADDR_W-1:0]             buf_wt_a_addr,
    input  logic [AXI_DATA_W-1:0]             buf_wt_a_wr_data,

    input  logic                              buf_bias_a_wr_en,
    input  logic [BUF_ADDR_W-1:0]             buf_bias_a_addr,
    input  logic [AXI_DATA_W-1:0]             buf_bias_a_wr_data,

    // MWU read-back interface (128-bit beat address from MWU)
    input  logic [BUF_ADDR_W-1:0]             buf_out_b_rd_addr,
    output logic [AXI_DATA_W-1:0]             buf_out_b_rd_data,

    // ── Compute side: to processing_core preload write ports ─────────────

    // FMIB preload (xfer_type=000)
    output logic                              fmib_wr_en,
    output logic [FMIB_ADDR_W-1:0]            fmib_wr_base_addr,
    output logic [FMIB_ADDR_W-1:0]            fmib_wr_row_addr,
    output logic [FMIB_ADDR_W-1:0]            fmib_wr_col_addr,
    output logic signed [DATA_WIDTH-1:0]      fmib_wr_data [SA_DIM],

    // WT preload (xfer_type=001)
    output logic                              wt_wr_en,
    output logic [WT_ADDR_W-1:0]              wt_wr_base_addr,
    output logic [WT_ADDR_W-1:0]              wt_wr_row_addr,
    output logic [WT_ADDR_W-1:0]              wt_wr_col_addr,
    output logic signed [DATA_WIDTH-1:0]      wt_wr_data [SA_DIM],

    // BIAS preload (xfer_type=010)
    output logic                              bias_wr_en,
    output logic [BIAS_ADDR_W-1:0]            bias_wr_base_addr,
    output logic [BIAS_ADDR_W-1:0]            bias_wr_row_addr,
    output logic [BIAS_ADDR_W-1:0]            bias_wr_col_addr,
    output logic signed [DATA_WIDTH-1:0]      bias_wr_data [SA_DIM],

    // AB readback (MWU packer source — xfer_type=100)
    output logic [AB_ADDR_W-1:0]              ab_rd_base_c,
    output logic [AB_ADDR_W-1:0]              ab_rd_row_c,
    output logic [AB_ADDR_W-1:0]              ab_rd_col_c,
    input  logic signed [DATA_WIDTH-1:0]      ab_out_data [SA_DIM],

    // ── LN parameter buffer write port (assembled from 2 beats per row) ──
    output logic                              ln_param_wr_en,
    output logic [LN_PARAM_ADDR_W-1:0]        ln_param_wr_addr,
    output logic [2*AXI_DATA_W-1:0]           ln_param_wr_data,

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
    logic [$clog2(BEATS_PER_ROW > 1 ? BEATS_PER_ROW : 2)-1:0] beat_in_row;  // 0..BEATS_PER_ROW-1
    logic [FMIB_ADDR_W-1:0]           row_count;        // rows committed so far (widest addr)
    logic [AXI_DATA_W-1:0]            beat_buf [BEATS_PER_ROW];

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
            default: begin dma_beat_valid = 1'b0;              dma_beat_data = '0; end
        endcase
    end

    // ─── Combinational commit detection ─────────────────────────────────
    // commit_row fires on the SAME cycle as the last beat arrives: no
    // registered delay. Row count and beat index are still registered.
    logic                              commit_row;
    logic [FMIB_ADDR_W-1:0]           commit_row_idx;
    logic [2:0]                        commit_type;

    assign commit_row     = dma_beat_valid && unpack_busy
                            && (unpack_type_r != 3'b011)
                            && (beat_in_row == BEATS_PER_ROW - 1);
    assign commit_type    = unpack_type_r;
    assign commit_row_idx = row_count;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            unpack_type_r  <= 3'b000;
            beat_in_row    <= '0;
            row_count      <= '0;
            unpack_busy    <= 1'b0;
            for (int b = 0; b < BEATS_PER_ROW; b++)
                beat_buf[b] <= '0;
        end else begin
            if (unpack_start) begin
                unpack_type_r <= unpack_type;
                beat_in_row   <= '0;
                row_count     <= '0;
                unpack_busy   <= 1'b1;
            end else if (dma_beat_valid && unpack_busy && unpack_type_r != 3'b011) begin
                beat_buf[beat_in_row] <= dma_beat_data;

                if (beat_in_row == BEATS_PER_ROW - 1) begin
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
        input  logic [AXI_DATA_W-1:0] beats [BEATS_PER_ROW],
        output logic signed [DATA_WIDTH-1:0] row_out [SA_DIM]
    );
        for (int b = 0; b < BEATS_PER_ROW; b++)
            for (int e = 0; e < ELEMS_PER_BEAT; e++)
                if (b * ELEMS_PER_BEAT + e < SA_DIM)
                    row_out[b * ELEMS_PER_BEAT + e] =
                        beats[b][e * DATA_WIDTH +: DATA_WIDTH];
    endfunction

    logic signed [DATA_WIDTH-1:0] commit_row_elems [SA_DIM];
    always_comb begin
        // Build the beat array: stored beats + live last beat
        automatic logic [AXI_DATA_W-1:0] merged [BEATS_PER_ROW];
        for (int b = 0; b < BEATS_PER_ROW; b++) begin
            if (b == BEATS_PER_ROW - 1)
                merged[b] = dma_beat_data;    // last beat: bypass accumulator
            else
                merged[b] = beat_buf[b];      // previous beats: from accumulator
        end
        assemble_row(merged, commit_row_elems);
    end

    // ─── Drive processing_core preload pins from commit ─────────────────
    // Each commit writes one full SA_DIM-wide row. The linearizer inside
    // bram_*_top computes the physical address from (base, row, col=0).

    // Latched base addresses (captured on unpack_start)
    logic [FMIB_ADDR_W-1:0]  fmib_base_r;
    logic [WT_ADDR_W-1:0]    wt_base_r;
    logic [BIAS_ADDR_W-1:0]  bias_base_r;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            fmib_base_r <= '0;
            wt_base_r   <= '0;
            bias_base_r <= '0;
        end else if (unpack_start) begin
            fmib_base_r <= pack_fmib_base;
            wt_base_r   <= pack_wt_base;
            bias_base_r <= pack_bias_base;
        end
    end

    always_comb begin
        // Default: all writes disabled
        fmib_wr_en        = 1'b0;
        fmib_wr_base_addr = '0;
        fmib_wr_row_addr  = '0;
        fmib_wr_col_addr  = '0;
        for (int c = 0; c < SA_DIM; c++)
            fmib_wr_data[c] = '0;

        wt_wr_en        = 1'b0;
        wt_wr_base_addr = '0;
        wt_wr_row_addr  = '0;
        wt_wr_col_addr  = '0;
        for (int c = 0; c < SA_DIM; c++)
            wt_wr_data[c] = '0;

        bias_wr_en        = 1'b0;
        bias_wr_base_addr = '0;
        bias_wr_row_addr  = '0;
        bias_wr_col_addr  = '0;
        for (int c = 0; c < SA_DIM; c++)
            bias_wr_data[c] = '0;

        if (commit_row) begin
            unique case (commit_type)
                3'b000: begin  // → FMIB  (COLUMN_MAJOR: sweep col for unique words)
                    fmib_wr_en        = 1'b1;
                    fmib_wr_base_addr = fmib_base_r;
                    fmib_wr_row_addr  = '0;
                    fmib_wr_col_addr  = FMIB_ADDR_W'(commit_row_idx);
                    fmib_wr_data      = commit_row_elems;
                end
                3'b001: begin  // → WT
                    wt_wr_en        = 1'b1;
                    wt_wr_base_addr = wt_base_r;
                    wt_wr_row_addr  = WT_ADDR_W'(commit_row_idx);
                    wt_wr_col_addr  = '0;
                    wt_wr_data      = commit_row_elems;
                end
                3'b010: begin  // → BIAS
                    bias_wr_en        = 1'b1;
                    bias_wr_base_addr = bias_base_r;
                    bias_wr_row_addr  = BIAS_ADDR_W'(commit_row_idx);
                    bias_wr_col_addr  = '0;
                    bias_wr_data      = commit_row_elems;
                end
                default: ;
            endcase
        end
    end

    // =====================================================================
    // ─────────────────────  LN PARAM 2-BEAT ASSEMBLER  ──────────────────
    // When unpack_type_r=011, DMA beats target the LN parameter buffer
    // (LN_MAX_CHUNKS × 32 B). Each row is delivered as 2 consecutive 16 B
    // beats: beat 0 = γ chunk (16 B), beat 1 = β chunk (16 B). On beat 1
    // we pulse ln_param_wr_en with the assembled 32 B and the current
    // chunk index as the row address.
    // =====================================================================

    logic                            ln_beat_phase;     // 0 = expect γ, 1 = expect β
    logic [LN_PARAM_ADDR_W-1:0]      ln_chunk_idx;
    logic [AXI_DATA_W-1:0]           ln_gamma_buf;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ln_param_wr_en   <= 1'b0;
            ln_param_wr_addr <= '0;
            ln_param_wr_data <= '0;
            ln_beat_phase    <= 1'b0;
            ln_chunk_idx     <= '0;
            ln_gamma_buf     <= '0;
        end else begin
            ln_param_wr_en <= 1'b0;  // default

            if (unpack_start) begin
                ln_beat_phase <= 1'b0;
                ln_chunk_idx  <= '0;
                ln_gamma_buf  <= '0;
            end else if (dma_beat_valid && unpack_busy &&
                         unpack_type_r == 3'b011) begin
                if (ln_beat_phase == 1'b0) begin
                    // First beat: capture γ chunk.
                    ln_gamma_buf  <= dma_beat_data;
                    ln_beat_phase <= 1'b1;
                end else begin
                    // Second beat: combine with γ and emit a 32 B row write.
                    ln_param_wr_en   <= 1'b1;
                    ln_param_wr_addr <= ln_chunk_idx;
                    ln_param_wr_data <= {dma_beat_data, ln_gamma_buf};
                    ln_chunk_idx     <= ln_chunk_idx + 1'b1;
                    ln_beat_phase    <= 1'b0;
                end
            end
        end
    end

    // =====================================================================
    // ──────────────────────────  MWU PACKER  ────────────────────────────
    // mem_controller's MWU walks buf_out_b_rd_addr in 128-b word units.
    // We translate to (ab_row, beat_in_row), drive the AB's Port C read
    // address, and slice the returned SA_DIM-byte row to the right 128-b
    // beat.
    //
    // processing_core's bram_tp has SYNCHRONOUS reads (1-cycle latency from
    // address to data). The MWU's S_PF state absorbs exactly that 1-cycle
    // latency, so no extra register is needed here -- we just pipeline `bir`
    // alongside the BRAM read so the beat-slice mux uses the correct index.
    // =====================================================================

    logic [BUF_ADDR_W-1:0]          pack_base_beat;
    logic                            pack_base_loaded;
    logic [AB_ADDR_W-1:0]           ab_base_r;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pack_busy        <= 1'b0;
            pack_base_beat   <= '0;
            pack_base_loaded <= 1'b0;
            ab_base_r        <= '0;
        end else begin
            if (pack_start) begin
                pack_busy        <= 1'b1;
                pack_base_loaded <= 1'b0;
                ab_base_r        <= pack_ab_base;
            end else if (pack_busy && !pack_base_loaded) begin
                // First cycle MWU drives buf_out_b_rd_addr after start: latch it.
                pack_base_beat   <= buf_out_b_rd_addr;
                pack_base_loaded <= 1'b1;
            end
        end
    end

    logic [BUF_ADDR_W-1:0]              beat_offset;
    logic [AB_ADDR_W-1:0]               row_off;
    logic [$clog2(BEATS_PER_ROW > 1 ? BEATS_PER_ROW : 2)-1:0]   bir;
    logic [AB_ADDR_W-1:0]               target_row;
    logic [AXI_DATA_W-1:0]              comb_beat_slice;

    always_comb begin
        // Use latched base when loaded, otherwise track the live address.
        beat_offset = pack_base_loaded
                        ? (buf_out_b_rd_addr - pack_base_beat)
                        : '0;
        row_off     = AB_ADDR_W'(beat_offset / BEATS_PER_ROW);
        bir         = $clog2(BEATS_PER_ROW > 1 ? BEATS_PER_ROW : 2)'(beat_offset % BEATS_PER_ROW);
        target_row  = ab_base_r + row_off;

        // Drive processing_core's AB Port C read address.
        // The linearizer inside bram_tp_top computes the physical address.
        ab_rd_base_c = '0;
        ab_rd_row_c  = target_row;
        ab_rd_col_c  = '0;

        // BRAM reads are combinational, so ab_out_data is valid same-cycle.
        // Use bir directly (no pipeline delay needed).
        comb_beat_slice = '0;
        for (int e = 0; e < ELEMS_PER_BEAT; e++) begin
            automatic int elem_idx = bir * ELEMS_PER_BEAT + e;
            if (elem_idx < SA_DIM)
                comb_beat_slice[e * DATA_WIDTH +: DATA_WIDTH] =
                    ab_out_data[elem_idx];
        end
    end

    // NOTE: bir_q pipeline removed — BRAM reads are assumed combinational.
    // If switching to synchronous BRAMs in the future, re-add:
    //     logic bir_q;
    //     always_ff @(posedge clk or negedge rst_n)
    //         bir_q <= (!rst_n) ? '0 : bir;
    // and replace `bir` with `bir_q` in the beat-slice mux above,
    // then change buf_out_b_rd_data to a combinational assign.

    // Register the beat slice to provide the 1-cycle read latency that
    // the MWU's S_PF prefetch stage expects (since the BRAM itself
    // doesn't provide it with combinational reads).
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            buf_out_b_rd_data <= '0;
        else
            buf_out_b_rd_data <= comb_beat_slice;
    end

endmodule
