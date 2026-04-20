// ============================================================================
// buffer_subsystem
// ============================================================================
// Width-reshape bridge between mem_controller (128-bit AXI words) and
// processing_core (SA_COL-wide INT8 row arrays).
//
//   DMA side  : 128-bit beats from mem_controller's
//                 buf_act_a_*  (xfer_type=00)
//                 buf_wt_a_*   (xfer_type=01)
//                 buf_sa_a_*   (xfer_type=10)
//                 buf_out_b_*  (xfer_type=11, MWU read-back)
//
//   Compute side : SA_COL-wide preload/read ports of processing_core
//                    act_wr_*, wt_wr_*, saob_wr_*, saob_rd_*
//
// Packing convention
//   One processing_core row = SA_COL * 8 b = 768 b = 6 * 128 b beats.
//   Beat 0 → elements [0..15], beat 1 → [16..31], ... beat 5 → [80..95].
//   Element ordering inside a beat: beat[7:0]=elem 0, beat[15:8]=elem 1, etc.
//
// MWU path
//   processing_core.bram_dp now has SYNCHRONOUS reads (1-cycle latency from
//   saob_rd_addr to saob_rd_data). The MWU's S_PF state was written to
//   absorb exactly that 1-cycle latency, so no extra register is needed
//   here -- we just have to pipeline `bir` alongside the BRAM read so the
//   beat-slice mux uses the same buf_out_b_rd_addr that produced the
//   currently-valid saob_rd_data.
//
// AGU/controller coexistence
//   This block ALSO drives the same preload pins the AGU/controller
//   normally drives. For the integration test, the AGU/controller is
//   held idle, so there is no contention. A future production wiring
//   should add a mux/arbiter between AGU writes and DMA writes.
// ============================================================================

module buffer_subsystem #(
    parameter int SA_ROW      = 49,
    parameter int SA_COL      = 96,
    parameter int DATA_WIDTH  = 8,
    parameter int AXI_DATA_W  = 128,
    parameter int BUF_ADDR_W  = 12,

    parameter int WT_BANKS    = 3,
    parameter int ACT_BANKS   = 4,
    parameter int WT_DEPTH    = WT_BANKS * SA_COL,
    parameter int ACT_DEPTH   = ACT_BANKS * SA_ROW,

    parameter int ROW_CNT_W   = (SA_ROW <= 1) ? 1 : $clog2(SA_ROW),
    parameter int WT_ADDR_W   = $clog2(WT_DEPTH),
    parameter int ACT_ADDR_W  = $clog2(ACT_DEPTH),

    parameter int ELEMS_PER_BEAT  = AXI_DATA_W / DATA_WIDTH,           // 16
    parameter int BEATS_PER_ROW   = (SA_COL * DATA_WIDTH) / AXI_DATA_W // 6
) (
    input  logic                              clk,
    input  logic                              rst_n,

    // ── Strap from mem_controller ────────────────────────────────────────
    input  logic                              pack_start,    // MRU xfer begins
    input  logic                              unpack_start,  // MWU xfer begins
    input  logic [1:0]                        pack_type,     // 00/01/10 sel

    // Logical row offset inside processing_core's BRAM (caller supplies).
    // Decoupled from mem_controller's xfer_buf_base (which is in 128-b
    // word units). Caller sets these on the same cycle as the strap.
    input  logic [ACT_ADDR_W-1:0]             pack_act_row_base,
    input  logic [WT_ADDR_W-1:0]              pack_wt_row_base,
    input  logic [ROW_CNT_W-1:0]              pack_saob_row_base,
    input  logic [ROW_CNT_W-1:0]              unpack_saob_row_base,

    // ── DMA side: from mem_controller ────────────────────────────────────
    input  logic                              buf_act_a_wr_en,
    input  logic [BUF_ADDR_W-1:0]             buf_act_a_addr,
    input  logic [AXI_DATA_W-1:0]             buf_act_a_wr_data,

    input  logic                              buf_wt_a_wr_en,
    input  logic [BUF_ADDR_W-1:0]             buf_wt_a_addr,
    input  logic [AXI_DATA_W-1:0]             buf_wt_a_wr_data,

    input  logic                              buf_sa_a_wr_en,
    input  logic [BUF_ADDR_W-1:0]             buf_sa_a_addr,
    input  logic [AXI_DATA_W-1:0]             buf_sa_a_wr_data,

    input  logic [BUF_ADDR_W-1:0]             buf_out_b_rd_addr,
    output logic [AXI_DATA_W-1:0]             buf_out_b_rd_data,

    // ── Compute side: to processing_core preload/read pins ───────────────
    output logic                              act_wr_en,
    output logic [ACT_ADDR_W-1:0]             act_wr_addr,
    output logic signed [DATA_WIDTH-1:0]      act_wr_data [4][SA_COL],

    output logic                              wt_wr_en,
    output logic [WT_ADDR_W-1:0]              wt_wr_addr,
    output logic signed [DATA_WIDTH-1:0]      wt_wr_data [SA_COL],

    output logic                              saob_wr_en,
    output logic [ROW_CNT_W-1:0]              saob_wr_addr,
    output logic signed [DATA_WIDTH-1:0]      saob_wr_data [SA_COL],

    output logic [ROW_CNT_W-1:0]              saob_rd_addr,
    input  logic signed [DATA_WIDTH-1:0]      saob_rd_data [SA_COL],

    // Status (informational)
    output logic                              pack_busy,
    output logic                              unpack_busy
);

    // =====================================================================
    // ───────────────────────────  MRU PACKER  ────────────────────────────
    // Accumulates BEATS_PER_ROW (=6) 128-b beats into one SA_COL row, then
    // pulses the corresponding processing_core preload write enable.
    // =====================================================================

    logic [1:0]                  pack_type_r;       // latched destination
    logic [$clog2(BEATS_PER_ROW)-1:0] beat_in_row;  // 0..5
    logic [ACT_ADDR_W-1:0]       row_count;         // rows committed so far
    logic [AXI_DATA_W-1:0]       beat_buf [BEATS_PER_ROW];

    // Active DMA-side beat for the latched channel (only one fires at a time).
    logic                        dma_beat_valid;
    logic [AXI_DATA_W-1:0]       dma_beat_data;

    always_comb begin
        dma_beat_valid = 1'b0;
        dma_beat_data  = '0;
        unique case (pack_type_r)
            2'b00: begin dma_beat_valid = buf_act_a_wr_en; dma_beat_data = buf_act_a_wr_data; end
            2'b01: begin dma_beat_valid = buf_wt_a_wr_en;  dma_beat_data = buf_wt_a_wr_data;  end
            2'b10: begin dma_beat_valid = buf_sa_a_wr_en;  dma_beat_data = buf_sa_a_wr_data;  end
            default: begin dma_beat_valid = 1'b0;           dma_beat_data = '0; end
        endcase
    end

    // Row-commit registered signals (one-cycle pulse with assembled row).
    logic                        commit_row;
    logic [ACT_ADDR_W-1:0]       commit_row_idx;  // widest of the three
    logic [AXI_DATA_W-1:0]       commit_beats [BEATS_PER_ROW];
    logic [1:0]                  commit_type;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pack_type_r  <= 2'b00;
            beat_in_row  <= '0;
            row_count    <= '0;
            pack_busy    <= 1'b0;
            commit_row   <= 1'b0;
            commit_type  <= 2'b00;
            commit_row_idx <= '0;
            for (int b = 0; b < BEATS_PER_ROW; b++) begin
                beat_buf[b]    <= '0;
                commit_beats[b] <= '0;
            end
        end else begin
            commit_row <= 1'b0;  // default

            if (pack_start) begin
                pack_type_r <= pack_type;
                beat_in_row <= '0;
                row_count   <= '0;
                pack_busy   <= 1'b1;
            end else if (dma_beat_valid && pack_busy) begin
                beat_buf[beat_in_row] <= dma_beat_data;

                if (beat_in_row == BEATS_PER_ROW - 1) begin
                    // Assemble & emit the row this cycle (committed next cycle).
                    for (int b = 0; b < BEATS_PER_ROW - 1; b++)
                        commit_beats[b] <= beat_buf[b];
                    commit_beats[BEATS_PER_ROW - 1] <= dma_beat_data;
                    commit_row     <= 1'b1;
                    commit_type    <= pack_type_r;
                    commit_row_idx <= row_count;
                    row_count      <= row_count + 1'b1;
                    beat_in_row    <= '0;
                end else begin
                    beat_in_row <= beat_in_row + 1'b1;
                end
            end
        end
    end

    // pack_busy clearing: drop after some idle cycles past final commit.
    // Simple heuristic: clear on next pack_start. (TB driven; no harm if it
    // stays high until next start.)

    // ─── Drive processing_core preload pins from commit ──────────────────
    // Convert 6×128-b row → SA_COL×8 b row.
    function automatic void unpack_row(
        input  logic [AXI_DATA_W-1:0] beats [BEATS_PER_ROW],
        output logic signed [DATA_WIDTH-1:0] row_out [SA_COL]
    );
        for (int b = 0; b < BEATS_PER_ROW; b++)
            for (int e = 0; e < ELEMS_PER_BEAT; e++)
                row_out[b * ELEMS_PER_BEAT + e] =
                    beats[b][e * DATA_WIDTH +: DATA_WIDTH];
    endfunction

    logic signed [DATA_WIDTH-1:0] commit_row_elems [SA_COL];
    always_comb begin
        unpack_row(commit_beats, commit_row_elems);
    end

    // act_wr_data is 4-slot. Drive all 4 slots with the same row; processing_core
    // selects one based on act_wr_addr. Rest of channels are single-row.
    always_comb begin
        act_wr_en   = 1'b0;
        act_wr_addr = '0;
        for (int s = 0; s < 4; s++)
            for (int c = 0; c < SA_COL; c++)
                act_wr_data[s][c] = '0;

        wt_wr_en   = 1'b0;
        wt_wr_addr = '0;
        for (int c = 0; c < SA_COL; c++)
            wt_wr_data[c] = '0;

        saob_wr_en   = 1'b0;
        saob_wr_addr = '0;
        for (int c = 0; c < SA_COL; c++)
            saob_wr_data[c] = '0;

        if (commit_row) begin
            unique case (commit_type)
                2'b00: begin
                    act_wr_en   = 1'b1;
                    act_wr_addr = pack_act_row_base + ACT_ADDR_W'(commit_row_idx);
                    for (int s = 0; s < 4; s++)
                        act_wr_data[s] = commit_row_elems;
                end
                2'b01: begin
                    wt_wr_en   = 1'b1;
                    wt_wr_addr = pack_wt_row_base + WT_ADDR_W'(commit_row_idx);
                    wt_wr_data = commit_row_elems;
                end
                2'b10: begin
                    saob_wr_en   = 1'b1;
                    saob_wr_addr = pack_saob_row_base + ROW_CNT_W'(commit_row_idx);
                    saob_wr_data = commit_row_elems;
                end
                default: ;
            endcase
        end
    end

    // =====================================================================
    // ──────────────────────────  MWU UNPACKER  ───────────────────────────
    // mem_controller's MWU walks buf_out_b_rd_addr in 128-b word units.
    // We translate to (saob_row, beat_in_row), drive saob_rd_addr (combo
    // BRAM read), and slice the returned 768-b row to the right 128-b beat.
    // =====================================================================

    logic [BUF_ADDR_W-1:0]          unpack_base_beat;
    logic                            unpack_base_loaded;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            unpack_busy        <= 1'b0;
            unpack_base_beat   <= '0;
            unpack_base_loaded <= 1'b0;
        end else begin
            if (unpack_start) begin
                unpack_busy        <= 1'b1;
                unpack_base_loaded <= 1'b0;
            end else if (unpack_busy && !unpack_base_loaded) begin
                // First cycle MWU drives buf_out_b_rd_addr after start: latch it.
                unpack_base_beat   <= buf_out_b_rd_addr;
                unpack_base_loaded <= 1'b1;
            end
        end
    end

    logic [BUF_ADDR_W-1:0]              beat_offset;
    logic [ACT_ADDR_W-1:0]              row_off;
    logic [$clog2(BEATS_PER_ROW)-1:0]   bir;
    logic [$clog2(BEATS_PER_ROW)-1:0]   bir_q;     // aligned with saob_rd_data
    logic [ROW_CNT_W-1:0]               target_row;
    logic [AXI_DATA_W-1:0]              comb_beat_slice;

    always_comb begin
        // Use latched base when loaded, otherwise track the live address.
        beat_offset = unpack_base_loaded
                        ? (buf_out_b_rd_addr - unpack_base_beat)
                        : '0;
        row_off     = ACT_ADDR_W'(beat_offset / BEATS_PER_ROW);
        bir         = $clog2(BEATS_PER_ROW)'(beat_offset % BEATS_PER_ROW);
        target_row  = unpack_saob_row_base + ROW_CNT_W'(row_off);

        // Drive the BRAM's synchronous read port.
        saob_rd_addr = target_row;

        // Slice the SA_COL byte row into the bir_q-th 128-b beat. bir_q is
        // the registered version that aligns with saob_rd_data.
        comb_beat_slice = '0;
        for (int e = 0; e < ELEMS_PER_BEAT; e++) begin
            automatic int elem_idx = bir_q * ELEMS_PER_BEAT + e;
            if (elem_idx < SA_COL)
                comb_beat_slice[e * DATA_WIDTH +: DATA_WIDTH] =
                    saob_rd_data[elem_idx];
        end
    end

    // Pipeline `bir` by 1 cycle to match the BRAM read latency. saob_rd_data
    // arriving on cycle N+1 corresponds to the addr/bir driven on cycle N.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            bir_q <= '0;
        else
            bir_q <= bir;
    end

    // BRAM is synchronous-read now, so the beat slice already reflects a
    // 1-cycle latency from buf_out_b_rd_addr. Drive buf_out_b_rd_data
    // combinationally from the slice -- MWU's S_PF state expects exactly
    // 1 cycle total.
    assign buf_out_b_rd_data = comb_beat_slice;

endmodule
