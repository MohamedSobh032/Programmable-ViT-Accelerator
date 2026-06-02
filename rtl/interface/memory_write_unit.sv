// ============================================================================
// Memory Write Unit — AXI4 Burst Write Master
// ============================================================================
// Reads data from an on-chip BRAM buffer and writes it to DRAM via the
// AXI4 HP port. No data transformation — BRAM entries map directly to
// 128-bit AXI write beats.
//
// BRAM Pipeline: Uses two prefetch states (PF_ADDR + PF_CAPTURE) to
// correctly handle the 1-cycle BRAM read latency. After each accepted
// AXI beat, returns to PF_ADDR for the next entry.
// ============================================================================

module memory_write_unit #(
    parameter int AXI_DATA_W = 128,
    parameter int AXI_ADDR_W = 32,
    parameter int BUF_ADDR_W = 16,
    // Max burst length (AWLEN value). 255 = 256 beats (AXI4 max).
    // Use 15 (16 beats) when the downstream slave is AXI3 (e.g. Z-7000 PS7 HP).
    parameter int MAX_BURST_LEN = 255
) (
    input  logic                        clk,
    input  logic                        rst_n,
    input  logic                        soft_reset,

    // ── Control Interface ──
    input  logic                        start,
    input  logic [AXI_ADDR_W-1:0]       dst_addr,
    input  logic [BUF_ADDR_W-1:0]       num_beats,

    output logic                        done,
    output logic                        busy,

    // ── AXI4 Write Master — Address Channel ──
    output logic [AXI_ADDR_W-1:0]       m_axi_awaddr,
    output logic [7:0]                  m_axi_awlen,
    output logic [2:0]                  m_axi_awsize,
    output logic [1:0]                  m_axi_awburst,
    output logic                        m_axi_awvalid,
    input  logic                        m_axi_awready,

    // ── AXI4 Write Master — Data Channel ──
    output logic [AXI_DATA_W-1:0]       m_axi_wdata,
    output logic [AXI_DATA_W/8-1:0]     m_axi_wstrb,
    output logic                        m_axi_wvalid,
    output logic                        m_axi_wlast,
    input  logic                        m_axi_wready,

    // ── AXI4 Write Master — Response Channel ──
    input  logic [1:0]                  m_axi_bresp,
    input  logic                        m_axi_bvalid,
    output logic                        m_axi_bready,

    // ── Buffer Read Port ──
    output logic [BUF_ADDR_W-1:0]       buf_rd_addr,
    output logic                        buf_rd_advance,
    output logic                        buf_rd_rewind,
    input  logic [AXI_DATA_W-1:0]       buf_rd_data,

    // ── Error status (sticky; cleared by rst_n or new start) ──
    output logic [1:0]                  err_bresp
);

    // =====================================================================
    // Constants
    // =====================================================================
    localparam int BYTES_PER_BEAT = AXI_DATA_W / 8;  // 16

    assign m_axi_awsize  = $clog2(BYTES_PER_BEAT);
    assign m_axi_awburst = 2'b01;  // INCR
    assign m_axi_wstrb   = '1;

    // =====================================================================
    // FSM
    //   S_PF presents the first beat's address to BRAM and waits one cycle
    //   for synchronous-read latency. Steady state in S_W_BEAT issues one
    //   AXI W beat per cycle: m_axi_wdata is driven combinationally from
    //   buf_rd_data, and rd_ptr is advanced on each accepted beat so the
    //   BRAM produces the next word the cycle after.
    // =====================================================================
    typedef enum logic [3:0] {
        S_IDLE,
        S_CALC,
        S_AW_SEND,
        S_PF,           // Prime BRAM for first beat of burst (1-cycle latency)
        S_W_BEAT,       // Stream beats: 1 per cycle while wready high
        S_B_RESP,
        S_DONE
    } state_t;

    state_t state;

    // =====================================================================
    // Registers
    //   rd_ptr   : address of the NEXT BRAM word to read (one ahead).
    //   data_reg : holds the current beat being driven on AXI W.
    // =====================================================================
    logic [AXI_ADDR_W-1:0]  current_addr;
    logic [BUF_ADDR_W-1:0]  rd_ptr;
    logic [BUF_ADDR_W-1:0]  beats_total;
    logic [BUF_ADDR_W-1:0]  beats_done;
    logic [7:0]             burst_len_reg;
    logic [7:0]             beat_count;
    logic [AXI_DATA_W-1:0]  data_reg;
    logic [AXI_DATA_W-1:0]  skid_data;
    logic                   skid_valid;

    // =====================================================================
    // Burst length calculation
    //   AXI4: ARLEN/AWLEN ≤ 255 (256 beats), and a burst must not cross a
    //   4KB boundary. burst_len_next = min(255, beats_remaining-1,
    //   beats_to_boundary-1).
    // =====================================================================
    localparam int BOUNDARY_BYTES      = 4096;
    localparam int BOUNDARY_BEATS_MAX  = BOUNDARY_BYTES / BYTES_PER_BEAT;  // 256

    logic [BUF_ADDR_W-1:0] beats_remaining;
    logic [9:0]            beats_to_boundary;
    logic [7:0]            cap_remaining;
    logic [7:0]            cap_boundary;
    logic [7:0]            burst_len_next;

    assign beats_remaining   = beats_total - beats_done;
    assign beats_to_boundary = 10'(BOUNDARY_BEATS_MAX) -
                               10'(current_addr[11:$clog2(BYTES_PER_BEAT)]);

    assign cap_remaining = (beats_remaining >= BUF_ADDR_W'(MAX_BURST_LEN+1))
                           ? 8'(MAX_BURST_LEN)
                           : beats_remaining[7:0] - 8'd1;

    assign cap_boundary  = (beats_to_boundary >= 10'(MAX_BURST_LEN+1))
                           ? 8'(MAX_BURST_LEN)
                           : beats_to_boundary[7:0] - 8'd1;

    assign burst_len_next = (cap_remaining < cap_boundary)
                            ? cap_remaining
                            : cap_boundary;

    // =====================================================================
    // AXI output signals
    //   data_reg holds the current beat. The BRAM is always being read
    //   one address ahead via rd_ptr, so on each wready we can capture
    //   the next beat into data_reg without bubbles.
    // =====================================================================
    assign m_axi_awvalid = (state == S_AW_SEND);
    assign m_axi_awaddr  = current_addr;
    assign m_axi_awlen   = burst_len_reg;

    assign m_axi_wvalid  = (state == S_W_BEAT);
    assign m_axi_wdata   = data_reg;
    assign m_axi_wlast   = (state == S_W_BEAT) && (beat_count == burst_len_reg);

    assign m_axi_bready  = (state == S_B_RESP);

    // =====================================================================
    // Buffer read address
    // =====================================================================
    assign buf_rd_addr = rd_ptr;
    assign buf_rd_advance = ((state == S_AW_SEND) && m_axi_awready) ||
                            (state == S_PF) ||
                            ((state == S_W_BEAT) && m_axi_wready && (beat_count != burst_len_reg));
    assign buf_rd_rewind  = (state == S_W_BEAT) && m_axi_wready && (beat_count == burst_len_reg);

    // =====================================================================
    // FSM + Datapath
    // =====================================================================
    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            state          <= S_IDLE;
            current_addr   <= '0;
            rd_ptr         <= '0;
            beats_total    <= '0;
            beats_done     <= '0;
            burst_len_reg  <= '0;
            beat_count     <= '0;
            data_reg       <= '0;
            done           <= 1'b0;
            busy           <= 1'b0;
            err_bresp      <= 2'b00;
            skid_data  <= '0;
            skid_valid <= 1'b0;
        end else begin
            done <= 1'b0;

            case (state)

                S_IDLE: begin
                    busy <= 1'b0;
                    if (start) begin
                        current_addr <= dst_addr;
                        rd_ptr       <= '0;
                        beats_total  <= num_beats;
                        beats_done   <= '0;
                        busy         <= 1'b1;
                        err_bresp    <= 2'b00;
                        skid_valid <= 1'b0;
                        state        <= S_CALC;
                    end
                end

                S_CALC: begin
                    if (beats_total == '0) begin
                        state <= S_DONE;
                    end else begin
                        burst_len_reg <= burst_len_next;
                        beat_count    <= '0;
                        state         <= S_AW_SEND;
                    end
                end

                S_AW_SEND: begin
                    if (m_axi_awready) begin
                        // BRAM at this posedge samples rd_ptr=base (current),
                        // so next cycle (S_PF) buf_rd_data = BRAM[base].
                        // Bump rd_ptr now so during S_PF BRAM samples base+1
                        // and produces BRAM[base+1] for the first S_W_BEAT.
                        rd_ptr <= rd_ptr + 1'b1;
                        state  <= S_PF;
                    end
                end

                // Capture beat 0 into data_reg. BRAM is now fetching beat 1
                // (rd_ptr was bumped in S_AW_SEND). Bump rd_ptr again so
                // S_W_BEAT's BRAM fetch is for beat 2.
                S_PF: begin
                    data_reg <= buf_rd_data;
                    rd_ptr   <= rd_ptr + 1'b1;
                    state    <= S_W_BEAT;
                end

                // Steady state: 1 beat / cycle while wready stays high.
                // On wready: drive data_reg out, capture next beat from
                // BRAM (already prefetched), advance rd_ptr.
                S_W_BEAT: begin
                    if (m_axi_wready) begin
                        // Beat accepted
                        beats_done   <= beats_done + 1'b1;
                        beat_count   <= beat_count + 1'b1;
                        current_addr <= current_addr + AXI_ADDR_W'(BYTES_PER_BEAT);
                
                        if (beat_count == burst_len_reg) begin
                            // Last beat of burst - go to B_RESP.
                            // rd_ptr is over-prefetched by 1; rewind. Discard skid if any.
                            rd_ptr     <= rd_ptr - 1'b1;
                            skid_valid <= 1'b0;
                            state      <= S_B_RESP;
                        end else begin
                            // Shift next beat into data_reg.
                            // Prefer skid (captured during stall); else take live BRAM output.
                            if (skid_valid) begin
                                data_reg   <= skid_data;
                                skid_valid <= 1'b0;
                                rd_ptr     <= rd_ptr + 1'b1;
                            end else begin
                                data_reg <= buf_rd_data;
                                rd_ptr   <= rd_ptr + 1'b1;
                            end
                        end
                    end else begin
                        // Stall: wready=0. Capture the live BRAM output into skid the
                        // first cycle we see the stall, then freeze rd_ptr so BRAM does
                        // not race ahead and overwrite useful data.
                        if (!skid_valid) begin
                            skid_data  <= buf_rd_data;
                            skid_valid <= 1'b1;
                            // rd_ptr held - BRAM keeps producing the same beat which we
                            // already have in skid; harmless.
                        end
                        // else: skid full, just hold.
                    end
                end

                S_B_RESP: begin
                    if (m_axi_bvalid) begin
                        if (m_axi_bresp != 2'b00 && err_bresp == 2'b00)
                            err_bresp <= m_axi_bresp;

                        // Abort on error: don't issue more bursts if
                        // this one failed (address fault, slave error).
                        if (beats_done >= beats_total || m_axi_bresp != 2'b00) begin
                            state <= S_DONE;
                        end else begin
                            // rd_ptr already points at first beat of next
                            // burst (over-prefetch was suppressed above).
                            state <= S_CALC;
                        end
                    end
                end

                S_DONE: begin
                    done  <= 1'b1;
                    busy  <= 1'b0;
                    state <= S_IDLE;
                end

            endcase
        end
    end

endmodule
