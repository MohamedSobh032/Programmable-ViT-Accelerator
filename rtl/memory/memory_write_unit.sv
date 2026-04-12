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
    parameter int BUF_ADDR_W = 16
) (
    input  logic                        clk,
    input  logic                        rst_n,

    // ── Control Interface ──
    input  logic                        start,
    input  logic [AXI_ADDR_W-1:0]       dst_addr,
    input  logic [BUF_ADDR_W-1:0]       num_beats,
    input  logic [BUF_ADDR_W-1:0]       buf_base_addr,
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
    input  logic [AXI_DATA_W-1:0]       buf_rd_data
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
    // =====================================================================
    typedef enum logic [3:0] {
        S_IDLE,
        S_CALC,
        S_AW_SEND,
        S_PF_ADDR,      // Present address to BRAM, wait for read
        S_PF_CAPTURE,   // BRAM data arrived, capture it
        S_W_BEAT,       // Send one data beat on AXI
        S_B_RESP,
        S_DONE
    } state_t;

    state_t state;

    // =====================================================================
    // Registers
    // =====================================================================
    logic [AXI_ADDR_W-1:0]  current_addr;
    logic [BUF_ADDR_W-1:0]  rd_ptr;
    logic [BUF_ADDR_W-1:0]  beats_total;
    logic [BUF_ADDR_W-1:0]  beats_done;
    logic [7:0]             burst_len_reg;
    logic [7:0]             beat_count;
    logic [AXI_DATA_W-1:0]  data_reg;

    // =====================================================================
    // Burst length calculation
    // =====================================================================
    logic [BUF_ADDR_W-1:0] beats_remaining;
    logic [7:0]            burst_len_next;

    assign beats_remaining = beats_total - beats_done;
    assign burst_len_next  = (beats_remaining >= BUF_ADDR_W'(256))
                             ? 8'd255
                             : beats_remaining[7:0] - 8'd1;

    // =====================================================================
    // AXI output signals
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

    // =====================================================================
    // FSM + Datapath
    // =====================================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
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
        end else begin
            done <= 1'b0;

            case (state)

                S_IDLE: begin
                    busy <= 1'b0;
                    if (start) begin
                        current_addr <= dst_addr;
                        rd_ptr       <= buf_base_addr;
                        beats_total  <= num_beats;
                        beats_done   <= '0;
                        busy         <= 1'b1;
                        state        <= S_CALC;
                    end
                end

                S_CALC: begin
                    burst_len_reg <= burst_len_next;
                    beat_count    <= '0;
                    state         <= S_AW_SEND;
                end

                S_AW_SEND: begin
                    if (m_axi_awready) begin
                        state <= S_PF_ADDR;
                    end
                end

                // BRAM reads buf_rd_addr = rd_ptr at this clock edge.
                // Data will be available next cycle.
                S_PF_ADDR: begin
                    state <= S_PF_CAPTURE;
                end

                // BRAM data has arrived. Capture it into data_reg.
                S_PF_CAPTURE: begin
                    data_reg <= buf_rd_data;
                    state    <= S_W_BEAT;
                end

                // Send captured data on AXI W channel.
                S_W_BEAT: begin
                    if (m_axi_wready) begin
                        beats_done   <= beats_done + 1'b1;
                        beat_count   <= beat_count + 1'b1;
                        current_addr <= current_addr + AXI_ADDR_W'(BYTES_PER_BEAT);

                        if (beat_count == burst_len_reg) begin
                            // Last beat of this burst
                            state <= S_B_RESP;
                        end else begin
                            // More beats — advance pointer, prefetch next
                            rd_ptr <= rd_ptr + 1'b1;
                            state  <= S_PF_ADDR;
                        end
                    end
                end

                S_B_RESP: begin
                    if (m_axi_bvalid) begin
                        if (beats_done >= beats_total) begin
                            state <= S_DONE;
                        end else begin
                            rd_ptr <= rd_ptr + 1'b1;
                            state  <= S_CALC;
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
