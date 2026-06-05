// ============================================================================
// Memory Write Unit
// ============================================================================
// Reads data from an on-chip BRAM buffer and writes it to DRAM.
// ============================================================================

module memory_write_unit #(
    parameter int AXI_DATA_W = 128,
    parameter int AXI_ADDR_W = 32,
    parameter int BUF_ADDR_W = 16,
    parameter int MAX_BURST_LEN = 255 // AXI4: 255, AXI3: 15 = 256 beats, 16 beats
) (
    input  logic                        clk,
    input  logic                        rst_n,
    input  logic                        soft_reset,

    //  Control Interface 
    input  logic                        start,
    input  logic [AXI_ADDR_W-1:0]       dst_addr,
    input  logic [BUF_ADDR_W-1:0]       num_beats,

    output logic                        done,
    output logic                        busy,

    //  AXI4 Write Master - Address Channel 
    output logic [AXI_ADDR_W-1:0]       m_axi_awaddr,
    output logic [7:0]                  m_axi_awlen,
    output logic [2:0]                  m_axi_awsize,
    output logic [1:0]                  m_axi_awburst,
    output logic                        m_axi_awvalid,
    input  logic                        m_axi_awready,

    //  AXI4 Write Master - Data Channel 
    output logic [AXI_DATA_W-1:0]       m_axi_wdata,
    output logic [AXI_DATA_W/8-1:0]     m_axi_wstrb,
    output logic                        m_axi_wvalid,
    output logic                        m_axi_wlast,
    input  logic                        m_axi_wready,

    //  AXI4 Write Master - Response Channel 
    input  logic [1:0]                  m_axi_bresp,
    input  logic                        m_axi_bvalid,
    output logic                        m_axi_bready,

    //  Buffer Read Port 
    output logic [BUF_ADDR_W-1:0]       buf_rd_addr,
    output logic                        buf_rd_advance,
    output logic                        buf_rd_rewind,
    input  logic [AXI_DATA_W-1:0]       buf_rd_data,

    //  Error status (sticky; cleared by rst_n or new start) 
    output logic [1:0]                  err_bresp
);

    // Constants
    localparam int BYTES_PER_BEAT = AXI_DATA_W / 8;  // 16

    assign m_axi_awsize  = $clog2(BYTES_PER_BEAT);
    assign m_axi_awburst = 2'b01;  // INCR
    assign m_axi_wstrb   = '1;

    // FSM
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

    // Registers
    //   rd_ptr   : address of the NEXT BRAM word to read (one ahead).
    //   data_reg : holds the current beat being driven on AXI W.
    logic [AXI_ADDR_W-1:0]  current_addr;
    logic [BUF_ADDR_W-1:0]  rd_ptr;
    logic [BUF_ADDR_W-1:0]  beats_total;
    logic [BUF_ADDR_W-1:0]  beats_done;
    logic [7:0]             burst_len_reg;
    logic [7:0]             beat_count;
    logic [AXI_DATA_W-1:0]  data_reg;
    logic [AXI_DATA_W-1:0]  skid_data;
    logic                   skid_valid;

    // Burst length calculation <- Same as MRU's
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

    // Buffer read address
    assign buf_rd_addr = rd_ptr;
    assign buf_rd_advance = ((state == S_AW_SEND) && m_axi_awready) ||
                            (state == S_PF) ||
                            ((state == S_W_BEAT) && m_axi_wready && (beat_count != burst_len_reg));
    assign buf_rd_rewind  = (state == S_W_BEAT) && m_axi_wready && (beat_count == burst_len_reg);

    // FSM + Datapath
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
                        // BRAM at this posedge samples rd_ptr=base (current)
                        // next cycle (S_PF): buf_rd_data = BRAM[base]
                        // Bump rd_ptr now so during S_PF BRAM samples base+1
                        // and produces BRAM[base+1] for the first S_W_BEAT
                        rd_ptr <= rd_ptr + 1'b1;
                        state  <= S_PF;
                    end
                end

                // Capture beat 0 into data_reg. BRAM is now fetching beat 1
                // (rd_ptr was bumped in S_AW_SEND)
                // Bump rd_ptr again so S_W_BEAT's BRAM fetch is for beat 2
                S_PF: begin
                    data_reg <= buf_rd_data;
                    rd_ptr   <= rd_ptr + 1'b1;
                    state    <= S_W_BEAT;
                end

                // Steady state: 1 beat / cycle while wready stays high
                // On wready: drive data_reg out, capture next beat from BRAM, advance rd_ptr.
                S_W_BEAT: begin
                    if (m_axi_wready) begin
                        // Beat accepted
                        beats_done   <= beats_done + 1'b1;
                        beat_count   <= beat_count + 1'b1;
                        current_addr <= current_addr + AXI_ADDR_W'(BYTES_PER_BEAT);
                
                        if (beat_count == burst_len_reg) begin
                            // Last beat of burst - go to B_RESP
                            // rd_ptr is over-prefetched by 1, subtract
                            // Discard skid if exists
                            rd_ptr     <= rd_ptr - 1'b1;
                            skid_valid <= 1'b0;
                            state      <= S_B_RESP;
                        end else begin
                            // Shift next beat into data_reg
                            // Take skid first (means wready stalled), take live BRAM output otherwise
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
                        // wready = 0, capture the live BRAM output into skid the first cycle we see the stall
                        if (!skid_valid) begin
                            skid_data  <= buf_rd_data;
                            skid_valid <= 1'b1;
                            // freeze rd_ptr so BRAM does not advance; we will re-read this beat when wready returns
                        end
                        // else: skid full, wait for wready
                    end
                end

                S_B_RESP: begin
                    if (m_axi_bvalid) begin
                        if (m_axi_bresp != 2'b00 && err_bresp == 2'b00)
                            err_bresp <= m_axi_bresp;

                        // Abort on error: don't issue more bursts
                        if (beats_done >= beats_total || m_axi_bresp != 2'b00) begin
                            state <= S_DONE;
                        end else begin
                            // rd_ptr already points at first beat of next burst (over-prefetch was suppressed above)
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
