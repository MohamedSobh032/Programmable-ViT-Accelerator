// ============================================================================
// Memory Read Unit
// ============================================================================
// Reads data from DRAM and writes it into a BRAM buffer.
// ============================================================================

module memory_read_unit #(
    parameter int AXI_DATA_W = 128,
    parameter int AXI_ADDR_W = 32,
    parameter int BUF_ADDR_W = 16,
    parameter int MAX_BURST_LEN = 255 // AXI4: 255, AXI3: 15 = 256 beats, 16 beats
) (
    input  logic                        clk,
    input  logic                        rst_n,
    input  logic                        soft_reset,

    //  Control Interface 
    input  logic                        start,          // pulse to begin
    input  logic [AXI_ADDR_W-1:0]       src_addr,       // DRAM byte address
    input  logic [BUF_ADDR_W-1:0]       num_beats,      // total 128-bit beats
    output logic                        done,
    output logic                        busy,

    //  AXI4 Read Master - Address Channel 
    output logic [AXI_ADDR_W-1:0]       m_axi_araddr,
    output logic [7:0]                  m_axi_arlen,    // burst length - 1
    output logic [2:0]                  m_axi_arsize,   // bytes per beat (log2)
    output logic [1:0]                  m_axi_arburst,  // burst type
    output logic                        m_axi_arvalid,
    input  logic                        m_axi_arready,

    //  AXI4 Read Master - Data Channel 
    input  logic [AXI_DATA_W-1:0]       m_axi_rdata,
    input  logic [1:0]                  m_axi_rresp,
    input  logic                        m_axi_rvalid,
    input  logic                        m_axi_rlast,
    output logic                        m_axi_rready,

    //  Buffer Write Port 
    output logic                        buf_wr_en,
    output logic [BUF_ADDR_W-1:0]       buf_wr_addr,
    output logic [AXI_DATA_W-1:0]       buf_wr_data,

    //  Error status (sticky; cleared by rst_n or new start) 
    output logic [1:0]                  err_rresp
);

    // Constants
    localparam int BYTES_PER_BEAT = AXI_DATA_W / 8;

    // AXI4 burst type: INCR
    assign m_axi_arsize  = $clog2(BYTES_PER_BEAT);    // 3'b100 = 16 bytes
    assign m_axi_arburst = 2'b01;                     // INCR

    // FSM
    typedef enum logic [2:0] {
        S_IDLE,
        S_CALC,
        S_AR_SEND,
        S_R_RECV,
        S_DONE
    } state_t;

    state_t state;

    // Registers
    logic [AXI_ADDR_W-1:0]  current_addr;    // DRAM address for next burst
    logic [BUF_ADDR_W-1:0]  beat_counter;    // beat index
    logic [BUF_ADDR_W-1:0]  beats_total;     // total beats to transfer
    logic [BUF_ADDR_W-1:0]  beats_done;      // beats transferred so far
    logic [7:0]             burst_len_reg;   // current burst length - 1

    // =====================================================================
    // Burst length calculation
    //   Four constraints (AXI4 spec + this DMA):
    //     1. ARLEN field is 8 bits  --> max 256 beats per burst.
    //     2. Cannot exceed beats_remaining.
    //     3. Burst MUST NOT cross a 4KB address boundary.
    //     4. Cannot exceed MAX_BURST_LEN (configurable by parameter, up to AXI4 max of 256).
    //  
    //   burst_len_next = min(255, beats_remaining-1, boundary_beats-1, MAX_BURST_LEN).
    // =====================================================================
    localparam int BOUNDARY_BYTES = 4096;
    localparam int BOUNDARY_BEATS_MAX = BOUNDARY_BYTES / BYTES_PER_BEAT;  // 256

    logic [BUF_ADDR_W-1:0] beats_remaining;
    logic [9:0]            beats_to_boundary;  // 0..256
    logic [7:0]            cap_remaining;
    logic [7:0]            cap_boundary;
    logic [7:0]            burst_len_next;

    assign beats_remaining = beats_total - beats_done;

    // Bytes left in the current 4KB page, divided by BYTES_PER_BEAT
    assign beats_to_boundary = 10'(BOUNDARY_BEATS_MAX) -
                               10'(current_addr[11:$clog2(BYTES_PER_BEAT)]);

    // Cap by MAX_BURST_LEN+1 beats AND beats_remaining
    assign cap_remaining = (beats_remaining >= BUF_ADDR_W'(MAX_BURST_LEN+1))
                           ? 8'(MAX_BURST_LEN)
                           : beats_remaining[7:0] - 8'd1;

    // Cap by 4KB boundary (boundary_beats may be 1..256), then by MAX_BURST_LEN+1
    assign cap_boundary  = (beats_to_boundary >= 10'(MAX_BURST_LEN+1))
                           ? 8'(MAX_BURST_LEN)
                           : beats_to_boundary[7:0] - 8'd1;

    assign burst_len_next = (cap_remaining < cap_boundary)
                            ? cap_remaining
                            : cap_boundary;

    // Buffer write - direct passthrough from AXI data channel
    assign buf_wr_data = m_axi_rdata;
    assign buf_wr_en   = (state == S_R_RECV) && m_axi_rvalid;

    // AXI handshake signals
    assign m_axi_arvalid = (state == S_AR_SEND);
    assign m_axi_rready  = (state == S_R_RECV);

    // AXI address channel outputs
    assign m_axi_araddr  = current_addr;
    assign m_axi_arlen   = burst_len_reg;

    // FSM + Datapath
    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            state         <= S_IDLE;
            current_addr  <= '0;
            beat_counter  <= '0;
            beats_total   <= '0;
            beats_done    <= '0;
            burst_len_reg <= '0;
            done          <= 1'b0;
            busy          <= 1'b0;
            err_rresp     <= 2'b00;
        end else begin
            done <= 1'b0;  // default: done is a pulse

            case (state)

                // IDLE: Wait for start command
                S_IDLE: begin
                    busy <= 1'b0;
                    if (start) begin
                        current_addr  <= src_addr;
                        beat_counter  <= '0;
                        beats_total   <= num_beats;
                        beats_done    <= '0;
                        busy          <= 1'b1;
                        err_rresp     <= 2'b00;  // clear sticky error on new transfer
                        state         <= S_CALC;
                    end
                end

                // CALC: Compute burst length for next burst
                S_CALC: begin
                    if (beats_total == '0) begin
                        state <= S_DONE;
                    end else begin
                        burst_len_reg <= burst_len_next;
                        state         <= S_AR_SEND;
                    end
                end
 
                // AR_SEND: Issue AXI read address
                S_AR_SEND: begin
                    if (m_axi_arready) begin
                        state <= S_R_RECV;
                    end
                end

                // R_RECV: Receive data beats, write to buffer
                S_R_RECV: begin
                    if (m_axi_rvalid) begin
                        // Write this beat to buffer
                        beat_counter <= beat_counter + 1'b1;
                        beats_done   <= beats_done + 1'b1;

                        // Advance DRAM address for next burst
                        current_addr <= current_addr + AXI_ADDR_W'(BYTES_PER_BEAT);

                        // Latch first non-OKAY response (sticky until next start)
                        if (m_axi_rresp != 2'b00 && err_rresp == 2'b00)
                            err_rresp <= m_axi_rresp;

                        // Check if this burst is finished
                        if (m_axi_rlast) begin
                            // Abort on error: finish this burst but don't issue another
                            if (beats_done + 1'b1 >= beats_total
                                || m_axi_rresp != 2'b00
                                || err_rresp   != 2'b00) begin
                                // All beats transferred, or error - stop
                                state <= S_DONE;
                            end else begin
                                // More bursts needed
                                state <= S_CALC;
                            end
                        end
                    end
                end

                // DONE: Pulse done, return to idle
                S_DONE: begin
                    done  <= 1'b1;
                    busy  <= 1'b0;
                    state <= S_IDLE;
                end

            endcase
        end
    end

    // Buffer write address is the registered value
    assign buf_wr_addr = beat_counter;

endmodule
