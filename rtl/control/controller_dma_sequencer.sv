// Dedicated DMA sequencer for controller-managed transfers.
// Handles FMIB, WT, BIAS, LN-parameter, and final writeback load ordering.
module controller_dma_sequencer (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        phase_change,
    input  logic [3:0]  state,
    input  logic [3:0]  next_state,
    input  logic        xfer_done,
    input  logic        xfer_busy,
    output logic        xfer_start,
    output logic [2:0]  xfer_type,
    output logic        mem_load_done,
    output logic        wt_load_done,
    output logic        ln_load_done,
    output logic        fmib_load_done,
    output logic        writeback_done,
    output logic [3:0]  mem_state_dbg,
    output logic [3:0]  mem_target_phase_out
);

    import controller_core_pkg::*;

    localparam logic [3:0] MEM_IDLE       = 4'd0;
    localparam logic [3:0] MEM_FMIB_ISSUE = 4'd1;
    localparam logic [3:0] MEM_FMIB_WAIT  = 4'd2;
    localparam logic [3:0] MEM_WT_ISSUE   = 4'd3;
    localparam logic [3:0] MEM_WT_WAIT    = 4'd4;
    localparam logic [3:0] MEM_BIAS_ISSUE = 4'd5;
    localparam logic [3:0] MEM_BIAS_WAIT  = 4'd6;
    localparam logic [3:0] MEM_LN_ISSUE   = 4'd7;
    localparam logic [3:0] MEM_LN_WAIT    = 4'd8;
    localparam logic [3:0] MEM_WB_ISSUE   = 4'd9;
    localparam logic [3:0] MEM_WB_WAIT    = 4'd10;
    localparam logic [3:0] MEM_DONE       = 4'd11;

    logic [3:0] mem_state;
    logic [3:0] mem_next_state;
    logic [3:0] mem_target_phase;
    logic       mem_load_req;
    logic       sel_has_bias;

    function automatic logic [3:0] first_mem_state(input logic [3:0] requested_phase);
        if (needs_fmib_load(requested_phase)) begin
            first_mem_state = MEM_FMIB_ISSUE;
        end else if (needs_writeback(requested_phase)) begin
            first_mem_state = MEM_WB_ISSUE;
        end else if (needs_ln_load(requested_phase)) begin
            first_mem_state = MEM_LN_ISSUE;
        end else begin
            first_mem_state = MEM_WT_ISSUE;
        end
    endfunction

    assign mem_load_req        = phase_change
                              && (needs_fmib_load(next_state)
                               || needs_wt_load(next_state)
                               || needs_ln_load(next_state)
                               || needs_writeback(next_state));
    assign mem_load_done       = (mem_state == MEM_DONE);
    assign wt_load_done        = mem_load_done && needs_wt_load(mem_target_phase);
    assign ln_load_done        = mem_load_done && is_ln_dma_phase(mem_target_phase);
    assign fmib_load_done      = mem_load_done && needs_fmib_load(mem_target_phase);
    assign writeback_done      = mem_load_done && needs_writeback(mem_target_phase);
    assign mem_state_dbg       = mem_state;
    assign mem_target_phase_out = mem_target_phase;
    assign sel_has_bias        = needs_bias_load(mem_target_phase);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mem_target_phase <= P_IDLE;
        end else if (mem_load_req) begin
            if (needs_ln_load(next_state)) begin
                // Reuse P_NORM2 to preserve the existing LN2 address select.
                mem_target_phase <= (state == P_PROJ) ? P_NORM2 : P_NORM1;
            end else begin
                mem_target_phase <= next_state;
            end
        end
    end

    always_comb begin
        mem_next_state = mem_state;

        unique case (mem_state)
            MEM_IDLE : begin
                if (mem_load_req) begin
                    mem_next_state = first_mem_state(next_state);
                end
            end
            MEM_FMIB_ISSUE : begin
                if (!xfer_busy) begin
                    mem_next_state = MEM_FMIB_WAIT;
                end
            end
            MEM_FMIB_WAIT : begin
                if (xfer_done) begin
                    mem_next_state = MEM_DONE;
                end
            end
            MEM_WT_ISSUE : begin
                if (!xfer_busy) begin
                    mem_next_state = MEM_WT_WAIT;
                end
            end
            MEM_WT_WAIT : begin
                if (xfer_done) begin
                    mem_next_state = sel_has_bias ? MEM_BIAS_ISSUE : MEM_DONE;
                end
            end
            MEM_BIAS_ISSUE : begin
                if (!xfer_busy) begin
                    mem_next_state = MEM_BIAS_WAIT;
                end
            end
            MEM_BIAS_WAIT : begin
                if (xfer_done) begin
                    mem_next_state = MEM_DONE;
                end
            end
            MEM_LN_ISSUE : begin
                if (!xfer_busy) begin
                    mem_next_state = MEM_LN_WAIT;
                end
            end
            MEM_LN_WAIT : begin
                if (xfer_done) begin
                    mem_next_state = MEM_DONE;
                end
            end
            MEM_WB_ISSUE : begin
                if (!xfer_busy) begin
                    mem_next_state = MEM_WB_WAIT;
                end
            end
            MEM_WB_WAIT : begin
                if (xfer_done) begin
                    mem_next_state = MEM_DONE;
                end
            end
            MEM_DONE : begin
                if (mem_load_req) begin
                    mem_next_state = first_mem_state(next_state);
                end else begin
                    mem_next_state = MEM_IDLE;
                end
            end
            default : begin
                mem_next_state = MEM_IDLE;
            end
        endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mem_state <= MEM_IDLE;
        end else begin
            mem_state <= mem_next_state;
        end
    end

    always_comb begin
        xfer_start = 1'b0;
        xfer_type  = XFER_FMIB;

        unique case (mem_state)
            MEM_FMIB_ISSUE : begin
                xfer_start = !xfer_busy;
                xfer_type  = XFER_FMIB;
            end
            MEM_WT_ISSUE : begin
                xfer_start = !xfer_busy;
                xfer_type  = XFER_WT;
            end
            MEM_BIAS_ISSUE : begin
                xfer_start = !xfer_busy;
                xfer_type  = XFER_BIAS;
            end
            MEM_LN_ISSUE : begin
                xfer_start = !xfer_busy;
                xfer_type  = XFER_LN_PARAMS;
            end
            MEM_WB_ISSUE : begin
                xfer_start = !xfer_busy;
                xfer_type  = XFER_WRITEBACK;
            end
            default : begin
            end
        endcase
    end

endmodule