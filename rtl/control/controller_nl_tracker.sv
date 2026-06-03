// =============================================================================
// controller_nl_tracker
// =============================================================================
// Non-linear block beat-position tracker.  Generates (nl_in_row, nl_in_col)
// and (nl_out_row, nl_out_col) in element units, and the done flags that
// signal the phase FSM when all input / output beats have been consumed.
//
// Two independent counters advance under different conditions:
//   In-counter  (nl_in_row/col):  increments on ctrl_nl_valid
//                                 (NL input data presented each cycle)
//   Out-counter (nl_out_row/col): increments on nl_out_valid
//                                 (NL output data written to AB each cycle)
//
// Row vs column advance:
//   Tile counters wrap at last_tile and increment row on wrap.
//   The AG-exposed column = tile_index << SA_DIM_SHIFT (element units).
//
// Per-phase profiles (last_tile_for_phase):
//   Most SA phases:  last_tile = (C - 1) >> SA_DIM_SHIFT  (C channels)
//   P_NORM1 (LN):   last_tile = cfg_ln_num_chunks - 1 (chunk-counted)
//   P_S (softmax):  last_tile = SM_VECTOR_DIM >> SA_DIM_SHIFT
//   P_V:            last_tile = head_dim >> SA_DIM_SHIFT
//   P_WRITEBACK:    never wraps (NEVER_WRAP_TILE sentinel)
//
// nl_tracker_phase_clear resets both counters on phase exit for phases
// whose NL beat sequence restarts at phase entry.
//
// Upstream: controller_phase_fsm (phase_clear), phase_decode (ctrl_nl_valid)
// Downstream: agu_core (nl_in/out row/col), controller_phase_context (nl_in_done)
// =============================================================================
(* keep_hierarchy = "soft" *) module controller_nl_tracker #(
    parameter int DIM_WIDTH      = 16,
    parameter int SA_DIM         = 16,
    parameter int LN_CHUNK_CNT_W = 8,
    parameter int SM_VECTOR_DIM  = 49
) (
    input  logic                          clk,
    input  logic                          rst_n,
    input  logic                          soft_reset,
    input  logic [3:0]                    next_phase_id,
    input  logic                          nl_tracker_phase_clear,
    input  logic [DIM_WIDTH-1:0]          cfg_M,
    input  logic [DIM_WIDTH-1:0]          cfg_C,
    input  logic [DIM_WIDTH-1:0]          cfg_C_mlp,
    input  logic [DIM_WIDTH-1:0]          cfg_head_dim_eff,
    input  logic [LN_CHUNK_CNT_W-1:0]     cfg_ln_num_chunks,
    input  logic                          ctrl_nl_valid,
    input  logic                          nl_out_valid,
    output logic                          nl_in_done,
    output logic                          nl_out_done,
    output logic [DIM_WIDTH-1:0]          nl_in_row,
    output logic [DIM_WIDTH-1:0]          nl_in_col,
    output logic [DIM_WIDTH-1:0]          nl_out_row,
    output logic [DIM_WIDTH-1:0]          nl_out_col
);

    import controller_core_pkg::*;

    localparam int SA_DIM_SHIFT = $clog2(SA_DIM);
    localparam logic [DIM_WIDTH-1:0] SM_STREAM_LAST_TILE = DIM_WIDTH'((SM_VECTOR_DIM > 0) ? ((SM_VECTOR_DIM - 1) >> SA_DIM_SHIFT) : 0);
    localparam logic [DIM_WIDTH-1:0] NEVER_WRAP_TILE     = {DIM_WIDTH{1'b1}};

    function automatic logic [DIM_WIDTH-1:0] last_tile_from_width(input logic [DIM_WIDTH-1:0] width);
        if (width == '0) begin
            last_tile_from_width = '0;
        end else begin
            last_tile_from_width = (width - DIM_WIDTH'(1)) >> SA_DIM_SHIFT;
        end
    endfunction

    function automatic logic [DIM_WIDTH-1:0] last_tile_from_chunk_count(input logic [LN_CHUNK_CNT_W-1:0] chunk_count);
        if (chunk_count == '0) begin
            last_tile_from_chunk_count = '0;
        end else begin
            last_tile_from_chunk_count = DIM_WIDTH'(chunk_count) - DIM_WIDTH'(1);
        end
    endfunction

    function automatic logic [DIM_WIDTH-1:0] tile_to_col(input logic [DIM_WIDTH-1:0] tile);
        tile_to_col = tile << SA_DIM_SHIFT;
    endfunction

    // Most phases either stream the natural matrix width or never wrap tiles at
    // all. Only softmax, LN, and V override that common profile.
    function automatic logic [DIM_WIDTH-1:0] profile_last_tile_for_phase(
        input logic [3:0]                phase,
        input logic                      row_first,
        input logic [DIM_WIDTH-1:0]      stream_last_tile,
        input logic [DIM_WIDTH-1:0]      ln_last_tile,
        input logic [DIM_WIDTH-1:0]      head_last_tile
    );
        profile_last_tile_for_phase = row_first ? stream_last_tile : NEVER_WRAP_TILE;

        unique case (phase)
            P_S     : profile_last_tile_for_phase = SM_STREAM_LAST_TILE;
            P_NORM1 : profile_last_tile_for_phase = ln_last_tile;
            P_V     : profile_last_tile_for_phase = head_last_tile;
            default : begin
            end
        endcase
    endfunction

    logic [DIM_WIDTH-1:0]      nl_in_row_q;
    logic [DIM_WIDTH-1:0]      nl_in_tile_q;
    logic                      nl_in_done_q;
    logic [DIM_WIDTH-1:0]      nl_out_row_q;
    logic [DIM_WIDTH-1:0]      nl_out_tile_q;
    logic                      nl_out_done_q;
    logic                      nl_in_beat;
    logic                      nl_out_beat;
    logic                      profile_nl_in_row_first_q;
    logic                      profile_nl_out_row_first_q;
    logic                      profile_nl_out_count_enable_q;
    logic [DIM_WIDTH-1:0]      profile_m_last_row_q;
    logic [DIM_WIDTH-1:0]      profile_nl_in_last_tile_q;
    logic [DIM_WIDTH-1:0]      profile_nl_out_last_tile_q;
    logic                      profile_nl_in_row_first_d;
    logic                      profile_nl_out_row_first_d;
    logic                      profile_nl_out_count_enable_d;
    logic [DIM_WIDTH-1:0]      profile_m_last_row_d;
    logic [DIM_WIDTH-1:0]      profile_nl_in_last_tile_d;
    logic [DIM_WIDTH-1:0]      profile_nl_out_last_tile_d;
    logic [DIM_WIDTH-1:0]      cfg_c_last_tile;
    logic [DIM_WIDTH-1:0]      cfg_c_mlp_last_tile;
    logic [DIM_WIDTH-1:0]      cfg_head_last_tile;
    logic [DIM_WIDTH-1:0]      cfg_ln_last_tile;
    logic [DIM_WIDTH-1:0]      phase_stream_last_tile;
    (* max_fanout = 32 *) logic profile_phase_load;
    (* max_fanout = 32 *) logic nl_in_phase_clear;
    (* max_fanout = 32 *) logic nl_out_phase_clear;

    assign cfg_c_last_tile     = last_tile_from_width(cfg_C);
    assign cfg_c_mlp_last_tile = last_tile_from_width(cfg_C_mlp);
    assign cfg_head_last_tile  = last_tile_from_width(cfg_head_dim_eff);
    assign cfg_ln_last_tile    = last_tile_from_chunk_count(cfg_ln_num_chunks);
    assign profile_phase_load  = nl_tracker_phase_clear;
    assign nl_in_phase_clear   = nl_tracker_phase_clear;
    assign nl_out_phase_clear  = nl_tracker_phase_clear;

    always_comb begin
        unique case (next_phase_id)
            P_MLP_GEMM1 : phase_stream_last_tile = cfg_c_mlp_last_tile;
            P_V         : phase_stream_last_tile = cfg_head_last_tile;
            default     : phase_stream_last_tile = cfg_c_last_tile;
        endcase
    end

    always_comb begin
        profile_m_last_row_d        = (cfg_M != '0) ? (cfg_M - DIM_WIDTH'(1)) : '0;
        profile_nl_in_row_first_d   = is_sa_direct_nl_phase(next_phase_id);
        profile_nl_out_row_first_d  = is_sa_direct_nl_phase(next_phase_id);
        profile_nl_out_count_enable_d = uses_nl_counters(next_phase_id) || (next_phase_id == P_S);

        profile_nl_in_last_tile_d  = profile_last_tile_for_phase(next_phase_id, profile_nl_in_row_first_d, phase_stream_last_tile,
                                                                  cfg_ln_last_tile, cfg_head_last_tile);
        profile_nl_out_last_tile_d = profile_last_tile_for_phase(next_phase_id, profile_nl_out_row_first_d, phase_stream_last_tile,
                                                                  cfg_ln_last_tile, cfg_head_last_tile);
    end

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            profile_m_last_row_q          <= '0;
            profile_nl_in_row_first_q     <= 1'b0;
            profile_nl_out_row_first_q    <= 1'b0;
            profile_nl_out_count_enable_q <= 1'b0;
            profile_nl_in_last_tile_q     <= '0;
            profile_nl_out_last_tile_q    <= '0;
        end else if (profile_phase_load) begin
            profile_m_last_row_q          <= profile_m_last_row_d;
            profile_nl_in_row_first_q     <= profile_nl_in_row_first_d;
            profile_nl_out_row_first_q    <= profile_nl_out_row_first_d;
            profile_nl_out_count_enable_q <= profile_nl_out_count_enable_d;
            profile_nl_in_last_tile_q     <= profile_nl_in_last_tile_d;
            profile_nl_out_last_tile_q    <= profile_nl_out_last_tile_d;
        end
    end

    assign nl_in_beat            = ctrl_nl_valid;
    assign nl_out_beat           = nl_out_valid && profile_nl_out_count_enable_q;
    assign nl_in_done            = nl_in_done_q;
    assign nl_out_done           = nl_out_done_q;
    assign nl_in_row             = nl_in_row_q;
    assign nl_in_col             = tile_to_col(nl_in_tile_q);
    assign nl_out_row            = nl_out_row_q;
    assign nl_out_col            = tile_to_col(nl_out_tile_q);

    controller_stream_counter #(
        .DIM_WIDTH (DIM_WIDTH)
    ) u_nl_in_counter (
        .clk        (clk),
        .rst_n      (rst_n),
        .soft_reset (soft_reset),
        .clear      (nl_in_phase_clear),
        .beat       (nl_in_beat),
        .row_first  (profile_nl_in_row_first_q),
        .last_row   (profile_m_last_row_q),
        .last_tile  (profile_nl_in_last_tile_q),
        .row_q      (nl_in_row_q),
        .tile_q     (nl_in_tile_q),
        .done_q     (nl_in_done_q)
    );

    controller_stream_counter #(
        .DIM_WIDTH (DIM_WIDTH)
    ) u_nl_out_counter (
        .clk        (clk),
        .rst_n      (rst_n),
        .soft_reset (soft_reset),
        .clear      (nl_out_phase_clear),
        .beat       (nl_out_beat),
        .row_first  (profile_nl_out_row_first_q),
        .last_row   (profile_m_last_row_q),
        .last_tile  (profile_nl_out_last_tile_q),
        .row_q      (nl_out_row_q),
        .tile_q     (nl_out_tile_q),
        .done_q     (nl_out_done_q)
    );

endmodule

(* keep_hierarchy = "soft" *) module controller_stream_counter #(
    parameter int DIM_WIDTH = 16
) (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     soft_reset,
    input  logic                     clear,
    input  logic                     beat,
    input  logic                     row_first,
    input  logic [DIM_WIDTH-1:0]     last_row,
    input  logic [DIM_WIDTH-1:0]     last_tile,
    output logic [DIM_WIDTH-1:0]     row_q,
    output logic [DIM_WIDTH-1:0]     tile_q,
    output logic                     done_q
);

    logic at_last_row;
    logic at_last_tile;

    assign at_last_row  = (row_q == last_row);
    assign at_last_tile = (tile_q == last_tile);

    always_ff @(posedge clk) begin
        if (!rst_n || soft_reset) begin
            row_q  <= '0;
            tile_q <= '0;
            done_q <= 1'b0;
        end else if (clear) begin
            row_q  <= '0;
            tile_q <= '0;
            done_q <= 1'b0;
        end else if (beat && !done_q) begin
            if (at_last_row && at_last_tile) begin
                done_q <= 1'b1;
            end else if (row_first) begin
                if (at_last_row) begin
                    row_q  <= '0;
                    tile_q <= tile_q + DIM_WIDTH'(1);
                end else begin
                    row_q <= row_q + DIM_WIDTH'(1);
                end
            end else if (at_last_tile) begin
                tile_q <= '0;
                row_q  <= row_q + DIM_WIDTH'(1);
            end else begin
                tile_q <= tile_q + DIM_WIDTH'(1);
            end
        end
    end

endmodule