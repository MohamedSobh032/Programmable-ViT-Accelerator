// =============================================================================
// attnmask_chunk
// =============================================================================
// Per-chunk combinational attention mask for Swin Transformer shifted window.
// Applies the causal (shifted window) masking rule to a VECTOR_SIZE-wide
// chunk of attention scores before the softmax max-tracking stage.
//
// Masking rule (shifted window, use_shift_win == 1):
//   A score (query_idx, key_idx) is unmasked only when query and key tokens
//   belong to the same "shift region" within the attention window:
//     - Row region:  (idx / WINDOW_SIZE_M) >= WINDOW_SIZE_M - SHIFT_SIZE_S
//     - Col region:  (idx % WINDOW_SIZE_M) >= WINDOW_SIZE_M - SHIFT_SIZE_S
//   The is_last_row_win / is_last_col_win flags gate row/col region checks
//   independently, matching the Swin shifted-window locality constraint.
//
// When use_shift_win == 0 all active lanes pass through unmasked.
// Inactive lanes (key_idx ≥ VECTOR_DIM) are always set to MIN_VAL = INT8_MIN.
//
// Upstream: softmax_chunk_mask_stage (provides col_base_i, row_i, lane_active)
// Downstream: softmax_chunk_mask_stage (data_out fed to max-reduction tree)
// =============================================================================
module attnmask_chunk #(
    parameter int VECTOR_SIZE,
    parameter int DATA_WIDTH,
    parameter int INDEX_WIDTH,
    parameter int WINDOW_SIZE_M,
    parameter int SHIFT_SIZE_S,
    parameter logic signed [DATA_WIDTH-1:0] MIN_VAL = {1'b1, {(DATA_WIDTH-1){1'b0}}}
) (
    input  logic                                use_shift_win,
    input  logic                                is_last_row_win,
    input  logic                                is_last_col_win,
    input  logic [INDEX_WIDTH-1:0]              query_idx_i,
    input  logic [INDEX_WIDTH-1:0]              col_base_i,
    input  logic                                lane_active_i [VECTOR_SIZE],
    input  logic signed [DATA_WIDTH-1:0]        data_in [VECTOR_SIZE],
    output logic signed [DATA_WIDTH-1:0]        data_out [VECTOR_SIZE],
    output logic                                pass_mask_o [VECTOR_SIZE]
);

    localparam int BP = WINDOW_SIZE_M - SHIFT_SIZE_S;

    // Functions to check if a given row/col index is in the shift region
    function automatic logic row_in_shift_region(input int idx);
        begin
            row_in_shift_region = ((idx / WINDOW_SIZE_M) >= BP);
        end
    endfunction

    function automatic logic col_in_shift_region(input int idx);
        begin
            col_in_shift_region = ((idx % WINDOW_SIZE_M) >= BP);
        end
    endfunction

    always_comb begin
        for (int i = 0; i < VECTOR_SIZE; i++) begin
            if (!lane_active_i[i]) begin
                pass_mask_o[i] = 1'b0;
                data_out[i]    = MIN_VAL;

            // produce kolo 3adi law m4 shifted window
            end else if (!use_shift_win) begin
                pass_mask_o[i] = 1'b1;
                data_out[i]    = data_in[i];

            end else begin
                // el awel 4of hya el window de taba3 last row aw last win wla la2, b3dha check el index nfso
                pass_mask_o[i] = (!is_last_row_win || (row_in_shift_region(int'(query_idx_i)) == row_in_shift_region(int'(col_base_i) + i)))
                              && (!is_last_col_win || (col_in_shift_region(int'(query_idx_i)) == col_in_shift_region(int'(col_base_i) + i)));
                // masked? tl3 a2a2l value possible.
                data_out[i] = pass_mask_o[i] ? data_in[i] : MIN_VAL;
            end
        end
    end

endmodule
