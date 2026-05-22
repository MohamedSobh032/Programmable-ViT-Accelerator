module attnmask #(
    parameter int VECTOR_SIZE,                                    // Must equal WINDOW_SIZE_M * WINDOW_SIZE_M
    parameter int DATA_WIDTH,
    parameter int WINDOW_SIZE_M,                                  // Window size (compile-time constant)
    parameter int SHIFT_SIZE_S,                                   // Cyclic shift amount (compile-time constant)
    parameter logic signed [DATA_WIDTH-1:0] MIN_VAL = 32'h80000000
) (
    input  logic                                clk,
    input  logic                                rst_n,

    // Execution Grid State
    input  logic                                start_mat,       // Identifies beginning of new matrix
    input  logic                                use_shift_win,   // 0 = no shifted-window mask effect
    input  logic                                is_last_row_win, // Provided directly from Master Controller
    input  logic                                is_last_col_win, // Provided directly from Master Controller

    // Decoupled Data Passthrough
    input  logic                                row_valid_in,
    input  logic signed [DATA_WIDTH-1:0]        data_in [VECTOR_SIZE],

    output logic signed [DATA_WIDTH-1:0]        data_out [VECTOR_SIZE],
    output logic [VECTOR_SIZE-1:0]              gating_mask,     // 1 = Pass/Valid, 0 = Block/Invalid
    output logic                                row_valid_out
);

    localparam int BP = WINDOW_SIZE_M - SHIFT_SIZE_S; // boundary point: positions >= BP are in the shifted region

    // Query position within the current window
    logic [3:0] q_r;
    logic [3:0] q_c;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            q_r <= '0;
            q_c <= '0;
        end else begin
            if (start_mat) begin
                q_r <= '0;
                q_c <= '0;
            end else if (row_valid_in) begin
                if (q_c == WINDOW_SIZE_M - 1) begin
                    q_c <= '0;
                    q_r <= q_r + 1;
                end else begin
                    q_c <= q_c + 1;
                end
            end
        end
    end

    // Combinational Zone Logic
    // Zone = {row_zone, col_zone}: 1 when the position is in the cyclically-shifted region.
    // A query and key may attend iff their zones match.
    // i/WINDOW_SIZE_M and i%WINDOW_SIZE_M are compile-time constants for each loop iteration.
    logic [1:0] q_zone;
    logic [VECTOR_SIZE-1:0] next_gating_mask;

    always_comb begin
        q_zone = {
            is_last_row_win && (q_r >= BP),
            is_last_col_win && (q_c >= BP)
        };

        for (int i = 0; i < VECTOR_SIZE; i++) begin
            if (!use_shift_win) begin
                // Disabled shifted-window masking means a zero mask contribution,
                // so every lane passes through unchanged.
                next_gating_mask[i] = 1'b1;
            end else begin
                next_gating_mask[i] = (q_zone == {
                    (is_last_row_win && (i / WINDOW_SIZE_M >= BP)),
                    (is_last_col_win && (i % WINDOW_SIZE_M >= BP))
                });
            end
        end
    end

    // Pipelined Output
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            row_valid_out <= 1'b0;
            gating_mask   <= '0;
            for (int i = 0; i < VECTOR_SIZE; i++)
                data_out[i] <= '0;
        end else begin
            row_valid_out <= row_valid_in;
            if (row_valid_in) begin
                gating_mask <= next_gating_mask;
                for (int i = 0; i < VECTOR_SIZE; i++)
                    data_out[i] <= next_gating_mask[i] ? data_in[i] : MIN_VAL;
            end
        end
    end

endmodule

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
    input  logic [INDEX_WIDTH-1:0]              row_idx_i,
    input  logic [INDEX_WIDTH-1:0]              col_base_i,
    input  logic                                lane_active_i [VECTOR_SIZE],
    input  logic signed [DATA_WIDTH-1:0]        data_in [VECTOR_SIZE],
    output logic signed [DATA_WIDTH-1:0]        data_out [VECTOR_SIZE],
    output logic                                pass_mask_o [VECTOR_SIZE]
);

    localparam int BP = WINDOW_SIZE_M - SHIFT_SIZE_S;

    logic       query_row_shift;
    logic       query_col_shift;

    function automatic logic row_in_shift_region(
        input int idx
    );
        begin
            row_in_shift_region = ((idx / WINDOW_SIZE_M) >= BP);
        end
    endfunction

    function automatic logic col_in_shift_region(
        input int idx
    );
        begin
            col_in_shift_region = ((idx % WINDOW_SIZE_M) >= BP);
        end
    endfunction

    always_comb begin
        query_row_shift = row_in_shift_region(int'(row_idx_i));
        query_col_shift = col_in_shift_region(int'(row_idx_i));

        for (int i = 0; i < VECTOR_SIZE; i++) begin
            if (!lane_active_i[i]) begin
                pass_mask_o[i] = 1'b0;
                data_out[i] = MIN_VAL;
            end else if (!use_shift_win) begin
                pass_mask_o[i] = 1'b1;
                data_out[i] = data_in[i];
            end else begin
                pass_mask_o[i] = (!is_last_row_win || (query_row_shift == row_in_shift_region(int'(col_base_i) + i)))
                              && (!is_last_col_win || (query_col_shift == col_in_shift_region(int'(col_base_i) + i)));
                data_out[i] = pass_mask_o[i] ? data_in[i] : MIN_VAL;
            end
        end
    end

endmodule
