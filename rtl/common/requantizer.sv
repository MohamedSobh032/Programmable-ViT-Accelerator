module requantizer_vector #(
    parameter int NUM_ELEMENTS = 16,
    parameter int IN_WIDTH     = 32,
    parameter int MULT_WIDTH   = 32,
    parameter int OUT_WIDTH    = 8
) (
    input  logic                            clk,
    input  logic                            rst_n,

    input  logic [7:0]                      right_shift [NUM_ELEMENTS],
    input  logic signed [MULT_WIDTH-1:0]    multiplier  [NUM_ELEMENTS],
    input  logic signed [OUT_WIDTH-1:0]     zero_point  [NUM_ELEMENTS],
    input  logic                            use_dyadic  [NUM_ELEMENTS],

    input  logic signed [IN_WIDTH-1:0]      data_in     [NUM_ELEMENTS],
    input  logic                            valid_in,

    output logic signed [OUT_WIDTH-1:0]     data_out    [NUM_ELEMENTS],
    output logic                            valid_out
);

    localparam int PRODUCT_W = IN_WIDTH + MULT_WIDTH;
    localparam int ROUND_W   = PRODUCT_W + 1;  // + 1 for the round-bit guard

    // Stage-1 flop outputs (post-multiply)
    logic signed [PRODUCT_W-1:0] product_q     [NUM_ELEMENTS];
    logic signed [IN_WIDTH-1:0]  passthrough_q [NUM_ELEMENTS];
    logic [7:0]                  right_shift_q [NUM_ELEMENTS];
    logic signed [OUT_WIDTH-1:0] zero_point_q  [NUM_ELEMENTS];
    logic                        use_dyadic_q  [NUM_ELEMENTS];
    logic                        valid_q;

    // Stage-2 flop outputs (post-shift and round)
    logic signed [ROUND_W-1:0]   rounded_q     [NUM_ELEMENTS];
    logic signed [OUT_WIDTH-1:0] zero_point_qq [NUM_ELEMENTS];
    logic                        use_dyadic_qq [NUM_ELEMENTS];
    logic                        valid_shift_q;

    // Saturation helper: clamp a wide signed value to the OUT_WIDTH signed range.
    // Synthesis infers comparators against the max/min constants.
    function automatic logic signed [OUT_WIDTH-1:0] saturate_to_out(
        input logic signed [ROUND_W-1:0] value
    );
        logic signed [ROUND_W-1:0] sat_pos;
        logic signed [ROUND_W-1:0] sat_neg;
        begin
            sat_pos = {{(ROUND_W-OUT_WIDTH){1'b0}}, 1'b0, {(OUT_WIDTH-1){1'b1}}};
            sat_neg = {{(ROUND_W-OUT_WIDTH){1'b1}}, 1'b1, {(OUT_WIDTH-1){1'b0}}};
            if (value > sat_pos)
                saturate_to_out = {1'b0, {(OUT_WIDTH-1){1'b1}}};
            else if (value < sat_neg)
                saturate_to_out = {1'b1, {(OUT_WIDTH-1){1'b0}}};
            else
                saturate_to_out = value[OUT_WIDTH-1:0];
        end
    endfunction

    // Payload flops stay resetless; valid_q/valid_shift_q/valid_out flush the
    // pipeline on reset so downstream state is never corrupted by stale data.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_q <= 1'b0;
        end else begin
            valid_q <= valid_in;
            for (int i = 0; i < NUM_ELEMENTS; i++) begin
                product_q[i]     <= $signed(data_in[i]) * $signed(multiplier[i]);
                passthrough_q[i] <= data_in[i];
                right_shift_q[i] <= right_shift[i];
                zero_point_q[i]  <= zero_point[i];
                use_dyadic_q[i]  <= use_dyadic[i];
            end
        end
    end

    // Stage 2 - Arithmetic right-shift + round-half-up.
    // Guard bit is product_ext[shift_amt - 1], added before the shift result
    // to implement ties-away-from-zero rounding.  When use_dyadic == 0,
    // the raw input is shifted directly (no multiply) to serve the residual path.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_shift_q <= 1'b0;
        end else begin
            valid_shift_q <= valid_q;
            for (int i = 0; i < NUM_ELEMENTS; i++) begin
                automatic logic signed [ROUND_W-1:0] product_ext;
                automatic logic signed [ROUND_W-1:0] passthrough_ext;
                automatic logic signed [ROUND_W-1:0] shifted_product;
                automatic logic signed [ROUND_W-1:0] round_inc;
                automatic int shift_amt;

                shift_amt = int'(right_shift_q[i]);
                if (shift_amt >= ROUND_W)
                    shift_amt = ROUND_W - 1;

                product_ext     = {product_q[i][PRODUCT_W-1], product_q[i]};
                passthrough_ext = {{(ROUND_W-IN_WIDTH){passthrough_q[i][IN_WIDTH-1]}}, passthrough_q[i]};
                shifted_product = product_ext >>> shift_amt;
                round_inc       = '0;

                if (shift_amt > 0)
                    round_inc = {{(ROUND_W-1){1'b0}}, product_ext[shift_amt - 1]};

                if (use_dyadic_q[i])
                    rounded_q[i] <= shifted_product + round_inc;
                else
                    rounded_q[i] <= passthrough_ext >>> shift_amt;

                zero_point_qq[i] <= zero_point_q[i];
                use_dyadic_qq[i] <= use_dyadic_q[i];
            end
        end
    end

    // Stage 3 - Zero-point offset and saturating clip.
    // zero_point is sign-extended to ROUND_W before addition so that both
    // positive (unsigned output bias) and negative (signed re-centering)
    // offsets are handled uniformly.  The saturate_to_out function provides
    // the final OUT_WIDTH clamp.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            valid_out <= 1'b0;
        end else begin
            valid_out <= valid_shift_q;
            for (int i = 0; i < NUM_ELEMENTS; i++) begin
                automatic logic signed [ROUND_W-1:0] zero_point_ext;
                automatic logic signed [ROUND_W-1:0] requant_value;

                zero_point_ext = {{(ROUND_W-OUT_WIDTH){zero_point_qq[i][OUT_WIDTH-1]}}, zero_point_qq[i]};
                if (use_dyadic_qq[i])
                    requant_value = rounded_q[i] + zero_point_ext;
                else
                    requant_value = rounded_q[i];

                data_out[i] <= saturate_to_out(requant_value);
            end
        end
    end

endmodule
