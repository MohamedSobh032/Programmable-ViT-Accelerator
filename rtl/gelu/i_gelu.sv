// =============================================================================
// Module  : i_gelu
// Paper   : "I-BERT: Integer-only BERT Quantization" (Kim et al., 2021)
//
// ── What it computes ─────────────────────────────────────────────────────────
//
//   GELU(x) = x * sigma(1.702 * x)
//
//   where sigma is the sigmoid function, approximated piecewise:
//     sigma(z) = 0                           for z < -T
//     sigma(z) = a(z+b)^2 + c               for -T <= z <= 0
//     sigma(z) = 1 - a(-z+b)^2 - c          for  0 < z <= T
//     sigma(z) = 1                           for z > T
//
// ── Runtime-configurable design ──────────────────────────────────────────────
//
//   The SA accumulator scale S_acc = S_act * S_wt varies per layer.
//   All quantization-dependent constants are loaded at runtime via ports:
//
//     q_scale   : floor(1.702 * 256 / S_acc)  — scale factor for 1.702*x
//                 (We multiply q_in * q_scale then >>8 to approximate 1.702*x
//                  in a canonical scale where the polynomial works)
//     q_b       : floor(b / S_canonical) — polynomial offset
//     q_upper   : floor(T / S_canonical) — positive saturation threshold
//     q_lower   : floor(-T / S_canonical) — negative saturation threshold
//     out_shift : right-shift for INT32->INT8 requantization
//
//   The polynomial coefficients (a) is fixed as a hardware constant because
//   it only depends on the sigmoid shape, not the scale.
//
// ── Pipeline (4 cycles, fully pipelined) ─────────────────────────────────────
//
//   Cycle 0: q_scaled = (q_in * q_scale) >>> 8, region classification
//   Cycle 1: sigmoid = a*(q_scaled + q_b)^2 + c   (Q16 fixed point)
//   Cycle 2: gelu_int32 = (q_in * sigma) >>> 16
//   Cycle 3: q_out = saturate(gelu_int32 >>> out_shift)
//
// =============================================================================

module i_gelu #(
    parameter integer DATA_W = 32,     // input width (signed)
    parameter integer OUT_W  = 8       // output width (signed)
) (
    input  logic                        clk,
    input  logic                        rst_n,

    // Runtime-configurable constants (loaded by Control Unit per layer)
    input  logic signed [15:0]          q_scale,     // floor(1.702 * 256 / S_acc)
    input  logic signed [15:0]          q_b,         // polynomial offset
    input  logic signed [15:0]          q_upper,     // sigma=1 threshold
    input  logic signed [15:0]          q_lower,     // sigma=0 threshold
    input  logic [7:0]                  out_shift,   // INT32->INT8 requant shift

    // Datapath
    input  logic                        valid_i,
    input  logic signed [DATA_W-1:0]    q_in,

    output logic signed [OUT_W-1:0]     q_out,
    output logic                        valid_o
);

    // =========================================================================
    // Constants
    // =========================================================================
    // Q16 representation of 1.0 (for sigmoid output range [0, 1])
    localparam signed [DATA_W-1:0] ONE_Q16 = 32'sd65536;

    // |a| = 0.2888 in Q16: floor(0.2888 * 2^16) = 18932
    // This is the quadratic coefficient of the sigmoid fit — shape only,
    // independent of scale.
    localparam [15:0] A_Q16 = 16'd18932;

    // INT8 saturation
    localparam signed [DATA_W-1:0] SAT_POS = 32'sd127;
    localparam signed [DATA_W-1:0] SAT_NEG = -32'sd128;

    // =========================================================================
    // STAGE 0: Scale input and classify region
    // =========================================================================
    // IMPORTANT: SystemVerilog concatenation {} always produces UNSIGNED.
    // We must use properly-typed signed wires to avoid signed/unsigned
    // contamination in *, +, and < operators.

    // Sign-extend 16-bit config inputs to 32-bit signed wires
    wire signed [DATA_W-1:0] q_scale_ext = {{16{q_scale[15]}}, q_scale};
    wire signed [DATA_W-1:0] q_upper_ext = {{16{q_upper[15]}}, q_upper};
    wire signed [DATA_W-1:0] q_lower_ext = {{16{q_lower[15]}}, q_lower};

    // q_scaled = (q_in * q_scale) >> 8
    wire signed [2*DATA_W-1:0] q_scaled_full;
    wire signed [DATA_W-1:0]   q_scaled;

    assign q_scaled_full = q_in * q_scale_ext;  // both signed → signed multiply
    assign q_scaled = DATA_W'(q_scaled_full >>> 8);

    // Region classification (all operands are signed wires → correct comparison)
    wire sat_pos  = (q_scaled > q_upper_ext);
    wire sat_neg  = (q_scaled < q_lower_ext);
    wire neg_half = q_scaled[DATA_W-1];  // sign bit = negative

    // For the polynomial: use |q_scaled| for the positive half
    wire signed [DATA_W-1:0] q_poly_in = neg_half ? q_scaled : (-q_scaled);

    // Stage-0 pipeline registers
    logic signed [DATA_W-1:0] s0_q_in;
    logic signed [DATA_W-1:0] s0_q_poly_in;
    logic                     s0_sat_pos, s0_sat_neg, s0_neg_half;
    logic                     s0_valid;
    logic [7:0]               s0_out_shift;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s0_valid    <= 1'b0;
            s0_q_in     <= '0;
            s0_q_poly_in<= '0;
            s0_sat_pos  <= 1'b0;
            s0_sat_neg  <= 1'b0;
            s0_neg_half <= 1'b0;
            s0_out_shift<= '0;
        end else begin
            s0_valid     <= valid_i;
            s0_q_in      <= q_in;
            s0_q_poly_in <= q_poly_in;
            s0_sat_pos   <= sat_pos;
            s0_sat_neg   <= sat_neg;
            s0_neg_half  <= neg_half;
            s0_out_shift <= out_shift;
        end
    end

    // =========================================================================
    // STAGE 1: Sigmoid polynomial sigma(z) in Q16
    // =========================================================================
    // For z <= 0:  sigma = 1.0 - |a| * (z + b)^2   (in Q16)
    // The fit gives sigma(0) ~ 0.5, sigma(-6) ~ 0
    wire signed [DATA_W-1:0] q_b_ext = {{16{q_b[15]}}, q_b};  // signed wire!
    wire signed [DATA_W-1:0] sum_s1;
    assign sum_s1 = s0_q_poly_in + q_b_ext;  // both signed → signed addition

    // Square: 32x32 -> 64 bits (both signed → signed multiply)
    wire signed [2*DATA_W-1:0] sq_s1;
    assign sq_s1 = sum_s1 * sum_s1;

    // a * sq: 16 * 32b-from-sq = 48 bits (we keep top bits via shift)
    wire signed [2*DATA_W-1:0] a_times_sq;
    assign a_times_sq = $signed(sq_s1[2*DATA_W-1:0]) * $signed({1'b0, A_Q16});

    // sigma_neg = 1.0 - |a| * sq, in Q16
    // a_times_sq is in Q32 (from Q16 * Q16), shift down by 16 to get Q16
    wire signed [DATA_W-1:0] sigma_neg;
    assign sigma_neg = ONE_Q16 - DATA_W'(a_times_sq >>> 16);

    // Apply region and symmetry
    wire signed [DATA_W-1:0] sigma_raw;
    assign sigma_raw = s0_sat_pos  ? ONE_Q16      :
                       s0_sat_neg  ? '0            :
                       s0_neg_half ? sigma_neg     :
                       (ONE_Q16 - sigma_neg);

    // Clamp sigma to [0, ONE_Q16]
    wire signed [DATA_W-1:0] sigma_clamped;
    assign sigma_clamped = (sigma_raw < 0)       ? '0      :
                           (sigma_raw > ONE_Q16) ? ONE_Q16 :
                           sigma_raw;

    // Stage-1 pipeline registers
    logic signed [DATA_W-1:0] s1_q_in;
    logic signed [DATA_W-1:0] s1_sigma;
    logic                     s1_valid;
    logic [7:0]               s1_out_shift;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid     <= 1'b0;
            s1_q_in      <= '0;
            s1_sigma     <= '0;
            s1_out_shift <= '0;
        end else begin
            s1_valid     <= s0_valid;
            s1_q_in      <= s0_q_in;
            s1_sigma     <= sigma_clamped;
            s1_out_shift <= s0_out_shift;
        end
    end

    // =========================================================================
    // STAGE 2: Multiply q_in * sigma -> GELU value
    // =========================================================================
    // sigma is Q16, so result needs >> 16
    wire signed [2*DATA_W-1:0] gelu_full;
    assign gelu_full = s1_q_in * s1_sigma;

    wire signed [DATA_W-1:0] gelu_int32;
    assign gelu_int32 = DATA_W'(gelu_full >>> 16);

    // Stage-2 pipeline registers
    logic signed [DATA_W-1:0] s2_gelu;
    logic                     s2_valid;
    logic [7:0]               s2_out_shift;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s2_valid     <= 1'b0;
            s2_gelu      <= '0;
            s2_out_shift <= '0;
        end else begin
            s2_valid     <= s1_valid;
            s2_gelu      <= gelu_int32;
            s2_out_shift <= s1_out_shift;
        end
    end

    // =========================================================================
    // STAGE 3: Requantize INT32 -> INT8
    // =========================================================================
    wire signed [DATA_W-1:0] shifted;
    assign shifted = s2_gelu >>> s2_out_shift;

    wire signed [OUT_W-1:0] saturated;
    assign saturated = (shifted > SAT_POS) ? OUT_W'(SAT_POS) :
                       (shifted < SAT_NEG) ? OUT_W'(SAT_NEG) :
                       shifted[OUT_W-1:0];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            q_out   <= '0;
            valid_o <= 1'b0;
        end else begin
            valid_o <= s2_valid;
            q_out   <= saturated;
        end
    end

endmodule
