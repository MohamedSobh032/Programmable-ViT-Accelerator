// =============================================================================
// Module  : i_gelu
// Paper   : "I-BERT: Integer-only BERT Quantization" (Kim et al., 2021)
//
// ── What it computes ─────────────────────────────────────────────────────────
//
//   GELU(x) = x * 1/2 * (1 + erf(x / sqrt(2)))
//
//   The error function is approximated by a second-order polynomial L(x):
//     L(x) = sgn(x) * [a * (clip(|x|, max = -b) + b)^2 + 1]
//
//   where a = -0.2888, b = -1.769.
//
//   Combined:
//     i-GELU(x) = x * 1/2 * (1 + L(x / sqrt(2)))
//
//   This differs from "h-GELU" (sigmoid variant x*sigma(1.702x)).  The I-BERT
//   erf-based polynomial achieves <= 1.8e-2 max error vs. the true GELU.
//
// ── Pure activation unit ─────────────────────────────────────────────────────
//
//   This module computes ONLY the GELU activation.  It does NOT perform
//   requantization (INT32->INT8).  Requantization is handled separately
//   by the requantizer module downstream in the activation_mux.
//
//   Input:  INT32 (signed, from SA accumulator / two_way_adder)
//   Output: INT32 (signed, GELU-activated value in accumulator scale)
//
// ── Runtime-configurable design ──────────────────────────────────────────────
//
//   The SA accumulator scale S_acc = S_act * S_wt varies per layer.
//   All quantization-dependent constants are loaded at runtime via ports:
//
//     q_scale   : floor(S_acc / (sqrt(2) * S_canonical) * 2^8)
//                 -- combined scale for x/sqrt(2) conversion to canonical domain.
//                 Absorbs the 1/sqrt(2) constant into the layer-dependent scale
//                 factor, avoiding an extra multiplier per lane.
//     q_b       : floor(b / S_canonical) -- polynomial offset (b = -1.769)
//     q_upper   : floor(-b / S_canonical) -- clip boundary  (= |q_b|)
//
//   The polynomial coefficient |a| = 0.2888 is a hardware constant because
//   it depends only on the erf approximation shape, not the scale.
//
// ── Pipeline (3 cycles, fully pipelined) ─────────────────────────────────────
//
//   Cycle 0: z = (q_in * q_scale) >>> 8, compute |z| and sgn(z)
//   Cycle 1: L(z) = sgn(z) * [1 - |a| * (clip(|z|, q_upper) + q_b)^2]  (Q16)
//            half_factor = 1 + L  (represents (1 + erf) in Q16)
//   Cycle 2: q_out = (q_in * half_factor) >>> 17
//            (>>> 16 for Q16 + >>> 1 for the 1/2 factor)
//
// =============================================================================

module i_gelu #(
    parameter integer DATA_W = 32      // input/output width (signed)
) (
    input  logic                        clk,
    input  logic                        rst_n,

    // Runtime-configurable constants (loaded by Control Unit per layer)
    input  logic signed [15:0]          q_scale,     // floor(S_acc / (sqrt(2)*S_can) * 256)
    input  logic signed [15:0]          q_b,         // floor(b / S_can), b = -1.769
    input  logic signed [15:0]          q_upper,     // floor(-b / S_can) = clip boundary

    // Datapath
    input  logic                        valid_i,
    input  logic signed [DATA_W-1:0]    q_in,

    output logic signed [DATA_W-1:0]    q_out,
    output logic                        valid_o
);

    // =========================================================================
    // Constants
    // =========================================================================
    // Q16 representation of 1.0 -- used for erf output range [-1, +1]
    localparam signed [DATA_W-1:0] ONE_Q16 = 32'sd65536;

    // |a| = 0.2888 in Q16: floor(0.2888 * 2^16) = 18932
    // Quadratic coefficient of the erf polynomial fit -- shape only,
    // independent of scale.
    localparam [15:0] A_Q16 = 16'd18932;

    // =========================================================================
    // STAGE 0: Scale input to compute z = x / sqrt(2) in canonical domain
    // =========================================================================
    // q_scale encodes S_acc / (sqrt(2) * S_canonical) * 256, so after the shift:
    //   z = (q_in * q_scale) >>> 8  ~=  q_in * S_acc / (sqrt(2) * S_canonical)
    //
    // IMPORTANT: SystemVerilog concatenation {} always produces UNSIGNED.
    // We must use properly-typed signed wires to avoid signed/unsigned
    // contamination in *, +, and < operators.

    // Sign-extend 16-bit config inputs to 32-bit signed wires
    wire signed [DATA_W-1:0] q_scale_ext = {{16{q_scale[15]}}, q_scale};
    wire signed [DATA_W-1:0] q_upper_ext = {{16{q_upper[15]}}, q_upper};

    // z = (q_in * q_scale) >>> 8
    wire signed [2*DATA_W-1:0] z_full;
    wire signed [DATA_W-1:0]   z;

    assign z_full = q_in * q_scale_ext;  // both signed -> signed multiply
    assign z      = DATA_W'(z_full >>> 8);

    // Absolute value and sign of z
    wire z_sign = z[DATA_W-1];  // 1 when z < 0
    wire signed [DATA_W-1:0] z_abs = z_sign ? (-z) : z;

    // Clip |z| to max = q_upper  (quantized -b = 1.769 in canonical scale)
    // When |z| > q_upper, sum = q_upper + q_b = 0, giving poly = 1.0 (erf -> +/-1)
    wire signed [DATA_W-1:0] z_clipped;
    assign z_clipped = (z_abs > q_upper_ext) ? q_upper_ext : z_abs;

    // Stage-0 pipeline registers
    logic signed [DATA_W-1:0] s0_q_in;
    logic signed [DATA_W-1:0] s0_z_clipped;
    logic                     s0_z_sign;
    logic                     s0_valid;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s0_valid     <= 1'b0;
            s0_q_in      <= '0;
            s0_z_clipped <= '0;
            s0_z_sign    <= 1'b0;
        end else begin
            s0_valid     <= valid_i;
            s0_q_in      <= q_in;
            s0_z_clipped <= z_clipped;
            s0_z_sign    <= z_sign;
        end
    end

    // =========================================================================
    // STAGE 1: Erf polynomial L(z) in Q16, then half_factor = 1 + L
    // =========================================================================
    // L(z) = sgn(z) * [a * (clip(|z|, max=-b) + b)^2 + 1]
    //      = sgn(z) * [1 - |a| * (clip(|z|, max=-b) + b)^2]  (since a < 0)
    //
    // The polynomial evaluates to 1.0 at the clip boundary (sum = 0)
    // and ~0.096 at z = 0 (sum = b).
    //
    // With S_canonical = 1/256 => S_canonical^2 = 2^-16, the Q16 scaling
    // in the |a|*sq product cancels perfectly with the >>>16 shift.

    wire signed [DATA_W-1:0] q_b_ext = {{16{q_b[15]}}, q_b}; // signed wire!

    // sum = clip(|z|) + b  (both in canonical scale)
    wire signed [DATA_W-1:0] sum_s1;
    assign sum_s1 = s0_z_clipped + q_b_ext;

    // Square: 32x32 -> 64 bits (both signed -> signed multiply)
    wire signed [2*DATA_W-1:0] sq_s1;
    assign sq_s1 = sum_s1 * sum_s1;

    // |a| * sq: treating A_Q16 as unsigned, extend with 0 MSB for signed mult
    wire signed [2*DATA_W-1:0] a_times_sq;
    assign a_times_sq = $signed(sq_s1[2*DATA_W-1:0]) * $signed({1'b0, A_Q16});

    // poly_q16 = 1.0 - |a| * (clip + b)^2 in Q16
    // Always in [0, ONE_Q16] because the polynomial is well-behaved in the
    // clipped domain |z| in [0, -b].
    wire signed [DATA_W-1:0] poly_q16;
    assign poly_q16 = ONE_Q16 - DATA_W'(a_times_sq >>> 16);

    // Apply sgn(z):  L = sgn(z) * poly
    //   z > 0  ->  L = +poly  ->  erf > 0  ->  GELU > x/2
    //   z < 0  ->  L = -poly  ->  erf < 0  ->  GELU < x/2
    //   z = 0  ->  L = +poly  ~= +0.096 (not exactly 0, but GELU(0) = 0*anything = 0)
    wire signed [DATA_W-1:0] L_q16;
    assign L_q16 = s0_z_sign ? (-poly_q16) : poly_q16;

    // half_factor = (1 + L) in Q16, range [0, 2*ONE_Q16]
    // This represents (1 + erf(z)).  The 1/2 factor is absorbed into the
    // >>>17 shift in Stage 2 (>>>16 for Q16 + >>>1 for 1/2).
    wire signed [DATA_W-1:0] half_factor;
    assign half_factor = ONE_Q16 + L_q16;

    // Safety clamp to [0, 2*ONE_Q16] -- should never trigger in normal operation
    wire signed [DATA_W-1:0] half_factor_clamped;
    assign half_factor_clamped = (half_factor < 0)                  ? '0 :
                                 (half_factor > (ONE_Q16 <<< 1))    ? DATA_W'(ONE_Q16 <<< 1) :
                                 half_factor;

    // Stage-1 pipeline registers
    logic signed [DATA_W-1:0] s1_q_in;
    logic signed [DATA_W-1:0] s1_half_factor;
    logic                     s1_valid;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid       <= 1'b0;
            s1_q_in        <= '0;
            s1_half_factor <= '0;
        end else begin
            s1_valid       <= s0_valid;
            s1_q_in        <= s0_q_in;
            s1_half_factor <= half_factor_clamped;
        end
    end

    // =========================================================================
    // STAGE 2: Multiply q_in * half_factor -> GELU value
    // =========================================================================
    // half_factor is (1 + L) in Q16.  We need:
    //   GELU = q_in * 1/2 * (1 + L)
    //        = (q_in * half_factor) >>> 17
    //          |-- >>> 16 for Q16 de-scaling
    //          +-- >>> 1  for the 1/2 factor
    wire signed [2*DATA_W-1:0] gelu_full;
    assign gelu_full = s1_q_in * s1_half_factor;

    wire signed [DATA_W-1:0] gelu_int32;
    assign gelu_int32 = DATA_W'(gelu_full >>> 17);

    // Stage-2 output register
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            q_out   <= '0;
            valid_o <= 1'b0;
        end else begin
            valid_o <= s1_valid;
            q_out   <= gelu_int32;
        end
    end

endmodule
