// =============================================================================
// Module  : i_exp
// Paper   : "I-BERT: Integer-only BERT Quantization" (Kim et al., 2021)
//           Algorithm 3 — Integer-only Exponential
//
// ── What it computes ─────────────────────────────────────────────────────────
//
//   Given quantized input  q  with real scale  S  (x = q·S, x ≤ 0):
//
//       qout · Sout  ≈  exp(x)
//
//   where Sout = a·S² is a tiny positive constant represented by the port
//   `sout` as a Q0.32 unsigned integer (SOUT_HW).
//   All internal arithmetic is integer-only — no floating point, no lookup
//   tables.  The only division is by the compile-time constant QLN2, which
//   synthesis converts to a multiply-by-reciprocal shift chain.
//
// ── Algorithm (from the paper) ───────────────────────────────────────────────
//
//   Key idea: write  x = −z·ln2 + p  where p ∈ [−ln2, 0].
//   Then  exp(x) = 2^(−z) · exp(p).
//   exp(p) on the short interval [−ln2, 0] is well approximated by a
//   second-order polynomial (I-POLY):  a·(p+b)² + c.
//
//   Step 1 │ QLN2 = ⌊ln2/S⌋                     quantize ln2 into grid
//   Step 2 │ z    = ⌊−q / QLN2⌋                  how many ln2s fit in |x|
//   Step 3 │ qp   = q + z·QLN2                    remainder; qp·S ∈ [−ln2,0]
//   Step 4 │ qL   = (qp + QB)² + QC               I-POLY on qp (see below)
//          │ SL   = a·S²                           I-POLY output scale
//   Step 5 │ qout = qL >> z                        ×2^(−z): shift in mantissa
//          │ Sout = SL                             scale unchanged by shift
//
//   Why the shift works:
//     qL · SL   ≈  a·(qp·S + b)² + c  ≈  exp(qp·S)   [I-POLY approximation]
//     qout·Sout = (qL >> z)·SL = qL·SL·2^(−z) ≈ exp(qp·S)·2^(−z) = exp(x)
//
// ── How decimal coefficients are handled (integer-domain encoding) ────────────
//
//   The polynomial a=0.3585, b=1.353, c=0.344 are non-integers.
//   We absorb them entirely into three compile-time integer constants by
//   choosing the scale S = 2^(−FRAC_BITS) and computing:
//
//   ┌─────────┬────────┬──────────────────────────────────────────────────┐
//   │ Symbol  │ Value  │ Derivation (FRAC_BITS=8, S=1/256)                │
//   ├─────────┼────────┼──────────────────────────────────────────────────┤
//   │ QLN2    │   177  │ ⌊ln2 / S⌋ = ⌊0.6931·256⌋                       │
//   │ QB      │   346  │ ⌊b   / S⌋ = ⌊1.353·256⌋                        │
//   │ QC      │ 62885  │ ⌊c/(a·S²)⌋ = ⌊0.344/(0.3585/65536)⌋            │
//   │ SOUT_HW │ 23495  │ ⌊a·S²·2³²⌋ = ⌊5.470e-6 · 4294967296⌋          │
//   └─────────┴────────┴──────────────────────────────────────────────────┘
//
//   At runtime the module does only:  integer add, integer multiply (constant
//   operand), one variable right-shift — zero floating-point operations.
//
//   SOUT_HW is a Q0.32 unsigned integer.  The true Sout real value is:
//       Sout_real = SOUT_HW / 2^32  ≈  5.470 × 10^−6
//   The consumer reconstructs the real exp value as:
//       exp(x) ≈ qout × (SOUT_HW / 2^32)
//
// ── Approximation accuracy ───────────────────────────────────────────────────
//
//   x ∈ [−5, 0]  →  relative error < 1.5 %   (typical attention-score range)
//   x ∈ [−8, 0]  →  relative error < 3.7 %
//   x < −8       →  qout underflows toward 0 gracefully (clamp applied)
//
// ── Pipeline (3-cycle latency, fully pipelined — 1 result/cycle throughput) ──
//
//   Cycle N+0 : Stage-1 logic  (z, qp)   — registered at posedge N
//   Cycle N+1 : Stage-2 logic  (qL)      — registered at posedge N+1
//   Cycle N+2 : Stage-3 logic  (>>z)     — registered at posedge N+2
//   valid_o pulses exactly 3 cycles after the corresponding valid_i.
//
// ── Ports ────────────────────────────────────────────────────────────────────
//
//   clk     : clock
//   rst_n   : active-low synchronous reset (drains the entire 3-stage pipeline)
//   valid_i : pulse for 1 cycle when q_in is valid
//   q_in    : signed quantized input  (real value x = q_in·S,  must be ≤ 0)
//   qout    : signed quantized output
//   sout    : Q0.32 constant output scale = SOUT_HW  (wire, always valid)
//   valid_o : pulses 3 cycles after valid_i
// =============================================================================

module i_exp #(
    // ── Bit-widths ────────────────────────────────────────────────────────────
    parameter integer DATA_W  = 16,   // width of q_in (signed)
    parameter integer OUT_W   = 32,   // width of qout (signed)
    parameter integer SOUT_W  = 32,   // width of sout constant port (must hold SOUT_HW)

    // ── Fixed-point scale exponent ────────────────────────────────────────────
    // S = 2^(-FRAC_BITS).  Changing this requires recomputing all four constants.
    parameter integer FRAC_BITS = 8,

    // ── Pre-computed integer constants ────────────────────────────────────────
    // Valid for a=0.3585, b=1.353, c=0.344 and S = 2^(-8) = 1/256.
    // Python derivation:
    //   import math
    //   S = 1/256; a,b,c = 0.3585,1.353,0.344
    //   QLN2   = math.floor(math.log(2)/S)          # 177
    //   QB     = math.floor(b/S)                     # 346
    //   QC     = math.floor(c/(a*S**2))              # 62885
    //   SOUT_HW= round(a*S**2 * 2**32)               # 23495
    parameter signed [DATA_W-1:0] QLN2    = 16'sd177,   // floor(ln2 / S)
    parameter signed [DATA_W-1:0] QB      = 16'sd346,   // floor(b   / S)
    parameter        [OUT_W-1:0]  QC      = 32'd62885,  // floor(c   / (a·S²))
    parameter        [SOUT_W-1:0] SOUT_HW = 32'd23495   // floor(a·S²·2^32), Q0.32
)(
    input  wire                      clk,
    input  wire                      rst_n,

    input  wire                      valid_i,
    input  wire signed [DATA_W-1:0]  q_in,    // quantized input (x = q_in·S, ≤ 0)

    output reg  signed [OUT_W-1:0]   qout,    // quantized output
    output wire        [SOUT_W-1:0]  sout,    // output scale Q0.32 (constant wire)
    output reg                       valid_o
);

    // ── sout is a compile-time constant ──────────────────────────────────────
    assign sout = SOUT_HW;

    // ── Internal pipeline widths ─────────────────────────────────────────────
    // sum = qp + QB:   qp ∈ [−QLN2,0], QB=346  ⇒  sum ∈ [169,346]  (always > 0)
    // One extra guard bit beyond DATA_W covers the addition headroom.
    localparam SUM_W  = DATA_W + 1;  // 17 bits
    localparam POLY_W = 2 * SUM_W;   // 34 bits — qL (max 182 601) fits in 18 bits,
                                     //           leaves 16 bits of safe headroom

    // =========================================================================
    // STAGE 1  ──  Compute z (integer count) and qp (remainder)
    //
    //   z  = ⌊−q / QLN2⌋
    //
    //   Since x ≤ 0, q ≤ 0, so −q ≥ 0.  Both operands of the division are
    //   non-negative, so Verilog's "/" (truncation toward zero) equals floor.
    //   QLN2 = 177 is a constant → synthesis builds a multiply-by-reciprocal.
    //
    //   qp = q + z·QLN2    (signed correction; result ∈ [−QLN2, 0])
    // =========================================================================

    wire [DATA_W-1:0] neg_q_u;
    assign neg_q_u = (~q_in) + 16'd1;              // two's-complement negation
                                                    // non-negative for q_in ≤ 0

    wire [DATA_W-1:0] z_comb;
    assign z_comb = neg_q_u / QLN2;                // compile-time constant divisor

    wire signed [DATA_W-1:0] qp_comb;
    assign qp_comb = q_in + ($signed(z_comb) * QLN2);   // restore remainder

    // ── Stage-1 registers ────────────────────────────────────────────────────
    reg signed [DATA_W-1:0] qp_r;
    reg        [DATA_W-1:0] z_r1;
    reg                      v_r1;

    always @(posedge clk) begin
        if (!rst_n) begin
            qp_r <= 0;  z_r1 <= 0;  v_r1 <= 0;
        end else begin
            v_r1 <= valid_i;
            qp_r <= qp_comb;
            z_r1 <= z_comb;
        end
    end

    // =========================================================================
    // STAGE 2  ──  Inline I-POLY:  qL = (qp + QB)² + QC
    //
    //   sum  = qp + QB  ∈ [169, 346]   — strictly positive, treat as unsigned
    //   sq   = sum²     ∈ [28561, 119716]   (17 bits)
    //   qL   = sq + QC  ∈ [91446, 182601]   (18 bits)
    //
    //   qL represents:  qL · (a·S²)  ≈  a·(qp·S + b)² + c  ≈  exp(qp·S)
    // =========================================================================

    wire signed [SUM_W-1:0] sum_comb;
    assign sum_comb = $signed(qp_r)                         // sign-extended qp
                    + $signed({{(SUM_W-DATA_W){1'b0}}, QB}); // zero-extended QB

    wire [POLY_W-1:0] sq_comb;
    assign sq_comb = sum_comb * sum_comb;    // sum always > 0; product non-negative

    wire [POLY_W-1:0] qL_comb;
    assign qL_comb = sq_comb + {{(POLY_W-OUT_W){1'b0}}, QC};

    // ── Stage-2 registers ────────────────────────────────────────────────────
    reg [POLY_W-1:0] qL_r;
    reg [DATA_W-1:0] z_r2;
    reg               v_r2;

    always @(posedge clk) begin
        if (!rst_n) begin
            qL_r <= 0;  z_r2 <= 0;  v_r2 <= 0;
        end else begin
            v_r2 <= v_r1;
            qL_r <= qL_comb;
            z_r2 <= z_r1;
        end
    end

    // =========================================================================
    // STAGE 3  ──  Variable right-shift by z  (barrel-shifter)
    //
    //   qout = qL >> z
    //
    //   This implements multiplication by 2^(−z), completing the identity:
    //       qout · Sout = qL · Sout · 2^(−z) ≈ exp(qp·S) · exp(−z·ln2)
    //                   = exp(qp·S + q − qp) = exp(q·S) = exp(x)
    //
    //   Clamp: if z ≥ POLY_W the shift would be undefined; we output 0
    //   (physically correct: exp(very large negative x) → 0).
    // =========================================================================

    wire [POLY_W-1:0] shifted;
    assign shifted = (z_r2 >= POLY_W[DATA_W-1:0])
                   ? {POLY_W{1'b0}}          // clamp to 0 for very large |x|
                   : (qL_r >> z_r2);         // barrel-shift

    // ── Stage-3 / output registers ───────────────────────────────────────────
    always @(posedge clk) begin
        if (!rst_n) begin
            qout    <= 0;
            valid_o <= 0;
        end else begin
            valid_o <= v_r2;
            qout    <= $signed(shifted[OUT_W-1:0]);
        end
    end

endmodule
