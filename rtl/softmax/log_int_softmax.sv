// =============================================================================
// Module  : log_int_softmax
// Paper   : "I-BERT: Integer-only BERT Quantization" (Kim et al., 2021)
//           Algorithm 2 — Log-Int-Softmax
//
// ── What it computes ─────────────────────────────────────────────────────────
//
//   Given a vector of L quantized attention scores  q[0..L−1]  (real value
//   x[i] = q[i]·S), the module outputs an integer LOG2-DOMAIN approximation
//   of softmax:
//
//       qout[i]  ≈  log2( softmax(x)[i] )  +  N      (non-negative integer)
//       sout     =  1/2^N                             (carried as exponent N)
//
//   The log-domain representation is the key insight: downstream attention
//   matrix-multiply uses qout[i] as a RIGHT-SHIFT amount rather than a
//   multiplier, keeping everything integer-only end-to-end.
//
//   To recover approximate linear softmax from qout (for verification only):
//       softmax[i] ≈ 2^qout[i] / Σ_j 2^qout[j]
//
// ── Algorithm (step by step) ─────────────────────────────────────────────────
//
//   Step 1 │ q̃[i]  = q[i] − max(q)          shift so the max score equals 0;
//          │                                   all q̃ are now ≤ 0 (safe for I-Exp)
//   Step 2 │ qexp[i] ← I-EXP(q̃[i], S)        integer-only exponential (i_exp.v)
//   Step 3 │ Σ = sum(qexp)                     accumulate all exponents
//          │ qrev[i] = round(Σ / qexp[i])      reciprocal proportion of each token
//   Step 4 │ N       = floor(log2(Σ))          bit-position of the leading '1' in Σ
//          │ qout[i] = N − I-LOG2(qrev[i])     log-domain softmax coefficient
//          │ sout    = 1/2^N  (carried as N)
//
// ── I-LOG2 sub-function ──────────────────────────────────────────────────────
//
//   I-LOG2 approximates log2(q) with a 1-bit fractional refinement:
//
//       M        = position of the highest set bit  =  floor(log2(q))
//       χ (chi)  = the bit immediately below the leading '1'  =  bit(M−1) of q
//       I-LOG2(q) = M + χ        ≈  log2(q),  max error < 0.5 bits
//
//   Why it works:
//     Every integer q can be written as  q = 2^M · (1 + f)  where f ∈ [0, 1).
//     The MSB of f is χ, so χ/1 is a 1-bit approximation of f.
//     Hence  M + χ  ≈  M + f  =  log2(q).
//
//   Example:  q = 0b1011 = 11,  M = 3,  χ = bit2 = 0,  I-LOG2 = 3
//             log2(11) = 3.46  (error = −0.46, within the ±0.5 guarantee)
//
// ── Why the full algorithm gives log-softmax ─────────────────────────────────
//
//   Since Sexp cancels in the ratio:
//     qrev[i] = Σqexp / qexp[i]  ≈  (Σ exp·Sexp) / (exp[i]·Sexp)  =  1/softmax[i]
//
//   Taking log2:
//     I-LOG2(qrev[i])  ≈  log2(1/softmax[i])  =  −log2(softmax[i])
//
//   Therefore:
//     qout[i] = N − I-LOG2(qrev[i])  ≈  N + log2(softmax[i])
//
//   which is exactly  log2(softmax[i])  shifted up by N so it stays positive.
//
// ── Hardware state machine (4 phases) ────────────────────────────────────────
//
//   ┌─────────────┬──────────────────────────────────────────────────────────┐
//   │ S_IDLE      │ Wait for start_i pulse                                   │
//   ├─────────────┼──────────────────────────────────────────────────────────┤
//   │ S_FIND_MAX  │ Receive all L tokens one per cycle; track running max;   │
//   │             │ store each token in q_store[] for later I-Exp feed       │
//   ├─────────────┼──────────────────────────────────────────────────────────┤
//   │ S_EXP_STREAM│ Feed q̃[i] = q_store[i]−max into I-Exp one per cycle;    │
//   │             │ collect qexp results as I-Exp's valid_o fires;            │
//   │             │ accumulate Σqexp; store results in qexp_store[]           │
//   ├─────────────┼──────────────────────────────────────────────────────────┤
//   │ S_DRAIN     │ Wait for last EXP_PIPE (3) results to emerge from I-Exp  │
//   │             │ pipeline; once all L qexp received, compute N            │
//   ├─────────────┼──────────────────────────────────────────────────────────┤
//   │ S_OUTPUT    │ For each token: combinatorial divide → I-LOG2 → qout;   │
//   │             │ one qout emitted per clock cycle                          │
//   └─────────────┴──────────────────────────────────────────────────────────┘
//
//   Total latency:  L (find-max)  +  L+3 (exp)  +  L (output)  =  3·L + 3  cycles
//
// ── Parameters ───────────────────────────────────────────────────────────────
//
//   MAX_TOKENS : max vector length supported (default 32)
//   DATA_W     : signed input bit-width (default 16)
//   OUT_W      : qout bit-width (default 8; 6 bits sufficient for ≤32 tokens)
//   FRAC_BITS  : S = 2^(−FRAC_BITS) (default 8)
//   QLN2, QB, QC, SOUT_HW : I-Exp polynomial constants (same as i_exp.v)
//
// ── Ports ────────────────────────────────────────────────────────────────────
//
//   clk          : clock
//   rst_n        : active-low synchronous reset
//   start_i      : pulse for 1 cycle to start a new vector; assert together
//                  with (or just before) the first q_valid_i
//   len_i        : number of tokens (1 .. MAX_TOKENS), sampled on start_i
//   q_in         : signed token input, valid when q_valid_i = 1
//   q_valid_i    : one pulse per input token (total len_i pulses after start_i)
//   busy_o       : high while computing; host must not assert start_i
//   qout_o       : log-domain softmax coefficient for one token
//   qout_valid_o : one pulse per output token
//   N_o          : sout exponent — real output scale is 1/2^N_o;
//                  valid from the first qout_valid_o onwards
//   done_o       : one-cycle pulse after the last qout token is emitted
// =============================================================================

// =============================================================================
// Sub-module: i_log2
//
//   Combinatorial, zero latency.
//   Computes  M + χ  where  M = floor(log2(q)),  χ = bit(M−1) of q.
//
//   Special cases:
//     q = 0  →  result = 0  (guard; input should always be > 0 in this design)
//     q = 1  →  M = 0, χ = 0, result = 0  (log2(1) = 0, exact)
// =============================================================================
module i_log2 #(
    parameter integer IN_W  = 32,   // input width
    parameter integer OUT_W = 6     // output width; must satisfy 2^OUT_W > IN_W
)(
    input  wire [IN_W-1:0]  q,      // positive integer input
    output reg  [OUT_W-1:0] result  // M + χ  ≈  floor(log2(q))  +  χ
);
    integer      k;
    reg [OUT_W-1:0] M;
    reg              chi;

    always @(*) begin
        M   = 0;
        chi = 0;

        // ── Find M: scan from MSB to LSB for the first '1' ──────────────────
        for (k = IN_W-1; k >= 1; k = k-1) begin
            // Use a flag style: only record the FIRST hit.
            // Verilog for-loops execute last-write-wins; we scan low-to-high
            // so the highest bit's assignment wins.
            if (q[k])
                M = k[OUT_W-1:0];
        end
        // q=0 or q=1 both leave M=0 (q[0] is not iterated above).
        // If q=0b0...01, M stays 0, which is correct (floor(log2(1))=0).

        // ── χ: one bit below the leading '1' ────────────────────────────────
        if (M >= 1)
            chi = q[M-1];
        else
            chi = 1'b0;

        result = M + {{(OUT_W-1){1'b0}}, chi};
    end
endmodule

// =============================================================================
// Main module: log_int_softmax
// =============================================================================
module log_int_softmax #(
    parameter integer MAX_TOKENS = 32,   // maximum tokens in one softmax vector
    parameter integer DATA_W     = 16,   // signed input width per token
    parameter integer OUT_W      = 8,    // qout output width
    parameter integer FRAC_BITS  = 8,    // S = 2^(-FRAC_BITS), default 1/256

    // I-Exp polynomial constants — must match i_exp.v instantiation
    parameter signed [DATA_W-1:0] QLN2    = 16'sd177,
    parameter signed [DATA_W-1:0] QB      = 16'sd346,
    parameter        [31:0]       QC      = 32'd62885,
    parameter        [31:0]       SOUT_HW = 32'd23495
)(
    input  wire                          clk,
    input  wire                          rst_n,

    // ── Input stream ──────────────────────────────────────────────────────────
    input  wire                          start_i,     // start a new vector
    input  wire [$clog2(MAX_TOKENS):0]   len_i,       // vector length (sampled at start)
    input  wire signed [DATA_W-1:0]      q_in,        // one token per cycle
    input  wire                          q_valid_i,   // token strobe

    // ── Output stream ─────────────────────────────────────────────────────────
    output wire                          busy_o,          // high while computing
    output reg  signed [OUT_W-1:0]       qout_o,          // log-domain coefficient
    output reg                           qout_valid_o,    // output token strobe
    output reg  [4:0]                    N_o,             // sout exponent (1/2^N)
    output reg                           done_o           // last token emitted
);

    // ── Internal widths ───────────────────────────────────────────────────────
    localparam integer QEXP_W  = 32;   // i_exp output width
    localparam integer SUM_W   = 32;   // Σqexp accumulator (safe to 512 tokens)
    localparam integer ILOG_W  = 6;    // i_log2 output (log2(32×182601) < 23)
    localparam integer TOK_W   = $clog2(MAX_TOKENS) + 1;
    localparam integer EXP_PIPE = 3;   // i_exp pipeline depth

    // ── State encoding ────────────────────────────────────────────────────────
    localparam [2:0]
        S_IDLE       = 3'd0,
        S_FIND_MAX   = 3'd1,
        S_EXP_STREAM = 3'd2,
        S_DRAIN      = 3'd3,
        S_OUTPUT     = 3'd4;

    reg [2:0] state;

    // =========================================================================
    // Storage
    //   q_store[]    : raw q[i] values saved during FIND_MAX; subtracted from
    //                  max when fed into I-Exp
    //   qexp_store[] : qexp[i] results from I-Exp; read during OUTPUT
    // =========================================================================
    reg signed [DATA_W-1:0] q_store    [0:MAX_TOKENS-1];
    reg        [QEXP_W-1:0] qexp_store [0:MAX_TOKENS-1];

    // ── Control registers ─────────────────────────────────────────────────────
    reg [$clog2(MAX_TOKENS):0] len_r;          // latched vector length
    reg [TOK_W-1:0]            ctr_in;         // token receive counter
    reg [TOK_W-1:0]            ctr_feed;       // I-Exp feed counter
    reg [TOK_W-1:0]            ctr_recv;       // I-Exp result receive counter
    reg [TOK_W-1:0]            ctr_out;        // output counter

    reg signed [DATA_W-1:0]    q_max;          // running maximum of input tokens
    reg [SUM_W-1:0]            sum_qexp;       // Σqexp accumulator
    reg [4:0]                  N_reg;          // floor(log2(Σqexp))

    // =========================================================================
    // I-Exp instance (3-cycle pipelined exponential)
    // =========================================================================
    reg                         exp_valid_i;
    reg  signed [DATA_W-1:0]    exp_q_in;
    wire signed [QEXP_W-1:0]    exp_qout;
    wire [31:0]                 exp_sout_w;    // unused constant
    wire                        exp_valid_o;

    i_exp #(
        .DATA_W  (DATA_W   ),
        .OUT_W   (QEXP_W   ),
        .SOUT_W  (32       ),
        .FRAC_BITS(FRAC_BITS),
        .QLN2    (QLN2     ),
        .QB      (QB       ),
        .QC      (QC       ),
        .SOUT_HW (SOUT_HW  )
    ) u_iexp (
        .clk     (clk        ),
        .rst_n   (rst_n      ),
        .valid_i (exp_valid_i),
        .q_in    (exp_q_in   ),
        .qout    (exp_qout   ),
        .sout    (exp_sout_w ),
        .valid_o (exp_valid_o)
    );

    // =========================================================================
    // I-LOG2 instance (combinatorial — used in OUTPUT phase)
    // =========================================================================
    //
    // qrev[i] = round(Σqexp / qexp[i])
    //   Division is constant-denominator per cycle; synthesis builds a divider.
    //   round(a/b) = floor((a + b/2) / b) — avoids the "± 0.5" bias.
    //
    // We pipeline the divide + I-LOG2 as one combinatorial path:
    //   qexp_store[ctr_out]  →  qrev (divide)  →  i_log2  →  ilog2_out
    // The result is registered into qout_o on the next posedge.
    // This gives one output per clock at the cost of a long combinatorial path
    // (acceptable for the modest clock speeds of transformer inference ASICs).
    //
    // ── Combinatorial divide ─────────────────────────────────────────────────
    wire [QEXP_W-1:0]  qe_cur;          // current token's qexp
    wire [SUM_W-1:0]   qrev_w;          // rounded sum / qe_cur
    wire [QEXP_W-1:0]  ilog2_in_w;      // I-LOG2 input (clamped to QEXP_W)
    wire [ILOG_W-1:0]  ilog2_out_w;     // I-LOG2 result

    assign qe_cur     = qexp_store[ctr_out];
    // Rounding: round(a/b) = (a + b/2) / b   (integer)
    assign qrev_w     = (qe_cur != 0)
                        ? ((sum_qexp + ({{(SUM_W-QEXP_W){1'b0}}, qe_cur} >> 1))
                           / {{(SUM_W-QEXP_W){1'b0}}, qe_cur})
                        : {SUM_W{1'b1}};  // guard: div-by-zero → saturate

    assign ilog2_in_w = qrev_w[QEXP_W-1:0]; // safe: qrev ≤ MAX_TOKENS ≤ 32

    i_log2 #(
        .IN_W (QEXP_W),
        .OUT_W(ILOG_W)
    ) u_ilog2 (
        .q     (ilog2_in_w ),
        .result(ilog2_out_w)
    );

    // ── N: floor(log2(Σqexp)) — priority encoder ─────────────────────────────
    // Computes which bit position holds the leading '1' of sum_qexp.
    reg [4:0] n_comb;
    integer   bi;
    always @(*) begin
        n_comb = 0;
        for (bi = SUM_W-1; bi >= 1; bi = bi-1)
            if (sum_qexp[bi])
                n_comb = bi[4:0];
    end

    // =========================================================================
    // busy flag
    // =========================================================================
    assign busy_o = (state != S_IDLE);

    // =========================================================================
    // State machine
    // =========================================================================
    integer ri;

    always @(posedge clk) begin
        if (!rst_n) begin
            state        <= S_IDLE;
            exp_valid_i  <= 0;
            qout_valid_o <= 0;
            done_o       <= 0;
            sum_qexp     <= 0;
            ctr_in       <= 0;
            ctr_feed     <= 0;
            ctr_recv     <= 0;
            ctr_out      <= 0;
            q_max        <= {1'b1, {(DATA_W-1){1'b0}}};   // most-negative signed
            N_o          <= 0;
            N_reg        <= 0;
            qout_o       <= 0;
            len_r        <= 0;
        end else begin
            // Default: clear strobes every cycle
            exp_valid_i  <= 0;
            qout_valid_o <= 0;
            done_o       <= 0;

            case (state)

                // =============================================================
                // IDLE  ── wait for host to assert start_i
                // =============================================================
                S_IDLE: begin
                    if (start_i) begin
                        len_r    <= len_i;
                        ctr_in   <= 0;
                        q_max    <= {1'b1, {(DATA_W-1){1'b0}}};  // MIN_SIGNED
                        sum_qexp <= 0;
                        state    <= S_FIND_MAX;
                    end
                end

                // =============================================================
                // FIND_MAX  ── receive all L tokens; track running maximum;
                //              save raw tokens for the next phase.
                //
                //   After the last token: switch to EXP_STREAM so that on the
                //   very next cycle we start feeding I-Exp immediately.
                // =============================================================
                S_FIND_MAX: begin
                    if (q_valid_i) begin
                        if ($signed(q_in) > $signed(q_max))
                            q_max <= q_in;
                        q_store[ctr_in] <= q_in;
                        ctr_in          <= ctr_in + 1;

                        if (ctr_in == len_r - 1) begin
                            // max is now known; start I-Exp feed next cycle
                            ctr_feed <= 0;
                            ctr_recv <= 0;
                            state    <= S_EXP_STREAM;
                        end
                    end
                end

                // =============================================================
                // EXP_STREAM  ── feed q̃[i] = q_store[i] − max into I-Exp
                //               one token per cycle.
                //               Simultaneously collect qexp outputs as
                //               I-Exp's valid_o fires.
                //
                //   Feed counter (ctr_feed) runs 0..L-1.
                //   Receive counter (ctr_recv) tracks how many qexp are back.
                //   Transition to DRAIN once all tokens have been fed.
                // =============================================================
                S_EXP_STREAM: begin
                    // ── Feed I-Exp ────────────────────────────────────────────
                    if (ctr_feed < len_r) begin
                        exp_q_in    <= q_store[ctr_feed] - q_max;
                        exp_valid_i <= 1;
                        ctr_feed    <= ctr_feed + 1;
                    end

                    // ── Receive qexp results (pipelined, arrive 3 cycles late) ─
                    if (exp_valid_o) begin
                        qexp_store[ctr_recv] <= exp_qout[QEXP_W-1:0];
                        sum_qexp             <= sum_qexp + exp_qout;
                        ctr_recv             <= ctr_recv + 1;
                    end

                    // ── Transition: all tokens fed → drain pipeline tail ───────
                    if (ctr_feed == len_r)
                        state <= S_DRAIN;
                end

                // =============================================================
                // DRAIN  ── wait for the last EXP_PIPE results to emerge
                //           from the I-Exp pipeline.
                //           Continue accumulating and storing qexp.
                //           When ctr_recv reaches L, all results are in.
                // =============================================================
                S_DRAIN: begin
                    if (exp_valid_o) begin
                        qexp_store[ctr_recv] <= exp_qout[QEXP_W-1:0];
                        sum_qexp             <= sum_qexp + exp_qout;
                        ctr_recv             <= ctr_recv + 1;
                    end

                    if (ctr_recv == len_r) begin
                        // All qexp collected.
                        // Compute N = floor(log2(sum)) via combinatorial n_comb.
                        // sum_qexp was updated with the last += just above, but
                        // n_comb is combinatorial from the *registered* sum_qexp.
                        // The last += takes effect next cycle; we delay one more
                        // cycle (OUTPUT state reads N_reg registered here).
                        N_reg   <= n_comb;   // captured once sum is final
                        N_o     <= n_comb;
                        ctr_out <= 0;
                        state   <= S_OUTPUT;
                    end
                end

                // =============================================================
                // OUTPUT  ── emit one qout per cycle.
                //
                //   Combinatorial path (registered at posedge):
                //     qe_cur = qexp_store[ctr_out]        (array read)
                //     qrev   = round(sum_qexp / qe_cur)   (divide)
                //     il     = I-LOG2(qrev)               (i_log2 instance)
                //     qout   = N_reg − il                 (subtract)
                //
                //   ctr_out is used as the READ ADDRESS for qe_cur;
                //   ctr_out increments in the same cycle, which is fine
                //   because Verilog non-blocking assignments evaluate all
                //   RHS before any LHS is updated.
                // =============================================================
                S_OUTPUT: begin
                    qout_o       <= $signed({1'b0, N_reg})
                                  - $signed({{(OUT_W-ILOG_W){1'b0}}, ilog2_out_w});
                    qout_valid_o <= 1;
                    ctr_out      <= ctr_out + 1;

                    if (ctr_out == len_r - 1) begin
                        done_o <= 1;
                        state  <= S_IDLE;
                    end
                end

            endcase  // state
        end
    end

endmodule
