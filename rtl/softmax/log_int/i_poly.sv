// =============================================================================
// Module : i_poly
// Description : Integer-only computation of second-order polynomial a(x+b)^2 + c
//
//   Algorithm (I-POLY):
//     Given quantized input q and scaling factor S (so x = q * S), and
//     fixed polynomial coefficients a, b, c, compute:
//
//         qb   = floor(b / S)          -- quantized shift for b
//         qc   = floor(c / (a * S^2))  -- quantized shift for c
//         Sout = floor(a * S^2)        -- output scaling factor
//         qout = (q + qb)^2 + qc       -- quantized output
//
//     such that:  qout * Sout ≈ a*(x + b)^2 + c
//
//   All arithmetic is integer-only (no division or floating point at runtime).
//   The three coefficient parameters (QB, QC, SOUT) are pre-computed externally
//   and passed in as parameters at synthesis/elaboration time.
//
// Parameters:
//   DATA_W  – bit-width of the input quantized value q  (default 8)
//   COEFF_W – bit-width of QB and QC pre-computed coefficients (default 16)
//   OUT_W   – bit-width of qout result (default 32; must be wide enough to
//             hold (q + qb)^2 + qc without overflow)
//   QB      – pre-computed floor(b / S),       signed integer
//   QC      – pre-computed floor(c / (a*S^2)), signed integer
//   SOUT    – pre-computed floor(a * S^2),     positive integer (output scale)
//
// Ports:
//   clk     – clock (output is registered, 1-cycle latency)
//   rst_n   – active-low synchronous reset
//   valid_i – pulse high for one cycle when q_in is valid
//   q_in    – quantized input x/S  (signed)
//   qout    – quantized polynomial output  (signed)
//   sout    – output scaling factor (constant, driven combinatorially)
//   valid_o – high for one cycle when qout is valid (= valid_i delayed 1 cycle)
// =============================================================================

module i_poly #(
    parameter integer DATA_W  = 8,   // width of q_in
    parameter integer COEFF_W = 16,  // width of QB, QC coefficients
    parameter integer OUT_W   = 32,  // width of qout output

    // Pre-computed integer coefficients (set these from your offline calibration)
    parameter signed [COEFF_W-1:0] QB   =  0,  // floor(b / S)
    parameter signed [COEFF_W-1:0] QC   =  0,  // floor(c / (a * S^2))
    parameter        [COEFF_W-1:0] SOUT =  1   // floor(a * S^2)
)(
    input  wire                   clk,
    input  wire                   rst_n,

    input  wire                   valid_i,
    input  wire signed [DATA_W-1:0]  q_in,   // quantized input  (q = x / S)

    output reg  signed [OUT_W-1:0]   qout,   // quantized output
    output wire        [COEFF_W-1:0] sout,   // output scaling factor (constant)
    output reg                        valid_o // output valid flag
);

    // -------------------------------------------------------------------------
    // sout is a constant -- wire it straight to the parameter
    // -------------------------------------------------------------------------
    assign sout = SOUT;

    // -------------------------------------------------------------------------
    // Internal signals (wider to prevent intermediate overflow)
    // -------------------------------------------------------------------------
    // Sum stage : q_in + QB  (sign-extend both operands to COEFF_W bits)
    wire signed [COEFF_W-1:0] sum;
    assign sum = {{(COEFF_W - DATA_W){q_in[DATA_W-1]}}, q_in}   // sign-extend q_in
                 + QB;

    // Square stage : sum^2   (result width = 2*COEFF_W bits)
    wire signed [2*COEFF_W-1:0] sq;
    assign sq = sum * sum;

    // Add QC stage : sq + QC (sign-extend QC to 2*COEFF_W)
    wire signed [2*COEFF_W-1:0] result_full;
    assign result_full = sq + {{(2*COEFF_W - COEFF_W){QC[COEFF_W-1]}}, QC};

    // -------------------------------------------------------------------------
    // Output register  (1-cycle pipeline)
    // -------------------------------------------------------------------------
    always @(posedge clk) begin
        if (!rst_n) begin
            qout    <= {OUT_W{1'b0}};
            valid_o <= 1'b0;
        end else begin
            valid_o <= valid_i;
            if (valid_i)
                // Truncate to output width (designer must ensure OUT_W is sufficient)
                qout <= result_full[OUT_W-1:0];
        end
    end

endmodule
