// =============================================================================
// isqrt_log_lut
// =============================================================================
// 560-entry log-indexed LUT that returns a fixed-point approximation of
// 1/sqrt(var) for integer variance values encountered during I-BERT LayerNorm.
//
// Bit-exact partner to software_verifications/layernorm/ln_golden_gen.py
//   isqrt_log_lut_op() / build_isqrt_log_lut().
//
// Address layout:
//   addr = E × 16 + M
//   where:
//     E = floor(log2(var_in)) clamped to [0, LUT_MAX_EXP=34]
//         (found by scanning for the highest set bit - CLZ-style priority enc)
//     M = 4-bit mantissa = (var_in >> max(0, E − 4)) & 0xF
//         (top 4 bits of the significand, provides sub-octave interpolation)
//
// Pipeline (1-cycle):
//   Cycle 0: CLZ / exponent + variable register (e_clamped_q, var_q, zero_q)
//   Cycle 0 (comb after ff): mantissa extraction, addr formation, ROM lookup
//   Result data is combinational off the registered e_clamped_q.
//
// Special case:
//   var_in == 0 --> data = 16'hFFFF (maximum value, avoids divide-by-zero;
//   this can only happen if all input activations are identical).
//
// ROM loading:
//   Under synthesis: bare filename `isqrt_log_rom.mem` (relative to Vivado
//   project root where $readmemh searches).
//   Under simulation: probes "isqrt_log_rom.mem" first (for testbenches run
//   from rtl/layer_norm/), falling back to "rtl/layer_norm/isqrt_log_rom.mem".
//
// Upstream: layer_norm.sv (MATH_PIPE FSM stage, provides 40-bit variance)
// Downstream: layer_norm.sv STREAM_OUT (multiplied by γ to form isqrt factor)
// =============================================================================

module isqrt_log_lut #(
    parameter int VAR_W       = 40,
    parameter int LUT_MAX_EXP = 34,
    parameter int LUT_MANT_B  = 4,
    parameter int LUT_SIZE    = (LUT_MAX_EXP + 1) * (1 << LUT_MANT_B)  // 560
)(
    input  logic             clk,
    input  logic             rst_n,
    input  logic [VAR_W-1:0] var_in,
    output logic [15:0]      data
);

    // ROM
    logic [15:0] rom [LUT_SIZE];
    initial begin
`ifdef SYNTHESIS
        $readmemh("isqrt_log_rom.mem", rom);
`else
        int rom_fd;
        rom_fd = $fopen("isqrt_log_rom.mem", "r");
        if (rom_fd != 0) begin
            $fclose(rom_fd);
            $readmemh("isqrt_log_rom.mem", rom);
        end else begin
            $readmemh("rtl/layer_norm/isqrt_log_rom.mem", rom);
        end
`endif
    end

    // CLZ-style priority encoder: e_raw = index of the highest set bit.
    // For a VAR_W-bit input this is equivalent to floor(log2(var_in)).
    logic [5:0] e_raw;
    always_comb begin
        e_raw = 6'd0;
        for (int b = 0; b < VAR_W; b++) begin
            if (var_in[b]) e_raw = 6'(b);
        end
    end

    logic [5:0] e_clamped_d;
    logic [5:0] e_clamped_q;
    logic [VAR_W-1:0] var_q;
    logic             zero_q;
    assign e_clamped_d = (e_raw > 6'(LUT_MAX_EXP)) ? 6'(LUT_MAX_EXP) : e_raw;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            e_clamped_q <= '0;
            var_q       <= '0;
            zero_q      <= 1'b1;
        end else begin
            e_clamped_q <= e_clamped_d;
            var_q       <= var_in;
            zero_q      <= (var_in == '0);
        end
    end

    // Mantissa extraction: (var_in >> max(0, e − LUT_MANT_B)) & 0xF.
    // Shift removes sub-significant bits; masking keeps only the 4 mantissa bits.
    logic [5:0] shift_amt;
    assign shift_amt = (e_clamped_q > 6'(LUT_MANT_B)) ? (e_clamped_q - 6'(LUT_MANT_B))
                                                      : 6'd0;

    logic [VAR_W-1:0] mant_full;
    assign mant_full = var_q >> shift_amt;
    logic [LUT_MANT_B-1:0] mant;
    assign mant = mant_full[LUT_MANT_B-1:0];

    // addr = E * 16 + M.  Since 1 << LUT_MANT_B == 16, this is a simple
    // concatenation {e_clamped_q[4:0], mant[3:0]} - no multiplier required.
    logic [$clog2(LUT_SIZE)-1:0] addr;
    assign addr = {e_clamped_q, mant};

    always_comb begin
        if (zero_q) data = 16'hFFFF;
        else              data = rom[addr];
    end

endmodule
