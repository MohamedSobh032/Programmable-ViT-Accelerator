"""
LayerNorm golden-vector generator — Config C2 (locked).

Bit-exact Python model of rtl/layer_norm/layer_norm.sv (C2 redesign:
I-BERT variance + 560-entry log-scaled isqrt LUT + signed Q1.7 M_gamma
+ INT16 b_int + global per-LN n_gamma + zero-points both input/output).

Produces .mem files consumed by tests/layer_norm/tb_layer_norm.sv:
  tests/layer_norm/golden/ln_input.mem    one 128-bit hex/line per input chunk
                                          (raw INT8, NOT centered by z_x)
  tests/layer_norm/golden/ln_params.mem   one 384-bit hex/line per param chunk
                                          (low 128 = signed M_gamma INT8 ×16,
                                           high 256 = signed b_int INT16 ×16)
  tests/layer_norm/golden/ln_golden.mem   one 128-bit hex/line per output chunk
  tests/layer_norm/golden/ln_cfg.mem      one 32-bit hex/line per phase:
                                          {n_gamma[20:16], z_y[15:8], z_x[7:0]}
  rtl/layer_norm/isqrt_log_rom.mem        560-entry, 16-bit ROM image

Layout convention inside each packed word: element 0 in low bits,
element N-1 in high bits.

Phases (must stay in lock-step with tb_layer_norm.sv):
  P1 (4 ops):  C=96 , gamma=signed, beta=0,    n_gamma=7, z_x=0,  z_y=0
  P2 (1 op):   C=96 , gamma=2x P1,  beta=0,    n_gamma=6, z_x=0,  z_y=0
  P3 (1 op):   C=96 , gamma=P1,     beta=8,    n_gamma=7, z_x=4,  z_y=-3
  P4 (1 op):   C=192, gamma=P1[:],  beta=0,    n_gamma=7, z_x=0,  z_y=0
"""

from __future__ import annotations
from pathlib import Path
import math

CHUNK = 16
DATA_W = 8

# ---------------------------------------------------------------------------
# log-LUT (mirrors rtl/layer_norm/isqrt_log_lut.sv exactly)
# ---------------------------------------------------------------------------
LUT_MAX_EXP = 34          # E in 0..34 → 35 buckets
LUT_MANT_BITS = 4         # 16 mantissa bins per bucket
LUT_SIZE = (LUT_MAX_EXP + 1) * (1 << LUT_MANT_BITS)   # 35 * 16 = 560


def build_isqrt_log_lut():
    """Build the 560-entry ROM. Address = (E * 16 + M)."""
    n_mant = 1 << LUT_MANT_BITS
    lut = []
    for e in range(LUT_MAX_EXP + 1):
        for m in range(n_mant):
            if e >= LUT_MANT_BITS:
                val = ((n_mant) | m) << (e - LUT_MANT_BITS)
            else:
                val = m
            val = max(val, 1)
            lut.append(min(int(round(65536.0 / math.sqrt(val))), 0xFFFF))
    return lut


ISQRT_LOG_LUT = build_isqrt_log_lut()
assert len(ISQRT_LOG_LUT) == LUT_SIZE


def leading_bit_pos(x: int) -> int:
    """Return floor(log2(x)) for x>=1 (CLZ-style position of highest set bit)."""
    if x <= 0:
        return 0
    return x.bit_length() - 1


def isqrt_log_lut_op(var_in: int) -> int:
    """Bit-exact lookup. var_in is a non-negative integer (≤ 40 bits)."""
    if var_in <= 0:
        return 0xFFFF
    e = leading_bit_pos(var_in)
    if e > LUT_MAX_EXP:
        e = LUT_MAX_EXP
    n_mant = 1 << LUT_MANT_BITS
    shift_amt = max(0, e - LUT_MANT_BITS)
    mant = (var_in >> shift_amt) & (n_mant - 1)
    addr = e * n_mant + mant
    if addr >= LUT_SIZE:
        addr = LUT_SIZE - 1
    return ISQRT_LOG_LUT[addr]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def sext(value: int, width: int) -> int:
    mask = (1 << width) - 1
    value &= mask
    sign = 1 << (width - 1)
    return (value ^ sign) - sign


def to_signed_byte(x: int) -> int:
    return sext(x & 0xFF, 8)


def sat(v: int, bits: int) -> int:
    hi = (1 << (bits - 1)) - 1
    lo = -(1 << (bits - 1))
    return min(hi, max(lo, v))


# ---------------------------------------------------------------------------
# C2 LayerNorm operation — bit-exact reference for the RTL datapath
# ---------------------------------------------------------------------------
def layer_norm_op_c2(x, M_gamma_signed, b_int, n_gamma, z_x, z_y):
    """
    x              : list[int]  raw INT8 inputs (length C, multiple of CHUNK)
    M_gamma_signed : list[int]  signed Q1.7 INT8 gamma encoding (length C)
    b_int          : list[int]  signed INT16 beta encoding      (length C)
    n_gamma        : int        global shift for this LN instance (0..30)
    z_x            : int        signed INT8 input zero-point
    z_y            : int        signed INT8 output zero-point

    Returns        : list[int]  INT8 outputs (length C)
    """
    n = len(x)
    assert n == len(M_gamma_signed) == len(b_int)
    assert n % CHUNK == 0
    C = n

    qc = [int(v) - int(z_x) for v in x]

    acc_sum    = sum(qc)
    acc_sum_sq = sum(v * v for v in qc)

    var = C * acc_sum_sq - acc_sum * acc_sum
    if var < 0:
        var = 0
    var &= (1 << 40) - 1

    isqrt_val = isqrt_log_lut_op(var)

    total_s = 16 + int(n_gamma)
    half = 1 << (total_s - 1)

    out = []
    for i in range(C):
        dev = C * qc[i] - acc_sum
        prod = dev * isqrt_val
        prod_g = prod * int(M_gamma_signed[i])
        s = prod_g + half
        # Python's `>>` on negative ints is arithmetic (floor) shift, matches RTL `>>>`.
        y_int = (s >> total_s) + int(b_int[i]) + int(z_y)
        out.append(sat(y_int, 8))
    return out


def layer_norm_op(x, gamma_signed, b_int, packed_cfg):
    """
    Backward-compat shim used by software_verifications/top/gen_verify.py.

    `packed_cfg` is a 32-bit packed config word with the layout used by
    ln_cfg.mem and the controller register file:
        bits[7:0]   = z_x  (signed INT8, two's complement byte)
        bits[15:8]  = z_y  (signed INT8, two's complement byte)
        bits[20:16] = n_gamma (5-bit unsigned)
    """
    z_x = sext((packed_cfg >> 0) & 0xFF, 8)
    z_y = sext((packed_cfg >> 8) & 0xFF, 8)
    n_g = (packed_cfg >> 16) & 0x1F
    return layer_norm_op_c2(x, gamma_signed, b_int, n_g, z_x, z_y)


# ---------------------------------------------------------------------------
# .mem helpers
# ---------------------------------------------------------------------------
def pack_chunk_hex(values):
    """16 INT8 elements → 128-bit hex word (element 0 in low bits)."""
    assert len(values) == CHUNK
    word = 0
    for i, v in enumerate(values):
        word |= ((v & 0xFF) << (i * 8))
    return f"{word:032x}"


def pack_param_row_hex(gamma_chunk, beta_chunk):
    """
    Pack one ln_param_buf row.
      Low  128 bits = 16× INT8 signed M_gamma (element 0 in low byte)
      High 256 bits = 16× INT16 signed b_int  (element 0 in low 16 bits)
    Total = 384 bits.
    """
    assert len(gamma_chunk) == CHUNK and len(beta_chunk) == CHUNK
    word = 0
    for i, v in enumerate(gamma_chunk):
        word |= ((v & 0xFF) << (i * 8))
    base = CHUNK * DATA_W
    for i, v in enumerate(beta_chunk):
        word |= ((v & 0xFFFF) << (base + i * 16))
    return f"{word:096x}"


def pack_cfg_word(z_x: int, z_y: int, n_gamma: int) -> int:
    return ((z_x & 0xFF)
            | ((z_y & 0xFF) << 8)
            | ((n_gamma & 0x1F) << 16))


# ---------------------------------------------------------------------------
# Calibration helper used by gen_verify.py: pick (M_gamma_signed, b_int,
# n_gamma) for given fp γ,β by emulating the freeze() path of
# QIntLayerNorm_HW with q1_signed/global.
# ---------------------------------------------------------------------------
def freeze_gamma_beta(gamma_fp, beta_fp, s_y):
    """
    Return (M_gamma_signed list[int], b_int list[int], n_gamma int).
    """
    qbits = 8
    qbits_eff = qbits - 1
    a_fp = [g / s_y for g in gamma_fp]
    abs_max = max(abs(x) for x in a_fp) if a_fp else 1.0
    if abs_max == 0:
        global_exp = 0
    else:
        _, global_exp = math.frexp(abs_max)
    n_gamma = max(0, qbits_eff - global_exp)
    scale = 1 << n_gamma
    M_gamma = []
    for v in a_fp:
        m = int(round(v * scale))
        m = max(-(1 << qbits_eff), min((1 << qbits_eff) - 1, m))
        M_gamma.append(m)
    b_int = [int(round(b / s_y)) for b in beta_fp]
    b_int = [max(-(1 << 15), min((1 << 15) - 1, b)) for b in b_int]
    return M_gamma, b_int, n_gamma


# ---------------------------------------------------------------------------
# Build the same test matrices used by tb_layer_norm.sv
# ---------------------------------------------------------------------------
def build_matrix_96():
    rows = [[0] * 96 for _ in range(4)]
    rows[0] = [to_signed_byte(i) for i in range(96)]
    rows[1] = [42] * 96
    rows[2] = [50 if (i % 2 == 0) else -50 for i in range(96)]
    pattern = [
         10, -20,  30, -40,  50, -60,  70, -80,
         15, -25,  35, -45,  55, -65,  75, -85,
         12, -22,  32, -42,  52, -62,  72, -82,
          5, -15,  25, -35,  45, -55,  65, -75,
         11, -21,  31, -41,  51, -61,  71, -81,
          8, -18,  28, -38,  48, -58,  68, -78,
         13, -23,  33, -43,  53, -63,  73, -83,
          7, -17,  27, -37,  47, -57,  67, -77,
          9, -19,  29, -39,  49, -59,  69, -79,
         14, -24,  34, -44,  54, -64,  74, -84,
          6, -16,  26, -36,  46, -56,  66, -76,
          4, -14,  24, -34,  44, -54,  64, -74,
    ]
    rows[3] = pattern
    return rows


def build_matrix_192():
    return [to_signed_byte(i) for i in range(192)]


# ---------------------------------------------------------------------------
# Phase definitions
# ---------------------------------------------------------------------------
def build_phases():
    m96 = build_matrix_96()
    m192 = build_matrix_192()

    g_p1 = [16 if (i % 2 == 0) else -12 for i in range(96)]
    b_p1 = [0] * 96

    g_p2 = [2 * v for v in g_p1]
    b_p2 = [0] * 96

    g_p3 = list(g_p1)
    b_p3 = [8] * 96

    g_p4 = (g_p1 + g_p1)[:192]
    b_p4 = [0] * 192

    phases = []
    for r in range(4):
        phases.append({
            "label":   f"P1.row{r}",
            "x":       m96[r],
            "gamma":   g_p1,
            "beta":    b_p1,
            "n_gamma": 7,
            "z_x":     0,
            "z_y":     0,
            "C":       96,
        })
    phases.append({
        "label": "P2", "x": m96[2], "gamma": g_p2, "beta": b_p2,
        "n_gamma": 6, "z_x": 0, "z_y": 0, "C": 96,
    })
    phases.append({
        "label": "P3", "x": m96[2], "gamma": g_p3, "beta": b_p3,
        "n_gamma": 7, "z_x": 4, "z_y": -3, "C": 96,
    })
    phases.append({
        "label": "P4", "x": m192, "gamma": g_p4, "beta": b_p4,
        "n_gamma": 7, "z_x": 0, "z_y": 0, "C": 192,
    })
    return phases


# Group consecutive ops that share gamma/beta into one param load.
def build_param_loads(phases):
    loads = []
    last = None
    for ph in phases:
        key = (tuple(ph["gamma"]), tuple(ph["beta"]), len(ph["gamma"]) // CHUNK)
        if key != last:
            loads.append((list(ph["gamma"]), list(ph["beta"]),
                          len(ph["gamma"]) // CHUNK))
            last = key
    return loads


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    repo_root = Path(__file__).resolve().parents[2]
    out_dir = repo_root / "tests" / "layer_norm" / "golden"
    out_dir.mkdir(parents=True, exist_ok=True)

    phases = build_phases()
    param_loads = build_param_loads(phases)

    in_lines = []
    out_lines = []
    cfg_lines = []
    for ph in phases:
        x = ph["x"]
        y = layer_norm_op_c2(x, ph["gamma"], ph["beta"],
                             ph["n_gamma"], ph["z_x"], ph["z_y"])
        n_chunks = len(x) // CHUNK
        for c in range(n_chunks):
            in_lines.append(pack_chunk_hex(x[c * CHUNK:(c + 1) * CHUNK]))
            out_lines.append(pack_chunk_hex(y[c * CHUNK:(c + 1) * CHUNK]))
        cfg_word = pack_cfg_word(ph["z_x"], ph["z_y"], ph["n_gamma"])
        cfg_lines.append(f"{cfg_word:08x}")

    param_lines = []
    for gamma_full, beta_full, n_chunks in param_loads:
        for c in range(n_chunks):
            g_chunk = gamma_full[c * CHUNK:(c + 1) * CHUNK]
            b_chunk = beta_full[c * CHUNK:(c + 1) * CHUNK]
            param_lines.append(pack_param_row_hex(g_chunk, b_chunk))

    (out_dir / "ln_input.mem").write_text("\n".join(in_lines) + "\n")
    (out_dir / "ln_golden.mem").write_text("\n".join(out_lines) + "\n")
    (out_dir / "ln_params.mem").write_text("\n".join(param_lines) + "\n")
    (out_dir / "ln_cfg.mem").write_text("\n".join(cfg_lines) + "\n")

    rom_path = repo_root / "rtl" / "layer_norm" / "isqrt_log_rom.mem"
    rom_path.write_text("\n".join(f"{v:04x}" for v in ISQRT_LOG_LUT) + "\n")

    print(f"[ln_golden_gen] wrote {len(in_lines)} input chunks, "
          f"{len(out_lines)} golden chunks, {len(param_lines)} param rows, "
          f"{len(cfg_lines)} phase cfg words to {out_dir}")
    print(f"[ln_golden_gen] wrote {LUT_SIZE}-entry isqrt log ROM to {rom_path}")


if __name__ == "__main__":
    main()
