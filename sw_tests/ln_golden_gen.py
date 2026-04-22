"""
LayerNorm golden-vector generator.

Bit-exact Python model of rtl/layer_norm/layer_norm.sv (including the
isqrt_lut). Produces three .mem files consumed by tests/layer_norm/tb_layer_norm.sv:

  tests/layer_norm/golden/ln_input.mem    one 128-bit hex/line per input chunk
  tests/layer_norm/golden/ln_params.mem   one 256-bit hex/line per param chunk
                                          (low 128 = gamma, high 128 = beta)
  tests/layer_norm/golden/ln_golden.mem   one 128-bit hex/line per output chunk

Layout convention inside each 128-bit word: byte 0 = element 0 (low 8 bits),
byte 15 = element 15 (high 8 bits). Matches ln_param_buf row layout and the
TB chunk-pack helper.

Phases (must stay in lock-step with tb_layer_norm.sv):
  P1 (4 ops):  C=96 , gamma=16 (1.0), beta=0   -- rows 0,1,2,3 of matrix_96
  P2 (1 op):   C=96 , gamma=32 (2.0), beta=0   -- row 2 of matrix_96
  P3 (1 op):   C=96 , gamma=16 (1.0), beta=8   -- row 2 of matrix_96
  P4 (1 op):   C=192, gamma=16 (1.0), beta=0   -- ramp row
"""

from __future__ import annotations
from pathlib import Path

# ---------------------------------------------------------------------------
# isqrt LUT (mirrors rtl/layer_norm/isqrt_lut.sv exactly)
# ---------------------------------------------------------------------------
ISQRT_LUT = [
    0xFFFF, 0x2000, 0x16A1, 0x127A, 0x1000, 0x0E50, 0x0D10, 0x0C18,
    0x0B50, 0x0AAB, 0x0A1F, 0x09A6, 0x093D, 0x08E0, 0x088D, 0x0843,
    0x0800, 0x07C3, 0x078B, 0x0757, 0x0728, 0x06FC, 0x06D3, 0x06AC,
    0x0688, 0x0666, 0x0647, 0x0629, 0x060C, 0x05F1, 0x05D8, 0x05BF,
    0x05A8, 0x0592, 0x057D, 0x0569, 0x0555, 0x0543, 0x0531, 0x0520,
    0x050F, 0x04FF, 0x04F0, 0x04E1, 0x04D3, 0x04C5, 0x04B8, 0x04AB,
    0x049E, 0x0492, 0x0487, 0x047B, 0x0470, 0x0465, 0x045B, 0x0451,
    0x0447, 0x043D, 0x0434, 0x042B, 0x0422, 0x0419, 0x0410, 0x0408,
    0x0400, 0x03F8, 0x03F0, 0x03E9, 0x03E1, 0x03DA, 0x03D3, 0x03CC,
    0x03C5, 0x03BF, 0x03B8, 0x03B2, 0x03AC, 0x03A6, 0x03A0, 0x039A,
    0x0394, 0x038E, 0x0389, 0x0383, 0x037E, 0x0379, 0x0373, 0x036E,
    0x0369, 0x0364, 0x0360, 0x035B, 0x0356, 0x0351, 0x034D, 0x0348,
    0x0344, 0x0340, 0x033C, 0x0337, 0x0333, 0x032F, 0x032B, 0x0327,
    0x0323, 0x031F, 0x031C, 0x0318, 0x0314, 0x0311, 0x030D, 0x030A,
    0x0306, 0x0303, 0x02FF, 0x02FC, 0x02F9, 0x02F5, 0x02F2, 0x02EF,
    0x02EC, 0x02E9, 0x02E6, 0x02E3, 0x02E0, 0x02DD, 0x02DA, 0x02D7,
    0x02D4, 0x02D1, 0x02CE, 0x02CC, 0x02C9, 0x02C6, 0x02C4, 0x02C1,
    0x02BE, 0x02BC, 0x02B9, 0x02B7, 0x02B4, 0x02B2, 0x02AF, 0x02AD,
    0x02AB, 0x02A8, 0x02A6, 0x02A4, 0x02A1, 0x029F, 0x029D, 0x029B,
    0x0298, 0x0296, 0x0294, 0x0292, 0x0290, 0x028E, 0x028C, 0x028A,
    0x0288, 0x0286, 0x0284, 0x0282, 0x0280, 0x027E, 0x027C, 0x027A,
    0x0278, 0x0276, 0x0274, 0x0272, 0x0271, 0x026F, 0x026D, 0x026B,
    0x0269, 0x0268, 0x0266, 0x0264, 0x0263, 0x0261, 0x025F, 0x025E,
    0x025C, 0x025A, 0x0259, 0x0257, 0x0255, 0x0254, 0x0252, 0x0251,
    0x024F, 0x024E, 0x024C, 0x024B, 0x0249, 0x0248, 0x0246, 0x0245,
    0x0243, 0x0242, 0x0240, 0x023F, 0x023E, 0x023C, 0x023B, 0x0239,
    0x0238, 0x0237, 0x0235, 0x0234, 0x0233, 0x0231, 0x0230, 0x022F,
    0x022D, 0x022C, 0x022B, 0x022A, 0x0228, 0x0227, 0x0226, 0x0225,
    0x0223, 0x0222, 0x0221, 0x0220, 0x021F, 0x021D, 0x021C, 0x021B,
    0x021A, 0x0219, 0x0218, 0x0216, 0x0215, 0x0214, 0x0213, 0x0212,
    0x0211, 0x0210, 0x020F, 0x020E, 0x020C, 0x020B, 0x020A, 0x0209,
    0x0208, 0x0207, 0x0206, 0x0205, 0x0204, 0x0203, 0x0202, 0x0201,
]
assert len(ISQRT_LUT) == 256

CHUNK = 16
DATA_W = 8


def sext(value: int, width: int) -> int:
    """Two's-complement sign-extend a `width`-bit int to a Python signed int."""
    mask = (1 << width) - 1
    value &= mask
    sign = 1 << (width - 1)
    return (value ^ sign) - sign


def to_signed_byte(x: int) -> int:
    return sext(x & 0xFF, 8)


def isqrt_addr(reg_var: int) -> int:
    """Match SV: var<0 -> 0; |var[31:14] -> 255; else var[13:6]."""
    rv32 = reg_var & 0xFFFFFFFF
    if rv32 & (1 << 31):
        return 0
    if (rv32 >> 14) & 0x3FFFF:
        return 255
    return (rv32 >> 6) & 0xFF


def layer_norm_op(x, gamma, beta, recip_c):
    """
    Bit-exact reference for one normalization op.
    `x`, `gamma`, `beta` lengths must equal num_chunks * CHUNK.
    Returns same-length list of INT8 outputs.
    """
    n = len(x)
    assert len(gamma) == n and len(beta) == n
    assert n % CHUNK == 0

    acc_sum    = sext(sum(x) & 0xFFFFFFFF, 32)
    acc_sum_sq = sext(sum(v * v for v in x) & 0xFFFFFFFF, 32)

    mean_q8 = sext(((acc_sum    * recip_c) >> 8)              & 0xFFFFFFFF, 32)
    e_xsq   = sext(((acc_sum_sq * recip_c + 32768) >> 16)     & 0xFFFFFFFF, 32)
    mean_sq = sext(((mean_q8 * mean_q8) >> 16)                & 0xFFFFFFFF, 32)

    var = e_xsq - mean_sq
    if var < 0:
        var = 0
    var &= 0xFFFFFFFF

    isqrt = ISQRT_LUT[isqrt_addr(var)]   # Q0.16, treated unsigned

    out = []
    for i, xi in enumerate(x):
        dev_q8 = sext(((xi << 8) - mean_q8) & 0xFFFFFFFF, 32)
        prod   = dev_q8 * isqrt
        normed = sext(((prod + 8388608) >> 24) & 0xFFFFFFFF, 32)
        prod_g = sext((normed * gamma[i]) & 0xFFFFFFFF, 32)
        biased = (prod_g + beta[i] + 8) >> 4
        if biased > 127:
            out.append(127)
        elif biased < -128:
            out.append(-128)
        else:
            out.append(biased)
    return out


# ---------------------------------------------------------------------------
# .mem helpers -- byte 0 in low 8 bits
# ---------------------------------------------------------------------------
def pack_chunk_hex(values):
    assert len(values) == CHUNK
    word = 0
    for i, v in enumerate(values):
        word |= ((v & 0xFF) << (i * 8))
    return f"{word:032x}"


def pack_param_row_hex(gamma_chunk, beta_chunk):
    assert len(gamma_chunk) == CHUNK and len(beta_chunk) == CHUNK
    word = 0
    for i, v in enumerate(gamma_chunk):
        word |= ((v & 0xFF) << (i * 8))
    for i, v in enumerate(beta_chunk):
        word |= ((v & 0xFF) << ((CHUNK + i) * 8))
    return f"{word:064x}"


# ---------------------------------------------------------------------------
# Build the same test matrices used by tb_layer_norm.sv
# ---------------------------------------------------------------------------
def build_matrix_96():
    rows = [[0] * 96 for _ in range(4)]

    # Row 0: ramp (wraps to int8)
    rows[0] = [to_signed_byte(i) for i in range(96)]

    # Row 1: constant 42
    rows[1] = [42] * 96

    # Row 2: alternating +/-50
    rows[2] = [50 if (i % 2 == 0) else -50 for i in range(96)]

    # Row 3: hand-listed pattern (mirrors tb_layer_norm.sv init_test_data)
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
    assert len(pattern) == 96
    rows[3] = pattern
    return rows


def build_matrix_192():
    return [to_signed_byte(i) for i in range(192)]


def main():
    out_dir = Path(__file__).resolve().parent.parent / "tests" / "layer_norm" / "golden"
    out_dir.mkdir(parents=True, exist_ok=True)

    matrix_96  = build_matrix_96()
    matrix_192 = build_matrix_192()

    # Operation list -- must match tb_layer_norm.sv phase orchestration.
    # Each entry: (input_vector, gamma_const, beta_const, recip_c)
    OPS = []
    # PHASE 1: 4 rows of C=96 with gamma=16, beta=0, recip_c=683
    for r in range(4):
        OPS.append((matrix_96[r], 16, 0, 683))
    # PHASE 2: row 2, gamma=32, beta=0
    OPS.append((matrix_96[2], 32, 0, 683))
    # PHASE 3: row 2, gamma=16, beta=8
    OPS.append((matrix_96[2], 16, 8, 683))
    # PHASE 4: ramp row C=192, gamma=16, beta=0, recip_c=341
    OPS.append((matrix_192, 16, 0, 341))

    # Param-load schedule -- TB calls load_params(0,...) before each phase boundary.
    # One param-set per distinct (gamma, beta, num_chunks) loaded into chunk 0..n-1.
    PARAM_LOADS = [
        (16, 0, 6),    # before P1
        (32, 0, 6),    # before P2
        (16, 8, 6),    # before P3
        (16, 0, 12),   # before P4
    ]

    # Emit input + golden, in op order
    in_lines  = []
    out_lines = []
    for x, g_val, b_val, recip in OPS:
        n_chunks = len(x) // CHUNK
        gamma = [g_val] * len(x)
        beta  = [b_val] * len(x)
        y = layer_norm_op(x, gamma, beta, recip)
        for c in range(n_chunks):
            in_lines.append(pack_chunk_hex(x[c*CHUNK:(c+1)*CHUNK]))
            out_lines.append(pack_chunk_hex(y[c*CHUNK:(c+1)*CHUNK]))

    # Emit param rows, in load order
    param_lines = []
    for g_val, b_val, n_chunks in PARAM_LOADS:
        gamma_chunk = [g_val] * CHUNK
        beta_chunk  = [b_val] * CHUNK
        for _ in range(n_chunks):
            param_lines.append(pack_param_row_hex(gamma_chunk, beta_chunk))

    (out_dir / "ln_input.mem").write_text("\n".join(in_lines)  + "\n")
    (out_dir / "ln_golden.mem").write_text("\n".join(out_lines) + "\n")
    (out_dir / "ln_params.mem").write_text("\n".join(param_lines) + "\n")

    print(f"[ln_golden_gen] wrote {len(in_lines)} input chunks, "
          f"{len(out_lines)} golden chunks, {len(param_lines)} param rows "
          f"to {out_dir}")


if __name__ == "__main__":
    main()
