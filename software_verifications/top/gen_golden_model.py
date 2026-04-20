#!/usr/bin/env python3
# ============================================================================
# gen_golden_model.py
# ----------------------------------------------------------------------------
# Bit-exact Python emulation of the processing_core_temp Swin-T Block-1
# matmul-and-ReLU verification flow.
#
# NOTE on transposed FMIB preload
# -------------------------------
# The systolic array reads its A operand as
#
#     A_tile = FMIB.read(row=m_offset, col=feed_count)
#                     -> SA_DIM-wide word feeding SA rows 0..SA_DIM-1
#
# For the SA grid (output-stationary, row-skewed) this means a SINGLE BRAM
# word must contain SA_DIM consecutive M-rows of A at one K-column — i.e.
# the on-chip A buffer must be laid out *column-major-by-tile*.  In the real
# system the DMA / weight loader will perform that transpose during the load.
# This script emits `input_a_t.mem` ordered as
#
#     for m_tile in 0..M_TILES-1:
#       for k    in 0..K-1:
#         for r  in 0..SA_DIM-1:
#           byte = A[m_tile*SA_DIM + r][k]   (0 if m_tile*SA_DIM+r >= M)
#
# so the testbench can blast it straight into FMIB through the row/col write
# ports without any further re-shuffling.
#
# The verification flow itself is therefore reduced to:
#
#     A (49x96) ---> FMIB (transposed-by-tile)
#     B (96x96) ---> Weights Buffer
#     bias(96)  ---> Bias Buffer
#
#     Step 1 : SA(FMIB x WT) + bias  -> OB        (INT32 accumulators)
#     Step 2 : NL(ReLU) on OB rows               -> Activation Buffer
#     Step 3 : read back AB                       -> expected_out.mem
#
# LayerNorm and FMIB->OB skip are NOT exercised here: they require an
# AB-side transpose unit (LN writes row-major; SA reads column-major-by-tile)
# which is a planned RTL addition.  This script still emits gamma/beta files
# so existing $readmemh calls in the testbench remain happy, but those vectors
# are functionally unused.
# ============================================================================

import random
from pathlib import Path

# ---------------------------------------------------------------------------- 
# Workload parameters (must match the testbench)
# ----------------------------------------------------------------------------
M           = 49
N           = 96
K           = 96
SA_DIM      = 16
M_TILES     = (M + SA_DIM - 1) // SA_DIM         # 4
RELU_REQ_SH = 6                                  # requant shift on ReLU input path
SEED        = 0xC0FFEE

OUT_DIR = Path(__file__).resolve().parent / "vectors"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------- 
# Helpers — bit-exact arithmetic primitives
# ----------------------------------------------------------------------------
def sat(v, bits):
    """Symmetric two's-complement saturation."""
    hi =  (1 << (bits - 1)) - 1
    lo = -(1 << (bits - 1))
    if v >  hi: return hi
    if v <  lo: return lo
    return v

def asr(v, s):
    """Arithmetic right shift — Python's >> already rounds toward -inf."""
    return v >> s

def requant(v_int32, shift, out_bits=8):
    """RTL requantizer: arithmetic right-shift then saturate."""
    return sat(asr(v_int32, shift), out_bits)

def relu_int8(v):
    return v if v > 0 else 0

def matmul_int(A, B):
    """Plain INT32 matmul — A: M×K int8, B: K×N int8 -> M×N int32."""
    Mr, Kr = len(A), len(A[0])
    Kr2, Nr = len(B), len(B[0])
    assert Kr == Kr2
    out = [[0]*Nr for _ in range(Mr)]
    for r in range(Mr):
        for k in range(Kr):
            a = A[r][k]
            if a == 0: continue
            row = B[k]
            o   = out[r]
            for c in range(Nr):
                o[c] += a * row[c]
    return out

# ---------------------------------------------------------------------------- 
# .mem file writers (one INT8 byte per line, hex, two chars)
# ----------------------------------------------------------------------------
def write_mem(path, flat_int8):
    with open(path, "w") as f:
        for v in flat_int8:
            f.write(f"{v & 0xFF:02x}\n")

def flatten(mat):
    return [v for row in mat for v in row]

# ---------------------------------------------------------------------------- 
# Build the column-major-by-tile FMIB image of A.
# Layout: A_t[m_tile_idx][k][r]  with r in 0..SA_DIM-1.
# ----------------------------------------------------------------------------
def transpose_by_tile(A):
    out = []
    for m_tile in range(M_TILES):
        for k in range(K):
            for r in range(SA_DIM):
                m = m_tile * SA_DIM + r
                out.append(A[m][k] if m < M else 0)
    return out

# ---------------------------------------------------------------------------- 
# Main
# ----------------------------------------------------------------------------
def main():
    rng = random.Random(SEED)

    # ---- Stimulus — small magnitudes keep accumulators well-behaved ----
    A     = [[rng.randint(-8, 7) for _ in range(K)] for _ in range(M)]
    B     = [[rng.randint(-3, 3) for _ in range(N)] for _ in range(K)]
    bias  = [ rng.randint(-8, 7) for _ in range(N) ]
    gamma = [ rng.randint( 8,16) for _ in range(K) ]   # unused in this flow
    beta  = [ rng.randint(-4, 4) for _ in range(K) ]   # unused in this flow

    # ---- Step 1: SA(A x B) + bias -> OB (INT32) ----
    matmul_out  = matmul_int(A, B)
    ob_after_mm = [
        [matmul_out[r][c] + bias[c] for c in range(N)]
        for r in range(M)
    ]

    # ---- Step 2: requant(OB, shift=6) -> ReLU -> AB (INT8) ----
    relu_in  = [[requant(v, RELU_REQ_SH) for v in row] for row in ob_after_mm]
    ab_final = [[relu_int8(v) for v in row] for row in relu_in]

    # ---- Emit .mem files ----
    write_mem(OUT_DIR / "input_a.mem",      flatten(A))                    # debug / reference
    write_mem(OUT_DIR / "input_a_t.mem",    transpose_by_tile(A))          # FMIB preload
    write_mem(OUT_DIR / "weights.mem",      flatten(B))
    write_mem(OUT_DIR / "bias.mem",         bias)
    write_mem(OUT_DIR / "gamma.mem",        gamma)                         # unused
    write_mem(OUT_DIR / "beta.mem",         beta)                          # unused
    write_mem(OUT_DIR / "expected_out.mem", flatten(ab_final))

    # ---- Summary ----
    nz = sum(1 for v in flatten(ab_final) if v != 0)
    print(f"[gen_golden_model] wrote vectors to {OUT_DIR}")
    print(f"    A: {M}x{K},  B: {K}x{N},  bias: {N}")
    print(f"    M_TILES = {M_TILES}  (FMIB preload size = {M_TILES*K*SA_DIM} bytes)")
    print(f"    ReLU shift = {RELU_REQ_SH}")
    print(f"    expected_out non-zero count = {nz}/{M*N}")

if __name__ == "__main__":
    main()
