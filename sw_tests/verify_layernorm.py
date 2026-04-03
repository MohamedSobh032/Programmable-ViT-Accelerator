"""
verify_layernorm.py — Golden reference for LayerNorm testbench
==============================================================
Computes PyTorch LayerNorm on the same test matrices used in
tb_layer_norm.sv.  Supports C=96 and C=192 test cases.

Usage:
    python verify_layernorm.py
"""

import torch
import torch.nn as nn
import numpy as np


def build_matrix_96():
    """Build the 4x96 INT8 matrix matching the testbench."""
    C = 96
    matrix = np.zeros((4, C), dtype=np.int8)
    for i in range(C):
        matrix[0, i] = np.int8(i)
    matrix[1, :] = 42
    for i in range(C):
        matrix[2, i] = 50 if i % 2 == 0 else -50
    row3_vals = [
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
    matrix[3, :] = np.array(row3_vals, dtype=np.int8)
    return matrix


def build_matrix_192():
    """Build a 1x192 ramp (wraps in INT8 at 128 → -128)."""
    vals = [(i if i < 128 else i - 256) for i in range(192)]
    return np.array(vals, dtype=np.int8).reshape(1, 192)


def run_layernorm(x, C, gamma=1.0, beta=0.0):
    """Apply LayerNorm and return float + INT8 quantized results."""
    ln = nn.LayerNorm(C, elementwise_affine=True)
    print(len(x[0]), sum(x[0]), sum(x[0]**2))
    with torch.no_grad():
        ln.weight.fill_(gamma)
        ln.bias.fill_(beta)
    y = ln(x)
    y_int8 = torch.clamp(torch.round(y), -128, 127).to(torch.int8)
    return y, y_int8


def print_rows(label, data, fmt="d"):
    print(f"\n--- {label} ---")
    for r in range(data.shape[0]):
        if fmt == "f":
            vals = ", ".join(f"{v:.4f}" for v in data[r].tolist())
        else:
            vals = ", ".join(f"{v}" for v in data[r].tolist())
        print(f"Row {r}: [{vals}]")


def compare_rtl(label, rtl_rows, ref_int8):
    """Compare RTL output against PyTorch INT8 reference."""
    print(f"\n--- {label} ---")
    for r in range(len(rtl_rows)):
        rtl = np.array(rtl_rows[r], dtype=np.int8)
        ref = ref_int8[r].numpy() if hasattr(ref_int8[r], 'numpy') else ref_int8[r]
        max_err = np.max(np.abs(rtl.astype(int) - ref.astype(int)))
        print(f"Row {r}: max_error={max_err}")


def main():
    print("=" * 60)
    print("  PyTorch LayerNorm Golden Reference")
    print("=" * 60)

    # ==================================================================
    # C=96 tests
    # ==================================================================
    m96 = build_matrix_96()
    x96 = torch.tensor(m96, dtype=torch.float32)

    # Phase 1: gamma=1.0, beta=0.0
    y1, y1_i8 = run_layernorm(x96, 96, gamma=1.0, beta=0.0)
    print_rows("PHASE 1: C=96, gamma=1.0, beta=0.0 (INT8)", y1_i8)

    # Phase 2: gamma=2.0, beta=0.0 on Row 2
    y2, y2_i8 = run_layernorm(x96[2:3], 96, gamma=2.0, beta=0.0)
    print_rows("PHASE 2: C=96, gamma=2.0, beta=0.0 (Row 2 INT8)", y2_i8)

    # Phase 3: gamma=1.0, beta=0.5 on Row 2
    y3, y3_i8 = run_layernorm(x96[2:3], 96, gamma=1.0, beta=0.5)
    print_rows("PHASE 3: C=96, gamma=1.0, beta=0.5 (Row 2 INT8)", y3_i8)

    # ==================================================================
    # C=192 test
    # ==================================================================
    m192 = build_matrix_192()
    x192 = torch.tensor(m192, dtype=torch.float32)

    y4, y4_i8 = run_layernorm(x192, 192, gamma=1.0, beta=0.0)
    print_rows("PHASE 4: C=192, gamma=1.0, beta=0.0 (INT8)", y4_i8)

    # Per-row statistics
    print("\n--- Per-Row Statistics (C=96) ---")
    for r in range(4):
        row = x96[r]
        mean = row.mean().item()
        var  = row.var(unbiased=False).item()
        print(f"Row {r}: mean={mean:.4f}, var={var:.4f}, std={var**0.5:.4f}")

    print("\n--- Per-Row Statistics (C=192) ---")
    row = x192[0]
    mean = row.mean().item()
    var  = row.var(unbiased=False).item()
    print(f"Row 0: mean={mean:.4f}, var={var:.4f}, std={var**0.5:.4f}")

    print("\n" + "=" * 60)
    print("  Paste RTL output and uncomment comparison section below.")
    print("=" * 60)

    # ==================================================================
    # RTL output to be compared with PyTorch output
    # ==================================================================
    rtl_phase1 = [
        [-2, -2, -2, -2, -2, -2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1],
        [0, 0, 1, -1, 1, -1, 2, -2, 0, 0, 1, -1, 1, -1, 2, -2, 0, 0, 1, -1, 1, -1, 2, -2, 0, 0, 1, -1, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 2, -2, 0, 0, 1, -1, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 2, -2, 0, 0, 1, -1, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 2, -2, 0, 0, 1, -1, 1, -1, 2, -2, 0, 0, 1, -1, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 1, -1]
    ]
    rtl_phase2 = [[2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2, 2, -2]]
    rtl_phase3 = [[2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0]]
    rtl_phase4 = [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]]  # C=192 row
    
    if rtl_phase1:
        compare_rtl("Phase 1 Comparison", rtl_phase1, y1_i8)
    if rtl_phase2:
        compare_rtl("Phase 2 Comparison (gamma=2.0)", rtl_phase2, y2_i8)
    if rtl_phase3:
        compare_rtl("Phase 3 Comparison (beta=0.5)", rtl_phase3, y3_i8)
    if rtl_phase4:
        compare_rtl("Phase 4 Comparison (C=192)", rtl_phase4, y4_i8)


if __name__ == "__main__":
    main()
