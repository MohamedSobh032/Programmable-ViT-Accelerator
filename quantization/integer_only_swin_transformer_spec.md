# Integer-Only Swin Transformer Inference: Complete Implementation Specification

> **Methods**: PTF-LayerNorm (FQ-ViT) · LIS-Softmax (FQ-ViT) · I-GELU (I-BERT)  
> **Target**: Hardware-mappable integer-only inference pipeline  
> **Document scope**: Every tensor, every scale, every intermediate — no omissions

---

## TABLE OF CONTENTS

1. [Global Precision Table](#1-global-precision-table)
2. [Calibration Phase](#2-calibration-phase)
3. [Patch Embedding (Conv2D)](#3-patch-embedding-conv2d)
4. [PTF-LayerNorm — Complete Specification](#4-ptf-layernorm--complete-specification)
5. [Linear Projections (Q, K, V, MLP)](#5-linear-projections-q-k-v-mlp)
6. [Window Partitioning & Cyclic Shift (SW-MSA)](#6-window-partitioning--cyclic-shift-sw-msa)
7. [Attention Score Computation (QKᵀ)](#7-attention-score-computation-qkt)
8. [LIS-Softmax — Complete Specification](#8-lis-softmax--complete-specification)
9. [Attention × Value MatMul](#9-attention--value-matmul)
10. [Output Projection & Residual](#10-output-projection--residual)
11. [I-GELU — Complete Specification](#11-i-gelu--complete-specification)
12. [MLP Sub-block](#12-mlp-sub-block)
13. [Patch Merging](#13-patch-merging)
14. [Scale & Zero-Point Propagation Rules](#14-scale--zero-point-propagation-rules)
15. [Hardware Mapping](#15-hardware-mapping)
16. [End-to-End Forward Pass Trace (One Swin Block)](#16-end-to-end-forward-pass-trace-one-swin-block)
17. [Worked Symbolic Numerical Example](#17-worked-symbolic-numerical-example)

---

## 1. GLOBAL PRECISION TABLE

Every named variable used throughout this document is defined here. Refer back as needed.

| Symbol | Description | Dtype | Bits | Signed | Scale Variable | Zero-point Variable | Notes |
|--------|-------------|-------|------|--------|----------------|---------------------|-------|
| `x_int8` | General activation | int8 | 8 | ✓ | `S_x` (fp32) | `zp_x` (int8) | Layer-wise asymmetric |
| `w_int8` | Weight matrix | int8 | 8 | ✓ | `S_w` (fp32) | `zp_w = 0` | Channel-wise symmetric |
| `b_int32` | Bias | int32 | 32 | ✓ | `S_b = S_x · S_w` | 0 | Pre-scaled at calibration |
| `acc_int32` | MatMul accumulator | int32 | 32 | ✓ | `S_x · S_w` | computed | Never overflows for INT8×INT8 |
| `y_int8` | Requantized output | int8 | 8 | ✓ | `S_y` (fp32) | `zp_y` (int8) | After rescale + clamp |
| `X_Q` | LayerNorm input (quantized) | int8 | 8 | ✓ | `S_ln_in` | `zp_ln_in` | Layer-wise asymmetric |
| `α_c` | PTF per-channel shift factor | uint8 | 3 | ✗ | — | — | α_c ∈ {0,1,2,3}, K=3 |
| `X̂_Q` | PTF-shifted activation | int16 | 16 | ✓ | `S_ln_in` | 0 | (X_Q − zp) << α_c |
| `M1` | Sum of X̂_Q (integer) | int32 | 32 | ✓ | `S_ln_in` | — | Σ X̂_Qi |
| `M2` | Sum of X̂_Q² (integer) | int64 | 64 | ✓ | `S_ln_in²` | — | Σ X̂_Qi² |
| `μ_int` | Integer mean approximation | int32 | 32 | ✓ | `S_ln_in` | — | M1 / C |
| `σ²_int` | Integer variance approx | int64 | 64 | ✓ | `S_ln_in²` | — | (C·M2 − M1²) / C² |
| `σ_int` | Integer std dev | int32 | 32 | ✓ | `S_ln_in` | — | i-sqrt(σ²_int) |
| `γ_int` | LN affine weight (γ) | int16 | 16 | ✓ | `S_γ` (fp32) | 0 | Per-channel, symmetric |
| `β_int` | LN affine bias (β) | int32 | 32 | ✓ | `S_β = S_γ · S_ln_in` | 0 | Absorbed into integer |
| `Y_LN` | LayerNorm output | int8 | 8 | ✓ | `S_ln_out` | `zp_ln_out` | After affine + requant |
| `Q_int8` | Query projection output | int8 | 8 | ✓ | `S_Q` | `zp_Q` | |
| `K_int8` | Key projection output | int8 | 8 | ✓ | `S_K` | `zp_K` | |
| `V_int8` | Value projection output | int8 | 8 | ✓ | `S_V` | `zp_V` | |
| `qk_int32` | QKᵀ accumulator | int32 | 32 | ✓ | `S_Q · S_K` | computed | Before scale and softmax |
| `qk_scaled_int32` | QKᵀ / √d_k (integer) | int32 | 32 | ✓ | `S_Q · S_K / √d_k` | — | Scale folded into requant |
| `attn_in_int8` | Softmax input | int8 | 8 | ✓ | `S_attn_in` | `zp_attn_in` | Requantized from qk |
| `exp_int32` | i-exp output | int32 | 32 | ✓ | `S_exp` | 0 | Unsigned conceptually (non-neg after shift) |
| `attn_int4` | LIS attention map | uint4 | 4 | ✗ | `1/2^N`, N=15 | 0 | Log2-quantized, unsigned |
| `av_int32` | Attention·V accumulator | int32 | 32 | ✓ | `S_V / 2^N` | computed | BitShift replaces multiply |
| `attn_out_int8` | Attention output | int8 | 8 | ✓ | `S_attn_out` | `zp_attn_out` | After rescale |
| `mlp1_int8` | MLP first linear output | int8 | 8 | ✓ | `S_mlp1` | `zp_mlp1` | Pre-GELU |
| `gelu_in_int32` | i-GELU input (high prec) | int32 | 32 | ✓ | `S_mlp1` | 0 | Kept INT32 for GELU eval |
| `erf_int32` | i-erf intermediate | int32 | 32 | ✓ | `S_erf` | 0 | Polynomial evaluation |
| `gelu_int32` | i-GELU output | int32 | 32 | ✓ | `S_gelu` | 0 | Before requant |
| `gelu_int8` | i-GELU output requantized | int8 | 8 | ✓ | `S_gelu_out` | `zp_gelu_out` | |
| `mlp2_int8` | MLP second linear output | int8 | 8 | ✓ | `S_mlp2` | `zp_mlp2` | |
| `res_int32` | Residual addition accumulator | int32 | 32 | ✓ | aligned scale | — | Must align scales |
| `out_int8` | Block output | int8 | 8 | ✓ | `S_out` | `zp_out` | |
| `S_merge_w` | Patch merge weight scale | fp32 | 32 | — | — | — | Channel-wise |
| `merge_int8` | Patch merge output | int8 | 8 | ✓ | `S_merge` | `zp_merge` | |

**Rounding convention (all modules)**: Round-to-nearest-even (banker's rounding) unless stated otherwise. Implemented as: `round(x) = floor(x + 0.5)`.

**Overflow rule**: All INT32 accumulators are guaranteed overflow-free for INT8×INT8 dot products up to length 512 (2^8 × 2^8 × 512 = 2^25 < 2^31). For Swin's window sizes (49 tokens max for 7×7 windows) and hidden dims ≤ 1024, INT32 is sufficient.

---

## 2. CALIBRATION PHASE

Calibration uses a small representative dataset (FQ-ViT uses 1000 ImageNet images). All scales and zero-points are computed offline; none are computed at runtime (static quantization).

### 2.1 Activation Scale/ZP Computation (Asymmetric, Layer-wise)

For each activation tensor `X` (collected across calibration batches):

```
l = min(X_float)          # scalar
u = max(X_float)          # scalar
S_x = (u - l) / (2^8 - 1)         # float32
zp_x = clip(round(-l / S_x), 0, 255)  # uint8 (stored as int8 offset)
```

Signed representation: `X_int8 = clip(round(X_float / S_x) + zp_x, 0, 255) - 128`  
(Equivalently stored as int8 in [-128, 127] with zero-point adjustment.)

### 2.2 Weight Scale/ZP Computation (Symmetric, Channel-wise)

For each output channel `c` of weight `W`:

```
α_c = max(|W_float[c, :]|)
S_w[c] = α_c / (2^7 - 1)          # float32, per output channel
zp_w[c] = 0                        # always zero for symmetric
W_int8[c, :] = clip(round(W_float[c, :] / S_w[c]), -127, 127)
```

### 2.3 PTF α-factor Calibration (LayerNorm inputs only)

For each LayerNorm in the network, collect `X_float` (the input activations):

```
# 1. Compute layer-wise scale (with K=3 headroom)
S_ln = (max(X_float) - min(X_float)) / (2^8 - 1) / 2^K    # K=3
zp_ln = clip(round(-min(X_float) / (2^K * S_ln)), 0, 2^8-1)

# 2. Per-channel α search
For each channel c:
    For α_c in {0, 1, 2, 3}:  # K=3 means α ∈ {0..3}
        X_reconstructed = round(X_float[:, :, c] / (2^α_c * S_ln)) * (2^α_c * S_ln)
        error[α_c] = ||X_float[:, :, c] - X_reconstructed||₂²
    α[c] = argmin_α error[α]    # stored as uint2 (2 bits per channel)
```

These `α[c]` values are stored as a constant lookup table of shape `[C]` with dtype uint8 (only 2 bits used).

### 2.4 Bias Pre-scaling

Bias must be aligned to the accumulator scale `S_x · S_w`:

```
b_int32[c] = round(b_float[c] / (S_x_in * S_w[c]))
```

This is computed once offline and stored as int32.

### 2.5 Requantization Multiplier (M, shift)

To avoid floating-point in hardware, the rescaling factor `S_acc / S_out` is decomposed into a fixed-point integer multiplier `M_int` and a right-shift `sh`:

```
ratio = (S_x * S_w) / S_y          # float32

# Decompose: ratio = M_int / 2^sh
sh = 31 - floor(log2(ratio))       # ensure M_int fits in int32
M_int = round(ratio * 2^sh)        # int32, typically ≤ 2^31-1
```

During inference: `y = (acc_int32 * M_int) >> sh` (arithmetic right shift).

---

## 3. PATCH EMBEDDING (CONV2D)

**Architecture**: Conv2D with kernel `P×P`, stride `P`, input channels `3`, output channels `C` (e.g., P=4, C=96 for Swin-T).

### 3.1 Data Types

| Tensor | Dtype | Scale | ZP |
|--------|-------|-------|----|
| Input image pixel (after normalize) | int8 | `S_img` | `zp_img` |
| Conv weight `W_patch[c_out, 3, P, P]` | int8 | `S_patch_w[c_out]` (per-channel) | 0 |
| Bias `b_patch[c_out]` | int32 | `S_img * S_patch_w[c_out]` | 0 |
| Output feature `Z_patch[B, H/P, W/P, C]` | int8 | `S_patch_out` | `zp_patch_out` |

### 3.2 Integer Computation

```
# For each output spatial position (oh, ow) and output channel c_out:

acc_int32[c_out] = b_int32[c_out]   # initialize with bias

For kh in [0, P):
  For kw in [0, P):
    For c_in in [0, 3):
      pixel = X_int8[oh*P + kh, ow*P + kw, c_in]   # int8
      weight = W_patch_int8[c_out, c_in, kh, kw]    # int8
      
      # Zero-point correction for asymmetric activation:
      pixel_adj = pixel - zp_img    # int16 (prevent overflow)
      
      acc_int32[c_out] += pixel_adj * weight         # int32 accumulation

# Requantize acc_int32 → int8:
acc_corrected = acc_int32[c_out]   # already ZP-corrected above
y_int32 = (acc_corrected * M_patch[c_out]) >> sh_patch[c_out]
y_int8[c_out] = clip(y_int32 + zp_patch_out, -128, 127)
```

**Note on zero-point correction**: For asymmetric activation `zp_img ≠ 0`, the full zero-point correction term is:

```
correction = zp_img * sum(W_patch_int8[c_out, :, :, :])
```

This is precomputed at calibration time as an int32 constant and folded into `b_int32`.

### 3.3 Output

`Z_patch`: shape `[B, H/P, W/P, C]`, dtype int8, scale `S_patch_out`, ZP `zp_patch_out`.

This is the input to the first Swin stage's LayerNorm.

---

## 4. PTF-LAYERNORM — COMPLETE SPECIFICATION

PTF-LayerNorm is the most complex module. We give the full derivation.

### 4.1 Inputs

| Variable | Dtype | Scale | ZP | Shape |
|----------|-------|-------|----|-------|
| `X_Q` | int8 | `S_ln_in` | `zp_ln_in` | `[B, L, C]` |
| `α[c]` | uint8 (2 bits used) | — | — | `[C]` |
| `S_ln_in` | fp32 constant | — | — | scalar |
| `zp_ln_in` | int8 constant | — | — | scalar |
| `γ_int[c]` | int16 | `S_γ` | 0 | `[C]` |
| `β_int[c]` | int32 | `S_β` | 0 | `[C]` |

### 4.2 Phase 1 — PTF Bit-Shift

For each token position `(b, l)` and channel `c`:

```
# Step 1: Remove zero-point (result is int16 to avoid overflow)
X_centered[c] = (int16)(X_Q[b, l, c]) - (int16)zp_ln_in    # int16

# Step 2: Left-shift by per-channel α
X̂_Q[c] = X_centered[c] << α[c]    # int16 (max shift = 3, so max val = 2^7 * 8 = 1024 → fits int16)
```

`X̂_Q[c]` has effective scale: `2^α[c] * S_ln_in` (different per channel, but only S_ln_in is stored globally).

### 4.3 Phase 2 — Integer Statistics

All computations below are for a single token `(b, l)` across channels `c = 0..C-1`:

```
# Integer first moment (sum)
M1 = Σ_{c=0}^{C-1} X̂_Q[c]           # int32 (C ≤ 1024, X̂_Q ≤ int16 → sum ≤ 1024*32767 < 2^25, fits int32)

# Integer second moment (sum of squares)
M2 = Σ_{c=0}^{C-1} X̂_Q[c]²          # int64 (X̂_Q² ≤ 32767² ≈ 2^30; × 1024 ≈ 2^40, needs int64)

# Integer mean (scaled by S_ln_in)
μ_int = M1 / C                        # int32 division, floor (or round)
# Represents: μ_X ≈ S_ln_in * μ_int

# Integer variance numerator
var_num = C * M2 - M1²                # int64 (carefully: C*M2 ≤ 1024*2^40 = 2^50, fits int64)
# Represents: σ²_X ≈ (S_ln_in² / C²) * var_num

# Integer standard deviation approximation
# σ_X ≈ (S_ln_in / C) * sqrt(var_num)
var_num_shifted = var_num             # int64

# Integer square root via Newton's method (Algorithm 4 from I-BERT)
σ_int = i_sqrt(var_num)              # int32, gives floor(sqrt(var_num))
# Note: σ_int approximates sqrt(C * M2 - M1²), which scales as C * σ_X / S_ln_in

# Adding epsilon for numerical stability (ε = 1e-5 in float → ε_int = round(ε / S_ln_in²))
ε_int = precomputed_int32_constant   # calibration: round(ε * C² / S_ln_in²)
σ_stable = i_sqrt(var_num + ε_int)  # int32
```

**i-sqrt implementation** (Newton's method, integer-only):
```
function i_sqrt(n: int64) -> int32:
    if n == 0: return 0
    x = 1 << ((bit_length(n) + 1) // 2)   # initial guess: 2^ceil(bits/2)
    while True:
        x_new = (x + n // x) // 2
        if x_new >= x: return x
        x = x_new
# Converges in ≤ 4 iterations for INT32 input, ≤ 6 for INT64
```

### 4.4 Phase 3 — Normalized Output (Integer-only LayerNorm body)

The LayerNorm output in float is: `Y = γ * (X̂ - μ) / σ + β`

In integer form, using the decomposition from the paper (Eq. 28–34):

```
# Compute affine factor A = (S_ln_in * γ[c]) / (S_ln_out * σ_approx)
# where σ_approx = S_ln_in * σ_int / C (the float σ_X approximation)
# Therefore A = γ[c] * C / (S_ln_out / S_ln_in * σ_int)
# This is per-channel and computed at runtime.

# Integer approximation of A (per-channel, per-token):
A_float[c] = (S_ln_in * γ_float[c]) / (S_ln_out * (S_ln_in / C) * σ_stable)
           = (γ_float[c] * C) / (S_ln_out * σ_stable)
# γ_float[c] = γ_int[c] * S_γ
A_float[c] = (γ_int[c] * S_γ * C) / (S_ln_out * σ_stable)

# Decompose A_float[c] into integer form (Eq. 31-32 from FQ-ViT appendix):
sign_A[c] = sign(A_float[c])          # ±1
N1[c] = target_bits - 1 - floor(log2(|A_float[c]|))   # int, target_bits=8
N2[c] = round(|A_float[c]| * 2^N1[c])                 # int32

# Fixed-point representation: A[c] ≈ sign_A[c] * N2[c] / 2^N1[c]

# Bias term B[c] = (β[c] / σ - γ[c] * μ / σ) / S_ln_out
# In integer: B_int[c] = round(B_float[c] * 2^N1[c])   (aligned to A)

# Output (per channel c, per token (b,l)):
num_int = X̂_Q[c] - μ_int                              # int32
prod_int = sign_A[c] * N2[c] * num_int + B_int[c]     # int64 intermediate
Y_Q_raw[c] = (prod_int + (1 << (N1[c]-1))) >> N1[c]   # int32, rounded right-shift
Y_LN[c] = clip(Y_Q_raw[c] + zp_ln_out, -128, 127)     # int8
```

### 4.5 Summary of PTF-LayerNorm Scales

| Intermediate | Effective Scale |
|---|---|
| `X_Q` → `X̂_Q` | `2^α[c] * S_ln_in` (per-channel) |
| `M1` | `S_ln_in` |
| `M2` | `S_ln_in²` |
| `σ_int` | `S_ln_in / C` (approx) |
| `Y_LN` | `S_ln_out` |

---

## 5. LINEAR PROJECTIONS (Q, K, V, MLP)

All linear layers share the same pipeline. We describe the general case; specific layers note any differences.

### 5.1 General MatMul Pipeline

```
Input:  X_in  [B, L, C_in]   int8, scale S_x, ZP zp_x
Weight: W     [C_out, C_in]  int8, scale S_w[c_out] per output channel, ZP = 0
Bias:   b     [C_out]        int32, scale S_x * S_w[c_out], ZP = 0
Output: Y_out [B, L, C_out]  int8, scale S_y, ZP zp_y
```

**Step 1: Zero-point correction (precomputed)**

```
# For asymmetric input:
zp_correction[c_out] = zp_x * Σ_{c_in} W_int8[c_out, c_in]   # int32, precomputed
# This is added to bias at calibration:
b_eff_int32[c_out] = b_int32[c_out] - zp_correction[c_out]
```

**Step 2: Integer MatMul**

```
For each output position (b, l) and output channel c_out:
    acc[c_out] = b_eff_int32[c_out]    # int32
    For c_in in [0, C_in):
        acc[c_out] += (int32)X_in_int8[b, l, c_in] * (int32)W_int8[c_out, c_in]
        # Note: int8 * int8 → int16 → accumulated into int32
```

**Step 3: Requantize (int32 → int8)**

```
# Per output channel c_out:
ratio[c_out] = S_x * S_w[c_out] / S_y    # fp32, precomputed as (M_int[c_out], sh[c_out])

scaled = (acc[c_out] * M_int[c_out]) >> sh[c_out]    # int32 arithmetic right shift
Y_out[c_out] = clip(scaled + zp_y, -128, 127)         # int8
```

### 5.2 Specific Projections

| Layer | Input Scale | Weight Scale | Bias Scale | Output Scale |
|-------|-------------|--------------|------------|--------------|
| Q projection | `S_ln_out` | `S_wQ[c]` | `S_ln_out * S_wQ[c]` | `S_Q` |
| K projection | `S_ln_out` | `S_wK[c]` | `S_ln_out * S_wK[c]` | `S_K` |
| V projection | `S_ln_out` | `S_wV[c]` | `S_ln_out * S_wV[c]` | `S_V` |
| Output proj | `S_attn_out` | `S_wO[c]` | `S_attn_out * S_wO[c]` | `S_proj_out` |
| MLP FC1 | `S_ln_out` | `S_wMLP1[c]` | `S_ln_out * S_wMLP1[c]` | `S_mlp1` |
| MLP FC2 | `S_gelu_out` | `S_wMLP2[c]` | `S_gelu_out * S_wMLP2[c]` | `S_mlp2` |

**Relative position bias**: Swin uses learnable relative position bias `B_rel[c_head, Nh*Nw, Nh*Nw]`. This is quantized to int8 with symmetric per-table scale `S_relpos`, and added to the QKᵀ accumulator after requantization alignment (see Section 7).

---

## 6. WINDOW PARTITIONING & CYCLIC SHIFT (SW-MSA)

These are data re-arrangement operations — **no arithmetic**, but they affect which data flows into attention. Importantly, they operate on int8 tensors with no scale change.

### 6.1 Window Partitioning

```
Input:  X [B, H, W, C]  int8
Output: X_windows [B * num_windows, Nw*Nw, C]  int8  (same scale and ZP)

num_windows = (H/Nw) * (W/Nw)   # e.g., for H=56, Nw=7: num_windows = 64
```

No computation — just reshape/gather. Scale and ZP unchanged.

### 6.2 Cyclic Shift (SW-MSA only)

```
# Shift by (-shift_size, -shift_size) pixels:
X_shifted [B, H, W, C] = torch.roll(X, shifts=(-s, -s), dims=(1, 2))  # int8, no arithmetic
```

Again, pure data movement. Same dtype, scale, ZP.

### 6.3 Attention Mask

The attention mask for SW-MSA is a **pre-computed int32 constant** added to the QKᵀ scores before softmax to block cross-region attention. Large negative values (typically -100 in float → very large negative int) effectively zero out those positions after softmax.

```
mask_int32[h, w] ∈ {0, LARGE_NEG}
# LARGE_NEG = round(-100.0 / S_attn_in) as int32, precomputed
# Added to qk_int8 (after requant) as int32 addition before LIS-Softmax
```

---

## 7. ATTENTION SCORE COMPUTATION (QKᵀ)

### 7.1 Inputs

| Variable | Dtype | Scale | ZP | Shape |
|----------|-------|-------|----|-------|
| `Q_int8` | int8 | `S_Q` | `zp_Q` | `[B*nW, nH, Nw², d_k]` |
| `K_int8` | int8 | `S_K` | `zp_K` | `[B*nW, nH, Nw², d_k]` |
| `B_rel_int8` | int8 | `S_relpos` | 0 | `[nH, Nw², Nw²]` |

where: `nW` = number of windows, `nH` = number of attention heads, `d_k = C / nH`.

### 7.2 Integer QKᵀ Computation

```
# For each (batch*window b, head h, query token i, key token j):

acc_qk_int32[b, h, i, j] = 0    # int32

# Zero-point corrections for asymmetric Q and K:
# Full correction = -zp_Q * Σ_k K[k] - zp_K * Σ_k Q[k] + zp_Q * zp_K * d_k
# The zp_Q term: precomputed per (b,h,j) as zp_correction_K[b,h,j]
# The zp_K term: precomputed per (b,h,i) as zp_correction_Q[b,h,i]
# The zp*zp term: scalar constant per layer = zp_Q * zp_K * d_k

For k in [0, d_k):
    acc_qk_int32[b, h, i, j] += Q_int8[b, h, i, k] * K_int8[b, h, j, k]   # int8 × int8 → int32

# Apply zero-point corrections:
acc_qk_int32[b, h, i, j] -= zp_correction_K[b, h, j]    # int32 (precomputed sums)
acc_qk_int32[b, h, i, j] -= zp_correction_Q[b, h, i]    # int32
acc_qk_int32[b, h, i, j] += zp_Q * zp_K * d_k           # int32 scalar

# Current effective float value: acc_qk_int32 * S_Q * S_K
```

### 7.3 Scale by 1/√d_k

In float: `score = QKᵀ / √d_k`. In integer form, this is folded into the requantization step:

```
# The requant multiplier already incorporates 1/√d_k:
ratio_qk = S_Q * S_K / (√d_k * S_attn_in)    # float32

# Decompose:
M_qk = round(ratio_qk * 2^sh_qk)              # int32 multiplier
# sh_qk chosen so M_qk ∈ [2^30, 2^31-1]

# Requantize to int8:
qk_scaled = (acc_qk_int32 * M_qk) >> sh_qk    # int32
attn_in_int8[b,h,i,j] = clip(qk_scaled + zp_attn_in, -128, 127)   # int8
```

### 7.4 Add Relative Position Bias

```
# Relative position bias is at scale S_relpos, attn scores at S_attn_in
# Must align to same scale before addition:
# B_rel contribution in attn_in units: B_rel_int8 * (S_relpos / S_attn_in)
relpos_ratio = round(S_relpos / S_attn_in * 2^sh_rp)   # int32, precomputed

attn_in_with_bias_int32[b,h,i,j] = (int32)attn_in_int8[b,h,i,j]
                                  + (B_rel_int8[h, i, j] * relpos_ratio) >> sh_rp
# Result is int32 representing value at scale S_attn_in

# SW-MSA mask (additive, large negative):
attn_in_with_bias_int32[b,h,i,j] += mask_int32[i,j]    # int32 + int32
```

This int32 tensor is the input to LIS-Softmax.

---

## 8. LIS-SOFTMAX — COMPLETE SPECIFICATION

### 8.1 Overview

LIS (Log-Int-Softmax) computes Softmax entirely in integer domain, outputting a **4-bit log2-quantized** attention map. This replaces float Softmax and enables the Attention×V matmul to use BitShift instead of multiply.

### 8.2 Inputs

| Variable | Dtype | Scale | ZP |
|----------|-------|-------|----|
| `attn_in_int32[i, j]` | int32 | `S_attn_in` | `zp_attn_in` (or 0 if handled above) |

For LIS, we assume input has been dequantized to a signed integer representation centered around 0. Let `q[j]` denote the j-th input score for query i (int32 at scale `S_attn_in`).

### 8.3 Step 1 — Maximum Subtraction (Numerical Stability)

```
q_max = max(q[0], q[1], ..., q[Nw²-1])    # int32 max, no arithmetic, just compare

q_tilde[j] = q[j] - q_max                  # int32, all values ≤ 0
# Effective float: q_tilde[j] * S_attn_in ≤ 0  ✓
```

### 8.4 Step 2 — i-exp (Integer-only Exponential)

i-exp approximates `exp(x̃)` using the decomposition `exp(x̃) = 2^{-z} * exp(p)` where `x̃ = (-ln2)*z + p`, `p ∈ (-ln2, 0]`.

**Constants (all precomputed, stored as int32)**:

```
S_attn_in = scale of input (float, known)

# ln(2) in units of S_attn_in:
q_ln2 = round(ln(2) / S_attn_in)      # int32, e.g., if S_attn_in = 0.01, q_ln2 = 69

# Polynomial coefficients for L(p) = 0.3585*(p+1.353)^2 + 0.344
# These are quantized to int at scale S_attn_in² for fixed-point polynomial evaluation:
a = 0.3585
b_coef = 1.353
c_coef = 0.344

# For fixed-point: store b and c in units of S_attn_in:
q_b = round(b_coef / S_attn_in)          # int32
# For quadratic term: compute at scale S_attn_in², so:
# S_L = a * S_attn_in² (the output scale of the polynomial)
S_L = a * S_attn_in * S_attn_in           # fp32 constant

q_c = round(c_coef / S_L)                 # int32 (c at scale S_L)

# Clipping bound: n * q_ln2 (protect against very negative inputs)
n_clip = 15   # clips values more negative than -15*ln2 ≈ -10.4
```

**i-exp algorithm (Algorithm 1 from FQ-ViT / I-BERT)**:

```
function i_exp(q_in: int32, q_ln2: int32, q_b: int32, q_c: int32, S_L: float32)
    -> (q_out: int32, S_out: float32):

    # Step 1: Clip to prevent extreme negative values
    q_in = max(q_in, -n_clip * q_ln2)       # int32

    # Step 2: Compute z = floor(-q_in / q_ln2)
    z = floor_div(-q_in, q_ln2)             # int32, z ≥ 0

    # Step 3: Compute p = q_in + z * q_ln2
    q_p = q_in + z * q_ln2                  # int32, represents p ∈ (-ln2, 0]
    # float equivalent: q_p * S_attn_in = p

    # Step 4: Evaluate polynomial L(p) = a*(p + b)^2 + c
    # In integer: L = a*(q_p + q_b)^2 + q_c  [at scale S_L = a*S_attn_in²]
    q_sum = q_p + q_b                        # int32  (p + b in units of S_attn_in)
    q_sq = q_sum * q_sum                     # int64 (to avoid overflow), then shift back if needed
    # q_sq at scale S_attn_in², so q_L = q_sq + q_c is at scale S_L:
    q_L = q_sq + q_c                         # int64 → int32 (q_c is already scaled)
    # More precisely: q_L = q_sum^2 + q_c   [both at scale S_attn_in² / a = S_L/a ... ]
    # Careful implementation: q_L = (q_sum * q_sum) + round(q_c * a)  [keep uniform scale]
    # Using scale S_attn_in²:
    #   q_L_at_Sattn² = round(a) * q_sum^2 + round(c / S_attn_in²)
    #   round(a * 2^16) = 23494, shift: q_L = (23494 * q_sum^2) >> 16 + q_c_at_Sattn²
    # (Implementation must choose a consistent fixed-point scale for S_L)

    # Step 5: Right-shift by z (implements 2^{-z} factor)
    # To prevent truncation error: left-shift first, then right-shift
    N_shift = n_clip   # = 15 for 4-bit attention
    q_out = q_L << (N_shift - z)             # int32 (shift left by N-z, equiv to divide by 2^z * 2^N)
    S_out = S_L / (2^N_shift)                # float scale of output

    return q_out, S_out
```

**Practical output**: `q_exp[j]` is int32 at scale `S_exp = S_L / 2^N_shift`. All `q_exp[j]` values are non-negative.

### 8.5 Step 3 — Summation and Reciprocal Softmax

```
# Sum of exponentials (denominator):
sum_exp = Σ_{j=0}^{Nw²-1} q_exp[j]    # int32 (sum of Nw² int32 values; 49 * 2^31 overflows!)
# IMPORTANT: Use int64 for sum_exp to prevent overflow.
sum_exp_int64 = Σ q_exp[j]              # int64

# Reciprocal fraction (inverted Softmax for log2):
# For LIS, we compute: attn_map = N - log2(sum_exp / exp_i)
#                              = N - log2(sum_exp) + log2(exp_i)
# Per FQ-ViT: q_rev[j] = floor(sum_exp / q_exp[j])   (integer division)
q_rev_int32[j] = (int32)(sum_exp_int64 / q_exp[j])   # integer division, result ≥ 1
# This represents (Σ exp_k) / exp_j = 1/softmax_j
```

### 8.6 Step 4 — Integer Log2 (Find First One)

```
function i_log2(q: int32) -> int32:
    # Finds M = position of most significant 1-bit (0-indexed from MSB)
    M = bit_length(q) - 1              # integer, e.g., q=0b1101 → M=3
    chi = (q >> (M - 1)) & 1          # the bit just below MSB
    return M + chi                     # round to nearest power-of-2 in log domain
    # e.g., q=0b1101: M=3, chi=1 (bit 2 of 0b1101 is 1), result=4
```

**Note**: This is a 1-instruction operation on hardware (CLZ instruction gives leading zero count, which gives M).

### 8.7 Step 5 — LIS Output

```
N = 2^b - 1 = 15   (for b=4, 4-bit quantization)

For each j:
    attn_int4[j] = clip(N - i_log2(q_rev_int32[j]), 0, N)   # uint4 ∈ [0, 15]
    # Represents: attn ≈ 2^{-(N - attn_int4[j])} = 2^{attn_int4[j] - N}
    # Scale: S_attn = 1 / 2^N = 1/32768

attn_int4 is stored as 4-bit unsigned integer (two values packed per byte in hardware).
```

### 8.8 LIS Scale Summary

| Stage | Dtype | Scale |
|-------|-------|-------|
| Input scores | int32 | `S_attn_in` |
| After max subtraction | int32 | `S_attn_in` |
| i-exp output | int32 | `S_exp = S_L / 2^N` |
| sum_exp | int64 | `S_exp` |
| q_rev (reciprocal) | int32 | dimensionless ratio |
| attn_int4 (LIS output) | uint4 | `1/2^N = 1/32768` |

---

## 9. ATTENTION × VALUE MATMUL

### 9.1 Key Insight: BitShift Replaces Multiply

Because `attn_int4[j]` represents `2^{attn_int4[j] - N}` at scale `1/2^N`, and V is quantized to int8:

```
Attn[i,j] · V[j, :] ≈ 2^{attn_int4[i,j] - N} · V_int8[j, :]
                     = (V_int8[j, :] << (N - attn_int4[i,j])) / 2^N   ... (FQ-ViT Eq. 17)
```

This converts every multiply into a **left-shift**.

### 9.2 Integer Computation

```
# Inputs:
# attn_int4[b, h, i, j]  : uint4,  scale 1/2^N
# V_int8[b, h, j, d]     : int8,   scale S_V, ZP zp_V
# N = 15 (for 4-bit attention)

# For each (b, h, i, d):
av_int32[b, h, i, d] = 0    # int32 accumulator

For j in [0, Nw²):
    shift = N - attn_int4[b, h, i, j]    # int, range [0, 15]
    v_adj = (int32)V_int8[b, h, j, d] - (int32)zp_V   # int32 (zero-point correction)
    av_int32[b, h, i, d] += v_adj << shift              # int32 left shift

# Effective scale of av_int32:
# Each term: 2^shift * S_V ≈ Attn[i,j] * 2^N * S_V
# Sum: (Σ Attn[i,j] * V[j,d]) * 2^N / S_attn
# av_int32 has scale: S_V / 2^N (as per FQ-ViT Eq. 44)
S_av = S_V / (2^N)     # = S_V / 32768
```

**Overflow analysis**: Each term is at most `2^15 * 127 = 4,161,536` (fits int32). Summing 49 tokens: max = `49 * 4,161,536 ≈ 2^27.9`, which fits int32.

### 9.3 Requantize to int8

```
ratio_av = S_av / S_attn_out = S_V / (2^N * S_attn_out)    # float32
M_av = round(ratio_av * 2^sh_av)                             # int32 multiplier

attn_out_int8[b, h, i, d] = clip(
    (av_int32[b, h, i, d] * M_av) >> sh_av + zp_attn_out,
    -128, 127
)   # int8
```

### 9.4 Head Concatenation & Output Projection

```
# Reshape: [B*nW, nH, Nw², d_k] → [B, H', W', C]  (no arithmetic, just reshape + window_reverse)
attn_out_int8: shape [B, H', W', C], scale S_attn_out, ZP zp_attn_out

# Cyclic shift reverse (SW-MSA only): torch.roll(+s, +s), no arithmetic

# Output projection (Linear layer, same as Section 5):
# W_O: int8, S_wO[c], ZP=0
# Bias: int32
# Output: proj_out_int8 [B, H', W', C], scale S_proj_out, ZP zp_proj_out
```

---

## 10. OUTPUT PROJECTION & RESIDUAL

### 10.1 Output Projection

Follows the standard linear pipeline from Section 5, with:
- Input: `attn_out_int8` at scale `S_attn_out`
- Weights at scale `S_wO[c]`
- Output at scale `S_proj_out`

### 10.2 First Residual Connection (Attention Branch)

```
# Residual: shortcut_int8 (input to this block) + proj_out_int8

# Inputs at potentially different scales → must align to common int32 representation
# Let S_res = S_proj_out (choose output scale as reference)

# Scale shortcut to match:
shortcut_ratio = S_x_in / S_proj_out    # fp32
M_shortcut = round(shortcut_ratio * 2^sh_res)   # int32

# Residual addition:
For each element e:
    shortcut_rescaled = ((int32)(shortcut_int8[e] - zp_shortcut) * M_shortcut) >> sh_res   # int32
    proj_adj = (int32)(proj_out_int8[e] - zp_proj_out)                                      # int32
    sum_int32[e] = shortcut_rescaled + proj_adj    # int32

# Requantize to int8 (output of first residual):
res1_int8[e] = clip((sum_int32[e] * M_res1) >> sh_res1 + zp_res1, -128, 127)  # int8
# scale S_res1, ZP zp_res1
```

**Note**: The second LayerNorm receives `res1_int8` as input. Its PTF factors `α[c]` are calibrated separately from the first LayerNorm's factors.

---

## 11. I-GELU — COMPLETE SPECIFICATION

I-GELU computes an integer-only approximation of GELU, used after the first MLP linear layer.

### 11.1 Definition

GELU(x) = x · ½ · (1 + erf(x/√2))

i-GELU approximates erf using the polynomial:
`L(x) = sgn(x) · [a · (clip(|x|, max=-b) + b)² + 1]`
where `a = -0.2888`, `b = -1.769`

### 11.2 Inputs

```
# MLP first linear output is available at INT32 precision before requantization
# (kept at INT32 as per I-BERT: "non-linear operations processed with INT32")
gelu_in_int32[e]   # int32, scale S_mlp1, ZP 0 (symmetric)
# Represents float value: x = gelu_in_int32[e] * S_mlp1
```

### 11.3 i-erf Computation

**Constants (precomputed at calibration, all int32)**:

```
a = -0.2888          # float
b_erf = -1.769       # float  (clip upper bound at -b = 1.769)
S_in = S_mlp1        # input scale

# Clip bound in integer units:
q_clip_bound = round(-b_erf / S_in)     # int32, = round(1.769 / S_mlp1)

# Polynomial output scale: S_L = a * S_in²
# (since L evaluates (x + b)^2 at scale S_in^2, then multiplies by a)
S_erf = |a| * S_in * S_in              # float

# Constant c = 1.0 in erf output (representing 1.0 at scale S_erf):
q_one = round(1.0 / S_erf)             # int32

# b_erf term in input units:
q_b_erf = round(b_erf / S_in)          # int32 (negative)
```

**Algorithm 2 (i-erf)**:

```
function i_erf(q_in: int32) -> (q_out: int32, S_out: float32):
    # Step 1: Extract sign
    sign_q = +1 if q_in >= 0 else -1    # int, ±1

    # Step 2: Absolute value and clip
    q_abs = abs(q_in)                    # int32
    q_abs_clipped = min(q_abs, q_clip_bound)   # int32, clip(|x|, max=1.769/S_in)

    # Step 3: Shift by b_erf
    # Note b_erf < 0, so q_b_erf < 0
    # clip(|x|, max=-b) + b = q_abs_clipped + q_b_erf (since b is negative, clip(|x|,1.769)-1.769)
    q_shifted = q_abs_clipped + q_b_erf  # int32  (can be negative if |x| < 1.769)

    # Step 4: Square (using int64 to prevent overflow)
    q_sq_int64 = (int64)q_shifted * (int64)q_shifted   # int64, scale S_in²

    # Step 5: Multiply by |a| and convert to S_erf scale
    # S_erf = |a| * S_in², so we need q_sq * |a|
    # Use fixed-point: |a| ≈ 18891 / 65536 (16-bit fixed-point approximation)
    a_fixed = 18891   # round(0.2888 * 2^16)
    q_a_sq_int64 = (q_sq_int64 * a_fixed) >> 16   # int64, now at scale S_erf

    # Step 6: Add 1.0 term (q_one at scale S_erf)
    q_L_int64 = q_a_sq_int64 + q_one              # int64

    # Step 7: Clamp to int32 (output is bounded: L ∈ [0, 1] → q_L ∈ [0, q_one])
    q_L_int32 = clip(q_L_int64, 0, q_one)         # int32

    # Step 8: Restore sign
    q_out = sign_q * q_L_int32                    # int32, scale S_erf

    return q_out, S_erf
    # q_out * S_erf ≈ erf(q_in * S_in)
```

### 11.4 i-GELU Computation

```
function i_gelu(q_in: int32, S_in: float32) -> (q_out: int32, S_out: float32):

    # Step 1: Compute i-erf at x/√2
    # x/√2 = q_in * S_in / √2, so pass q_in with adjusted scale S_in/√2:
    # (In practice: multiply q_in by round(√2 inverse) in fixed-point)
    sqrt2_inv_fixed = 46341   # round(1/√2 * 2^16) = round(0.7071 * 65536)
    q_in_scaled = (int32)(((int64)q_in * sqrt2_inv_fixed) >> 16)   # int32, scale ≈ S_in/√2

    q_erf, S_erf = i_erf(q_in_scaled)    # int32, scale S_erf = |a| * (S_in/√2)²

    # Step 2: Compute (1 + erf(x/√2)) / 2
    # erf term: q_erf at scale S_erf
    # 1.0 at scale S_erf: q_one (precomputed)
    q_1_plus_erf = q_erf + q_one           # int32 (note: erf ∈ [-1,1], so result ∈ [0, 2*q_one])
    # Divide by 2 (right-shift):
    q_half_factor = q_1_plus_erf >> 1      # int32, scale S_erf (represents ½(1+erf))

    # Step 3: Multiply by x
    # x = q_in * S_in, half_factor = q_half_factor * S_erf
    # GELU = x * half_factor
    q_gelu_int64 = (int64)q_in * (int64)q_half_factor    # int64
    S_gelu = S_in * S_erf                                  # float

    # Step 4: Normalize (reduce scale for int32 output)
    # Choose normalization shift sh_gelu so result fits int32:
    sh_gelu = ceil(log2(S_gelu / S_gelu_out))   # precomputed int
    q_gelu_int32 = (int32)(q_gelu_int64 >> sh_gelu)   # int32, scale S_gelu_out

    return q_gelu_int32, S_gelu_out
```

### 11.5 Requantize i-GELU Output

```
# After i-GELU: q_gelu_int32 at scale S_gelu
# Requantize to int8 for MLP second linear:
ratio_gelu = S_gelu / S_gelu_out     # float32
M_gelu = round(ratio_gelu * 2^sh_gelu_rq)   # int32 multiplier
gelu_int8 = clip((q_gelu_int32 * M_gelu) >> sh_gelu_rq + zp_gelu_out, -128, 127)   # int8
```

---

## 12. MLP SUB-BLOCK

### 12.1 Structure

```
LayerNorm → FC1 → I-GELU → FC2 → Residual
```

### 12.2 Full MLP Pipeline

```
# Input: res1_int8 [B, L, C]  int8, scale S_res1

# LN2 (PTF-LayerNorm): same as Section 4 but with different calibrated α and scales
LN2_out_int8 [B, L, C]   int8, scale S_ln2_out, ZP zp_ln2_out

# FC1 (Linear, C → 4C, following Swin convention):
mlp1_acc_int32 [B, L, 4C]   int32, scale S_ln2_out * S_wMLP1[c]
# Kept at INT32 — do NOT requantize before GELU (I-BERT prescription)
# ZP correction for LN2 output applied in the matmul

# I-GELU (on INT32 input):
gelu_int32 [B, L, 4C]   int32, scale S_gelu
# Then requantize → gelu_int8 [B, L, 4C]  int8, scale S_gelu_out

# FC2 (Linear, 4C → C):
mlp2_acc_int32 [B, L, C]   int32
mlp2_int8 [B, L, C]         int8, scale S_mlp2, ZP zp_mlp2

# Second Residual (res1_int8 + mlp2_int8 → block_out_int8):
# Scale alignment as in Section 10.2
block_out_int8 [B, L, C]   int8, scale S_block_out, ZP zp_block_out
```

---

## 13. PATCH MERGING

Patch Merging downsamples spatial resolution by 2× and doubles channels.

### 13.1 Data Flow

```
Input: block_out_int8 [B, H, W, C]   int8, scale S_in_merge

# Step 1: Gather patches (no arithmetic)
# Concatenate 4 non-overlapping 2×2 patches:
merged = concat([
    block_out_int8[:, 0::2, 0::2, :],   # top-left     shape [B, H/2, W/2, C]
    block_out_int8[:, 1::2, 0::2, :],   # bottom-left
    block_out_int8[:, 0::2, 1::2, :],   # top-right
    block_out_int8[:, 1::2, 1::2, :],   # bottom-right
], dim=-1)
# merged: [B, H/2, W/2, 4C]  int8, same scale S_in_merge (just data rearrangement)

# Step 2: LayerNorm (PTF) on merged [B, H/2, W/2, 4C]
# α factors calibrated for 4C channels
merged_ln_int8 [B, H/2, W/2, 4C]   int8, scale S_merge_ln

# Step 3: Linear projection 4C → 2C
# W_merge: int8, scale S_wmerge[c], ZP=0
# Output:
merged_out_int8 [B, H/2, W/2, 2C]  int8, scale S_merge_out, ZP zp_merge_out
```

No special arithmetic — Patch Merging is just gather + LayerNorm + Linear.

---

## 14. SCALE & ZERO-POINT PROPAGATION RULES

### 14.1 Master Propagation Table

| Operation | Input Scales | Output Scale | Rule |
|-----------|-------------|--------------|------|
| Linear (MatMul + bias) | `S_x, S_w[c]` | `S_y` (calibrated) | Requant: `M = S_x·S_w/S_y` |
| QKᵀ | `S_Q, S_K` | `S_attn_in` | Requant folds `1/√d_k`: `M = S_Q·S_K/(√d_k·S_attn_in)` |
| LIS-Softmax | `S_attn_in` | `1/2^N` | No scale param; log2 domain |
| Attn×V | `1/2^N, S_V` | `S_attn_out` | `S_av = S_V/2^N`; requant to `S_attn_out` |
| PTF-LayerNorm | `S_ln_in` | `S_ln_out` | Runtime A,B absorb scale ratio |
| I-GELU | `S_mlp1` | `S_gelu_out` | Fixed-point poly; scale tracked symbolically |
| Residual add | `S_a, S_b` | `S_out` | Rescale one branch; add in int32; requant |
| BitShift (PTF) | `S_ln_in` | `2^α[c]·S_ln_in` per channel | No multiply, just shift |
| Patch merge | `S_in` | `S_in` | Gather only, no arithmetic |

### 14.2 Requantization Multiplier Decomposition

For any rescaling by rational `r = S_acc / S_out`:

```
# Find integer multiplier and shift:
sh = 31 - floor(log2(r))        # shift so M fills 31 bits
M = round(r * 2^sh)             # M ≤ 2^31 - 1 (fits int32)

# Runtime: result = (acc_int32 * M) >> sh
# Intermediate: int64 (acc*M can exceed int32)
# Then clamp to int32/int8 as needed
```

### 14.3 Zero-Point Propagation in MatMul

For `Y = (X - zp_x) * W` with asymmetric X and symmetric W:

```
Y_int = (X_q * W) - zp_x * Σ(W)    # Σ(W) is sum of weights, precomputed per output channel
# This correction is folded into b_eff_int32 at calibration.
# No runtime floating-point cost.
```

### 14.4 Rounding Strategy

All shifts use **arithmetic right shift with rounding** (add half before shift):

```
y = (x + (1 << (sh - 1))) >> sh     # round-to-nearest
```

---

## 15. HARDWARE MAPPING

### 15.1 Fixed-Point Representation Format

All scales are implicitly in **Qm.n format** where the integer `M_int` and shift `sh` define the effective fixed-point factor. On hardware:

| Operation | Format | Notes |
|-----------|--------|-------|
| Weight storage | Q0.7 (int8, sym) | Channel-wise scales stored as fp32 lookup |
| Activation storage | Q0.7 (int8, asym) | ZP stored as int8 constant |
| Accumulator | Q0.31 (int32) | After MAC, before rescale |
| Rescale multiplier `M` | Q0.31 (int32) | Stored as 32-bit constant per layer |
| PTF α | Q0.2 (uint2/uint8) | Stored as LUT[C], 2 bits used |
| LIS attention | Q0.4 (uint4) | Two packed per byte |
| i-exp output | Q0.31 (int32) | Scale tracked by `S_exp` |
| i-erf intermediate | Q0.31 (int32) | `S_erf = |a| * S_in²` |

### 15.2 MAC → Accumulate → Rescale → Clamp Pipeline

```
For each output element:

Stage 1: MAC (integer multiply-accumulate)
    for each input element k:
        acc += (int32)(x_int8[k] - zp_x) * (int32)(w_int8[k])   # int32
    acc += b_eff_int32                                              # int32

Stage 2: Rescale (fixed-point multiply + shift)
    acc_64 = (int64)acc * (int64)M_int                            # int64
    acc_scaled = (int32)((acc_64 + (1LL << (sh-1))) >> sh)       # int32, rounded

Stage 3: Clamp and requantize
    y_int8 = (int8)clip(acc_scaled + zp_out, -128, 127)          # int8

Total pipeline: 3 stages, no floating-point
```

### 15.3 BitShift Hardware Path (LIS Attention × V)

```
For each (query i, value channel d):
    acc = 0   # int32
    for j in [0, Nw²):
        shift_amount = N - attn_int4[i, j]      # int, range [0, 15]
        v_adj = (int32)(v_int8[j, d]) - zp_V   # int32
        acc += v_adj << shift_amount             # barrel-shift, 1 clock cycle on most hardware
    # → acc has effective scale S_V / 2^N
```

Hardware cost vs standard: replaces `Nw²` multiplications with `Nw²` barrel-shifts (much cheaper).

### 15.4 Memory Layout

```
Weights (static):
    w_int8 [C_out, C_in]: row-major, contiguous int8
    S_w[C_out]: float32 array (one per output channel)
    b_eff_int32[C_out]: int32 array

Activations (streaming):
    x_int8 [B, L, C]: NHWC layout for spatial, [B, L, C] for sequence
    
PTF factors:
    α[C]: uint8 array (one per channel per LayerNorm)
    
LIS attention:
    attn_int4 [nW, nH, Nw², Nw²]: packed uint4, row-major
    Two uint4 packed per uint8 byte:
        byte = (attn[i] & 0xF) | ((attn[i+1] & 0xF) << 4)

Rescale constants per layer:
    M_int[C_out]: int32 array
    sh[C_out]: int8 array (shift amounts, typically 20-31)
    zp_out: int8 scalar
```

### 15.5 i-sqrt Implementation (Newton's Method Hardware)

```
For INT32 input n (used in PTF-LayerNorm):
    x = 1 << ((32 - clz(n) + 1) / 2)     # clz = count leading zeros, 1 instruction
    # Iterate (≤ 4 times for INT32, ≤ 6 for INT64):
    repeat:
        x_new = (x + n / x) / 2            # 1 division + 1 add + 1 shift
        if x_new >= x: break
        x = x_new
    return x
```

### 15.6 CLZ + FindFirstOne (i-log2 Hardware)

```
# i-log2(q) = M + χ where:
M = 31 - clz(q)           # most significant bit position, 1 instruction (CLZ)
χ = (q >> (M - 1)) & 1    # next bit, 1 instruction
return M + χ
# Total: 3 instructions
```

---

## 16. END-TO-END FORWARD PASS TRACE (ONE SWIN BLOCK)

We trace one complete Swin Transformer block (W-MSA variant). All shapes assume: `B=1, L=49 (7×7 window), C=96, nH=3, d_k=32, b=4`.

```
══════════════════════════════════════════════════════════════════
INPUT
══════════════════════════════════════════════════════════════════
x_in: shape [1, 49, 96], dtype=int8, scale=S_in, ZP=zp_in

══════════════════════════════════════════════════════════════════
STEP 1: LAYERNORM 1 (PTF)
══════════════════════════════════════════════════════════════════
1a. PTF Shift
    X_centered[l,c] = x_in[l,c] - zp_in                → int16 [49, 96]
    X̂_Q[l,c] = X_centered[l,c] << α[c]                 → int16 [49, 96]
    (α[c] ∈ {0,1,2,3} from calibration LUT)

1b. Statistics (per token l)
    M1[l] = Σ_c X̂_Q[l,c]                               → int32 [49]
    M2[l] = Σ_c X̂_Q[l,c]²                              → int64 [49]
    var_num[l] = 96*M2[l] - M1[l]²                      → int64 [49]
    σ_int[l] = i_sqrt(var_num[l] + ε_int)               → int32 [49]

1c. Normalized output
    A_float[l,c] = γ_int[c] * S_γ * C / (S_ln_out * σ_int[l])   → float (runtime!)
    # Approximated as: N2[l,c] / 2^N1[l,c], int32/int
    Y_LN1[l,c] = clip((sign_A * N2 * (X̂_Q - μ_int) + B_int) >> N1 + zp_ln1_out, -128,127)
    Output: Y_LN1 [49, 96], int8, scale=S_ln1_out, ZP=zp_ln1_out

══════════════════════════════════════════════════════════════════
STEP 2: QKV PROJECTIONS
══════════════════════════════════════════════════════════════════
2a. Q projection (96 → 96):
    acc_Q[l, c] = b_eff_Q[c] + Σ_{c'} Y_LN1[l,c'] * W_Q[c,c']   → int32 [49, 96]
    Q_int8[l, c] = clip((acc_Q * M_Q[c]) >> sh_Q[c] + zp_Q, -128,127) → int8 [49, 96]
    Reshape → [3, 49, 32]  (nH=3, d_k=32)

2b. K projection (same): K_int8 [3, 49, 32], int8, S_K
2c. V projection (same): V_int8 [3, 49, 32], int8, S_V

══════════════════════════════════════════════════════════════════
STEP 3: ATTENTION SCORES (QKᵀ)
══════════════════════════════════════════════════════════════════
For each head h in [0,3), query i in [0,49), key j in [0,49):
    acc_qk[h,i,j] = b_eff_qk + Σ_{k=0}^{31} Q_int8[h,i,k] * K_int8[h,j,k]
                    - zp_correction_K[h,j] - zp_correction_Q[h,i] + const_zz
    → int32 [3, 49, 49]

# Fold 1/√32 = 1/5.66 into requant:
ratio_qk = S_Q * S_K / (5.657 * S_attn_in)
attn_in_int8[h,i,j] = clip((acc_qk * M_qk) >> sh_qk + zp_attn_in, -128, 127)
    → int8 [3, 49, 49]

# Add relative position bias (pre-scaled to S_attn_in units):
attn_in_int32[h,i,j] = (int32)attn_in_int8[h,i,j]
                       + (B_rel_int8[h,i,j] * M_relpos) >> sh_relpos
    → int32 [3, 49, 49]

══════════════════════════════════════════════════════════════════
STEP 4: LIS-SOFTMAX
══════════════════════════════════════════════════════════════════
For each head h, query i:
    q_tilde[j] = attn_in_int32[h,i,j] - max_j(attn_in_int32[h,i,:])   → int32 [49]
    q_exp[j], S_exp = i_exp(q_tilde[j])                                  → int32 [49]
    sum_exp = Σ_j q_exp[j]                                               → int64
    q_rev[j] = sum_exp / q_exp[j]                                        → int32 [49]
    attn_int4[h,i,j] = clip(N - i_log2(q_rev[j]), 0, 15)               → uint4 [49]
    # N=15, packed as uint4

Output: attn_int4 [3, 49, 49], uint4, scale=1/32768

══════════════════════════════════════════════════════════════════
STEP 5: ATTENTION × V (BITSHIFT)
══════════════════════════════════════════════════════════════════
For each head h, query i, value dim d:
    av_int32[h,i,d] = Σ_{j=0}^{48} (V_int8[h,j,d] - zp_V) << (15 - attn_int4[h,i,j])
    → int32 [3, 49, 32],  scale = S_V / 32768

attn_out_int8[h,i,d] = clip((av_int32 * M_av) >> sh_av + zp_attn_out, -128, 127)
    → int8 [3, 49, 32]
Reshape → [49, 96]

══════════════════════════════════════════════════════════════════
STEP 6: OUTPUT PROJECTION
══════════════════════════════════════════════════════════════════
acc_O[l,c] = b_eff_O[c] + Σ_{c'} attn_out_int8[l,c'] * W_O[c,c']   → int32 [49, 96]
proj_out_int8 = clip((acc_O * M_O[c]) >> sh_O[c] + zp_proj_out, -128, 127)   → int8 [49, 96]

══════════════════════════════════════════════════════════════════
STEP 7: FIRST RESIDUAL
══════════════════════════════════════════════════════════════════
# Align x_in scale to proj_out scale:
x_in_rescaled[l,c] = ((int32)(x_in[l,c] - zp_in) * M_res1) >> sh_res1   → int32
proj_adj[l,c]       = (int32)(proj_out_int8[l,c] - zp_proj_out)           → int32
sum_res1[l,c]       = x_in_rescaled + proj_adj                            → int32

res1_int8 = clip((sum_res1 * M_res1_rq) >> sh_res1_rq + zp_res1, -128, 127)  → int8 [49, 96]

══════════════════════════════════════════════════════════════════
STEP 8: LAYERNORM 2 (PTF) — same structure as Step 1
══════════════════════════════════════════════════════════════════
Input: res1_int8 [49, 96], int8, S_res1
Output: Y_LN2 [49, 96], int8, S_ln2_out
(Separate calibrated α_LN2[c] and scale/ZP parameters)

══════════════════════════════════════════════════════════════════
STEP 9: MLP FC1
══════════════════════════════════════════════════════════════════
acc_MLP1[l,c] = b_eff_MLP1[c] + Σ_{c'} Y_LN2[l,c'] * W_MLP1[c,c']  → int32 [49, 384]
# DO NOT requantize — keep int32 for I-GELU

══════════════════════════════════════════════════════════════════
STEP 10: I-GELU
══════════════════════════════════════════════════════════════════
For each element e in [49*384]:
    x_int32 = acc_MLP1[e]             # int32, scale S_mlp1 = S_ln2_out * S_wMLP1

    # i-erf:
    sign_e = sign(x_int32)
    q_abs = min(abs(x_int32), q_clip_bound)
    q_shifted = q_abs + q_b_erf       # int32
    q_sq = q_shifted * q_shifted      # int64
    q_a_sq = (q_sq * 18891) >> 16     # int64, |a|≈18891/2^16
    q_L = clip(q_a_sq + q_one, 0, q_one)   # int32 at scale S_erf
    q_erf_result = sign_e * q_L       # int32

    # i-GELU = x * (1 + erf(x/√2)) / 2:
    q_1pe = q_erf_result + q_one      # int32 (1 + erf)
    q_half = q_1pe >> 1               # int32 (halved)
    q_gelu_int64 = (int64)x_int32 * (int64)q_half   # int64
    gelu_int32[e] = (int32)(q_gelu_int64 >> sh_gelu_norm)   # int32, scale S_gelu

gelu_int8 = clip((gelu_int32 * M_gelu_rq) >> sh_gelu_rq + zp_gelu_out, -128,127)  → int8 [49, 384]

══════════════════════════════════════════════════════════════════
STEP 11: MLP FC2
══════════════════════════════════════════════════════════════════
acc_MLP2[l,c] = b_eff_MLP2[c] + Σ_{c'} gelu_int8[l,c'] * W_MLP2[c,c']  → int32 [49, 96]
mlp2_int8 = clip((acc_MLP2 * M_MLP2[c]) >> sh_MLP2[c] + zp_mlp2, -128, 127)      → int8 [49, 96]

══════════════════════════════════════════════════════════════════
STEP 12: SECOND RESIDUAL
══════════════════════════════════════════════════════════════════
res1_rescaled = ((int32)(res1_int8 - zp_res1) * M_res2) >> sh_res2   → int32
mlp2_adj      = (int32)(mlp2_int8 - zp_mlp2)                         → int32
sum_res2      = res1_rescaled + mlp2_adj                              → int32

block_out_int8 = clip((sum_res2 * M_res2_rq) >> sh_res2_rq + zp_out, -128, 127)  → int8 [49, 96]

══════════════════════════════════════════════════════════════════
OUTPUT
══════════════════════════════════════════════════════════════════
block_out_int8: shape [1, 49, 96], dtype=int8, scale=S_out, ZP=zp_out
→ Passed to next Swin block (or Patch Merging if end of stage)
══════════════════════════════════════════════════════════════════
```

---

## 17. WORKED SYMBOLIC NUMERICAL EXAMPLE

To make the pipeline concrete, we trace single-element values symbolically.

### 17.1 PTF-LayerNorm Example

```
Assume: C=4, S_ln_in=0.05, zp_ln_in=10, K=3

X_Q (raw int8 for one token):  [12, 8, 50, 6]
α   (calibrated):              [0,  1, 2,  0]

Step 1 - Center:
    X_centered = [12-10, 8-10, 50-10, 6-10] = [2, -2, 40, -4]  (int16)

Step 2 - PTF Shift:
    X̂_Q = [2<<0, -2<<1, 40<<2, -4<<0] = [2, -4, 160, -4]  (int16)

Effective float: [2*0.05, -4*0.05, 160*0.05, -4*0.05] = [0.10, -0.20, 8.00, -0.20]
(This represents the "equalized" input as if channel 3 was scaled up 4×)

Step 3 - Statistics:
    M1 = 2 + (-4) + 160 + (-4) = 154                     (int32)
    M2 = 4 + 16 + 25600 + 16 = 25636                     (int64)
    var_num = 4*25636 - 154² = 102544 - 23716 = 78828    (int64)
    σ_int = i_sqrt(78828) ≈ 280                           (int32)
    (280² = 78400 ≈ 78828 ✓)

Step 4 - Affine (illustrative for channel 2):
    A_float[2] = γ[2] * S_γ * C / (S_ln_out * σ_int)
               = (assume γ[2]*S_γ=1.0) → 1.0 * 4 / (S_ln_out * 280)
    μ_int = 154/4 = 38
    num = X̂_Q[2] - μ_int = 160 - 38 = 122
    Y_Q_raw[2] = sign_A * N2 * 122 / 2^N1 + B_offset
```

### 17.2 LIS-Softmax Example

```
Assume: N=15, S_attn_in=0.02, d_k=32
Input scores (int32): q = [-50, -20, 0, -100, -30]  (after ZP correction)
Float equivalents:        [-1.0, -0.4, 0.0, -2.0, -0.6]

Step 1 - Subtract max:
    q_max = 0
    q_tilde = [-50, -20, 0, -100, -30]   (all ≤ 0 ✓)

Step 2 - i-exp for q_tilde[1] = -20 (float: -0.4):
    q_ln2 = round(0.6931 / 0.02) = 35
    z = floor(20/35) = 0
    q_p = -20 + 0*35 = -20
    (polynomial evaluation at q_p=-20, scale 0.02)
    L(-0.4) ≈ exp(-0.4) ≈ 0.670  → q_exp[1] ≈ round(0.670 / S_exp)

Step 3 - Suppose q_exp values are [int32]:
    q_exp = [9000, 21000, 32768, 3000, 17000]
    sum_exp = 82768  (int64)

Step 4 - q_rev:
    q_rev[2] = 82768 / 32768 = 2  (integer division)
    → attn_int4[2] = 15 - i_log2(2) = 15 - 1 = 14  ✓ (highest attention)

    q_rev[3] = 82768 / 3000 = 27
    → i_log2(27): 27 = 0b11011, M=4, χ=1, result=5
    → attn_int4[3] = 15 - 5 = 10  (lower attention)

Final attn_int4 = [_, 13, 14, 10, _] (values for keys 0..4)
Float meaning: ≈ 2^(14-15) = 0.5 for key 2, 2^(10-15) ≈ 0.031 for key 3
```

### 17.3 Attention × V BitShift Example

```
Assume N=15, V_int8[j=2, d=0] = 64, zp_V = 0
attn_int4[i=0, j=2] = 14

shift = N - attn_int4 = 15 - 14 = 1
contribution = 64 << 1 = 128

For j=3: attn_int4=10, V=32
    shift = 15 - 10 = 5
    contribution = 32 << 5 = 1024

av_int32 = 128 + 1024 + ... (sum over all j)
Scale: S_V / 2^15 = S_V / 32768
```

---

## APPENDIX A: CONSTANTS SUMMARY TABLE

| Constant | Value | Dtype | Purpose |
|----------|-------|-------|---------|
| K (PTF) | 3 | int | Max α exponent |
| N (LIS) | 15 | int | 4-bit log2 range |
| i-exp clip | 15 | int | Max z in i-exp |
| i-exp a | 0.3585 | float | Polynomial coefficient |
| i-exp b | 1.353 | float | Polynomial coefficient |
| i-exp c | 0.344 | float | Polynomial coefficient |
| i-erf a | -0.2888 | float | Polynomial coefficient |
| i-erf b | -1.769 | float | Clip bound (−b = 1.769) |
| sqrt2_inv | 0.7071 | float | For x/√2 in i-GELU |
| ε (LN) | 1e-5 | float | Numerical stability |
| Newton iters (sqrt) | ≤6 | int | For INT64 input |
| Rounding | RTN | — | Round-to-nearest |

---

## APPENDIX B: IMPLEMENTATION CHECKLIST

Hardware engineers should verify each item:

- [ ] All int8×int8 products widened to int32 before accumulation
- [ ] Bias pre-stored as int32 at scale `S_x * S_w`
- [ ] ZP correction terms precomputed and folded into bias
- [ ] Rescale multiplier `M` stored as int32; product computed in int64
- [ ] PTF α stored as uint8 LUT, indexed by channel
- [ ] i-sqrt uses int64 arithmetic for LayerNorm variance
- [ ] i-exp: polynomial intermediate products in int64
- [ ] i-erf: q_sq is int64 before multiplying by `|a|`
- [ ] LIS sum_exp uses int64 (not int32)
- [ ] LIS attn_int4 packed as two uint4 per byte
- [ ] BitShift in Attn×V uses arithmetic left-shift
- [ ] Residual scale alignment uses int64 intermediate
- [ ] All right-shifts are arithmetic (sign-preserving)
- [ ] Rounding: add `1 << (sh-1)` before each right-shift
- [ ] CLZ instruction used for i-log2 (3 instructions total)
- [ ] SW-MSA mask pre-quantized as large negative int32
- [ ] Relative position bias pre-scaled to S_attn_in units

---

*End of Specification*

*Sources: FQ-ViT (Lin et al., 2023) — PTF and LIS methods; I-BERT (Kim et al., 2021) — i-GELU, i-exp, i-sqrt, i-erf methods; Jacob et al. (2018) — foundational integer-only quantization framework.*
