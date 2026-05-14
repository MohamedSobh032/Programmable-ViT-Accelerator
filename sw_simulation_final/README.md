# Quantized Swin-Transformer Tiny — Hardware Engineer Reference

**Target audience:** FPGA / ASIC / accelerator engineers integrating this INT8 inference pipeline.
This document is the authoritative specification for the arithmetic, memory layout,
quantization scheme, and fixed-point pipeline used by `quant_swin_hw.ipynb`.

---

## Table of Contents

1. [Repository Contents](#1-repository-contents)
2. [System Overview](#2-system-overview)
3. [Dataset & Model Configuration](#3-dataset--model-configuration)
4. [Quantization Scheme — Foundations](#4-quantization-scheme--foundations)
5. [Fixed-Point Requantization — Dyadic Scaling](#5-fixed-point-requantization--dyadic-scaling)
6. [Module-by-Module Hardware Specification](#6-module-by-module-hardware-specification)
   - 6.1 [QLinear](#61-qlinear)
   - 6.2 [QIntLayerNorm](#62-qintlayernorm)
   - 6.3 [QIntGELU](#63-qintgelu)
   - 6.4 [QIntSoftmax](#64-qintsoftmax)
   - 6.5 [QWindowAttention](#65-qwindowattention)
   - 6.6 [QMlp](#66-qmlp)
   - 6.7 [QSwinBlock](#67-qswinblock)
7. [Float-Only Components (CPU Side)](#7-float-only-components-cpu-side)
8. [End-to-End Integer Pipeline](#8-end-to-end-integer-pipeline)
9. [Memory Layout & Sizing](#9-memory-layout--sizing)
10. [Calibration & Freeze Procedure](#10-calibration--freeze-procedure)
11. [Precision & Overflow Analysis](#11-precision--overflow-analysis)
12. [Trace File Schema](#12-trace-file-schema)
13. [hw_trace_tool.py Reference](#13-hw_trace_toolpy-reference)
14. [Numeric Examples](#14-numeric-examples)
15. [Glossary](#15-glossary)

---

## 1. Repository Contents

| File | Description |
|------|-------------|
| `quant_swin_hw.ipynb` | Hardware-oriented cleaned notebook. Runs training, calibration, INT8 evaluation, SNR diagnostic, and exports `quant_trace.pkl`. |
| `hw_trace_tool.py` | CLI tool for processing `quant_trace.pkl`. Two modes: `summary` (full log) and `module` (HEX dumps for RTL/HW verification). |
| `quant_trace.pkl` | Generated after running `quant_swin_hw.ipynb`. Input to `hw_trace_tool.py`. |
| `README.md` | This document. |

---

## 2. System Overview

```
┌────────────────────────────────────────────────────────────────┐
│                        System Partitioning                      │
├─────────────────────────────┬──────────────────────────────────┤
│      CPU (float32)          │     Accelerator (INT8)            │
├─────────────────────────────┼──────────────────────────────────┤
│  PatchEmbed (Conv2D fp32)   │                                   │
│  Initial LayerNorm          │                                   │
│                             │  ┌─ QSwinBlock (INT8 in/out) ─┐  │
│  CPU quantizes activations  │  │  QIntLayerNorm              │  │
│  (uint8 per-tensor)  ──────►│  │  QWindowAttention           │  │
│                             │  │    QIntSoftmax              │  │
│                             │  │    QLinear (QKV, proj)      │  │
│                             │  │  QMlp                       │  │
│                             │  │    QLinear (fc1, fc2)       │  │
│                             │  │    QIntGELU                 │  │
│                             │  └──────────────────────────── ┘  │
│  CPU requantizes between    │◄──── INT8 output                  │
│  consecutive QSwinBlocks    │                                   │
│                             │  (Repeat per block in each stage) │
│  PatchMerging (fp32)        │                                   │
│  Final head + softmax fp32  │                                   │
└─────────────────────────────┴──────────────────────────────────┘
```

**Key design principle:** The accelerator dispatches one `QSwinBlock` at a time.
Residual additions that span block boundaries are computed on CPU in float32.
All `QSwinBlock`-internal residuals are computed in INT8/INT32 on the accelerator.

---

## 3. Dataset & Model Configuration

| Parameter | Value |
|-----------|-------|
| Dataset | CIFAR-10 |
| Image size | 224 × 224 (resized) |
| Number of classes | 10 |
| Batch size | 64 |
| Calibration batches | 10 |
| Fine-tune epochs | 5 |
| Model | Swin-Transformer Tiny |
| `embed_dim` | 96 |
| `depths` | (2, 2, 6, 2) |
| `num_heads` | (3, 6, 12, 24) |
| `window_size` | 7 |
| `patch_size` | 4 |
| Checkpoint | `swin_cifar10_best.pth` |
| Trace output | `quant_trace.pkl` |
| Device | CUDA if available, else CPU |

---

## 4. Quantization Scheme — Foundations

### 4.1 Uniform Affine Quantization

All tensor quantization uses the standard affine (asymmetric) formula:

$$
q = \text{clamp}\!\left(\text{round}\!\left(\frac{x}{s}\right) + z,\ q_{\min},\ q_{\max}\right)
$$

$$
\hat{x} = (q - z) \cdot s
$$

where $s$ is the **scale** (float32), $z$ is the **zero-point** (integer).

### 4.2 Activation Quantization — Asymmetric Per-Tensor

| Property | Value |
|----------|-------|
| Bit-width | 8 |
| Signed/unsigned | **Unsigned** INT8 (range 0–255, `uint8`) |
| Granularity | Per-tensor |
| Zero-point ($z$) | Learned integer in [0, 255] |
| Scale ($s$) | Learned positive float32 |
| Observer | MinMax (running min/max during calibration) |
| Formula | $q = \text{clamp}(\text{round}(x/s) + z,\ 0,\ 255)$ |

> **Hardware note:** Even though the type is unsigned (0–255), hardware must treat
> subtracted values `(q - z_in)` as signed INT8 during accumulation.
> The subtraction itself is performed in INT16 or INT32 to avoid underflow.

### 4.3 Weight Quantization — Symmetric Per-Channel

| Property | Value |
|----------|-------|
| Bit-width | 8 |
| Signed/unsigned | **Signed** INT8 (range −127 to +127; −128 excluded) |
| Granularity | Per output-channel |
| Zero-point ($z_w$) | Always 0 (symmetric) |
| Scale ($s_w[oc]$) | Per-channel float32 |
| Formula | $w_{\text{int}}[oc] = \text{clamp}(\text{round}(W[oc]/s_w[oc]),\ -127,\ 127)$ |

> **Hardware note:** $z_w = 0$ means the weight does NOT need zero-point subtraction.
> This eliminates an entire correction term from the bias pre-computation, simplifying
> the MAC datapath.

### 4.4 Bias Quantization — Implicit INT32 / INT64

Bias is not independently quantized. It is rescaled to the accumulated scale and stored as INT32/INT64:

$$
b_{\text{int}}[oc] = \text{round}\!\left(\frac{b[oc]}{s_x \cdot s_w[oc]}\right)
$$

This value is **pre-loaded into the accumulator** before the MAC loop begins.

### 4.5 Quantization Observer

Class: `MinMaxObserver`

Tracks running min/max across all calibration batches:
```python
self.min_val = min(self.min_val, x.min())
self.max_val = max(self.max_val, x.max())
```

After calibration:
```python
q_range = 2^8 - 1 = 255
s = (max_val - min_val) / q_range
z = clamp(round(-min_val / s), 0, 255)
```

---

## 5. Fixed-Point Requantization — Dyadic Scaling

### 5.1 The Requantization Problem

After a linear operation:

$$
\text{acc} = \sum_k (q_x[k] - z_x) \cdot w_{\text{int}}[k] + b_{\text{int}}
$$

The accumulated value lives at scale $S_{\text{acc}} = s_x \cdot s_w$.
We need to map it to the output scale $s_y$:

$$
\text{ratio} = \frac{S_{\text{acc}}}{s_y} = \frac{s_x \cdot s_w}{s_y}
$$

### 5.2 Dyadic Fixed-Point Decomposition

`compute_requant_fixed_point(ratio)` decomposes the ratio using `math.frexp`:

```python
mantissa, exponent = math.frexp(ratio)   # ratio = mantissa × 2^exponent
M_int  = round(mantissa × 2^31)          # Q31 integer mantissa
shift  = 31 - exponent                   # total right-shift
```

Mathematical identity:

$$
\text{acc} \times \text{ratio} = \frac{\text{acc} \times M_{\text{int}}}{2^{31}} \times 2^{\text{exponent}} = \frac{\text{acc} \times M_{\text{int}}}{2^{\text{shift}}}
$$

### 5.3 Requantization Hardware Operation

```
y_int = (acc × M_int + 2^(shift-1)) >> shift  +  z_out
y_int = clamp(y_int, INT8_MIN, INT8_MAX)
```

Where:
- `acc` is **INT64** (mandatory — see Section 11)
- `M_int` is a **Q31 scalar** per output channel
- `>> shift` is arithmetic right-shift (round-half-up by adding `2^(shift-1)` first)
- `z_out` is the output zero-point

> **Critical rounding rule:** Always add `+half` (never `±half`). The original
> IQS-style code used `±half` based on sign — this is incorrect because
> INT8 range is asymmetric (−128 to +127) and bias introduces signed accumulations
> even for non-negative inputs.

### 5.4 Per-Channel vs Scalar Requantization

- **QLinear weights**: per-channel → `M_int` and `shift` are vectors of length `out_features`
- **QSwinBlock residual addition**: scalar (single ratio for the entire activation tensor)
- **QIntLayerNorm affine**: per-channel `M_gamma` and scalar `n_gamma`

---

## 6. Module-by-Module Hardware Specification

### 6.1 QLinear

**Role:** Fully-connected layer with INT8 MAC + requantize.

#### Attributes (set at `freeze()`)

| Attribute | Type | Description |
|-----------|------|-------------|
| `s_x` | float32 scalar | Input activation scale |
| `z_x` | int scalar | Input activation zero-point (uint8) |
| `s_y` | float32 scalar | Output activation scale |
| `z_y` | int scalar | Output activation zero-point (int8) |
| `s_w` | float32 vector `[out_features]` | Per-channel weight scale |
| `z_w` | int vector `[out_features]` | Per-channel weight zero-point (always 0) |
| `w_int` | int8 `[out_features, in_features]` | Quantized weights |
| `b_int` | int64 `[out_features]` | Quantized bias |
| `M_req` | int64 `[out_features]` | Q31 requant multiplier per output channel |
| `shift_req` | int64 `[out_features]` | Right-shift per output channel |

#### Forward Datapath

```
Input:  x_uint8  [B, ..., in_features]   (uint8, asymmetric)
Output: y_int8   [B, ..., out_features]  (int8, asymmetric)

Step 1: x_int  = x_uint8.long() - z_x           # signed int64, broadcastable
Step 2: acc    = x_int @ w_int.T + b_int         # int64 matmul + bias
Step 3: half   = 1 << (shift_req - 1)            # round-half-up constant
Step 4: scaled = (acc * M_req + half) >> shift_req
Step 5: y      = scaled + z_y
Step 6: y      = clamp(y, INT8_MIN, INT8_MAX)
```

#### Accumulator Bit-Width

$$
|\text{acc}|_{\max} = \text{in\_features} \times 127 \times 127 + |b_{\text{int}}|_{\max}
$$

For `in_features=96` (smallest Swin block): $96 \times 127^2 = 1{,}548{,}672 \ll \text{INT32\_MAX}$.
For `in_features=768` (largest MLP hidden): $768 \times 127^2 \approx 12.4M \ll \text{INT32\_MAX}$.

INT32 accumulator is sufficient for this model, but **INT64 is used for safety**.

---

### 6.2 QIntLayerNorm

**Role:** Integer-only Layer Normalization with Config C fused affine rescaling.

#### Key Attributes

| Attribute | Description |
|-----------|-------------|
| `C` | Number of channels (normalized_shape[-1]) |
| `s_x`, `z_x` | Input scale/zp |
| `s_y`, `z_y` | Output scale/zp |
| `M_gamma` | INT8 vector `[C]` — fixed-point signed gamma multiplier (q1_signed) |
| `n_gamma` | INT64 scalar — global right-shift for gamma |
| `sign_gamma` | INT64 vector `[C]` — absorbed into M_gamma, kept as +1 |
| `b_int` | INT64 vector `[C]` — integer bias (beta term) |

#### Freeze Computation

```python
a_fp    = gamma / s_y                          # target activation scale factors
# Note: a_fp is NOT divided by s_x — that scale is absorbed into the normalization step
qbits_eff = 7                                  # 8-bit signed gamma (1 bit sign)
global_exp = max(exponent(a_fp))
n_gamma = qbits_eff - global_exp               # global shift
M_gamma = clamp(round(a_fp * 2^n_gamma), -128, 127) # Q1.7 signed
sign_gamma = 1                                 # sign absorbed in M_gamma
b_int   = round(beta / s_y)
```

#### Forward Datapath

```
x_int  = input.long()
q_c    = x_int - z_x                            # [B, N, C] int64

# Compute I-BERT integer variance (no float needed)
acc_sum    = sum(q_c, dim=-1, keepdim=True)     # int64 [B, N, 1]
acc_sum_sq = sum(q_c^2, dim=-1, keepdim=True)   # int64 [B, N, 1]
var        = (C * acc_sum_sq - acc_sum^2).clamp(min=0) # int64 [B, N, 1]
isqrt_val  = isqrt_log_lut(var)                 # Q0.16 Log-scaled LUT

# Fused affine normalization
deviation = C * q_c - acc_sum                   # int64 [B, N, C]
prod      = deviation * isqrt_val               # Q16 normalized value
prod_g    = prod * M_gamma                      # fused multiply with INT8 gamma
total_shift = 16 + n_gamma
y         = ((prod_g + 2^(total_shift-1)) >> total_shift) * sign_gamma + b_int
y         = clamp(y + z_y, INT8_MIN, INT8_MAX)
```

> **Hardware note:** The `isqrt` uses Newton-Raphson integer square root:
> ```python
> def isqrt(n: torch.Tensor) -> torch.Tensor:
>     x = (n.float().sqrt()).long().clamp(min=1)
>     # 2 refinement iterations
>     for _ in range(2):
>         x = (x + n // x) >> 1
>     x = torch.where(x * x > n, x - 1, x)
>     return x.clamp(min=1)
> ```
> A hardware block must implement this as iterative integer divide or use a
> lookup table for the initial estimate.

---

### 6.3 QIntGELU

**Role:** INT8 GELU activation via 256-entry lookup table.

#### Key Attributes

| Attribute | Description |
|-----------|-------------|
| `s_x`, `z_x` | Input scale/zp |
| `s_y`, `z_y` | Output scale/zp |
| `_lut_gelu` | int8 tensor `[256]` — precomputed GELU values |

#### Freeze — LUT Construction

```python
# Build 256 representative float values (one per INT8 input)
q_vals  = torch.arange(0, 256, dtype=torch.float32)    # uint8 space
x_float = (q_vals - z_x) * s_x                          # dequantize
y_float = x_float * 0.5 * (1 + torch.erf(x_float / sqrt(2)))  # true GELU
lut     = round(y_float / s_y) + z_y
lut     = clamp(lut, INT8_MIN, INT8_MAX).to(torch.int8)  # _lut_gelu
```

#### Forward Datapath

```
idx   = (x_uint8.long() + 128 - z_x).clamp(0, 255)   # remap to LUT index
                                                        # for uint8 input: idx = x_uint8
y     = lut_gelu[idx]                                   # int8 table lookup
```

> **Hardware note:** This is a pure LUT operation — zero multiplications.
> The LUT fits in 256 bytes. Hardware can implement as a 256×8 ROM.

---

### 6.4 QIntSoftmax

**Role:** Fixed-point softmax using exponential LUT. Returns unnormalized
`(q_exp, S)` for deferred division in `QWindowAttention`.

#### Parameters

| Parameter | Description |
|-----------|-------------|
| `q_ln2` | Integer representation of ln(2) at input scale: `q_ln2 = round(ln(2) / s_x)` |
| `_N_EXP` | Fixed exponent scaling factor = 23 (i.e., `2^23`) |
| `floor_factor` | Clamp lower bound = −2^7 = −128 (prevents LUT underflow) |
| `_q_bar_min` | `floor_factor * q_ln2` — minimum shifted logit value |
| `_lut_exp` | int64 tensor of length `abs(q_bar_min)+1` — exponential LUT |
| `s_x` | Input logit scale (float32) |

#### LUT Construction

```python
k_range  = torch.arange(0, abs(q_bar_min)+1)         # [0 .. |q_bar_min|]
x_vals   = -k_range.float() * s_x                     # float logit values
lut_exp  = round(exp(x_vals) * 2^N_EXP).long()        # int64 scaled exponentials
```

#### Forward Datapath

```
q       = x_int.long()                                 # INT64
q_max   = q.amax(dim=-1, keepdim=True)                 # per-row max
q_bar   = (q - q_max).clamp(q_bar_min, 0)             # shift to ≤ 0, clamp floor
idx     = (-q_bar).clamp(0, len(lut_exp)-1)            # LUT address
q_exp   = lut_exp[idx]                                 # INT64 exponentials
S       = q_exp.sum(dim=-1, keepdim=True)              # INT64 row sums
return q_exp, S                                         # deferred normalisation
```

> **Hardware note:** The return value is NOT a probability — normalisation
> (division by S) is performed in the AxV step of `QWindowAttention`.
> This avoids a costly INT64 division per element.

---

### 6.5 QWindowAttention

**Role:** Multi-head window self-attention with INT8 QKV projection,
INT8 softmax, INT8 value accumulation, and INT8 output projection.

#### Internal Modules

| Sub-module | Type | Description |
|------------|------|-------------|
| `qkv` | `QLinear` | Projects input [B×Nw, C] → [B×Nw, 3×H×head_dim] |
| `softmax` | `QIntSoftmax` | Attention score softmax |
| `proj` | `QLinear` | Output projection [B×Nw, C] → [B×Nw, C] |

#### Attention Score Computation

After QKV projection:
```
q, k, v = split(qkv_out, chunks=3, dim=-1)          # int8 each
attn_int = (q.long() - z_qkv) @ (k.long() - z_qkv).T   # int64 QK^T per head
attn_int = attn_int * M_qk + half >> shift_qk            # requantize to int8
attn_int = clamp(attn_int + optional_mask, INT8_MIN, INT8_MAX)
q_exp, S = softmax(attn_int)                          # INT64 q_exp, S
```

#### Attention × Value (AxV) with Deferred Normalization

```
# v_int lives at z_qkv offset
v_shifted = v.long() - z_qkv                        # int64
acc_av    = q_exp @ v_shifted                        # int64 matmul (sum over N_w tokens)
av_normed = round(acc_av / S)                       # integer division — deferred softmax norm
```

The final output is requantized from the AxV scale to `s_av`:
```
ratio_av = s_qkv / s_av                              # ratio = scale_in / scale_out for AxV
y_av = requantize(av_normed, ratio_av, z_av)         # → int8
```

Then fed to `proj` QLinear.

> **Hardware note:** `round(acc_av / S)` is a signed integer division.
> If `S` is guaranteed non-zero (softmax row sum of non-negative exponentials),
> this is safe. Hardware should implement as `(acc_av * inv_S) >> 32` where
> `inv_S` is precomputed as a fixed-point reciprocal.

---

### 6.6 QMlp

**Role:** Two-layer MLP with INT8 layers and INT8 GELU.

**Sub-modules:**

| Sub-module | Type | Description |
|------------|------|-------------|
| `fc1` | `QLinear` | Expand: `[..., C]` → `[..., 4C]` |
| `act` | `QIntGELU` | Activation: `[..., 4C]` → `[..., 4C]` |
| `fc2` | `QLinear` | Contract: `[..., 4C]` → `[..., C]` |

**Critical alignment:** `fc2.s_x` and `fc2.z_x` must equal `act.s_y` and `act.z_y`.
This is enforced in `QMlp.freeze()`:
```python
self.fc2.s_x = self.act.s_y
self.fc2.z_x = self.act.z_y
```
If this alignment is skipped, `fc2` will requantize using wrong input statistics → catastrophic output error.

---

### 6.7 QSwinBlock

**Role:** Complete Swin Transformer block: LN → W-Attention → residual → LN → MLP → residual.

#### Residual Addition (Integer)

Two INT8 residual additions occur per block. Both use fixed-point dyadic scaling:

```
# Residual 1: after Window Attention
# x:   input activation at scale (s_x, z_x)   — typically input of norm1
# attn: output of proj at scale (s_attn, z_attn)
acc_res1  = (x.long() - z_x) * M_res1           # or ratio-scaled
             + (attn.long() - z_attn) * M_attn1  # weighted sum
y_res1    = (acc_res1 + half1) >> shift1 + z_res1
y_res1    = clamp(y_res1, INT8_MIN, INT8_MAX)     # → int8

# Residual 2: after MLP
acc_res2  = (y_res1.long() - z_res1) * M_res2 + (mlp_out.long() - z_mlp) * M_mlp
y_res2    = (acc_res2 + half2) >> shift2 + z_res2
y_res2    = clamp(y_res2, INT8_MIN, INT8_MAX)     # → int8
```

All `M_res*`, `shift*`, `z_res*`, `s_res*` are computed in `QSwinBlock.freeze()`.

---

## 7. Float-Only Components (CPU Side)

These components run in **float32 only** and are NOT on the accelerator:

| Component | Description |
|-----------|-------------|
| `PatchEmbed` | 2D Conv + LayerNorm — first layer, float32 |
| `PatchMerging` | Downsampling between stages — float32 |
| `SwinTransformer.norm` | Final normalization — float32 |
| `SwinTransformer.head` | Classification head (Linear) — float32 |
| Residuals across blocks | Float activations inter-block |

The float components are standard PyTorch modules with no quantization.

---

## 8. End-to-End Integer Pipeline

```
Image (float32, [1, 3, 224, 224])
    │
    ▼
PatchEmbed (float32 conv)  →  [1, 3136, 96]
    │
    ▼ LayerNorm (float32)
    │
    ├── CPU quantizes: x_uint8 = quant(x_float, s_x, z_x)   [uint8]
    │
    ▼
┌─── QSwinBlock ─────────────────────────────────────────────────────────┐
│  1. norm1 = QIntLayerNorm(x_uint8)           → int8                   │
│  2. attn  = QWindowAttention(norm1)          → int8                   │
│     2a. qkv  = QLinear(norm1)                → int8                   │
│     2b. [q,k,v] = split(qkv); attn_scores = qk_int @ k.T             │
│     2c. Requantize attn_scores               → int8                   │
│     2d. q_exp, S = QIntSoftmax(attn_scores)  → int64                  │
│     2e. acc_av = q_exp @ v                   → int64                  │
│     2f. av_norm = acc_av / S                 → int64                  │
│     2g. av_int8 = requantize(av_norm)        → int8                   │
│     2h. y_proj = QLinear(av_int8)            → int8                   │
│  3. y1 = _int_add_requant(x, y_proj)         → int8  (residual 1)     │
│  4. norm2 = QIntLayerNorm(y1)                → int8                   │
│  5. mlp   = QMlp(norm2)                      → int8                   │
│     5a. fc1 = QLinear(norm2)                 → int8                   │
│     5b. act = QIntGELU(fc1)                  → int8                   │
│     5c. fc2 = QLinear(act)                   → int8                   │
│  6. y2 = _int_add_requant(y1, mlp)           → int8  (residual 2)     │
└────────────────────────────────────────────────────────────────────────┘
    │
    ▼ CPU dequantizes: x_float = (y2.float() - z_out) * s_out
    │
    ├── (Optional) PatchMerging (float32) between stages
    │
    └── (Repeat per block / stage)
    │
    ▼
Final LayerNorm + head (float32)  →  logits [1, 10]
```

---

## 9. Memory Layout & Sizing

### 9.1 Tensor Layout

All tensors are stored in **C-contiguous row-major order** (same as `numpy` default / `torch.Tensor.contiguous()`).

For a 4-D weight tensor `[out_ch, in_ch, kH, kW]` (OIHW):
- Innermost dimension (kW) is stored contiguously
- Access pattern: `offset = ((oc * in_ch + ic) * kH + kr) * kW + kc`

For a 2-D weight tensor `[out_features, in_features]`:
- Access pattern: `offset = oc * in_features + ic`

### 9.2 Data Type Sizing

| Type | Bytes/element | Usage |
|------|---------------|-------|
| `torch.int8` / `torch.uint8` | 1 | Activations, weights |
| `torch.int32` | 4 | Intermediate requant |
| `torch.int64` | 8 | Accumulators, softmax |
| `torch.float32` | 4 | Scales, float-side ops |

### 9.3 Model Parameter Memory (approximate)

| Stage | Depths | embed_dim | Param memory (INT8 weights) |
|-------|--------|-----------|----------------------------|
| Stage 0 | 2 blocks | 96 | ~2.8 MB |
| Stage 1 | 2 blocks | 192 | ~5.6 MB |
| Stage 2 | 6 blocks | 384 | ~33 MB |
| Stage 3 | 2 blocks | 768 | ~26 MB |
| **Total** | **12 blocks** | — | **~68 MB** |

> These are rough estimates. Use `hw_trace_tool.py --mode summary` for exact per-layer byte counts from actual traced forward pass.

### 9.4 Activation Buffer Sizing (largest tensors)

For Stage 0, window size 7, input resolution 56×56:

| Tensor | Shape | Size |
|--------|-------|------|
| Input to block | `[1, 3136, 96]` | 301 KB |
| QKV projection output | `[64, 49, 288]` | 903 KB |
| Attention scores | `[64, 3, 49, 49]` | 462 KB |
| MLP hidden | `[1, 3136, 384]` | 1.2 MB |

---

## 10. Calibration & Freeze Procedure

### 10.1 Two-Phase Workflow

**Phase 1 — Calibration (float32 forward pass)**

```python
model.model_open_calibrate()    # sets all observers active
for batch in calib_loader:
    model(batch)                 # accumulates min/max in MinMaxObserver
model.model_close_calibrate()   # freezes scales & zero-points
```

During calibration, the model runs in **float32**. The `MinMaxObserver` records
activation ranges. Weight ranges are computed directly from the loaded weights.

**Phase 2 — Freeze (one-time setup)**

```python
model.model_set_quant(True)
```

This calls `freeze()` on all quantized modules, which:
1. Computes `w_int` from float weights + `s_w`
2. Computes `b_int` from float bias + accumulated scale
3. Computes `M_req`, `shift_req` from `compute_requant_fixed_point(ratio)`
4. Builds LUTs for `QIntGELU` and `QIntSoftmax`
5. Computes `M_gamma`, `n_gamma`, `sign_gamma`, `b_int` for `QIntLayerNorm`
6. Aligns `fc2.s_x / z_x` to `act.s_y / z_y` in each `QMlp`

After `freeze()`, all operations are purely integer.

### 10.2 Calling `model_set_quant(False)` / `model_set_quant(True)`

Toggles between float and INT8 mode for all `QSwinBlock`s:
- `False`: float32 inference (for SNR comparison)
- `True`: full INT8 inference

---

## 11. Precision & Overflow Analysis

### 11.1 MAC Accumulator

| Parameter | Value |
|-----------|-------|
| Input range (centred) | $[-z_x, 255-z_x] \subseteq [-127, 255]$ |
| Weight range | $[-127, +127]$ (excludes −128) |
| Max per-element product | $255 \times 127 = 32{,}385$ |
| Max accumulated (in\_features=768) | $768 \times 32{,}385 \approx 24.9M$ |
| INT32\_MAX | $2{,}147{,}483{,}647$ |
| Headroom | $\approx 86\times$ |
| Bias range (int64) | Can be very large; INT64 always sufficient |

**Verdict:** INT32 is safe for all layers in this model. INT64 is used for correctness guarantees.

### 11.2 LayerNorm Variance Computation

| Expression | Max value | Type needed |
|------------|-----------|-------------|
| `q_c` | $[-127, 255]$ | INT16 |
| `q_c^2` | $65{,}025$ | INT32 |
| `m2 = sum(q_c^2)` for C=96 | $6{,}242{,}400$ | INT32 |
| `C * m2` for C=768 | $\approx 4.8 \times 10^9$ | **INT64** |
| `m1 = sum(q_c)` for C=768 | $\pm 195{,}840$ | INT32 |
| `m1^2` | $\approx 3.8 \times 10^{10}$ | **INT64** |

**Verdict:** INT64 required for variance computation when C > ~256.

### 11.3 Softmax Exponentials

| Expression | Max value |
|------------|-----------|
| `q_bar` | $0$ (always ≤ 0) |
| `q_bar_min` | $-128 \times q\_ln2$ |
| `lut_exp[0]` | $2^{23} \approx 8.4M$ |
| `S = sum(lut_exp)` for N_w=49 | $\leq 49 \times 2^{23} \approx 412M$ |
| `acc_av = q_exp @ v` | $\leq 49 \times 2^{23} \times 127 \approx 52G$ → **INT64** |

**Verdict:** INT64 mandatory for AxV accumulation.

### 11.4 Rounding Modes

| Stage | Mode | Implementation |
|-------|------|----------------|
| Quantize activations | Round-nearest-even | `torch.round` |
| Requantize (MAC output) | Round-half-up | `(acc * M + half) >> shift` |
| LayerNorm affine | Round-half-up | `(prod_d + half) >> n_gamma` |
| AxV normalization | `torch.round` | floating: `round(acc_av / S)` |
| LUT lookup (GELU, exp) | Exact | Pre-computed at freeze |

---

## 12. Trace File Schema

`quant_trace.pkl` is a Python `pickle` file containing:

```python
{
    "trace": OrderedDict {           # module_name → entry_dict
        "<module_name>": {
            "module_type":   str,    # "QLinear" | "QIntLayerNorm" | "QIntGELU" | "QIntSoftmax"
            "input_shape":   tuple,
            "input_dtype":   str,    # e.g. "torch.uint8"
            "input_layout":  str,    # human description
            "output_shape":  tuple,
            "output_dtype":  str,
            "output_layout": str,
            "scale_in":      float,
            "zp_in":         int,
            "scale_out":     float | None,
            "zp_out":        int | None,
            "scale_w":       Tensor | None,  # per-channel weight scales
            "zp_w":          Tensor | None,  # per-channel weight zp (all 0)
            "alpha":         None,           # reserved
            "q_input":       TensorSummary | None,
            "q_weights":     TensorSummary | None,
            "q_bias":        TensorSummary | None,
            "q_output":      TensorSummary | None,
            "weight_shape":  tuple | None,
            "weight_dtype":  str | None,
            "weight_bits":   int | None,
            "weight_mem_bytes": int,
            "bias_shape":    tuple | None,
            "bias_dtype":    str | None,
            "bias_mem_bytes": int,
            "m_int":         TensorSummary | None,  # Q31 requant multiplier
            "shift":         TensorSummary | None,  # right-shift count
            "rounding_mode": str,
            "saturation_mode": str,
            "accumulator_bitwidth": int,
            "act_in_bytes":  int,
            "act_out_bytes": int,
            "tensor_layout": "row_major_C_contiguous",
            # QIntLayerNorm extras:
            "ln_C": int, "ln_M_gamma": TensorSummary, "ln_n_gamma": TensorSummary,
            "ln_sign_gamma": TensorSummary, "ln_b_int": TensorSummary,
            # QIntGELU extras:
            "gelu_lut": TensorSummary,
            # QIntSoftmax extras:
            "softmax_q_ln2": int, "softmax_N_EXP": int, "softmax_floor_factor": int,
            "softmax_lut_exp": TensorSummary, "softmax_q_bar_min": int,
            "softmax_S": TensorSummary,
        },
        ...
    },
    "memory": {
        "total_param_bytes":      int,
        "total_activation_bytes": int,
        "peak_activation_bytes":  int,
        "per_layer": {
            "<module_name>": {"weight": int, "bias": int, "activation": int},
            ...
        }
    },
    "logits":          Tensor,    # [1, 10] float32
    "predicted_class": int,
    "input_image":     Tensor,    # [1, 3, 224, 224] float32
    "metadata": {
        "timestamp":   str,       # ISO-8601
        "model_type":  str,       # "QSwinTransformer-Tiny"
        "num_classes": 10,
        "img_size":    224,
        "seed":        42,
    }
}
```

### TensorSummary schema

```python
{
    "shape": tuple,
    "dtype": str,
    "min":   float,
    "max":   float,
    "mean":  float,
    "data":  torch.Tensor,   # actual tensor (CPU)
}
```

---

## 13. hw_trace_tool.py Reference

### Installation

No additional dependencies beyond PyTorch standard library (uses `struct`, `pickle`, `argparse`).

### Usage

```bash
# Full trace summary log (default mode):
python hw_trace_tool.py

# Explicit summary mode with custom output:
python hw_trace_tool.py --mode summary --trace quant_trace.pkl --log my_report.log

# Interactive module selection:
python hw_trace_tool.py --mode module

# Specific module by full name:
python hw_trace_tool.py --mode module --module layers.0.blocks.0.attn.qkv

# Partial name match (unambiguous):
python hw_trace_tool.py --mode module --module blocks.0.attn.qkv

# Custom output directory:
python hw_trace_tool.py --mode module --module layers.0.blocks.0.attn.qkv --outdir hw_out/
```

### Output Files

**`--mode summary`**

| File | Description |
|------|-------------|
| `quant_trace.log` (default) | Full log: memory summary, per-module detail (I/O shapes, precision, quant params, dyadic multipliers, tensor stats) |

**`--mode module`**

| File | Description |
|------|-------------|
| `<module>_inputs_weights_biases.hex` | IEEE-754 hex scales/zp, full input tensor, weight tensor, bias tensor |
| `<module>_outputs.hex` | Full output tensor in two's-complement hex |
| `<module>_summary.log` | Human-readable precision spec, datapath sequence, validation guide |

### Hex Format

All integer values are printed as zero-padded uppercase two's-complement hex:
- `int8`  → 2 hex digits, e.g. `0xFF` = −1
- `int32` → 8 hex digits, e.g. `0x0000007F` = 127
- `int64` → 16 hex digits

All float32 values are printed as IEEE-754 big-endian hex:
- `1.0` → `0x3F800000`
- `-1.0` → `0xBF800000`

---

## 14. Numeric Examples

### Example: QLinear Requantization

Assume:
- `in_features = 4`
- `s_x = 0.02`, `z_x = 128`
- `s_w = [0.01, 0.01]` (2 output channels)
- `s_y = 0.03`, `z_y = 0`
- `w_int = [[127, -127, 64, -64], [32, -32, 16, -16]]`
- `b_int = [100, 50]`
- `x_uint8 = [130, 122, 140, 110]`

**Step 1:** Centre input
```
x_int = [130-128, 122-128, 140-128, 110-128] = [2, -6, 12, -18]
```

**Step 2:** MAC
```
acc[0] = 2×127 + (-6)×(-127) + 12×64 + (-18)×(-64) + 100
       = 254 + 762 + 768 + 1152 + 100 = 3036

acc[1] = 2×32 + (-6)×(-32) + 12×16 + (-18)×(-16) + 50
       = 64 + 192 + 192 + 288 + 50 = 786
```

**Step 3:** Requantize (compute ratio for ch 0)
```
ratio = s_x × s_w[0] / s_y = 0.02 × 0.01 / 0.03 = 0.006667
mantissa, exponent = frexp(0.006667) → (0.8533, -6)
M_int = round(0.8533 × 2^31) = 1833308160
shift = 31 - (-6) = 37
```

**Step 4:** Apply
```
half = 2^(37-1) = 2^36 = 68719476736
scaled = (3036 × 1833308160 + 68719476736) >> 37
       = (5567999574360 + 68719476736) >> 37
       = 5636719051096 >> 37
       ≈ 40 (approximately; exact value depends on rounding)
y[0] = 40 + 0 = 40
```

---

### Example: QIntGELU LUT

For `s_x = 0.02`, `z_x = 128`:

| `q` (uint8) | `x_float = (q-128)×0.02` | `GELU(x_float)` | `lut[q]` |
|-------------|--------------------------|-----------------|----------|
| 0 | −2.56 | ≈ −0.0003 | 0 |
| 64 | −1.28 | ≈ −0.147 | round(−0.147/s_y)+z_y |
| 128 | 0.0 | 0.0 | z_y |
| 192 | +1.28 | ≈ 1.133 | round(1.133/s_y)+z_y |
| 255 | +2.54 | ≈ 2.540 | clamp(round(2.540/s_y)+z_y, -128, 127) |

---

## 15. Glossary

| Term | Definition |
|------|------------|
| **INT8** | 8-bit signed integer, range −128 to +127 |
| **UINT8** | 8-bit unsigned integer, range 0 to 255 |
| **INT32** | 32-bit signed integer (accumulator) |
| **INT64** | 64-bit signed integer (safe accumulator) |
| **FP32** | 32-bit IEEE-754 float (scales, float-side ops) |
| **Affine quantization** | $q = \text{clamp}(\text{round}(x/s)+z, q_{\min}, q_{\max})$ |
| **Symmetric quantization** | Affine with $z=0$ (used for weights) |
| **Asymmetric quantization** | Affine with $z \neq 0$ (used for activations) |
| **Per-tensor** | Single scale/zp shared across all elements of a tensor |
| **Per-channel** | Separate scale/zp per output channel |
| **MinMaxObserver** | Observer tracking running min/max for scale calibration |
| **Dyadic scaling** | $\text{ratio} = M_{\text{int}} / 2^{\text{shift}}$ — exact multiply-shift on integers |
| **Q31** | Fixed-point with 31 fractional bits (mantissa in $[0.5, 1)$ × $2^{31}$) |
| **QSwinBlock** | Quantized Swin Transformer block (full INT8 pipeline) |
| **QLinear** | INT8 fully-connected layer with per-channel weight quant + dyadic requant |
| **QIntLayerNorm** | Integer-only layer normalization using integer sqrt + fixed-point affine |
| **QIntGELU** | INT8 GELU via 256-entry lookup table |
| **QIntSoftmax** | Fixed-point softmax with deferred normalisation (returns q_exp, S) |
| **QWindowAttention** | INT8 window multi-head self-attention |
| **QMlp** | INT8 two-layer MLP (QLinear × 2 + QIntGELU) |
| **Calibration** | Float32 forward pass to collect activation statistics |
| **Freeze** | Post-calibration step: quantize weights, build LUTs, compute dyadic params |
| **PatchEmbed** | Float32 Conv2D that converts input image to patch tokens |
| **PatchMerging** | Float32 spatial downsampling between Swin stages |
| **window_size** | Spatial window size for local attention = 7 (7×7 = 49 tokens per window) |
| **CIFAR-10** | 10-class image classification dataset; images resized to 224×224 |
| **SNR** | Signal-to-noise ratio (dB) comparing float and INT8 activations: $10\log_{10}(\sigma^2_\text{signal}/\sigma^2_\text{noise})$ |
| **CosSim** | Cosine similarity between float and INT8 activation vectors |
| **Round-half-up** | Rounding mode: $\lfloor x + 0.5 \rfloor$ (always add half, never subtract) |
| **isqrt** | Integer square root using Newton-Raphson iteration |
| **LUT** | Lookup table: precomputed ROM indexed by integer input |

---

*End of document.*

