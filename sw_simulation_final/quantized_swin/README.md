# quantized_swin

**Enterprise-grade modular Python package for hardware-faithful INT8 quantization of Swin Transformer models.**

This package refactors a monolithic notebook implementation into a clean, Single-Responsibility-Principle-compliant architecture while preserving **exact mathematical and functional parity** with the original. Every quantization formula, bit-shifting operation, fixed-point integer conversion, lookup-table address computation, and calibration routine is identical to the source.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Directory Structure](#directory-structure)
3. [Module Reference](#module-reference)
   - [config.py](#configpy)
   - [core/](#core)
   - [utils/](#utils)
   - [layers/](#layers)
   - [models/](#models)
   - [pipeline/](#pipeline)
   - [trace/](#trace)
4. [Quantization Design](#quantization-design)
5. [Hardware Execution Model](#hardware-execution-model)
6. [Dependency Stack](#dependency-stack)
7. [Configuration Reference](#configuration-reference)
8. [Execution Instructions](#execution-instructions)
9. [Extending the Package](#extending-the-package)

---

## Architecture Overview

```
FP32 Image
    │
    ▼
PatchEmbed  (float Conv2d + LayerNorm)
    │
    ▼
BasicLayer ×4  ◄─── CPU orchestration layer
    │   ├── CPU quantise input  (fp32 → int8)
    │   ├── QSwinBlock[0]       ◄─── ACCELERATOR (int8-only)
    │   ├── CPU inter-block requantise
    │   ├── QSwinBlock[1]       ◄─── ACCELERATOR (int8-only)
    │   └── CPU dequantise output (int8 → fp32)
    │
    ▼
LayerNorm + AdaptiveAvgPool1d + Linear head  (float)
    │
    ▼
Logits
```

Each `QSwinBlock` contains:

```
INT8 input
    ├── QIntLayerNorm  (I-BERT variance + log-LUT isqrt + fused INT8 gamma)
    ├── QWindowAttention
    │       ├── QLinear (QKV projection)
    │       ├── INT64 QK matmul  (double-precision simulation)
    │       ├── requantize_precomputed → INT8 logits
    │       ├── QIntSoftmax  (exp LUT + sigma LUT, no runtime division)
    │       ├── INT64 AxV matmul
    │       ├── requantize_precomputed
    │       └── QLinear (proj)
    ├── _int_add_requant  (residual 1, fixed-point, zero float)
    ├── QIntLayerNorm
    ├── QMlp
    │       ├── QLinear (fc1)
    │       ├── QIntGELU  (64-entry INT8 LUT)
    │       └── QLinear (fc2, scale-aligned to GELU output)
    └── _int_add_requant  (residual 2, fixed-point, zero float)
INT8 output
```

---

## Directory Structure

```
quantized_swin/
├── __init__.py
├── config.py                   # All hyperparameters and runtime settings
├── run_pipeline.py             # Top-level orchestration script
│
├── core/                       # Quantization primitives
│   ├── __init__.py
│   ├── bit_types.py            # BitType class + BT_INT8 / BT_UINT8 / BT_INT32
│   ├── observers.py            # MinMaxObserver (per-tensor & per-channel)
│   └── luts.py                 # _get_log_lut, _leading_bit_pos, isqrt_log_lut
│
├── utils/                      # Low-level fixed-point arithmetic
│   ├── __init__.py
│   └── arithmetic.py           # compute_requant_fixed_point, requantize,
│                               # requantize_precomputed
│
├── layers/                     # Quantized operator implementations
│   ├── __init__.py
│   ├── linear.py               # QLinear
│   ├── layernorm.py            # QIntLayerNorm
│   ├── gelu.py                 # QIntGELU
│   └── softmax.py              # QIntSoftmax
│
├── models/                     # Transformer component blocks + full model
│   ├── __init__.py
│   ├── windowing.py            # to_2tuple, window_partition, window_reverse
│   ├── attention.py            # QWindowAttention
│   ├── mlp.py                  # QMlp
│   ├── swin_block.py           # QSwinBlock
│   └── swin_model.py           # DropPath, Mlp, PatchEmbed, WindowAttention,
│                               # SwinTransformerBlock, PatchMerging,
│                               # BasicLayer, SwinTransformer,
│                               # build_swin_tiny, replace_swin_blocks
│
├── pipeline/                   # Data loading and evaluation utilities
│   ├── __init__.py
│   ├── data.py                 # get_cifar10_loaders
│   └── evaluate.py             # evaluate (top-1 accuracy)
│
└── trace/                      # Hardware-validation trace infrastructure
    ├── __init__.py
    ├── builders.py             # _make_tensor_summary + per-module entry builders
    └── hooks.py                # register_trace_hooks, _trace_cache, _hook_handles
```

---

## Module Reference

### `config.py`

Centralises every tunable constant in one place.

| Symbol | Type | Default | Description |
|---|---|---|---|
| `APPROX_SOFTMAX_KWARGS` | `dict` | `{w:8, input_range:12.0, …}` | Hardware softmax LUT configuration |
| `DEVICE` | `torch.device` | CUDA if available, else CPU | Runtime compute device |
| `CHECKPOINT_PATH` | `Path` | `swin_cifar10_best.pth` | CIFAR-10 fine-tuned checkpoint |
| `TRACE_PATH` | `Path` | `quant_trace.pkl` | Output pickle for hardware validation |
| `NUM_CLASSES` | `int` | `10` | CIFAR-10 output classes |
| `CALIB_BATCHES` | `int` | `10` | Calibration batches (pass 1) |
| `FINETUNE_EPOCHS` | `int` | `5` | Training epochs if no checkpoint found |
| `BATCH_SIZE` | `int` | `64` | DataLoader batch size |
| `IMG_SIZE` | `int` | `224` | Input image resolution |
| `SEED` | `int` | `42` | Deterministic seed for trace export |

---

### `core/`

**`bit_types.py`** — `BitType` descriptor and three canonical instances.

- `BitType(bits, signed, name)` — holds `lower_bound`, `upper_bound`, `torch_dtype()`.
- `BT_INT8` — 8-bit signed `[-128, 127]`
- `BT_UINT8` — 8-bit unsigned `[0, 255]`
- `BT_INT32` — 32-bit signed `[-2^31, 2^31−1]`

**`observers.py`** — `MinMaxObserver(mode)`.

- `mode="per_tensor"` — asymmetric, maps the full observed range to the INT8 code-book.
- `mode="per_channel_weight"` — symmetric per output-channel, forces `zero_point=0`.
- `update(v)` — accumulate running min/max.
- `compute_scale_zp(bit_type)` → `(scale, zero_point)`.

**`luts.py`** — Log-addressed inverse-square-root lookup table.

- `_get_log_lut(max_exp, mant_bits)` — builds and caches the `65536/sqrt(x)` LUT.
- `_leading_bit_pos(x)` — pure-integer `floor(log2(x))` via binary search.
- `isqrt_log_lut(var_tensor)` — dispatches variance values through the LUT.

---

### `utils/`

**`arithmetic.py`** — dyadic requantization helpers (no float at inference time).

| Function | Description |
|---|---|
| `compute_requant_fixed_point(ratio)` | Decompose float ratio → `(M: int64 Q31, shift: int64)`. Called once at `freeze()`. |
| `requantize(acc, ratio, zp_out)` | Float-ratio requantization with runtime `frexp`. Used in CPU inter-block path only. |
| `requantize_precomputed(acc, M, shift, zp_out)` | Fixed-point requantization with pre-loaded registers. Zero float ops. Hardware inference path. |

All three implement the round-half-up formula:

```
scaled = acc * M
half   = 1 << (shift − 1)   (if shift > 0)
y      = (scaled + half) >> shift   +   zp_out
```

---

### `layers/`

**`linear.py`** — `QLinear(in_features, out_features, bias)`

Weights: INT8 symmetric per-channel. Activations: INT8 asymmetric per-tensor. MAC: INT64 via `torch.matmul(...double()...)`. Stores hardware registers `M_req`, `shift_req`.

**`layernorm.py`** — `QIntLayerNorm(normalized_shape, eps)`

Config-C design. Integer variance formula: `C·Σx² − (Σx)²`. ISQRT via log LUT. Fused INT8 gamma with global shift. Pre-quantised beta.

**`gelu.py`** — `QIntGELU()`

64-entry INT8 LUT built at `freeze()` from exact GELU evaluations. Single array index at inference — zero float ops, zero approximation error.

**`softmax.py`** — `QIntSoftmax(dim, vector_dim)`

Exp LUT + sigma LUT pair eliminates runtime division. Scale adapter maps calibrated INT8 logit codes to LUT-domain codes via precomputed `(M_input, shift_input)`. Class-level CPU and per-device LUT caching.

---

### `models/`

**`windowing.py`** — `to_2tuple`, `window_partition`, `window_reverse`.

**`attention.py`** — `QWindowAttention(dim, window_size, num_heads, qkv_bias)`.

QK path: INT64 → requantize → INT8 logits + RPB. AxV path: INT64 on sigma-LUT probability codes → INT8. All ratios precomputed at `freeze()`.

**`mlp.py`** — `QMlp(in_features, hidden_features, out_features, drop)`.

Scale alignment: `fc2.s_x`, `fc2.z_x`, `fc2.b_int`, `fc2.ratio`, `fc2.M_req`, `fc2.shift_req` all overwritten in `freeze()` to match `act.s_y / act.z_y`.

**`swin_block.py`** — `QSwinBlock(dim, input_resolution, num_heads, ...)`.

Integer residual addition via `_int_add_requant`. Four `(M, shift)` register pairs for the two residual branches. Receives/returns INT8; all internal ops are integer-only.

**`swin_model.py`** — Full model stack.

- Float components: `DropPath`, `Mlp`, `PatchEmbed`, `WindowAttention`, `SwinTransformerBlock`, `PatchMerging`.
- `BasicLayer` — CPU orchestration with quantise / inter-block requantize / dequantise wrappers.
- `SwinTransformer` — lifecycle methods: `model_open_calibrate()`, `model_open_last_calibrate()`, `model_close_calibrate()`, `model_set_quant(bool)`, `freeze_blocks()`, `save_checkpoint()`, `load_checkpoint()`.
- `build_swin_tiny(num_classes, pretrained)` — factory.
- `replace_swin_blocks(model)` — in-place `SwinTransformerBlock → QSwinBlock` swap.

---

### `pipeline/`

**`data.py`** — `get_cifar10_loaders(batch_size, img_size, num_workers, data_root)`.

Returns `(train_loader, val_loader)` with the exact pre-processing pipeline and Brainchip mirror URL from the original implementation.

**`evaluate.py`** — `evaluate(model, loader, device, desc)`.

`@torch.no_grad()` top-1 accuracy sweep returning a percentage float.

---

### `trace/`

**`builders.py`** — Per-module trace entry builders.

- `_make_tensor_summary(t)` — compact `{shape, dtype, min, max, mean, data}` dict.
- `_build_qlinear_entry(...)` — full schema entry for `QLinear`.
- `_build_qintlayernorm_entry(...)` — full schema entry for `QIntLayerNorm`.
- `_build_qintgelu_entry(...)` — full schema entry for `QIntGELU`.
- `_build_qintsoftmax_entry(...)` — full schema entry for `QIntSoftmax`.

**`hooks.py`** — `register_trace_hooks(model)`.

Attaches `register_forward_hook` callbacks to every traceable module. Populates `_trace_cache` (module-level `OrderedDict`). Clears stale hooks on re-registration. Callers must call `h.remove()` on `_hook_handles` after the inference pass.

---

## Quantization Design

### Weight quantization

Symmetric per-output-channel. Zero-point is always 0, eliminating the `z_w·Σx` correction term from the MAC accumulator. Weights are clamped to `[-127, 127]` (not `[-128, 127]`) to prevent signed overflow.

### Activation quantization

Asymmetric per-tensor. Maps `[min_observed, max_observed]` to the full `[-128, 127]` range using a non-zero zero-point. Avoids wasting integer codes on unobserved regions.

### Requantization

All requantization uses the dyadic fixed-point formula derived from `torch.frexp`:

```
ratio = s_in * s_w / s_out
mantissa, exp = frexp(ratio)
M     = round(mantissa * 2^31)   # Q31 multiplier
shift = 31 - exp
y = (acc * M + (1 << (shift-1))) >> shift  +  zp_out
```

`M` and `shift` are computed once at `freeze()` and stored as int64 tensors — no floating-point operations occur at inference time.

### Softmax approximation

The `QIntSoftmax` layer replaces `exp(x) / Σexp(x)` with two LUT lookups:

1. **Exp LUT** — maps `|row_max − x|` codes to `round(exp(−x_float) * prec)`.
2. **Sigma LUT** — 2-D table mapping `(Σexp_code, x_abs_code)` directly to the normalised probability, absorbing the division.

Input codes are scaled from the calibrated INT8 domain to the fixed LUT domain via a precomputed `(M_input, shift_input)` scale adapter.

---

## Hardware Execution Model

```
CPU                                     ACCELERATOR
────────────────────────────────────────────────────────────────
FP32 → quantise (s, z from norm1)
                                 ──────► QSwinBlock[i]
                                             QIntLayerNorm
                                             QWindowAttention
                                               QLinear (QKV)
                                               INT64 QK matmul
                                               requantize_precomputed
                                               QIntSoftmax (LUT pair)
                                               INT64 AxV matmul
                                               requantize_precomputed
                                               QLinear (proj)
                                             _int_add_requant (res1)
                                             QIntLayerNorm
                                             QMlp
                                               QLinear (fc1)
                                               QIntGELU (LUT)
                                               QLinear (fc2)
                                             _int_add_requant (res2)
                                 ◄────── INT8 output
inter-block requantize (s_prev → s_next)
                                 ──────► QSwinBlock[i+1]
                                         …
                                 ◄────── INT8 output
dequantise → FP32 → PatchMerging
```

---

## Dependency Stack

| Package | Version | Role |
|---|---|---|
| `torch` | ≥ 2.0.0 | Core tensor operations, INT64 matmul, `frexp`, `register_forward_hook` |
| `torchvision` | ≥ 0.15.0 | CIFAR-10 dataset, image transforms |
| `tqdm` | ≥ 4.65.0 | Progress bars for training / calibration loops |
| `numpy` | ≥ 1.24.0 | Deterministic seed in trace export |

All dependencies are standard and available on PyPI. No CUDA is required; the model runs on CPU with a performance penalty.

---

## Configuration Specs

To change any global setting, edit **`quantized_swin/config.py`** only. The rest of the package reads from there.

### Softmax hardware parameters (`APPROX_SOFTMAX_KWARGS`)

```python
APPROX_SOFTMAX_KWARGS = dict(
    w=8,                   # LUT code bit-width; prec = 2^w − 1 = 255
    input_range=12.0,      # Maps [0, prec] codes to [0, 12.0] float magnitude
    exp_addr_width=6,      # Exp LUT has 2^6 = 64 entries
    sigma_addr1_width=6,   # Sigma LUT axis-1 has 64 entries
    sigma_addr2_width=8,   # Sigma LUT axis-2 has 256 entries
)
```

Changing any of these values invalidates cached LUTs; clear `QIntSoftmax._CPU_LUT_CACHE` and `QIntSoftmax._DEVICE_LUT_CACHE` and re-run `freeze_blocks()`.

---

## Execution Instructions

### 1. Install dependencies

```bash
pip install torch torchvision tqdm numpy
```

### 2. Run the full pipeline

```bash
cd quantized_swin
python run_pipeline.py
```

This will:

- Download CIFAR-10 (~170 MB) to `./data/` on first run.
- Download Swin-Tiny pretrained weights (~112 MB) to `./swin_tiny_pretrained.pth` on first run.
- Fine-tune for `FINETUNE_EPOCHS` epochs **only** if `swin_cifar10_best.pth` does not exist.
- Run two-pass calibration, freeze all blocks, evaluate FP32 and INT8 accuracy.
- Print a per-layer SNR / CosSim diagnostic table.
- Export the hardware-validation trace to `quant_trace.pkl`.

### 3. Load the trace for inspection

```python
import pickle
with open("quant_trace.pkl", "rb") as f:
    payload = pickle.load(f)

trace  = payload["trace"]          # OrderedDict of per-module entries
memory = payload["memory"]         # Param + activation memory breakdown
logits = payload["logits"]         # Model output on the trace image

for name, entry in trace.items():
    print(name, entry["module_type"], entry["input_shape"], entry["output_shape"])
```

### 4. Run individual stages programmatically

```python
import torch
from quantized_swin.config          import DEVICE, NUM_CLASSES
from quantized_swin.models.swin_model import build_swin_tiny, replace_swin_blocks
from quantized_swin.pipeline.data    import get_cifar10_loaders
from quantized_swin.pipeline.evaluate import evaluate

# Build and fine-tune / load
model = build_swin_tiny(num_classes=NUM_CLASSES, pretrained=True).to(DEVICE)
model.load_checkpoint("swin_cifar10_best.pth")

# Calibrate
_, val_loader = get_cifar10_loaders()
replace_swin_blocks(model)
model.model_open_calibrate()
model.eval()
with torch.no_grad():
    for i, (imgs, _) in enumerate(val_loader):
        if i >= 10: break
        model(imgs.to(DEVICE))
model.model_open_last_calibrate()
with torch.no_grad():
    for i, (imgs, _) in enumerate(val_loader):
        if i >= 1: break
        model(imgs.to(DEVICE))
model.model_close_calibrate()
model.freeze_blocks()

# Evaluate
model.model_set_quant(True)
acc = evaluate(model, val_loader, DEVICE, desc="INT8 eval")
print(f"INT8 accuracy: {acc:.2f}%")
```

---

## Extending the Package

### Adding a new quantized layer

1. Create `quantized_swin/layers/my_layer.py` with a class that implements `calibrate()`, `freeze()`, and `forward(x, quant=False)`.
2. Export from `quantized_swin/layers/__init__.py`.
3. Add a builder function in `quantized_swin/trace/builders.py`.
4. Register a hook in `quantized_swin/trace/hooks.py`.

### Changing the dataset

Replace `get_cifar10_loaders` in `pipeline/data.py` with a function returning `(train_loader, val_loader)`. Update `NUM_CLASSES` in `config.py`.

### Changing the model backbone

Replace `build_swin_tiny` in `models/swin_model.py`. Any model whose `SwinTransformerBlock` instances are compatible with `replace_swin_blocks` will work without further changes.
