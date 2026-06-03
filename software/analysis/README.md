# Swin Transformer Tiny — PTQ Analysis for FPGA Integer-Only Deployment

A clean, modular Python repository implementing a full **Post-Training
Quantization (PTQ)** analysis pipeline for *Swin Transformer Tiny*
fine-tuned on CIFAR-10, targeting FPGA integer-only inference.

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Pipeline Stages](#pipeline-stages)
4. [Environment Setup](#environment-setup)
5. [Running the Pipeline](#running-the-pipeline)
6. [Configuration](#configuration)
7. [Module Reference](#module-reference)
8. [Output](#output)
9. [Design Decisions](#design-decisions)

---

## Overview

The pipeline characterises every sub-module inside every
`SwinTransformerBlock` of a timm Swin-Tiny model and produces a
comprehensive Markdown report (`swin_block_quantization_report.md`)
containing:

- Per-module activation and weight statistics
- SQNR / MSE for 6 quantization techniques at 8-bit, 6-bit, and 4-bit
- Automated mixed-precision bit-width recommendations
- FPGA hardware mapping guidance (DSP packing, LUT sizing, memory savings)

---

## Architecture

```
swin_ptq_project/
├── config.py         # Global constants, hyper-parameters, thresholds
├── data_loader.py    # CIFAR-10 transforms + DataLoader factory
├── model.py          # Swin-Tiny initialisation + param count helpers
├── engine.py         # evaluate(), train_one_epoch(), run_finetuning()
├── profiler.py       # SwinProfiler — hooks, calibration, aggregation
├── quant_ops.py      # 6 PTQ techniques, SQNR/MSE metrics, simulation
├── recommender.py    # Module classification + bit-width recommendation
├── reporter.py       # Markdown report builder
├── main.py           # Orchestration entry-point
├── requirements.txt  # Pinned dependency list
└── README.md         # This file
```

### Dependency Graph (import flow — no circular imports)

```
config.py  ◄──── all other modules
               │
data_loader    model    engine    profiler    quant_ops    recommender    reporter
               │         │          │              │             │             │
               └─────────┴──────────┴──────────────┴─────────────┴─────────────┘
                                          main.py
```

---

## Pipeline Stages

| # | Stage | Module | Description |
|---|-------|--------|-------------|
| 1 | Setup | `config.py` | Seed, device selection |
| 2 | Data Loading | `data_loader.py` | CIFAR-10 train / val loaders |
| 3 | Model Init | `model.py` | timm Swin-Tiny + CIFAR-10 head |
| 4 | Fine-Tuning | `engine.py` | Warm-up + cosine LR, AdamW |
| 5 | Hook Registration | `profiler.py` | Attach forward hooks |
| 6 | Calibration | `profiler.py` | Forward passes to collect stats |
| 7 | Stat Aggregation | `profiler.py` | Collapse per-batch → scalars |
| 8 | PTQ Simulation | `quant_ops.py` | 6 techniques × 3 bit-widths |
| 9 | Recommendations | `recommender.py` | SQNR-threshold bit selection |
| 10 | Report | `reporter.py` | Write Markdown report |

---

## Environment Setup

### Prerequisites

- Python **3.10+**
- CUDA-capable GPU (optional — CPU fallback is fully supported)

### Installation

```bash
# 1. Clone / copy the repository
cd swin_ptq_project

# 2. Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\activate.bat       # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

### GPU note

If you have a CUDA GPU, `torch` will automatically detect it
(`DEVICE = cuda:0`).  Mixed-precision training (AMP) is also enabled
automatically on CUDA.  On CPU the pipeline runs fully — only slower
and without AMP.

---

## Running the Pipeline

```bash
python main.py
```

Expected console output (abbreviated):

```
Using device: cuda
============================================================

[Stage 1] Loading CIFAR-10 data...
Train batches: 782 | Val batches: 79

[Stage 2] Initialising Swin Transformer Tiny...
Classification head: Linear(in_features=768, out_features=10, ...)
Total params: 27.5M  |  Trainable: 27.5M

[Stage 3] Fine-tuning on CIFAR-10...
Epoch 1: warming up (head only)
Epoch 01/05  Train Loss=... Acc=...  |  Val Loss=... Acc=...
...
Best validation accuracy: 0.XXXX

[Stage 4] Registering forward hooks and running calibration...
Registered NNN forward hooks on NNN sub-modules.
Loaded best checkpoint for profiling.
Profiling complete. Calibration batches used: 20

[Stage 5] Aggregating activation and weight statistics...
...

[Stage 6] Running PTQ simulation (6 techniques × 3 bit-widths)...
PTQ simulation complete — 5 activation + 5 weight techniques evaluated.

[Stage 7] Computing bit-width recommendations...
Bit-width distribution across all monitored sub-modules:
  4-bit : X modules
  6-bit : Y modules
  8-bit : Z modules

[Stage 8] Removing forward hooks...
All forward hooks removed.

[Stage 9] Writing Markdown report...
Report written to: swin_block_quantization_report.md
Report lines: NNNN

============================================================
Pipeline complete.
  Best val accuracy   : 0.XXXX
  Sub-modules profiled: NNN
  Report saved to     : swin_block_quantization_report.md
============================================================
```

---

## Configuration

All tuneable parameters live in **`config.py`**.  Key settings:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `NUM_EPOCHS` | `5` | Fine-tuning epochs (increase for higher accuracy) |
| `LR` | `1e-4` | Peak learning rate |
| `WARMUP_EPOCHS` | `1` | Head-only warm-up epochs |
| `BATCH_TRAIN` | `64` | Training batch size |
| `BATCH_VAL` | `128` | Validation / calibration batch size |
| `CALIB_BATCHES` | `20` | Calibration batches for profiling |
| `BIT_WIDTHS` | `[8, 6, 4]` | Bit-widths to simulate |
| `SQNR_THRESH` | `{4: 40, 6: 30, 8: 20}` | Min acceptable SQNR per bit-width |
| `NONLINEAR_FLOOR` | `{norm:8, softmax:8, act:6}` | LUT module bit-width floors |
| `REPORT_PATH` | `"swin_block_quantization_report.md"` | Output report path |

---

## Module Reference

### `config.py`
Single source of truth for all constants.  Import directly; never
instantiate.

### `data_loader.py` — `build_loaders()`
Returns `(train_loader, val_loader)`.  CIFAR-10 is downloaded automatically.

### `model.py` — `build_model()`, `count_params()`
`build_model()` fetches pretrained Swin-Tiny from timm, replaces the head,
and moves the model to `DEVICE`.

### `engine.py` — `evaluate()`, `train_one_epoch()`, `run_finetuning()`
Stateless training primitives.  `run_finetuning()` runs the full schedule
and saves the best checkpoint to `CKPT_PATH`.

### `profiler.py` — `SwinProfiler`
Stateful class.  Lifecycle: `register_hooks()` → `run_calibration()` →
`aggregate()` → `remove_hooks()`.  Exposes `module_registry` dict.

### `quant_ops.py` — `run_ptq_simulation()`
Contains all six quantization technique implementations and the simulation
driver.  All functions are pure (no side effects).

| Technique | Key | Description |
|-----------|-----|-------------|
| Uniform Symmetric min-max | `sym_minmax` | Scale = abs_max / qmax |
| Uniform Asymmetric min-max | `asym_minmax` | Integer zero-point |
| Percentile Clipping | `percentile_sym` | 99.9th-percentile clip |
| KL-Divergence | `kl_sym` | TensorRT-style histogram search |
| Power-of-Two Scale | `pow2_sym` | Bit-shift friendly |
| Per-Channel Symmetric | `per_channel_sym` | Per-output-channel scale |

### `recommender.py` — `build_recommendations()`
Returns `{key: {bits, best_act_tech, best_wgt_tech, justification}}` for
every profiled module.

### `reporter.py` — `write_report()`
Builds and writes the full Markdown report.  All data passed explicitly as
keyword arguments.

### `main.py` — `main()`
Orchestrates all stages in order.  No logic lives here — only wiring.

---

## Output

Running `main.py` produces:

| File | Description |
|------|-------------|
| `./data/` | CIFAR-10 dataset (auto-downloaded) |
| `best_swin_cifar10.pt` | Best fine-tuned model checkpoint |
| `swin_block_quantization_report.md` | Full PTQ analysis report |

The report contains four main sections:

1. **Executive Summary** — model-wide SQNR overview, bit-width distribution,
   readiness verdict.
2. **Per-Module Metrics Table** — one row per sub-module with all statistics.
3. **Justification and Analysis** — per-category narratives, layer-by-layer
   SQNR trends, technique win-rate table, per-module justifications.
4. **Hardware Deployment Recommendations** — PE architecture, LUT sizing,
   FPGA mapping table, memory and DSP savings vs FP32.

---

## Design Decisions

**Single Responsibility Principle (SRP)**  
Each file owns exactly one concern.  `profiler.py` never calls a
quantization function; `quant_ops.py` never reads a DataLoader.

**No Circular Imports**  
All modules import only from `config.py` (constants) and modules
lower in the dependency hierarchy.  Runtime objects (model, loaders,
stats) are passed explicitly as function / constructor arguments.

**Encapsulated Global State**  
The original `profile_stats`, `hook_handles`, and `module_registry`
globals are encapsulated inside `SwinProfiler`, preventing accidental
re-use or mutation across pipeline runs.

**Pure Functions for Math**  
Every quantization technique and metric function in `quant_ops.py`
is a pure function (tensor in → tensor out) with no side effects,
making them independently testable.

**Faithful Logic Preservation**  
No mathematical operation, threshold value, loop structure, or
formatting string from the original `swin_ptq_analysis.py` has been
altered.  The pipeline produces bit-for-bit identical output to the
original monolithic script.
