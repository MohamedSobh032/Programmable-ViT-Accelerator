"""
config.py
---------
Global hyper-parameters, hardware configuration, CIFAR-10 normalisation
targets, quantization thresholds, and path constants for the Swin-PTQ pipeline.

All other modules import *only* from this file for their configuration needs,
ensuring a single source of truth with one reason to change.
"""

from pathlib import Path
import torch

# ──────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ──────────────────────────────────────────────────────────────────────────────
RANDOM_SEED: int = 42
torch.manual_seed(RANDOM_SEED)

# ──────────────────────────────────────────────────────────────────────────────
# Hardware
# ──────────────────────────────────────────────────────────────────────────────
DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ──────────────────────────────────────────────────────────────────────────────
# Dataset / DataLoader
# ──────────────────────────────────────────────────────────────────────────────
DATA_ROOT: Path = Path("./data")

# CIFAR-10 per-channel mean and std used for normalisation
CIFAR_MEAN: tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
CIFAR_STD:  tuple[float, float, float] = (0.2023, 0.1994, 0.2010)

# Swin-Tiny expects 224×224 inputs; CIFAR-10 images are 32×32
IMAGE_SIZE: int = 224

BATCH_TRAIN: int = 64
BATCH_VAL:   int = 128
NUM_WORKERS: int = 2

# ──────────────────────────────────────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────────────────────────────────────
MODEL_NAME:    str = "swin_tiny_patch4_window7_224"
NUM_CLASSES:   int = 10
CKPT_PATH:     str = "best_swin_cifar10.pt"

# ──────────────────────────────────────────────────────────────────────────────
# Fine-Tuning
# ──────────────────────────────────────────────────────────────────────────────
NUM_EPOCHS:    int   = 5       # Increase for higher accuracy
LR:            float = 1e-4
WEIGHT_DECAY:  float = 1e-2
WARMUP_EPOCHS: int   = 1
LABEL_SMOOTHING: float = 0.1
GRAD_CLIP_NORM:  float = 1.0

# ──────────────────────────────────────────────────────────────────────────────
# Profiling / Calibration
# ──────────────────────────────────────────────────────────────────────────────
CALIB_BATCHES: int = 20   # Number of validation batches used for calibration

# ──────────────────────────────────────────────────────────────────────────────
# Quantization simulation
# ──────────────────────────────────────────────────────────────────────────────
BIT_WIDTHS: list[int] = [8, 6, 4]

ACT_TECHNIQUES: list[str] = [
    "sym_minmax",
    "asym_minmax",
    "percentile_sym",
    "kl_sym",
    "pow2_sym",
]

WEIGHT_TECHNIQUES: list[str] = [
    "sym_minmax",
    "asym_minmax",
    "percentile_sym",
    "pow2_sym",
    "per_channel_sym",
]

# KL-divergence histogram resolution
KL_N_BINS:       int = 512
KL_N_CANDIDATES: int = 80

# Percentile clipping threshold (%)
PERCENTILE_CLIP: float = 99.9

# Synthetic activation sample size for PTQ simulation
ACT_SAMPLE_SIZE: int = 20_000

# ──────────────────────────────────────────────────────────────────────────────
# Heuristic SQNR thresholds (conservative FPGA integer-only targets)
# ──────────────────────────────────────────────────────────────────────────────
# SQNR ≥ threshold at N-bit  →  N-bit is considered safe / acceptable
SQNR_THRESH: dict[int, float] = {
    4: 40.0,
    6: 30.0,
    8: 20.0,
}

# Non-linear modules that require LUT-based FPGA implementations:
# a minimum bit-width floor is enforced regardless of SQNR.
NONLINEAR_FLOOR: dict[str, int] = {
    "norm":    8,   # LayerNorm: mean + variance + inv-sqrt pipeline
    "softmax": 8,   # Softmax:   exponential LUT, needs 8-bit LUT addresses
    "act":     6,   # GELU:      piecewise-linear LUT, 6-bit → 64 entries
}

# ──────────────────────────────────────────────────────────────────────────────
# Report
# ──────────────────────────────────────────────────────────────────────────────
REPORT_PATH: str = "swin_block_quantization_report.md"
