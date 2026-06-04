"""
Shared settings for the Swin-PTQ pipeline.

Keep the values in one place so the rest of the modules can pull from the same
source without guessing where a setting came from.
"""

from pathlib import Path
import torch

# Reproducibility and seed setup
RANDOM_SEED: int = 42
torch.manual_seed(RANDOM_SEED)

# Device selection
DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Dataset and loader settings
DATA_ROOT: Path = Path("./data")

# CIFAR-10 channel stats used for normalization
CIFAR_MEAN: tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
CIFAR_STD:  tuple[float, float, float] = (0.2023, 0.1994, 0.2010)

# Swin-Tiny expects 224x224 inputs; CIFAR-10 starts at 32x32
IMAGE_SIZE: int = 224

BATCH_TRAIN: int = 64
BATCH_VAL:   int = 128
NUM_WORKERS: int = 2

# Model setup
MODEL_NAME:    str = "swin_tiny_patch4_window7_224"
NUM_CLASSES:   int = 10
CKPT_PATH:     str = "best_swin_cifar10.pt"

# Fine-tuning settings
NUM_EPOCHS:    int   = 5       # Raise this if you want better accuracy
LR:            float = 1e-4
WEIGHT_DECAY:  float = 1e-2
WARMUP_EPOCHS: int   = 1
LABEL_SMOOTHING: float = 0.1
GRAD_CLIP_NORM:  float = 1.0

# Profiling and calibration
CALIB_BATCHES: int = 20   # Validation batches to use for calibration

# Quantization simulation settings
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

# Histogram bins for KL-based clipping
KL_N_BINS:       int = 512
KL_N_CANDIDATES: int = 80

# Percentile used for clipping (%)
PERCENTILE_CLIP: float = 99.9

# Number of synthetic activations used during PTQ simulation
ACT_SAMPLE_SIZE: int = 20_000

# SQNR thresholds used by the simple selection rule
# If SQNR stays above the threshold at N bits, that width is treated as safe.
SQNR_THRESH: dict[int, float] = {
    4: 40.0,
    6: 30.0,
    8: 20.0,
}

# Non-linear blocks that must keep a minimum bit-width floor.
NONLINEAR_FLOOR: dict[str, int] = {
    "norm":    8,   # LayerNorm: mean, variance, and inv-sqrt pipeline
    "softmax": 8,   # Softmax: exponential LUT, needs 8-bit addresses
    "act":     6,   # GELU: piecewise-linear LUT, 6 bits gives 64 entries
}

# Report output
REPORT_PATH: str = "swin_block_quantization_report.md"
