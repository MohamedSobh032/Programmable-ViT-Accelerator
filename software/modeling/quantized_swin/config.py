"""
config.py
=========
Central config for the quantized Swin Transformer package.

Keep the knobs, paths, and device choice here so the rest of the code can
import them instead of hard-coding values in multiple places.
"""

from pathlib import Path
import torch

# ---------------------------------------------------------------------------
# Approximate-softmax hardware settings
# ---------------------------------------------------------------------------
APPROX_SOFTMAX_KWARGS: dict = dict(
    w=8,                    # bit-width of LUT codes
    input_range=12.0,       # absolute value domain mapped to [0, 2^w - 1]
    exp_addr_width=6,       # address bits for the exp LUT     → 64 entries
    sigma_addr1_width=6,    # address bits for sigma LUT axis-1 → 64 entries
    sigma_addr2_width=8,    # address bits for sigma LUT axis-2 → 256 entries
)

# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------
DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# File paths
# ---------------------------------------------------------------------------
CHECKPOINT_PATH: Path = Path("swin_cifar10_best.pth")
TRACE_PATH:      Path = Path("quant_trace.pkl")

# ---------------------------------------------------------------------------
# Dataset and model settings
# ---------------------------------------------------------------------------
NUM_CLASSES:     int   = 10
CALIB_BATCHES:   int   = 10
FINETUNE_EPOCHS: int   = 5
BATCH_SIZE:      int   = 64
IMG_SIZE:        int   = 224

# ---------------------------------------------------------------------------
# Seed for deterministic trace export
# ---------------------------------------------------------------------------
SEED: int = 42
