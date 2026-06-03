"""
quantized_swin
==============
Enterprise-grade modular package for hardware-faithful INT8 quantization of
Swin Transformer models.  All quantization arithmetic is preserved bit-exact
from the original single-file implementation.
"""

from quantized_swin.config import (
    APPROX_SOFTMAX_KWARGS,
    DEVICE,
    CHECKPOINT_PATH,
    TRACE_PATH,
    NUM_CLASSES,
    CALIB_BATCHES,
    FINETUNE_EPOCHS,
    BATCH_SIZE,
    IMG_SIZE,
    SEED,
)

__all__ = [
    "APPROX_SOFTMAX_KWARGS",
    "DEVICE",
    "CHECKPOINT_PATH",
    "TRACE_PATH",
    "NUM_CLASSES",
    "CALIB_BATCHES",
    "FINETUNE_EPOCHS",
    "BATCH_SIZE",
    "IMG_SIZE",
    "SEED",
]
