"""
quantized_swin
==============
Small package for the quantized Swin Transformer stack.

It keeps the INT8 math, config, and trace helpers together so the model can
be wired up from one place.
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
