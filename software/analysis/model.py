"""
model.py
--------
Model initialisation and utility helpers for the Swin Transformer Tiny
fine-tuned on CIFAR-10.

Single Responsibility: owns everything related to model construction —
fetching pre-trained weights from timm, replacing the classification head,
and reporting parameter counts.

Usage
-----
    from model import build_model, count_params
    model = build_model()
    total, trainable = count_params(model)
"""

import timm
import torch.nn as nn

from config import DEVICE, MODEL_NAME, NUM_CLASSES


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def build_model() -> nn.Module:
    """
    Instantiate a Swin Transformer Tiny with ImageNet pre-trained weights and
    replace the classification head to output ``NUM_CLASSES`` logits.

    The model is immediately moved to the global ``DEVICE`` (GPU if available,
    otherwise CPU).

    Returns
    -------
    model : nn.Module
        The ready-to-fine-tune Swin-Tiny model on ``DEVICE``.
    """
    model = timm.create_model(
        MODEL_NAME,
        pretrained=True,
        num_classes=NUM_CLASSES,
    )
    model = model.to(DEVICE)

    print("Classification head:", model.head)
    total, trainable = count_params(model)
    print(f"Total params: {total/1e6:.1f}M  |  Trainable: {trainable/1e6:.1f}M")

    return model


def count_params(model: nn.Module) -> tuple[int, int]:
    """
    Count total and trainable parameters in a model.

    Parameters
    ----------
    model : nn.Module
        Any PyTorch module.

    Returns
    -------
    total : int
        Total number of parameters (frozen + trainable).
    trainable : int
        Number of parameters with ``requires_grad = True``.
    """
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
