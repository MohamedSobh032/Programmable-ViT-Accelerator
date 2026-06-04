"""
Model setup helpers for the Swin-Tiny classifier used in the analysis
pipeline.

This module builds the pre-trained model, swaps in the CIFAR-10 head, and
reports parameter counts.

Usage
-----
    from model import build_model, count_params
    model = build_model()
    total, trainable = count_params(model)
"""

import timm
import torch.nn as nn

from config import DEVICE, MODEL_NAME, NUM_CLASSES


# Public helpers

def build_model() -> nn.Module:
    """
    Build a Swin Transformer Tiny with ImageNet weights and swap the
    classifier head to ``NUM_CLASSES`` outputs.

    The model is moved to ``DEVICE`` before it is returned.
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
    """Return total and trainable parameter counts for a model."""
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
