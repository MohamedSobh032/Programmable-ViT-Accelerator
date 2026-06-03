"""
data_loader.py
--------------
CIFAR-10 dataset construction, augmentation pipelines, and DataLoader
initialisation for Swin Transformer Tiny (224×224 input).

Single Responsibility: owns everything related to data loading —
transforms, dataset objects, and DataLoader instances.

Usage
-----
    from data_loader import build_loaders
    train_loader, val_loader = build_loaders()
"""

import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from config import (
    DATA_ROOT,
    CIFAR_MEAN,
    CIFAR_STD,
    IMAGE_SIZE,
    BATCH_TRAIN,
    BATCH_VAL,
    NUM_WORKERS,
)


# ──────────────────────────────────────────────────────────────────────────────
# Transform definitions
# ──────────────────────────────────────────────────────────────────────────────

def _build_train_transform() -> transforms.Compose:
    """
    Augmentation pipeline for training images.

    Steps:
      1. Resize to IMAGE_SIZE × IMAGE_SIZE (224) to match Swin-Tiny.
      2. Random horizontal flip for spatial symmetry augmentation.
      3. RandAugment (2 ops, magnitude 9) for auto-augment diversity.
      4. Convert to float tensor in [0, 1].
      5. Normalise with CIFAR-10 channel statistics.
    """
    return transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])


def _build_val_transform() -> transforms.Compose:
    """
    Deterministic pipeline for validation / calibration images.

    Steps:
      1. Resize to IMAGE_SIZE × IMAGE_SIZE (224).
      2. Convert to float tensor in [0, 1].
      3. Normalise with CIFAR-10 channel statistics.
    """
    return transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])


# ──────────────────────────────────────────────────────────────────────────────
# Public factory
# ──────────────────────────────────────────────────────────────────────────────

def build_loaders() -> tuple[DataLoader, DataLoader]:
    """
    Construct and return (train_loader, val_loader) for CIFAR-10.

    Both datasets are downloaded automatically to ``DATA_ROOT`` if absent.

    Returns
    -------
    train_loader : DataLoader
        Shuffled loader with training augmentations.
    val_loader : DataLoader
        Ordered loader with deterministic validation transforms.
    """
    train_ds = torchvision.datasets.CIFAR10(
        DATA_ROOT,
        train=True,
        download=True,
        transform=_build_train_transform(),
    )
    val_ds = torchvision.datasets.CIFAR10(
        DATA_ROOT,
        train=False,
        download=True,
        transform=_build_val_transform(),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_TRAIN,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_VAL,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")
    return train_loader, val_loader
