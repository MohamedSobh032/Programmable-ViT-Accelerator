"""
Build the CIFAR-10 loaders used by the Swin-Tiny analysis pipeline.

This module stays focused on data work only: transforms, datasets, and the
DataLoader objects that wrap them.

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


# Transform setup

def _build_train_transform() -> transforms.Compose:
    """Training-time transforms.

    Resize to 224, add a horizontal flip, apply RandAugment, turn the image
    into a tensor, and finish with CIFAR-10 normalization.
    """
    return transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])


def _build_val_transform() -> transforms.Compose:
    """Validation and calibration transforms.

    This is the same resize-and-normalize path every time, with no random
    augmentation mixed in.
    """
    return transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])


# Public loader factory

def build_loaders() -> tuple[DataLoader, DataLoader]:
    """
    Build and return the CIFAR-10 train and validation loaders.

    The dataset is downloaded into ``DATA_ROOT`` if it is not already there.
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
