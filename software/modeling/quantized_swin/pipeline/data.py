"""
pipeline/data.py
================
CIFAR-10 dataset loaders with the exact pre-processing pipeline used in the
original single-file implementation.

Train transforms
----------------
``Resize(img_size + 32)`` → ``RandomCrop(img_size)`` →
``RandomHorizontalFlip`` → ``ToTensor`` → ``Normalize(mean, std)``

Val transforms
--------------
``Resize(img_size)`` → ``CenterCrop(img_size)`` →
``ToTensor`` → ``Normalize(mean, std)``

The CIFAR-10 download URL is redirected to the Brainchip mirror to avoid
the original AWS S3 rate-limit issues.
"""

import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from quantized_swin.config import BATCH_SIZE, IMG_SIZE


def get_cifar10_loaders(
    batch_size:  int = BATCH_SIZE,
    img_size:    int = IMG_SIZE,
    num_workers: int = 2,
    data_root:   str = "./data",
):
    """
    Return ``(train_loader, val_loader)`` for CIFAR-10.

    Parameters
    ----------
    batch_size : int
    img_size : int
        Target image resolution after resizing/cropping.
    num_workers : int
        DataLoader worker processes.
    data_root : str
        Directory where the dataset is (or will be) stored.

    Returns
    -------
    tuple[DataLoader, DataLoader]
        ``(train_loader, val_loader)``
    """
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)

    train_tf = transforms.Compose([
        transforms.Resize(img_size + 32),
        transforms.RandomCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    # Mirror URL that avoids AWS S3 rate-limit issues
    torchvision.datasets.CIFAR10.url = (
        "https://data.brainchip.com/dataset-mirror/cifar10/cifar-10-python.tar.gz"
    )

    train_ds = torchvision.datasets.CIFAR10(
        data_root, train=True,  download=True, transform=train_tf
    )
    val_ds = torchvision.datasets.CIFAR10(
        data_root, train=False, download=True, transform=val_tf
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader
