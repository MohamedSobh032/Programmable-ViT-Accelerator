"""
pipeline/evaluate.py
====================
Top-1 accuracy evaluation over a DataLoader.

The ``evaluate`` function accepts an explicit ``device`` argument rather
than importing ``DEVICE`` from config, making it safe to call from any
context regardless of how the config module was initialised.
"""

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


@torch.no_grad()
def evaluate(
    model:  torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    desc:   str = "Eval",
) -> float:
    """
    Compute top-1 accuracy on *loader*.

    Parameters
    ----------
    model : nn.Module
        Model to evaluate.  Should already be on *device*.
    loader : DataLoader
    device : torch.device
        Device to which input batches are moved.
    desc : str
        tqdm progress-bar label.

    Returns
    -------
    float
        Top-1 accuracy as a percentage (0 – 100).
    """
    model.eval()
    correct = total = 0
    for imgs, labels in tqdm(loader, desc=desc, leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        preds        = model(imgs).argmax(1)
        correct     += (preds == labels).sum().item()
        total       += labels.size(0)
    return 100.0 * correct / total
