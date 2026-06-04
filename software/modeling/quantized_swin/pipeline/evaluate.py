"""
pipeline/evaluate.py
====================
Top-1 accuracy helper for a DataLoader.

The ``evaluate`` function takes an explicit ``device`` instead of importing
``DEVICE`` from config, so it can be called from any setup.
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
        Model to evaluate. It should already live on *device*.
    loader : DataLoader
    device : torch.device
        Device to which input batches are moved.
    desc : str
        Label shown in the tqdm progress bar.

    Returns
    -------
    float
        Top-1 accuracy as a percentage from 0 to 100.
    """
    model.eval()
    correct = total = 0
    for imgs, labels in tqdm(loader, desc=desc, leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        preds        = model(imgs).argmax(1)
        correct     += (preds == labels).sum().item()
        total       += labels.size(0)
    return 100.0 * correct / total
