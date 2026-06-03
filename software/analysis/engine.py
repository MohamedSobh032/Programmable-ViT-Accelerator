"""
engine.py
---------
Training and evaluation loop primitives for the Swin-PTQ pipeline.

Single Responsibility: owns the forward / backward pass logic, metric
accumulation, and the full fine-tuning schedule (warm-up + cosine annealing).

All functions receive every dependency they need as explicit parameters —
no hidden global state is accessed here.

Usage
-----
    from engine import evaluate, train_one_epoch, run_finetuning
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from config import (
    DEVICE,
    NUM_EPOCHS,
    LR,
    WEIGHT_DECAY,
    WARMUP_EPOCHS,
    LABEL_SMOOTHING,
    GRAD_CLIP_NORM,
    CKPT_PATH,
)


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────────────────────────────────────

def evaluate(
    net: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
) -> tuple[float, float]:
    """
    Evaluate ``net`` on ``loader`` and return (mean_loss, accuracy).

    Parameters
    ----------
    net : nn.Module
        The model to evaluate.
    loader : DataLoader
        Validation / test DataLoader.
    criterion : nn.Module
        Loss function (e.g. CrossEntropyLoss).

    Returns
    -------
    avg_loss : float
        Sample-weighted average loss over the full loader.
    accuracy : float
        Fraction of correctly classified samples in [0, 1].
    """
    net.eval()
    total_loss = correct = seen = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            logits = net(imgs)
            loss   = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            correct    += (logits.argmax(1) == labels).sum().item()
            seen       += labels.size(0)
    return total_loss / seen, correct / seen


# ──────────────────────────────────────────────────────────────────────────────
# Training step
# ──────────────────────────────────────────────────────────────────────────────

def train_one_epoch(
    net: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
) -> tuple[float, float]:
    """
    Run one full pass over ``loader`` updating ``net`` with ``optimizer``.

    AMP mixed-precision is applied when ``scaler`` is provided (CUDA only).
    Gradient norms are clipped to ``GRAD_CLIP_NORM`` every step.

    Parameters
    ----------
    net : nn.Module
        Model in training mode.
    loader : DataLoader
        Training DataLoader.
    criterion : nn.Module
        Loss function.
    optimizer : optim.Optimizer
        Optimiser (typically AdamW).
    scaler : GradScaler or None
        AMP gradient scaler; pass ``None`` for CPU / FP32 runs.

    Returns
    -------
    avg_loss : float
        Sample-weighted average training loss.
    accuracy : float
        Training accuracy for this epoch in [0, 1].
    """
    net.train()
    total_loss = correct = seen = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = net(imgs)
                loss   = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP_NORM)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = net(imgs)
            loss   = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct    += (logits.argmax(1) == labels).sum().item()
        seen       += labels.size(0)
    return total_loss / seen, correct / seen


# ──────────────────────────────────────────────────────────────────────────────
# Fine-tuning driver
# ──────────────────────────────────────────────────────────────────────────────

def run_finetuning(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
) -> tuple[float, list[dict]]:
    """
    Execute the full fine-tuning schedule and return the best validation
    accuracy together with the per-epoch training history.

    Schedule
    --------
    * **Epoch 1 (warm-up):** Only the classification head is trained;
      backbone parameters are frozen.
    * **Epochs 2-N:** All parameters are unfrozen and trained with cosine
      annealing LR decay.

    The best model checkpoint is saved to ``CKPT_PATH`` whenever validation
    accuracy improves.

    Parameters
    ----------
    model : nn.Module
        Model on ``DEVICE``.
    train_loader : DataLoader
        Training DataLoader.
    val_loader : DataLoader
        Validation DataLoader.

    Returns
    -------
    best_val_acc : float
        Best validation accuracy observed across all epochs.
    history : list[dict]
        One dict per epoch with keys
        ``epoch``, ``tr_loss``, ``tr_acc``, ``vl_loss``, ``vl_acc``.
    """
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=NUM_EPOCHS - WARMUP_EPOCHS,
        eta_min=1e-6,
    )

    use_amp = DEVICE.type == "cuda"
    scaler  = torch.cuda.amp.GradScaler() if use_amp else None

    history:      list[dict] = []
    best_val_acc: float      = 0.0

    for epoch in range(1, NUM_EPOCHS + 1):
        # Warm-up: freeze backbone for the first WARMUP_EPOCHS epoch(s)
        if epoch <= WARMUP_EPOCHS:
            for name, p in model.named_parameters():
                p.requires_grad = ("head" in name)
            print(f"Epoch {epoch}: warming up (head only)")
        else:
            for p in model.parameters():
                p.requires_grad = True

        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler
        )
        vl_loss, vl_acc = evaluate(model, val_loader, criterion)

        if epoch > WARMUP_EPOCHS:
            scheduler.step()

        history.append({
            "epoch":   epoch,
            "tr_loss": tr_loss,
            "tr_acc":  tr_acc,
            "vl_loss": vl_loss,
            "vl_acc":  vl_acc,
        })

        print(
            f"Epoch {epoch:02d}/{NUM_EPOCHS}  "
            f"Train Loss={tr_loss:.4f} Acc={tr_acc:.3f}  |  "
            f"Val Loss={vl_loss:.4f} Acc={vl_acc:.3f}"
        )

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save(model.state_dict(), CKPT_PATH)

    print(f"\nBest validation accuracy: {best_val_acc:.4f}")
    return best_val_acc, history
