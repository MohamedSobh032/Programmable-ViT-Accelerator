"""
Training and evaluation helpers for the Swin-PTQ pipeline.

This module handles the forward and backward passes, metric tracking, and the
full fine-tuning schedule. Everything it needs is passed in directly.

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


# Evaluation loop

def evaluate(
    net: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
) -> tuple[float, float]:
    """Run ``net`` on ``loader`` and return mean loss plus accuracy."""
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


# One training epoch

def train_one_epoch(
    net: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
) -> tuple[float, float]:
    """
    Run one training pass over ``loader`` and update ``net`` with ``optimizer``.

    When ``scaler`` is set, AMP is used on CUDA and gradients are clipped to
    ``GRAD_CLIP_NORM`` on every step.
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


# Fine-tuning driver

def run_finetuning(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
) -> tuple[float, list[dict]]:
    """
    Run the full fine-tuning schedule and return the best validation accuracy
    plus the per-epoch history.

    Epoch 1 warms up the head only, then the whole model is unfrozen and
    trained with cosine learning-rate decay.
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
        # Freeze the backbone during the warm-up epoch(s)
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
