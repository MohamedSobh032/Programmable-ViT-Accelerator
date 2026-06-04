"""
run_pipeline.py
===============
Top-level orchestration script for the quantized Swin pipeline.

It boots the environment, loads data, builds or restores the model, runs
calibration, checks accuracy, and writes the trace payload.
"""

import math
import pickle
import random
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from tqdm.auto import tqdm

from quantized_swin.config import (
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
from quantized_swin.models.swin_model  import build_swin_tiny, replace_swin_blocks
from quantized_swin.models.swin_block  import QSwinBlock
from quantized_swin.pipeline.data      import get_cifar10_loaders
from quantized_swin.pipeline.evaluate  import evaluate
from quantized_swin.trace.hooks        import register_trace_hooks, _trace_cache, _hook_handles
from quantized_swin.trace.builders     import _make_tensor_summary


# ===========================================================================
# Stage 1: environment setup
# ===========================================================================

print(f"Device:    {DEVICE}")
print(f"PyTorch    {torch.__version__}")
print(f"Torchvision {torchvision.__version__}")


# ===========================================================================
# Stage 2: data loading
# ===========================================================================

train_loader, val_loader = get_cifar10_loaders(
    batch_size=BATCH_SIZE,
    img_size=IMG_SIZE,
)
print(f"Train: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)}")


# ===========================================================================
# Stage 3: model construction
# ===========================================================================

print("Building Swin-Tiny...")
model = build_swin_tiny(num_classes=NUM_CLASSES, pretrained=True).to(DEVICE)


# ===========================================================================
# Stage 4: fine-tuning or checkpoint load
# ===========================================================================

if CHECKPOINT_PATH.exists():
    print(f"Loading CIFAR-10 checkpoint from {CHECKPOINT_PATH}")
    model.load_checkpoint(CHECKPOINT_PATH)
else:
    print(f"No checkpoint at {CHECKPOINT_PATH}. Starting fine-tuning…")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=FINETUNE_EPOCHS
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    best_acc  = 0.0

    for epoch in range(1, FINETUNE_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{FINETUNE_EPOCHS}"):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            running_loss += loss.item()
        scheduler.step()
        val_acc = evaluate(model, val_loader, DEVICE, desc=f"Val {epoch}")
        print(
            f"Epoch {epoch:02d} | "
            f"Loss {running_loss / len(train_loader):.4f} | "
            f"Val {val_acc:.2f}%"
        )
        if val_acc > best_acc:
            best_acc = val_acc
            model.save_checkpoint(CHECKPOINT_PATH)
            print(f"  Best saved ({best_acc:.2f}%)")

    print(f"Fine-tuning done. Best val acc: {best_acc:.2f}%")
    model.load_checkpoint(CHECKPOINT_PATH)


# ===========================================================================
# Stage 5: block replacement
# ===========================================================================

replace_swin_blocks(model)


# ===========================================================================
# Stage 6: two-pass calibration
# ===========================================================================

print(f"Running calibration ({CALIB_BATCHES} batches)…")

model.model_open_calibrate()
model.eval()
with torch.no_grad():
    for i, (imgs, _) in enumerate(tqdm(val_loader, desc="Calib pass 1")):
        if i >= CALIB_BATCHES:
            break
        model(imgs.to(DEVICE))

model.model_open_last_calibrate()
with torch.no_grad():
    for i, (imgs, _) in enumerate(tqdm(val_loader, desc="Calib pass 2")):
        if i >= 1:
            break
        model(imgs.to(DEVICE))

model.model_close_calibrate()
model.freeze_blocks()
print("Calibration complete.")


# ===========================================================================
# Stage 7: FP32 vs INT8 accuracy check
# ===========================================================================

model.model_set_quant(False)
fp32_acc = evaluate(model, val_loader, DEVICE, desc="FP32 eval")
print(f"\nFP32 Accuracy:  {fp32_acc:.2f}%")

model.model_set_quant(True)
model.eval()
int8_acc = evaluate(model, val_loader, DEVICE, desc="INT8 eval")
print(f"INT8 Accuracy:  {int8_acc:.2f}%")
print(f"Accuracy drop:  {fp32_acc - int8_acc:.2f}%")


# ===========================================================================
# Stage 8: deterministic single-pass trace export
# ===========================================================================

# Set a deterministic seed.
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark     = False

# Pick one fixed image from the first validation batch.
_val_iter             = iter(val_loader)
_batch_imgs, _batch_labels = next(_val_iter)
img_single            = _batch_imgs[0:1].to(DEVICE)
label_single          = _batch_labels[0].item()

# Register trace hooks.
model.model_set_quant(True)
model.eval()
register_trace_hooks(model)

# Run one INT8 forward pass.
with torch.no_grad():
    logits = model(img_single)

# Remove the hooks.
for h in _hook_handles:
    h.remove()
_hook_handles.clear()

pred_class = int(logits.argmax(1).item())
print(f"\nTrue label:      {label_single}")
print(f"Predicted class: {pred_class}")
print(f"Logit range:     [{logits.min().item():.4f}, {logits.max().item():.4f}]")
print(f"Modules traced:  {len(_trace_cache)}")


# Gather memory stats.
def _compute_memory_stats(trace: OrderedDict) -> dict:
    total_param = total_act = peak_act = 0
    per_layer: dict = {}
    for name, entry in trace.items():
        w_bytes = entry.get("weight_mem_bytes", 0) or 0
        b_bytes = entry.get("bias_mem_bytes",   0) or 0
        a_bytes = entry.get("act_out_bytes",    0) or 0
        total_param += w_bytes + b_bytes
        total_act   += a_bytes
        peak_act     = max(peak_act, a_bytes)
        per_layer[name] = {
            "weight":     w_bytes,
            "bias":       b_bytes,
            "activation": a_bytes,
        }
    return {
        "total_param_bytes":      total_param,
        "total_activation_bytes": total_act,
        "peak_activation_bytes":  peak_act,
        "per_layer":              per_layer,
    }


memory_stats = _compute_memory_stats(_trace_cache)

# Build and serialize the trace payload.
payload = {
    "trace":           _trace_cache,
    "memory":          memory_stats,
    "logits":          logits.detach().cpu(),
    "predicted_class": pred_class,
    "input_image":     img_single.detach().cpu(),
    "metadata": {
        "timestamp":   datetime.now().isoformat(),
        "model_type":  "QSwinTransformer-Tiny",
        "num_classes": NUM_CLASSES,
        "img_size":    IMG_SIZE,
        "seed":        SEED,
    },
}

with open(TRACE_PATH, "wb") as f:
    pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

print(f"\nTrace exported → {TRACE_PATH}")
print(f"  Modules:        {len(_trace_cache)}")
print(f"  Param memory:   {memory_stats['total_param_bytes']      / 1024:.1f} KB")
print(f"  Act memory:     {memory_stats['total_activation_bytes'] / 1024:.1f} KB")
print(f"  Peak act mem:   {memory_stats['peak_activation_bytes']  / 1024:.1f} KB")

# Restore FP32 mode
model.model_set_quant(False)
