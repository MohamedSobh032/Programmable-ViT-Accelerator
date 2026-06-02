#!/usr/bin/env python3
"""Build a minimal .npz with ONLY the arrays the Python host code needs."""

import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

npz_path = ROOT / "sw_simulation_final" / "swin_cifar10_best.npz"
data = np.load(str(npz_path), allow_pickle=False)

# Only keys actually accessed by Python host code:
NEEDED_KEYS = [
    # PatchEmbed (via2_preprocess.py)
    "patch_embed.proj.weight",   # (96, 3, 4, 4)
    "patch_embed.proj.bias",     # (96,)
    "patch_embed.norm.weight",   # (96,)
    "patch_embed.norm.bias",     # (96,)
    # PatchMerging boundaries (via2_orchestrator.py) — 3 transitions
    "layers.0.downsample.norm.weight",      # (384,)
    "layers.0.downsample.norm.bias",        # (384,)
    "layers.0.downsample.reduction.weight", # (192, 384)
    "layers.1.downsample.norm.weight",      # (768,)
    "layers.1.downsample.norm.bias",        # (768,)
    "layers.1.downsample.reduction.weight", # (384, 768)
    "layers.2.downsample.norm.weight",      # (1536,)
    "layers.2.downsample.norm.bias",        # (1536,)
    "layers.2.downsample.reduction.weight", # (768, 1536)
    # Final classifier head (via2_classify.py)
    "norm.weight",   # (768,)
    "norm.bias",     # (768,)
    "head.weight",   # (10, 768)
    "head.bias",     # (10,)
]

slim = {}
total = 0
for key in NEEDED_KEYS:
    if key in data.files:
        arr = data[key]
        slim[key] = arr
        total += arr.nbytes
        print(f"  {key:55s}  {str(arr.shape):>15s}  {arr.dtype}  {arr.nbytes:>10,} bytes")
    else:
        print(f"  {key:55s}  *** MISSING ***")

slim_path = ROOT / "sw_simulation_final" / "swin_cifar10_slim.npz"
np.savez(str(slim_path), **slim)
disk_size = slim_path.stat().st_size

print(f"\nArrays: {total:,} bytes ({total / 1024 / 1024:.2f} MB)")
print(f"On disk: {disk_size:,} bytes ({disk_size / 1024 / 1024:.2f} MB)")

orig_size = npz_path.stat().st_size
print(f"Original: {orig_size:,} bytes ({orig_size / 1024 / 1024:.2f} MB)")
print(f"Reduction: {(1 - disk_size / orig_size) * 100:.1f}%")
