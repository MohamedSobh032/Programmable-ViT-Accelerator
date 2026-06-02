"""Check if npz weights match pth weights exactly."""
import torch, numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

pth = torch.load(ROOT / "sw_simulation_final" / "swin_tiny_pretrained.pth", map_location="cpu")
npz = dict(np.load(ROOT / "sw_simulation_final" / "swin_imagenet.npz", allow_pickle=False))

for stage in range(3):
    for key_part in ["norm.weight", "norm.bias", "reduction.weight"]:
        key = f"layers.{stage}.downsample.{key_part}"
        if key in pth and key in npz:
            pth_np = pth[key].numpy()
            npz_np = npz[key]
            match = np.array_equal(pth_np, npz_np)
            if not match:
                diff = np.abs(pth_np.astype(np.float64) - npz_np.astype(np.float64))
                print(f"MISMATCH {key}: max_diff={diff.max():.2e} mean_diff={diff.mean():.2e} shape={pth_np.shape}")
            else:
                print(f"MATCH {key}: shape={pth_np.shape}")
        elif key in pth:
            print(f"MISSING from npz: {key}")
        else:
            print(f"MISSING from pth: {key}")
