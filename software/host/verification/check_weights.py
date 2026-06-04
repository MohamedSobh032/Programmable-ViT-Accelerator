#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    pth = torch.load(
        ROOT / "software" / "modeling" / "swin_tiny_pretrained.pth",
        map_location="cpu",
    )
    npz = dict(
        np.load(
            ROOT / "software" / "modeling" / "swin_imagenet.npz",
            allow_pickle=False,
        )
    )

    for stage in range(3):
        for key_part in ("norm.weight", "norm.bias", "reduction.weight"):
            key = f"layers.{stage}.downsample.{key_part}"
            if key in pth and key in npz:
                pth_np = pth[key].numpy()
                npz_np = npz[key]
                if np.array_equal(pth_np, npz_np):
                    print(f"MATCH {key}: shape={pth_np.shape}")
                    continue

                diff = np.abs(pth_np.astype(np.float64) - npz_np.astype(np.float64))
                print(
                    f"MISMATCH {key}: max_diff={diff.max():.2e} "
                    f"mean_diff={diff.mean():.2e} shape={pth_np.shape}"
                )
            elif key in pth:
                print(f"MISSING from npz: {key}")
            else:
                print(f"MISSING from pth: {key}")


if __name__ == "__main__":
    main()
