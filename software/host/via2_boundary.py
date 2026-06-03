from __future__ import annotations

from pathlib import Path

import numpy as np


def load_state_dict(checkpoint_path: Path):
    """Load the converted NumPy checkpoint next to the original model path."""
    npz_path = checkpoint_path.with_suffix(".npz")
    if not npz_path.exists():
        raise FileNotFoundError(
            f"NumPy weights not found at {npz_path}. "
            f"Run convert_weights.py first to convert the .pth checkpoint."
        )
    return np.load(str(npz_path), allow_pickle=False)


def transition_output(
    x_q: np.ndarray,
    in_h: int,
    in_w: int,
    in_c: int,
    in_scale: float,
    in_zp: int,
    out_scale: float,
    out_zp: int,
    norm_weight: np.ndarray,
    norm_bias: np.ndarray,
    reduction_weight: np.ndarray,
) -> np.ndarray:
    """PatchMerging boundary between accelerator stages."""
    # Float64 keeps this path aligned with the reference vectors.
    x = (
        x_q.reshape(1, in_h * in_w, in_c).astype(np.float64)
        - float(in_zp)
    ) * float(in_scale)
    x = x.reshape(1, in_h, in_w, in_c)

    x = np.concatenate(
        [
            x[:, 0::2, 0::2, :],
            x[:, 1::2, 0::2, :],
            x[:, 0::2, 1::2, :],
            x[:, 1::2, 1::2, :],
        ],
        axis=-1,
    ).reshape(1, -1, 4 * in_c)

    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    y = (
        (x - mean) / np.sqrt(var + 1e-5)
        * norm_weight.astype(np.float64)
        + norm_bias.astype(np.float64)
    )

    y = y @ reduction_weight.astype(np.float64).T
    return (
        np.clip(np.round(y / float(out_scale)) + int(out_zp), -128, 127)
        .astype(np.int8)
        .ravel()
    )
