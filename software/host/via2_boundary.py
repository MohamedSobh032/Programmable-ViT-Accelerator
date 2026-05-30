"""via2_boundary.py – NumPy-only boundary helpers.

This module replaces ``boundary_to_payload_h.py`` for the application
runtime.  It provides the two functions the orchestrator needs without
importing PyTorch:

* :func:`load_state_dict` – loads a pre-converted ``.npz`` checkpoint.
* :func:`transition_output` – performs the host-side transition between
  accelerator stages (dequantize → PatchMerging → LayerNorm → linear
  projection → requantize).

.. note::

   The ``.npz`` file must be generated beforehand by running
   ``convert_weights.py`` on the original ``.pth`` checkpoint.
"""

from __future__ import annotations

import numpy as np
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------

def load_state_dict(checkpoint_path: Path):
    """Load a pre-converted ``.npz`` checkpoint (lazy).

    Parameters
    ----------
    checkpoint_path:
        Path to the original ``.pth`` file **or** the ``.npz`` file
        directly.  If a ``.pth`` path is given the function looks for a
        ``.npz`` sibling with the same stem.

    Returns
    -------
    NpzFile
        Lazy dict-like mapping of parameter names to NumPy arrays.
        Arrays are only read from disk when first accessed, so initial
        load is near-instant even for large checkpoints.

    Raises
    ------
    FileNotFoundError
        If the ``.npz`` file does not exist.  The error message
        reminds the user to run ``convert_weights.py`` first.
    """
    npz_path = checkpoint_path.with_suffix(".npz")
    if not npz_path.exists():
        raise FileNotFoundError(
            f"NumPy weights not found at {npz_path}. "
            f"Run convert_weights.py first to convert the .pth checkpoint."
        )
    return np.load(str(npz_path), allow_pickle=False)


# ---------------------------------------------------------------------------
# Host-side stage transition
# ---------------------------------------------------------------------------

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
    """Perform the host-side transition between accelerator stages.

    This is a direct NumPy port of the PyTorch version formerly in
    ``boundary_to_payload_h.py``.  The pipeline is:

    1. **Dequantize** the int8 activation tensor.
    2. **Reshape** to spatial layout ``(1, H, W, C)``.
    3. **PatchMerging** – gather 2×2 patches and concatenate along the
       channel axis, producing shape ``(1, H/2 * W/2, 4C)``.
    4. **LayerNorm** over the last axis.
    5. **Linear projection** (no bias) to halve the channel dimension.
    6. **Requantize** back to int8 for the next accelerator stage.

    Parameters
    ----------
    x_q:
        Flat int8 activation tensor from the accelerator.
    in_h, in_w, in_c:
        Spatial height, width, and channel count of the *input* feature
        map (before patch merging).
    in_scale, in_zp:
        Quantisation parameters of the incoming activations.
    out_scale, out_zp:
        Quantisation parameters expected by the next stage.
    norm_weight, norm_bias:
        LayerNorm affine parameters (shape ``(4 * in_c,)``).
    reduction_weight:
        Linear projection weight matrix, shape ``(2 * in_c, 4 * in_c)``.

    Returns
    -------
    np.ndarray
        Flat int8 array of requantized activations ready for the next
        accelerator stage.
    """
    # 1. Dequantize: (x_q - zp) * scale  (float64 for bit-exact match)
    x = (
        x_q.reshape(1, in_h * in_w, in_c).astype(np.float64)
        - float(in_zp)
    ) * float(in_scale)

    # 2. Reshape to spatial layout (NHWC)
    x = x.reshape(1, in_h, in_w, in_c)

    # 3. PatchMerging – 2×2 gather + channel concatenation
    x = np.concatenate(
        [
            x[:, 0::2, 0::2, :],
            x[:, 1::2, 0::2, :],
            x[:, 0::2, 1::2, :],
            x[:, 1::2, 1::2, :],
        ],
        axis=-1,
    ).reshape(1, -1, 4 * in_c)

    # 4. LayerNorm (axis=-1, eps=1e-5)
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    y = (
        (x - mean) / np.sqrt(var + 1e-5)
        * norm_weight.astype(np.float64)
        + norm_bias.astype(np.float64)
    )

    # 5. Linear projection (no bias): y @ W^T
    y = y @ reduction_weight.astype(np.float64).T

    # 6. Requantize to int8
    return (
        np.clip(np.round(y / float(out_scale)) + int(out_zp), -128, 127)
        .astype(np.int8)
        .ravel()
    )
