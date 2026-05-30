#!/usr/bin/env python3
"""convert_weights.py – One-time PyTorch → NumPy weight converter.

This script is the **only** file in the project that imports ``torch``.
It reads a ``.pth`` checkpoint (and, optionally, a ``quant_trace.pkl``),
converts every tensor to a NumPy array, and saves the result as a single
``.npz`` archive that the rest of the (NumPy-only) pipeline can load.

Usage
-----
    python convert_weights.py \
        --checkpoint sw_simulation_final/swin_cifar10_best.pth \
        --trace      sw_simulation_final/quant_trace.pkl \
        --output     sw_simulation_final/swin_cifar10_best.npz
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_state_dict(raw: Any) -> Dict[str, torch.Tensor]:
    """Return the model state-dict from a checkpoint blob.

    PyTorch checkpoints may wrap the state-dict under a ``'model'`` or
    ``'state_dict'`` key, or they may *be* the state-dict directly.
    """
    if isinstance(raw, dict):
        if "model" in raw:
            return raw["model"]
        if "state_dict" in raw:
            return raw["state_dict"]
    return raw  # already a state-dict (or close enough)


def _tensor_to_numpy(t: torch.Tensor) -> np.ndarray:
    """Safely convert a PyTorch tensor to a NumPy array."""
    return t.detach().cpu().numpy()


def _walk_trace(
    trace: Dict[str, Any],
    prefix: str = "trace",
) -> Dict[str, np.ndarray]:
    """Recursively walk a quant-trace dict, collecting scalar values.

    Every numeric leaf (``scale``, ``zero_point``, …) is stored as a
    0-d NumPy array so it can be saved inside the ``.npz`` archive.
    """
    arrays: Dict[str, np.ndarray] = {}
    for key, value in trace.items():
        full_key = f"{prefix}.{key}"
        if isinstance(value, dict):
            arrays.update(_walk_trace(value, prefix=full_key))
        elif isinstance(value, (int, float)):
            arrays[full_key] = np.array(value)
        elif isinstance(value, torch.Tensor):
            arrays[full_key] = _tensor_to_numpy(value)
        elif isinstance(value, np.ndarray):
            arrays[full_key] = value
        # Skip non-numeric / non-tensor leaves silently.
    return arrays


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a PyTorch .pth checkpoint (and optional "
                    "quant_trace.pkl) to a NumPy .npz archive.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("sw_simulation_final/swin_cifar10_best.pth"),
        help="Path to the .pth checkpoint file.",
    )
    parser.add_argument(
        "--trace",
        type=Path,
        default=Path("sw_simulation_final/quant_trace.pkl"),
        help="Path to the quant_trace.pkl file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("sw_simulation_final/swin_cifar10_best.npz"),
        help="Path for the output .npz file.",
    )
    args = parser.parse_args()

    # -- 1. Load & convert model weights --------------------------------
    if not args.checkpoint.exists():
        print(f"ERROR: checkpoint not found: {args.checkpoint}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading checkpoint: {args.checkpoint}")
    raw = torch.load(str(args.checkpoint), map_location="cpu")
    state_dict = _extract_state_dict(raw)

    arrays: Dict[str, np.ndarray] = {}
    for name, param in state_dict.items():
        if isinstance(param, torch.Tensor):
            arrays[name] = _tensor_to_numpy(param)
        elif isinstance(param, np.ndarray):
            arrays[name] = param
        else:
            # Store scalars as 0-d arrays so npz can handle them.
            arrays[name] = np.array(param)

    print(f"  -> {len(arrays)} model weight(s) extracted.")

    # -- 2. Load & convert quant trace ----------------------------------
    trace_count = 0
    if args.trace.exists():
        print(f"Loading quant trace: {args.trace}")
        with open(args.trace, "rb") as fh:
            trace_data = pickle.load(fh)

        if isinstance(trace_data, dict) and "trace" in trace_data:
            trace_arrays = _walk_trace(trace_data["trace"])
        elif isinstance(trace_data, dict):
            trace_arrays = _walk_trace(trace_data)
        else:
            trace_arrays = {}

        arrays.update(trace_arrays)
        trace_count = len(trace_arrays)
        print(f"  -> {trace_count} trace scalar(s)/tensor(s) extracted.")
    else:
        print(f"  (no quant trace found at {args.trace}, skipping)")

    # -- 3. Save .npz ---------------------------------------------------
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(args.output), **arrays)
    print(f"\nSaved {len(arrays)} arrays to {args.output}")

    # -- 4. Summary -----------------------------------------------------
    print("\n--- Key / Shape summary ---")
    for name, arr in sorted(arrays.items()):
        print(f"  {name:60s}  {str(arr.shape):>20s}  {arr.dtype}")

    print(f"\nTotal: {len(arrays)} entries "
          f"({len(arrays) - trace_count} weights + {trace_count} trace scalars)")


if __name__ == "__main__":
    main()
