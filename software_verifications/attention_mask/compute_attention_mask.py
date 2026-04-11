#!/usr/bin/env python3
"""
Compute the Swin shifted-window attention mask standalone.

This reproduces the same logic used in the notebook's SwinTransformerBlock:
- Build region-labeled image mask
- Partition into windows
- Compute pairwise difference mask
- Map non-zero differences to -100 and zero differences to 0

Usage examples:
  python sw_tests/compute_attention_mask.py
  python sw_tests/compute_attention_mask.py --height 56 --width 56 --window-size 7 --shift-size 3
  python sw_tests/compute_attention_mask.py --save-npy sw_tests/attn_mask.npy --verbose
"""

import argparse
import os
from pathlib import Path

import torch


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """Partition [B, H, W, C] tensor into windows."""
    bsz, height, width, channels = x.shape
    x = x.view(
        bsz,
        height // window_size,
        window_size,
        width // window_size,
        window_size,
        channels,
    )
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, channels)


def compute_attn_mask(height: int, width: int, window_size: int, shift_size: int) -> torch.Tensor | None:
    """Reproduce the Swin shifted-window attention mask."""
    if shift_size <= 0:
        return None

    if shift_size >= window_size:
        raise ValueError("shift_size must be in [0, window_size).")
    if height % window_size != 0 or width % window_size != 0:
        raise ValueError("height and width must be divisible by window_size.")

    img_mask = torch.zeros((1, height, width, 1), dtype=torch.float32)

    h_slices = (
        slice(0, -window_size),
        slice(-window_size, -shift_size),
        slice(-shift_size, None),
    )
    w_slices = (
        slice(0, -window_size),
        slice(-window_size, -shift_size),
        slice(-shift_size, None),
    )

    cnt = 0
    for hs in h_slices:
        for ws in w_slices:
            img_mask[:, hs, ws, :] = cnt
            cnt += 1

    mask_windows = window_partition(img_mask, window_size)
    mask_windows = mask_windows.view(-1, window_size * window_size)
    attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
    attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))

    return attn_mask


def summarize_mask(attn_mask: torch.Tensor) -> None:
    """Print a compact summary for quick validation."""
    n_windows, n_tokens, _ = attn_mask.shape
    unique_values = torch.unique(attn_mask)

    print("Attention mask computed")
    print(f"  shape         : {tuple(attn_mask.shape)}")
    print(f"  windows (nW)  : {n_windows}")
    print(f"  tokens/window : {n_tokens}")
    print(f"  unique values : {unique_values.tolist()}")

    zeros = (attn_mask == 0).sum().item()
    negs = (attn_mask == -100).sum().item()
    total = attn_mask.numel()
    print(f"  zero count    : {zeros}")
    print(f"  -100 count    : {negs}")
    print(f"  total entries : {total}")


def build_gating_mask(attn_mask: torch.Tensor) -> torch.Tensor:
    """Convert attention values to gating bits: 1 where mask==0, else 0."""
    return (attn_mask == 0).to(torch.int32)


def save_gating_mem(gating_mask: torch.Tensor, out_path: Path) -> None:
    """Save gating mask rows as binary lines for $readmemb in SystemVerilog.

    File format:
      - One line per (window, query_row)
      - Each line is VECTOR_SIZE bits (49 bits for M=7)
      - Bit order matches DUT indexing: bit 0 -> key index 0, bit 48 -> key index 48
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_windows, n_rows, n_cols = gating_mask.shape
    with out_path.open("w", encoding="ascii") as f:
        for w_idx in range(n_windows):
            for r_idx in range(n_rows):
                row_bits = gating_mask[w_idx, r_idx, :n_cols].tolist()
                bit_string = "".join(str(int(b)) for b in reversed(row_bits))
                f.write(bit_string + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Swin shifted-window attention mask")
    parser.add_argument("--height", type=int, default=56, help="Feature-map height (default: 56)")
    parser.add_argument("--width", type=int, default=56, help="Feature-map width (default: 56)")
    parser.add_argument("--window-size", type=int, default=7, help="Window size (default: 7)")
    parser.add_argument("--shift-size", type=int, default=3, help="Shift size (default: 3)")
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32", help="Output dtype")
    parser.add_argument("--save-npy", type=str, default=None, help="Optional output .npy path")
    parser.add_argument(
        "--save-gating-mem",
        type=str,
        default=None,
        help="Optional output path for $readmemb gating mask file",
    )
    parser.add_argument("--verbose", action="store_true", help="Print first window mask matrix")
    args = parser.parse_args()

    attn_mask = compute_attn_mask(args.height, args.width, args.window_size, args.shift_size)
    if attn_mask is None:
        print("shift_size <= 0, so attention mask is None (no SW-MSA shift).")
        return

    if args.dtype == "float16":
        attn_mask = attn_mask.half()
    else:
        attn_mask = attn_mask.float()

    summarize_mask(attn_mask)

    if args.verbose:
        print("\nFirst window attention mask:")
        print(attn_mask[0])

    if args.save_npy:
        out_path = Path(args.save_npy)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("NumPy is required for --save-npy") from exc

        np.save(out_path, attn_mask.cpu().numpy())
        print(f"\nSaved mask to: {os.path.abspath(out_path)}")

    if args.save_gating_mem:
        out_path = Path(args.save_gating_mem)
        gating_mask = build_gating_mask(attn_mask)
        save_gating_mem(gating_mask, out_path)
        print(f"Saved gating mem to: {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
