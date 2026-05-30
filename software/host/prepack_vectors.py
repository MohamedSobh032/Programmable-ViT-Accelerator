#!/usr/bin/env python3
"""prepack_vectors.py — One-time PC-side conversion of .mem vectors to binary.

Walks every block and window directory under the full_swin_vectors root,
packs shared weights/biases/params into ready-to-DMA binary blobs, and
saves per-window config words as raw binary.

The output directory mirrors the original structure but with a 'packed/'
subdirectory per block and '.bin' files per window:

    full_swin_vectors/
      s0_b0/
        packed/
          wt_q.bin, wt_k.bin, ...  (DDR-ready binary blobs)
          residual.json
        w000/config_words.bin
        w001/config_words.bin
        ...

Run this once on your PC, then copy the updated full_swin_vectors to the
SD card. The Zedboard code will detect the packed/ directory and skip all
.mem parsing.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

# Add the host directory to the path so we can import payload helpers
sys.path.insert(0, str(Path(__file__).resolve().parent))

import via2_payload_pack as payload_pack
import via2_payload_helper as payload_h


BLOCK_RE_PATTERN = r"s(\d+)_b(\d+)"
WINDOW_RE_PATTERN = r"w(\d+)"


def pack_block(block_dir: Path) -> dict[str, int]:
    """Pack all shared blobs for a block and save as binary files."""
    import re

    packed_dir = block_dir / "packed"
    packed_dir.mkdir(exist_ok=True)

    # Use the first window to get the full payload (shared weights are the same
    # regardless of which window we use).
    window_dirs = sorted(
        [d for d in block_dir.iterdir() if d.is_dir() and re.fullmatch(WINDOW_RE_PATTERN, d.name)],
        key=lambda p: int(re.fullmatch(WINDOW_RE_PATTERN, p.name).group(1)),
    )
    if not window_dirs:
        print(f"  [SKIP] {block_dir.name}: no window directories found")
        return {}

    payload = payload_pack.pack_payload(window_dirs[0], new_block=1)
    sizes: dict[str, int] = {}

    # Save each shared blob as a separate binary file named by its DDR slot
    for blob in payload.iter_blobs(include_shared=True):
        if blob.group != "shared" or blob.ddr_slot is None:
            continue
        bin_path = packed_dir / f"{blob.ddr_slot}.bin"
        bin_path.write_bytes(blob.data)
        sizes[blob.ddr_slot] = len(blob.data)

    # Save residual arrays as JSON (tiny, not worth binary encoding)
    residual = payload_pack.residual_slots(payload.residual_arrays)
    (packed_dir / "residual.json").write_text(
        json.dumps(residual, indent=2), encoding="utf-8"
    )

    return sizes


def pack_window_configs(block_dir: Path) -> int:
    """Convert per-window config_words.mem to config_words.bin."""
    import re

    count = 0
    for window_dir in sorted(block_dir.iterdir()):
        if not window_dir.is_dir() or not re.fullmatch(WINDOW_RE_PATTERN, window_dir.name):
            continue

        mem_path = window_dir / "config_words.mem"
        if not mem_path.exists():
            continue

        words = payload_h.read_mem_u32(str(mem_path))[:64]
        while len(words) < 64:
            words.append(0)

        bin_path = window_dir / "config_words.bin"
        bin_path.write_bytes(struct.pack(f"<{len(words)}I", *words))
        count += 1

    return count


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pre-pack .mem vector files into binary for fast Zedboard loading."
    )
    parser.add_argument(
        "--vector-root",
        type=Path,
        default=Path("software_verifications/top/full_swin_vectors"),
        help="Root directory containing s*_b* block directories.",
    )
    args = parser.parse_args()

    root = args.vector_root.resolve()
    if not root.exists():
        print(f"ERROR: vector root not found: {root}", file=sys.stderr)
        return 1

    import re

    block_dirs = sorted(
        [d for d in root.iterdir() if d.is_dir() and re.fullmatch(BLOCK_RE_PATTERN, d.name)],
        key=lambda p: p.name,
    )

    if not block_dirs:
        print(f"ERROR: no s*_b* directories found in {root}", file=sys.stderr)
        return 1

    print(f"[prepack] Found {len(block_dirs)} block(s) in {root}")
    total_bytes = 0
    total_windows = 0

    for block_dir in block_dirs:
        t0 = time.monotonic()
        sizes = pack_block(block_dir)
        n_windows = pack_window_configs(block_dir)
        elapsed = time.monotonic() - t0

        block_bytes = sum(sizes.values())
        total_bytes += block_bytes
        total_windows += n_windows
        print(
            f"  {block_dir.name}: {len(sizes)} shared blobs "
            f"({block_bytes:,} bytes), {n_windows} window configs, "
            f"{elapsed:.2f}s"
        )

    print(
        f"\n[prepack] Done! {total_bytes:,} bytes of shared blobs, "
        f"{total_windows} window configs packed."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
