#!/usr/bin/env python3
"""Build a minimal deployment directory with only the files needed for inference."""

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "software_verifications" / "top" / "full_swin_vectors"
DST = ROOT / "software_verifications" / "top" / "full_swin_packed"

def main():
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)

    # Copy root manifest if it exists
    root_manifest = SRC / "manifest.json"
    if root_manifest.exists():
        shutil.copy2(root_manifest, DST / "manifest.json")

    total_files = 0
    total_bytes = 0

    for block_dir in sorted(SRC.iterdir()):
        if not block_dir.is_dir() or not block_dir.name.startswith("s"):
            continue

        dst_block = DST / block_dir.name
        dst_block.mkdir()

        # Copy block_manifest.json
        manifest = block_dir / "block_manifest.json"
        if manifest.exists():
            shutil.copy2(manifest, dst_block / "block_manifest.json")
            total_files += 1

        # Copy packed/ directory (binary blobs + residual.json)
        packed_src = block_dir / "packed"
        if packed_src.exists():
            packed_dst = dst_block / "packed"
            packed_dst.mkdir()
            for f in packed_src.iterdir():
                shutil.copy2(f, packed_dst / f.name)
                total_files += 1
                total_bytes += f.stat().st_size

        # Copy only config_words.bin from each window dir
        for window_dir in sorted(block_dir.iterdir()):
            if not window_dir.is_dir() or not window_dir.name.startswith("w"):
                continue
            bin_file = window_dir / "config_words.bin"
            if bin_file.exists():
                dst_win = dst_block / window_dir.name
                dst_win.mkdir()
                shutil.copy2(bin_file, dst_win / "config_words.bin")
                total_files += 1
                total_bytes += bin_file.stat().st_size

    print(f"[build_packed] Created {DST}")
    print(f"[build_packed] {total_files} files, {total_bytes:,} bytes ({total_bytes / 1024 / 1024:.1f} MB)")

if __name__ == "__main__":
    main()
