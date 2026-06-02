#!/usr/bin/env python3
"""Check host-side Swin stage scatter and next-block window packing.

This script validates the Python/application glue around the accelerator:

1. Partition a block-global activation tensor into window `fmib_x_col` payloads.
2. Scatter per-window accelerator outputs back into a block-global tensor.
3. Feed that reconstructed tensor into the next block and repack its windows.

It uses generated golden vectors as the stand-in for FPGA-returned window
outputs. Once the Linux runner can return live bytes, the same scatter/packing
functions are the path that should sit around it.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


HOST_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST_DIR))

from via2_constants import SA_DIM, WINDOW_SIZE

BLOCK_RE = re.compile(r"s(\d+)_b(\d+)$")
WINDOW_RE = re.compile(r"w(\d+)$")
DEFAULT_VECTOR_ROOT = (
    Path("software_verifications") / "top" / "full_swin_vectors"
)


def clean_line(line: str) -> str:
    return line.strip().split("//")[0].strip()


def read_mem_bytes(path: Path) -> bytes:
    out = bytearray()
    for line in path.read_text().splitlines():
        line = clean_line(line)
        if line:
            out.append(int(line, 16) & 0xFF)
    return bytes(out)


def read_mem_indices(path: Path) -> list[int]:
    out: list[int] = []
    for line in path.read_text().splitlines():
        line = clean_line(line)
        if line:
            out.append(int(line, 16))
    return out


def load_manifest(block_dir: Path) -> dict[str, int | bool | float]:
    return json.loads((block_dir / "block_manifest.json").read_text())


def block_index(path: Path, stage: int) -> int:
    match = BLOCK_RE.fullmatch(path.name)
    if not match or int(match.group(1)) != stage:
        raise ValueError(f"Not a stage-{stage} block directory: {path}")
    return int(match.group(2))


def sorted_stage_blocks(vector_root: Path, stage: int) -> list[Path]:
    blocks = [
        path
        for path in vector_root.iterdir()
        if path.is_dir()
        and BLOCK_RE.fullmatch(path.name)
        and int(BLOCK_RE.fullmatch(path.name).group(1)) == stage
    ]
    return sorted(blocks, key=lambda path: block_index(path, stage))


def sorted_window_dirs(block_dir: Path) -> list[Path]:
    windows = [
        path
        for path in block_dir.iterdir()
        if path.is_dir() and WINDOW_RE.fullmatch(path.name)
    ]
    return sorted(windows, key=lambda path: int(WINDOW_RE.fullmatch(path.name).group(1)))


def rolled_token_index(row: int, col: int, height: int, width: int, shift: int) -> int:
    if shift <= 0:
        return row * width + col
    src_row = (row + shift) % height
    src_col = (col + shift) % width
    return src_row * width + src_col


def partition_token_indices(height: int, width: int, shift: int) -> list[list[int]]:
    windows: list[list[int]] = []
    for win_row in range(height // WINDOW_SIZE):
        for win_col in range(width // WINDOW_SIZE):
            indices: list[int] = []
            row_base = win_row * WINDOW_SIZE
            col_base = win_col * WINDOW_SIZE
            for local_row in range(WINDOW_SIZE):
                for local_col in range(WINDOW_SIZE):
                    indices.append(
                        rolled_token_index(
                            row_base + local_row,
                            col_base + local_col,
                            height,
                            width,
                            shift,
                        )
                    )
            windows.append(indices)
    return windows


def window_from_global(global_bytes: bytes, indices: list[int], c_dim: int) -> bytes:
    out = bytearray()
    for token_idx in indices:
        start = token_idx * c_dim
        out.extend(global_bytes[start : start + c_dim])
    return bytes(out)


def fmib_col_image(window_bytes: bytes, c_dim: int) -> bytes:
    if len(window_bytes) % c_dim != 0:
        raise ValueError(
            f"Window byte count {len(window_bytes)} is not divisible by C={c_dim}"
        )
    m_dim = len(window_bytes) // c_dim
    m_tiles = (m_dim + SA_DIM - 1) // SA_DIM
    out = bytearray()
    for m_tile in range(m_tiles):
        for col in range(c_dim):
            for lane in range(SA_DIM):
                row = m_tile * SA_DIM + lane
                out.append(window_bytes[row * c_dim + col] if row < m_dim else 0)
    return bytes(out)


def compare_bytes(
    label: str,
    got: bytes,
    expected: bytes,
    max_print: int = 8,
    show_ok: bool = False,
) -> int:
    if got == expected:
        if show_ok:
            print(f"[OK] {label:<42s} {len(got):8d} bytes")
        return 0

    limit = min(len(got), len(expected))
    mismatches = 0
    for idx in range(limit):
        if got[idx] != expected[idx]:
            if mismatches < max_print:
                print(
                    f"[FAIL] {label} idx={idx} "
                    f"got=0x{got[idx]:02x} exp=0x{expected[idx]:02x}"
                )
            mismatches += 1
    mismatches += abs(len(got) - len(expected))
    print(
        f"[FAIL] {label}: {mismatches} mismatches "
        f"(got_len={len(got)} exp_len={len(expected)})"
    )
    return mismatches


def compare_indices(label: str, got: list[int], expected: list[int]) -> int:
    if got == expected:
        return 0
    limit = min(len(got), len(expected))
    first = next((idx for idx in range(limit) if got[idx] != expected[idx]), limit)
    got_value = got[first] if first < len(got) else None
    exp_value = expected[first] if first < len(expected) else None
    print(
        f"[FAIL] {label}: first mismatch at {first} "
        f"got={got_value} exp={exp_value}"
    )
    return 1


def check_window_inputs(
    block_dir: Path,
    manifest: dict[str, int | bool | float],
    global_input: bytes,
    indices_by_window: list[list[int]],
) -> int:
    c_dim = int(manifest["c_dim"])
    errors = 0
    for window_idx, window_dir in enumerate(sorted_window_dirs(block_dir)):
        window_bytes = window_from_global(
            global_input, indices_by_window[window_idx], c_dim
        )
        got_fmib = fmib_col_image(window_bytes, c_dim)
        exp_fmib = read_mem_bytes(window_dir / "fmib_x_col.mem")
        errors += compare_bytes(
            f"{block_dir.name}/{window_dir.name} fmib_x_col", got_fmib, exp_fmib
        )
    return errors


def scatter_window_outputs(
    block_dir: Path,
    manifest: dict[str, int | bool | float],
    indices_by_window: list[list[int]],
) -> tuple[bytes, int]:
    height = int(manifest["h_dim"])
    width = int(manifest["w_dim"])
    c_dim = int(manifest["c_dim"])
    token_count = height * width
    reconstructed = bytearray(token_count * c_dim)
    write_counts = [0 for _ in range(token_count)]
    errors = 0

    for window_idx, window_dir in enumerate(sorted_window_dirs(block_dir)):
        generated_indices = read_mem_indices(window_dir / "scatter_indices.mem")
        errors += compare_indices(
            f"{block_dir.name}/{window_dir.name} scatter_indices",
            indices_by_window[window_idx],
            generated_indices,
        )

        output = read_mem_bytes(window_dir / "expected_final.mem")
        expected_len = WINDOW_SIZE * WINDOW_SIZE * c_dim
        if len(output) != expected_len:
            print(
                f"[FAIL] {block_dir.name}/{window_dir.name} expected_final "
                f"got {len(output)} bytes, expected {expected_len}"
            )
            errors += 1
            continue

        for row, token_idx in enumerate(generated_indices):
            src = row * c_dim
            dst = token_idx * c_dim
            reconstructed[dst : dst + c_dim] = output[src : src + c_dim]
            write_counts[token_idx] += 1

    bad_counts = [idx for idx, count in enumerate(write_counts) if count != 1]
    if bad_counts:
        print(
            f"[FAIL] {block_dir.name} scatter coverage: "
            f"{len(bad_counts)} tokens not written exactly once"
        )
        errors += len(bad_counts)

    return bytes(reconstructed), errors


def check_block(block_dir: Path, live_input: bytes | None) -> tuple[bytes, int]:
    manifest = load_manifest(block_dir)
    height = int(manifest["h_dim"])
    width = int(manifest["w_dim"])
    c_dim = int(manifest["c_dim"])
    shift = int(manifest["shift_size"])
    token_bytes = height * width * c_dim
    global_input = read_mem_bytes(block_dir / "global_input.mem")
    expected_global = read_mem_bytes(block_dir / "expected_global.mem")
    errors = 0

    if len(global_input) != token_bytes:
        print(
            f"[FAIL] {block_dir.name} global_input size {len(global_input)}, "
            f"expected {token_bytes}"
        )
        errors += 1
    if len(expected_global) != token_bytes:
        print(
            f"[FAIL] {block_dir.name} expected_global size {len(expected_global)}, "
            f"expected {token_bytes}"
        )
        errors += 1

    if live_input is None:
        live_input = global_input
        print(f"[INFO] {block_dir.name}: using generated global_input as stage input")
    else:
        errors += compare_bytes(
            f"{block_dir.name} live input -> generated global_input",
            live_input,
            global_input,
            show_ok=True,
        )

    indices_by_window = partition_token_indices(height, width, shift)
    errors += check_window_inputs(block_dir, manifest, live_input, indices_by_window)
    reconstructed, scatter_errors = scatter_window_outputs(
        block_dir, manifest, indices_by_window
    )
    errors += scatter_errors
    errors += compare_bytes(
        f"{block_dir.name} scattered windows -> expected_global",
        reconstructed,
        expected_global,
        show_ok=True,
    )

    return reconstructed, errors


def check_stage(vector_root: Path, stage: int) -> int:
    blocks = sorted_stage_blocks(vector_root, stage)
    if not blocks:
        raise FileNotFoundError(f"No stage {stage} blocks found in {vector_root}")

    print(f"[INFO] Checking stage {stage}: {len(blocks)} blocks")
    live_input: bytes | None = None
    total_errors = 0
    for block_dir in blocks:
        reconstructed, errors = check_block(block_dir, live_input)
        total_errors += errors
        live_input = reconstructed

    if total_errors == 0:
        print(f"[PASS] stage {stage} host dataflow is consistent")
    else:
        print(f"[FAIL] stage {stage} host dataflow found {total_errors} errors")
    return total_errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vector-root", type=Path, default=DEFAULT_VECTOR_ROOT)
    parser.add_argument("--stage", type=int, default=0)
    args = parser.parse_args()

    return 0 if check_stage(args.vector_root, args.stage) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
