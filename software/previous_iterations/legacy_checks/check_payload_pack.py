#!/usr/bin/env python3
"""Archived check: compare the binary packer against a generated C header."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "software" / "host"))

import via2_payload_pack


DEFAULT_BLOCK_DIR = (
    ROOT / "software_verifications" / "top" / "full_swin_vectors" / "s0_b0"
)
DEFAULT_VEC_DIR = (
    DEFAULT_BLOCK_DIR / "w000"
)
BLOCK_HEADER_TOOL = (
    ROOT
    / "software"
    / "previous_iterations"
    / "payload_header_tools"
    / "block_to_payload_h.py"
)

ARRAY_RE = re.compile(
    r"static const uint(8|32)_t\s+(\w+)\[(\d+)\]\s*"
    r"(?:__attribute__\(\(aligned\(\d+\)\)\)\s*)?=\s*\{(.*?)\};",
    re.DOTALL,
)
ARRAY2_RE = re.compile(
    r"static const uint(8|32)_t\s+(\w+)\[(\d+)\]\[(\d+)\]\s*"
    r"(?:__attribute__\(\(aligned\(\d+\)\)\)\s*)?=\s*\{(.*?)\};",
    re.DOTALL,
)
TOKEN_RE = re.compile(r"0x([0-9a-fA-F]+)")
FIRST_WINDOW_ALIASES = {
    "via2_block_config_words": "via2_config_words",
    "fmib_x_col_windows": "fmib_x_col",
    "expected_final_windows": "expected_final",
}

RESIDUAL_HEADER_NAMES = {
    "enable": "residual_enable",
    "a_multiplier": "residual_a_multiplier",
    "a_shift": "residual_a_shift",
    "a_zero_point": "residual_a_zero_point",
    "b_multiplier": "residual_b_multiplier",
    "b_shift": "residual_b_shift",
    "b_zero_point": "residual_b_zero_point",
    "out_zero_point": "residual_out_zero_point",
}


def parse_header_arrays(path: Path) -> dict[str, bytes | list[int]]:
    arrays: dict[str, bytes | list[int]] = {}
    text = path.read_text(encoding="utf-8", errors="replace")
    for width, name, count_s, row_count_s, body in ARRAY2_RE.findall(text):
        alias = FIRST_WINDOW_ALIASES.get(name)
        if alias is None:
            continue
        expected_count = int(count_s) * int(row_count_s)
        row_count = int(row_count_s)
        values = [int(token, 16) for token in TOKEN_RE.findall(body)]
        if len(values) != expected_count:
            raise ValueError(
                f"{name}: parsed {len(values)} values, expected {expected_count}"
            )
        first_row = values[:row_count]
        if width == "8":
            arrays[alias] = bytes(value & 0xFF for value in first_row)
        else:
            arrays[alias] = [value & 0xFFFFFFFF for value in first_row]

    for width, name, count_s, body in ARRAY_RE.findall(text):
        expected_count = int(count_s)
        values = [int(token, 16) for token in TOKEN_RE.findall(body)]
        if len(values) != expected_count:
            raise ValueError(
                f"{name}: parsed {len(values)} values, expected {expected_count}"
            )

        if width == "8":
            arrays[name] = bytes(value & 0xFF for value in values)
        else:
            arrays[name] = [value & 0xFFFFFFFF for value in values]
    return arrays


def compare_bytes(name: str, got: bytes, expected: bytes) -> int:
    if got == expected:
        print(f"[OK] {name:<18s} {len(got):8d} bytes")
        return 0

    limit = min(len(got), len(expected))
    first = next((idx for idx in range(limit) if got[idx] != expected[idx]), limit)
    print(
        f"[FAIL] {name}: bytes differ at {first}; "
        f"got_len={len(got)} exp_len={len(expected)}"
    )
    return 1


def compare_words(name: str, got: list[int], expected: list[int]) -> int:
    if got == expected:
        print(f"[OK] {name:<18s} {len(got):8d} words")
        return 0

    limit = min(len(got), len(expected))
    first = next((idx for idx in range(limit) if got[idx] != expected[idx]), limit)
    got_v = got[first] if first < len(got) else None
    exp_v = expected[first] if first < len(expected) else None
    print(
        f"[FAIL] {name}: words differ at {first}; "
        f"got={got_v} exp={exp_v} got_len={len(got)} exp_len={len(expected)}"
    )
    return 1


def default_block_dir(vec_dir: Path) -> Path:
    if WINDOW_DIR_RE.fullmatch(vec_dir.name):
        return vec_dir.parent
    return vec_dir


def generate_block_header(block_dir: Path, header: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            str(BLOCK_HEADER_TOOL),
            "--block-dir",
            str(block_dir),
            "--out",
            str(header),
        ],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        if result.stdout:
            print(result.stdout, end="")
        if result.stderr:
            print(result.stderr, end="", file=sys.stderr)
        raise RuntimeError(f"failed to generate comparison header from {block_dir}")


WINDOW_DIR_RE = re.compile(r"w\d+$")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vec-dir", type=Path, default=DEFAULT_VEC_DIR)
    parser.add_argument(
        "--block-dir",
        type=Path,
        help=(
            "Block vector directory used to generate the comparison header. "
            "Defaults to the parent of --vec-dir when it is a wNNN directory."
        ),
    )
    parser.add_argument(
        "--header",
        type=Path,
        help=(
            "Optional pre-generated bare-metal header. If omitted, the header "
            "is generated into a temporary directory."
        ),
    )
    args = parser.parse_args()

    vec_dir = args.vec_dir.resolve()
    payload = via2_payload_pack.pack_payload(vec_dir)
    manifest = payload.manifest()

    if args.header is not None:
        header_arrays = parse_header_arrays(args.header.resolve())
    else:
        block_dir = (
            args.block_dir.resolve()
            if args.block_dir is not None
            else default_block_dir(vec_dir).resolve()
        )
        with tempfile.TemporaryDirectory(prefix="via2_payload_check_") as tmp:
            header = Path(tmp) / "via2_block_payload.h"
            generate_block_header(block_dir, header)
            header_arrays = parse_header_arrays(header)

    blob_by_name = {blob.name: blob.data for blob in payload.blobs}

    errors = 0
    errors += compare_words(
        "via2_config_words",
        payload.config_words[:64],
        header_arrays["via2_config_words"],  # type: ignore[arg-type]
    )

    for name, data in blob_by_name.items():
        if name == "config_words":
            continue
        expected = header_arrays.get(name)
        if not isinstance(expected, bytes):
            print(f"[FAIL] {name}: missing uint8_t array in header")
            errors += 1
            continue
        errors += compare_bytes(name, data, expected)

    for app_name, header_name in RESIDUAL_HEADER_NAMES.items():
        got = payload.residual_arrays.get(app_name, [])
        expected_raw = header_arrays.get(header_name)
        if isinstance(expected_raw, bytes):
            expected = list(expected_raw)
        elif isinstance(expected_raw, list):
            expected = expected_raw
        else:
            print(f"[FAIL] {header_name}: missing residual array in header")
            errors += 1
            continue
        errors += compare_words(header_name, got, expected)

    ids = manifest["ids"]
    shape = manifest["shape"]
    if errors:
        print(f"[FAIL] payload check found {errors} mismatch groups")
        return 1

    print(
        "[PASS] app payload matches generated header "
        f"for s{ids['stage']}_b{ids['block']}/w{ids['window']:03d} "
        f"(C={shape['c_dim']}, C_MLP={shape['c_mlp_dim']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
