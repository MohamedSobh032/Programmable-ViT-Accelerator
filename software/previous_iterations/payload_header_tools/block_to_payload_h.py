#!/usr/bin/env python3
"""Emit a C header for one full-Swin block worth of ViA2 windows."""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import mem_to_payload_h as payload_h


WINDOW_RE = re.compile(r"w(\d+)$")


def window_index(path: Path) -> int:
    match = WINDOW_RE.fullmatch(path.name)
    if not match:
        raise ValueError(f"Not a window directory name: {path}")
    return int(match.group(1))


def sorted_window_dirs(block_dir: Path) -> list[Path]:
    windows = [
        path
        for path in block_dir.iterdir()
        if path.is_dir() and WINDOW_RE.fullmatch(path.name)
    ]
    return sorted(windows, key=window_index)


def emit_u8_matrix(fh, name: str, rows: list[bytes], per_line: int = 16) -> None:
    if not rows:
        raise ValueError(f"{name}: no rows")
    row_len = len(rows[0])
    for idx, row in enumerate(rows):
        if len(row) != row_len:
            raise ValueError(f"{name}[{idx}]: got {len(row)} bytes, expected {row_len}")

    fh.write(
        f"static const uint8_t {name}[{len(rows)}][{row_len}] "
        "__attribute__((aligned(16))) = {\n"
    )
    for row in rows:
        fh.write("    {\n")
        for i in range(0, row_len, per_line):
            chunk = row[i : i + per_line]
            fh.write("        " + ",".join(f"0x{b:02x}" for b in chunk) + ",\n")
        fh.write("    },\n")
    fh.write("};\n\n")


def emit_u32_matrix(fh, name: str, rows: list[list[int]], per_line: int = 4) -> None:
    if not rows:
        raise ValueError(f"{name}: no rows")
    row_len = len(rows[0])
    for idx, row in enumerate(rows):
        if len(row) != row_len:
            raise ValueError(f"{name}[{idx}]: got {len(row)} words, expected {row_len}")

    fh.write(
        f"static const uint32_t {name}[{len(rows)}][{row_len}] "
        "__attribute__((aligned(16))) = {\n"
    )
    for row in rows:
        fh.write("    {\n")
        for i in range(0, row_len, per_line):
            chunk = row[i : i + per_line]
            fh.write(
                "        "
                + ",".join(f"0x{word & 0xFFFFFFFF:08x}U" for word in chunk)
                + ",\n"
            )
        fh.write("    },\n")
    fh.write("};\n\n")


def emit_block_macros(
    fh, full_swin: bool, window_count: int, act_bytes: int, out_bytes: int
) -> None:
    if full_swin:
        fh.write("#define VIA2_BLOCK_PAYLOAD_HAS_FULL_SWIN 1\n")
    fh.write(f"#define VIA2_BLOCK_PAYLOAD_WINDOW_COUNT {window_count}U\n")
    fh.write(f"#define VIA2_BLOCK_PAYLOAD_M_DIM {payload_h.M_DIM}U\n")
    fh.write(f"#define VIA2_BLOCK_PAYLOAD_C_DIM {payload_h.C_DIM}U\n")
    fh.write(f"#define VIA2_BLOCK_PAYLOAD_C_MLP_DIM {payload_h.C_MLP_DIM}U\n")
    fh.write(f"#define VIA2_BLOCK_PAYLOAD_NUM_HEADS {payload_h.NUM_HEADS}U\n")
    fh.write(f"#define VIA2_BLOCK_PAYLOAD_HEAD_DIM {payload_h.HEAD_DIM}U\n")
    fh.write(f"#define VIA2_BLOCK_PAYLOAD_SA_DIM {payload_h.SA_DIM}U\n")
    fh.write(f"#define VIA2_BLOCK_PAYLOAD_ACT_BYTES {act_bytes}U\n")
    fh.write(f"#define VIA2_BLOCK_PAYLOAD_OUT_BYTES {out_bytes}U\n\n")


def read_window_payload(window_dir: Path, shared_dir: Path) -> tuple[list[int], bytes, bytes]:
    cfg_words = payload_h.configure(str(window_dir), str(shared_dir))[:64]
    act = payload_h.pack_fmib(payload_h.read_mem_u8(str(window_dir / "fmib_x_col.mem")))
    expected = payload_h.read_mem_u8(str(window_dir / "expected_final.mem"))[
        : payload_h.M_DIM * payload_h.C_DIM
    ]
    return cfg_words, act, expected


def shared_payloads(shared_dir: Path, full_swin: bool) -> list[tuple[str, bytes]]:
    sp = lambda name: str(shared_dir / name)
    payloads = [
        (
            "w_q",
            payload_h.pack_weight(
                payload_h.read_mem_u8(sp("w_q.mem")),
                payload_h.C_DIM,
                payload_h.C_DIM,
            ),
        ),
        (
            "w_k",
            payload_h.pack_weight(
                payload_h.read_mem_u8(sp("w_k.mem")),
                payload_h.C_DIM,
                payload_h.C_DIM,
            ),
        ),
        (
            "w_v",
            payload_h.pack_weight(
                payload_h.read_mem_u8(sp("w_v.mem")),
                payload_h.C_DIM,
                payload_h.C_DIM,
            ),
        ),
        (
            "w_o",
            payload_h.pack_weight(
                payload_h.read_mem_u8(sp("w_o.mem")),
                payload_h.C_DIM,
                payload_h.C_DIM,
            ),
        ),
        (
            "w_m1",
            payload_h.pack_weight(
                payload_h.read_mem_u8(sp("w_m1.mem")),
                payload_h.C_DIM,
                payload_h.C_MLP_DIM,
            ),
        ),
        (
            "w_m2",
            payload_h.pack_weight(
                payload_h.read_mem_u8(sp("w_m2.mem")),
                payload_h.C_MLP_DIM,
                payload_h.C_DIM,
            ),
        ),
        (
            "ln1_chunks",
            payload_h.pack_ln(
                payload_h.read_mem_words_le(sp("ln1_params.mem"), payload_h.ln_param_bytes())
            ),
        ),
        (
            "ln2_chunks",
            payload_h.pack_ln(
                payload_h.read_mem_words_le(sp("ln2_params.mem"), payload_h.ln_param_bytes())
            ),
        ),
    ]

    if full_swin:
        payloads.extend(
            [
                ("b_q", payload_h.pack_bias32(payload_h.read_mem_u32(sp("b_q.mem")), payload_h.C_DIM)),
                ("b_k", payload_h.pack_bias32(payload_h.read_mem_u32(sp("b_k.mem")), payload_h.C_DIM)),
                ("b_v", payload_h.pack_bias32(payload_h.read_mem_u32(sp("b_v.mem")), payload_h.C_DIM)),
                ("b_o", payload_h.pack_bias32(payload_h.read_mem_u32(sp("b_o.mem")), payload_h.C_DIM)),
                (
                    "b_m1",
                    payload_h.pack_bias32(
                        payload_h.read_mem_u32(sp("b_m1.mem")),
                        payload_h.C_MLP_DIM,
                    ),
                ),
                ("b_m2", payload_h.pack_bias32(payload_h.read_mem_u32(sp("b_m2.mem")), payload_h.C_DIM)),
                ("b_rpb", payload_h.pack_rpb32(payload_h.read_mem_u32(sp("b_rpb.mem")))),
                (
                    "requant_blob",
                    payload_h.pack_requant(
                        payload_h.read_mem_u32(sp("requant_multiplier.mem")),
                        payload_h.read_mem_u32(sp("requant_shift.mem")),
                        payload_h.read_mem_u32(sp("requant_zero_point.mem")),
                        payload_h.read_mem_u32(sp("requant_use_dyadic.mem")),
                    ),
                ),
                ("gelu_lut", payload_h.read_mem_u8(sp("gelu_lut.mem"))),
            ]
        )
    else:
        payloads.extend(
            [
                ("b_q", payload_h.pack_bias8(payload_h.read_mem_u8(sp("b_q.mem")), payload_h.C_DIM)),
                ("b_k", payload_h.pack_bias8(payload_h.read_mem_u8(sp("b_k.mem")), payload_h.C_DIM)),
                ("b_v", payload_h.pack_bias8(payload_h.read_mem_u8(sp("b_v.mem")), payload_h.C_DIM)),
                (
                    "b_m1",
                    payload_h.pack_bias8(
                        payload_h.read_mem_u8(sp("b_m1.mem")),
                        payload_h.C_MLP_DIM,
                    ),
                ),
                ("b_m2", payload_h.pack_bias8(payload_h.read_mem_u8(sp("b_m2.mem")), payload_h.C_DIM)),
            ]
        )
    return payloads


def residual_arrays(shared_dir: Path, full_swin: bool) -> list[tuple[str, list[int], str]]:
    if not full_swin:
        return []

    sp = lambda name: str(shared_dir / name)
    return [
        ("residual_enable", payload_h.read_mem_u32(sp("residual_enable.mem")), "u32"),
        (
            "residual_a_multiplier",
            payload_h.read_mem_u32(sp("residual_a_multiplier.mem")),
            "u32",
        ),
        ("residual_a_shift", payload_h.read_mem_u32(sp("residual_a_shift.mem")), "u8"),
        (
            "residual_a_zero_point",
            payload_h.read_mem_u32(sp("residual_a_zero_point.mem")),
            "u8",
        ),
        (
            "residual_b_multiplier",
            payload_h.read_mem_u32(sp("residual_b_multiplier.mem")),
            "u32",
        ),
        ("residual_b_shift", payload_h.read_mem_u32(sp("residual_b_shift.mem")), "u8"),
        (
            "residual_b_zero_point",
            payload_h.read_mem_u32(sp("residual_b_zero_point.mem")),
            "u8",
        ),
        (
            "residual_out_zero_point",
            payload_h.read_mem_u32(sp("residual_out_zero_point.mem")),
            "u8",
        ),
    ]


def build_payload(block_dir: Path) -> tuple[Path, bool, list[list[int]], list[bytes], list[bytes]]:
    windows = sorted_window_dirs(block_dir)
    if not windows:
        raise FileNotFoundError(f"No wNNN directories found under {block_dir}")

    _, shared_dir_s, full_swin = payload_h.find_layout(str(windows[0]))
    shared_dir = Path(shared_dir_s)
    cfgs: list[list[int]] = []
    acts: list[bytes] = []
    expected: list[bytes] = []
    shape = None

    for idx, window_dir in enumerate(windows):
        if window_index(window_dir) != idx:
            raise ValueError(f"Expected contiguous {idx:03d}, found {window_dir.name}")
        _, this_shared_s, this_full_swin = payload_h.find_layout(str(window_dir))
        if Path(this_shared_s) != shared_dir:
            raise ValueError(f"{window_dir}: shared dir changed to {this_shared_s}")
        if this_full_swin != full_swin:
            raise ValueError(f"{window_dir}: full_swin changed")

        cfg, act, exp = read_window_payload(window_dir, shared_dir)
        this_shape = (
            payload_h.M_DIM,
            payload_h.C_DIM,
            payload_h.C_MLP_DIM,
            payload_h.NUM_HEADS,
            payload_h.HEAD_DIM,
            payload_h.SA_DIM,
        )
        if shape is None:
            shape = this_shape
        elif this_shape != shape:
            raise ValueError(f"{window_dir}: shape changed from {shape} to {this_shape}")
        cfgs.append(cfg)
        acts.append(act)
        expected.append(exp)

    return shared_dir, full_swin, cfgs, acts, expected


def emit_header(out: Path, block_dir: Path) -> None:
    shared_dir, full_swin, cfgs, acts, expected = build_payload(block_dir)
    shared = shared_payloads(shared_dir, full_swin)
    residual = residual_arrays(shared_dir, full_swin)

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="\n") as fh:
        fh.write("// Auto-generated by tools/block_to_payload_h.py - do not edit.\n")
        fh.write("#ifndef VIA2_BLOCK_PAYLOAD_H_\n#define VIA2_BLOCK_PAYLOAD_H_\n\n")
        fh.write("#include <stdint.h>\n\n")
        emit_block_macros(fh, full_swin, len(cfgs), len(acts[0]), len(expected[0]))
        emit_u32_matrix(fh, "via2_block_config_words", cfgs)
        emit_u8_matrix(fh, "fmib_x_col_windows", acts)
        emit_u8_matrix(fh, "expected_final_windows", expected)
        for name, data in shared:
            payload_h.emit_u8_array(fh, name, data)
        for name, values, kind in residual:
            if kind == "u32":
                payload_h.emit_u32_array(fh, name, values[:2])
            else:
                payload_h.emit_u8_array(fh, name, bytes(v & 0xFF for v in values[:2]))
        fh.write("#endif // VIA2_BLOCK_PAYLOAD_H_\n")

    total_window_bytes = sum(len(data) for data in acts) + sum(len(data) for data in expected)
    total_shared_bytes = sum(len(data) for _, data in shared)
    print(f"[block_to_payload_h] wrote {out}")
    print(f"  block_dir     : {block_dir}")
    print(f"  shared_dir    : {shared_dir}")
    print(f"  windows       : {len(cfgs)}")
    print(f"  full_swin     : {int(full_swin)}")
    print(f"  window bytes  : {total_window_bytes}")
    print(f"  shared bytes  : {total_shared_bytes}")


def print_summary(block_dir: Path) -> None:
    shared_dir, full_swin, cfgs, acts, expected = build_payload(block_dir)
    print(f"block_dir={block_dir}")
    print(f"shared_dir={shared_dir}")
    print(f"windows={len(cfgs)}")
    print(f"full_swin={int(full_swin)}")
    print(
        "shape="
        f"M{payload_h.M_DIM}_C{payload_h.C_DIM}_CMLP{payload_h.C_MLP_DIM}_"
        f"H{payload_h.NUM_HEADS}_HD{payload_h.HEAD_DIM}_SA{payload_h.SA_DIM}"
    )
    print(f"act_bytes={len(acts[0])}")
    print(f"out_bytes={len(expected[0])}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--block-dir", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    block_dir = args.block_dir.resolve()
    if args.dry_run:
        print_summary(block_dir)
        return 0
    if args.out is None:
        parser.error("--out is required unless --dry-run is used")
    emit_header(args.out.resolve(), block_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
