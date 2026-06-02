#!/usr/bin/env python3
"""Emit a C header for one full-Swin stage worth of ViA2 blocks/windows."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import block_to_payload_h as block_h
import mem_to_payload_h as payload_h


BLOCK_RE = re.compile(r"s(\d+)_b(\d+)$")


def prefixed(name_prefix: str, name: str) -> str:
    if name_prefix.startswith("via2_") and name.startswith("via2_"):
        return f"{name_prefix}_{name[len('via2_'):]}"
    return f"{name_prefix}_{name}" if name_prefix else name


def block_index(path: Path, stage: int) -> int:
    match = BLOCK_RE.fullmatch(path.name)
    if not match or int(match.group(1)) != stage:
        raise ValueError(f"Not a stage-{stage} block directory name: {path}")
    return int(match.group(2))


def sorted_block_dirs(vector_root: Path, stage: int) -> list[Path]:
    blocks = [
        path
        for path in vector_root.iterdir()
        if path.is_dir()
        and BLOCK_RE.fullmatch(path.name)
        and int(BLOCK_RE.fullmatch(path.name).group(1)) == stage
    ]
    return sorted(blocks, key=lambda path: block_index(path, stage))


def emit_u8_3d(fh, name: str, values: list[list[bytes]], per_line: int = 16) -> None:
    if not values or not values[0]:
        raise ValueError(f"{name}: no data")
    block_count = len(values)
    row_count = len(values[0])
    row_len = len(values[0][0])
    for b_idx, block in enumerate(values):
        if len(block) != row_count:
            raise ValueError(f"{name}[{b_idx}]: inconsistent row count")
        for r_idx, row in enumerate(block):
            if len(row) != row_len:
                raise ValueError(
                    f"{name}[{b_idx}][{r_idx}]: got {len(row)}, expected {row_len}"
                )

    fh.write(
        f"static const uint8_t {name}[{block_count}][{row_count}][{row_len}] "
        "__attribute__((aligned(16))) = {\n"
    )
    for block in values:
        fh.write("    {\n")
        for row in block:
            fh.write("        {\n")
            for i in range(0, row_len, per_line):
                chunk = row[i : i + per_line]
                fh.write(
                    "            "
                    + ",".join(f"0x{byte:02x}" for byte in chunk)
                    + ",\n"
                )
            fh.write("        },\n")
        fh.write("    },\n")
    fh.write("};\n\n")


def emit_u32_3d(
    fh, name: str, values: list[list[list[int]]], per_line: int = 4
) -> None:
    if not values or not values[0]:
        raise ValueError(f"{name}: no data")
    block_count = len(values)
    row_count = len(values[0])
    row_len = len(values[0][0])
    for b_idx, block in enumerate(values):
        if len(block) != row_count:
            raise ValueError(f"{name}[{b_idx}]: inconsistent row count")
        for r_idx, row in enumerate(block):
            if len(row) != row_len:
                raise ValueError(
                    f"{name}[{b_idx}][{r_idx}]: got {len(row)}, expected {row_len}"
                )

    fh.write(
        f"static const uint32_t {name}[{block_count}][{row_count}][{row_len}] "
        "__attribute__((aligned(16))) = {\n"
    )
    for block in values:
        fh.write("    {\n")
        for row in block:
            fh.write("        {\n")
            for i in range(0, row_len, per_line):
                chunk = row[i : i + per_line]
                fh.write(
                    "            "
                    + ",".join(f"0x{word & 0xFFFFFFFF:08x}U" for word in chunk)
                    + ",\n"
                )
            fh.write("        },\n")
        fh.write("    },\n")
    fh.write("};\n\n")


def emit_stage_macros(
    fh,
    macro_prefix: str,
    stage: int,
    block_count: int,
    window_count: int,
    full_swin: bool,
    h_dim: int,
    w_dim: int,
    act_bytes: int,
    out_bytes: int,
    global_bytes: int,
) -> None:
    if full_swin:
        fh.write(f"#define {macro_prefix}_HAS_FULL_SWIN 1\n")
    fh.write(f"#define {macro_prefix}_STAGE {stage}U\n")
    fh.write(f"#define {macro_prefix}_BLOCK_COUNT {block_count}U\n")
    fh.write(f"#define {macro_prefix}_WINDOW_COUNT {window_count}U\n")
    fh.write(f"#define {macro_prefix}_H_DIM {h_dim}U\n")
    fh.write(f"#define {macro_prefix}_W_DIM {w_dim}U\n")
    fh.write(f"#define {macro_prefix}_M_DIM {payload_h.M_DIM}U\n")
    fh.write(f"#define {macro_prefix}_C_DIM {payload_h.C_DIM}U\n")
    fh.write(f"#define {macro_prefix}_C_MLP_DIM {payload_h.C_MLP_DIM}U\n")
    fh.write(f"#define {macro_prefix}_NUM_HEADS {payload_h.NUM_HEADS}U\n")
    fh.write(f"#define {macro_prefix}_HEAD_DIM {payload_h.HEAD_DIM}U\n")
    fh.write(f"#define {macro_prefix}_SA_DIM {payload_h.SA_DIM}U\n")
    fh.write(f"#define {macro_prefix}_ACT_BYTES {act_bytes}U\n")
    fh.write(f"#define {macro_prefix}_OUT_BYTES {out_bytes}U\n")
    fh.write(f"#define {macro_prefix}_GLOBAL_BYTES {global_bytes}U\n\n")


def emit_shared_blocks(
    fh,
    shared_by_block: list[dict[str, bytes]],
    name_prefix: str = "",
    per_line: int = 16,
) -> None:
    names = list(shared_by_block[0].keys())
    for name in names:
        array_name = prefixed(name_prefix, f"{name}_blocks")
        rows = [block[name] for block in shared_by_block]
        row_len = len(rows[0])
        for idx, row in enumerate(rows):
            if len(row) != row_len:
                raise ValueError(
                    f"{name}[{idx}]: got {len(row)} bytes, expected {row_len}"
                )
        fh.write(
            f"static const uint8_t {array_name}[{len(rows)}][{row_len}] "
            "__attribute__((aligned(16))) = {\n"
        )
        for row in rows:
            fh.write("    {\n")
            for i in range(0, row_len, per_line):
                chunk = row[i : i + per_line]
                fh.write(
                    "        "
                    + ",".join(f"0x{byte:02x}" for byte in chunk)
                    + ",\n"
                )
            fh.write("    },\n")
        fh.write("};\n\n")


def emit_residual_blocks(
    fh,
    residual_by_block: list[dict[str, tuple[list[int], str]]],
    name_prefix: str = "",
) -> None:
    names = list(residual_by_block[0].keys())
    for name in names:
        array_name = prefixed(name_prefix, f"{name}_blocks")
        kind = residual_by_block[0][name][1]
        rows = [block[name][0][:2] for block in residual_by_block]
        if kind == "u32":
            block_h.emit_u32_matrix(fh, array_name, rows)
        else:
            block_h.emit_u8_matrix(
                fh,
                array_name,
                [bytes(word & 0xFF for word in row) for row in rows],
            )


def build_stage(
    vector_root: Path, stage: int
) -> tuple[
    list[Path],
    bool,
    int,
    int,
    list[list[list[int]]],
    list[list[bytes]],
    list[list[bytes]],
    list[dict[str, bytes]],
    list[dict[str, tuple[list[int], str]]],
    list[int],
    list[bytes],
    list[bytes],
]:
    blocks = sorted_block_dirs(vector_root, stage)
    if not blocks:
        raise FileNotFoundError(f"No s{stage}_b* directories found under {vector_root}")

    cfgs_by_block: list[list[list[int]]] = []
    acts_by_block: list[list[bytes]] = []
    expected_by_block: list[list[bytes]] = []
    shared_by_block: list[dict[str, bytes]] = []
    residual_by_block: list[dict[str, tuple[list[int], str]]] = []
    shifts_by_block: list[int] = []
    global_input_by_block: list[bytes] = []
    expected_global_by_block: list[bytes] = []
    full_swin_ref = None
    shape_ref = None
    window_count_ref = None
    h_dim_ref = None
    w_dim_ref = None
    global_bytes_ref = None

    for idx, block_dir in enumerate(blocks):
        if block_index(block_dir, stage) != idx:
            raise ValueError(f"Expected contiguous block {idx}, found {block_dir.name}")

        manifest = json.loads((block_dir / "block_manifest.json").read_text())
        shared_dir, full_swin, cfgs, acts, expected = block_h.build_payload(block_dir)
        h_dim = int(manifest["h_dim"])
        w_dim = int(manifest["w_dim"])
        c_dim = int(manifest["c_dim"])
        shift = int(manifest["shift_size"])
        global_bytes = h_dim * w_dim * c_dim
        global_input = payload_h.read_mem_u8(str(block_dir / "global_input.mem"))
        expected_global = payload_h.read_mem_u8(str(block_dir / "expected_global.mem"))
        if len(global_input) != global_bytes:
            raise ValueError(
                f"{block_dir}: global_input.mem got {len(global_input)} bytes, "
                f"expected {global_bytes}"
            )
        if len(expected_global) != global_bytes:
            raise ValueError(
                f"{block_dir}: expected_global.mem got {len(expected_global)} bytes, "
                f"expected {global_bytes}"
            )

        shape = (
            payload_h.M_DIM,
            payload_h.C_DIM,
            payload_h.C_MLP_DIM,
            payload_h.NUM_HEADS,
            payload_h.HEAD_DIM,
            payload_h.SA_DIM,
        )
        if full_swin_ref is None:
            full_swin_ref = full_swin
            shape_ref = shape
            window_count_ref = len(cfgs)
            h_dim_ref = h_dim
            w_dim_ref = w_dim
            global_bytes_ref = global_bytes
        elif full_swin_ref != full_swin or shape_ref != shape:
            raise ValueError(f"{block_dir}: stage block shape/full_swin mismatch")
        elif window_count_ref != len(cfgs):
            raise ValueError(f"{block_dir}: window count changed")
        elif h_dim_ref != h_dim or w_dim_ref != w_dim or global_bytes_ref != global_bytes:
            raise ValueError(f"{block_dir}: global tensor shape changed")

        shared = dict(block_h.shared_payloads(shared_dir, full_swin))
        residual = {
            name: (values, kind)
            for name, values, kind in block_h.residual_arrays(shared_dir, full_swin)
        }

        cfgs_by_block.append(cfgs)
        acts_by_block.append(acts)
        expected_by_block.append(expected)
        shared_by_block.append(shared)
        residual_by_block.append(residual)
        shifts_by_block.append(shift)
        global_input_by_block.append(global_input)
        expected_global_by_block.append(expected_global)

    return (
        blocks,
        bool(full_swin_ref),
        int(h_dim_ref),
        int(w_dim_ref),
        cfgs_by_block,
        acts_by_block,
        expected_by_block,
        shared_by_block,
        residual_by_block,
        shifts_by_block,
        global_input_by_block,
        expected_global_by_block,
    )


def emit_header(
    out: Path,
    vector_root: Path,
    stage: int,
    name_prefix: str = "",
    macro_prefix: str = "VIA2_STAGE_PAYLOAD",
) -> None:
    (
        blocks,
        full_swin,
        h_dim,
        w_dim,
        cfgs_by_block,
        acts_by_block,
        expected_by_block,
        shared_by_block,
        residual_by_block,
        shifts_by_block,
        global_input_by_block,
        expected_global_by_block,
    ) = build_stage(vector_root, stage)

    out.parent.mkdir(parents=True, exist_ok=True)
    guard = f"{macro_prefix}_H_"
    with out.open("w", newline="\n") as fh:
        fh.write("// Auto-generated by tools/stage_to_payload_h.py - do not edit.\n")
        fh.write(f"#ifndef {guard}\n#define {guard}\n\n")
        fh.write("#include <stdint.h>\n\n")
        emit_stage_macros(
            fh,
            macro_prefix,
            stage,
            len(blocks),
            len(cfgs_by_block[0]),
            full_swin,
            h_dim,
            w_dim,
            len(acts_by_block[0][0]),
            len(expected_by_block[0][0]),
            len(global_input_by_block[0]),
        )
        payload_h.emit_u32_array(
            fh, prefixed(name_prefix, "via2_stage_block_shift"), shifts_by_block
        )
        block_h.emit_u8_matrix(
            fh, prefixed(name_prefix, "via2_stage_global_input"), global_input_by_block
        )
        block_h.emit_u8_matrix(
            fh,
            prefixed(name_prefix, "via2_stage_expected_global"),
            expected_global_by_block,
        )
        emit_u32_3d(fh, prefixed(name_prefix, "via2_stage_config_words"), cfgs_by_block)
        emit_u8_3d(fh, prefixed(name_prefix, "fmib_x_col_stage"), acts_by_block)
        emit_u8_3d(fh, prefixed(name_prefix, "expected_final_stage"), expected_by_block)
        emit_shared_blocks(fh, shared_by_block, name_prefix)
        emit_residual_blocks(fh, residual_by_block, name_prefix)
        fh.write(f"#endif // {guard}\n")

    print(f"[stage_to_payload_h] wrote {out}")
    print(f"  vector_root   : {vector_root}")
    print(f"  stage         : {stage}")
    print(f"  blocks        : {len(blocks)}")
    print(f"  windows/block : {len(cfgs_by_block[0])}")
    print(f"  full_swin     : {int(full_swin)}")
    print(f"  global shape  : {h_dim}x{w_dim}x{payload_h.C_DIM}")
    print(f"  shifts        : {shifts_by_block}")
    print(f"  act bytes     : {len(acts_by_block[0][0])}")
    print(f"  out bytes     : {len(expected_by_block[0][0])}")
    print(f"  global bytes  : {len(global_input_by_block[0])}")


def print_summary(vector_root: Path, stage: int) -> None:
    (
        blocks,
        full_swin,
        h_dim,
        w_dim,
        cfgs,
        acts,
        expected,
        _,
        _,
        shifts,
        global_inputs,
        _,
    ) = build_stage(vector_root, stage)
    print(f"vector_root={vector_root}")
    print(f"stage={stage}")
    print(f"blocks={len(blocks)}")
    print(f"windows_per_block={len(cfgs[0])}")
    print(f"full_swin={int(full_swin)}")
    print(f"global_shape={h_dim}x{w_dim}x{payload_h.C_DIM}")
    print(f"shifts={','.join(str(shift) for shift in shifts)}")
    print(
        "shape="
        f"M{payload_h.M_DIM}_C{payload_h.C_DIM}_CMLP{payload_h.C_MLP_DIM}_"
        f"H{payload_h.NUM_HEADS}_HD{payload_h.HEAD_DIM}_SA{payload_h.SA_DIM}"
    )
    print(f"act_bytes={len(acts[0][0])}")
    print(f"out_bytes={len(expected[0][0])}")
    print(f"global_bytes={len(global_inputs[0])}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vector-root", required=True, type=Path)
    parser.add_argument("--stage", required=True, type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--name-prefix", default="")
    parser.add_argument("--macro-prefix", default="VIA2_STAGE_PAYLOAD")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    vector_root = args.vector_root.resolve()
    if args.dry_run:
        print_summary(vector_root, args.stage)
        return 0
    if args.out is None:
        parser.error("--out is required unless --dry-run is used")
    emit_header(
        args.out.resolve(),
        vector_root,
        args.stage,
        name_prefix=args.name_prefix,
        macro_prefix=args.macro_prefix,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
