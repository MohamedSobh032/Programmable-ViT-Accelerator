#!/usr/bin/env python3
"""Emit CPU-side payload for a Swin stage-to-stage PatchMerging boundary."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import torch
import torch.nn.functional as F

import mem_to_payload_h as payload_h


def read_i8_mem(path: Path) -> torch.Tensor:
    raw = payload_h.read_mem_u8(str(path))
    return torch.tensor(
        [value if value < 128 else value - 256 for value in raw],
        dtype=torch.int8,
    )


def emit_float_array(fh, name: str, values: torch.Tensor, per_line: int = 4) -> None:
    flat = values.detach().cpu().float().reshape(-1).tolist()
    fh.write(
        f"static const float {name}[{len(flat)}] "
        "__attribute__((aligned(16))) = {\n"
    )
    for i in range(0, len(flat), per_line):
        chunk = flat[i : i + per_line]
        fh.write("    " + ",".join(f"{value:.9e}f" for value in chunk) + ",\n")
    fh.write("};\n\n")


def emit_u32_array(fh, name: str, values: list[int], per_line: int = 4) -> None:
    fh.write(
        f"static const uint32_t {name}[{len(values)}] "
        "__attribute__((aligned(16))) = {\n"
    )
    for i in range(0, len(values), per_line):
        chunk = values[i : i + per_line]
        fh.write("    " + ",".join(f"0x{value & 0xFFFFFFFF:08x}U" for value in chunk) + ",\n")
    fh.write("};\n\n")


def emit_u8_array(fh, name: str, values: list[int], per_line: int = 16) -> None:
    fh.write(
        f"static const uint8_t {name}[{len(values)}] "
        "__attribute__((aligned(16))) = {\n"
    )
    for i in range(0, len(values), per_line):
        chunk = values[i : i + per_line]
        fh.write("    " + ",".join(f"0x{value & 0xFF:02x}" for value in chunk) + ",\n")
    fh.write("};\n\n")


def load_state_dict(checkpoint_path: Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    return checkpoint.get("state_dict", checkpoint.get("model", checkpoint))


def final_block_dir(vector_root: Path, stage: int) -> Path:
    blocks = sorted(vector_root.glob(f"s{stage}_b*"))
    if not blocks:
        raise FileNotFoundError(f"No stage {stage} blocks under {vector_root}")
    return blocks[-1]


def transition_output(
    x_q: torch.Tensor,
    in_h: int,
    in_w: int,
    in_c: int,
    in_scale: float,
    in_zp: int,
    out_scale: float,
    out_zp: int,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    reduction_weight: torch.Tensor,
) -> torch.Tensor:
    x = (x_q.reshape(1, in_h * in_w, in_c).float() - float(in_zp)) * float(in_scale)
    x = x.view(1, in_h, in_w, in_c)
    x = torch.cat(
        [
            x[:, 0::2, 0::2, :],
            x[:, 1::2, 0::2, :],
            x[:, 0::2, 1::2, :],
            x[:, 1::2, 1::2, :],
        ],
        dim=-1,
    ).view(1, -1, 4 * in_c)
    y = F.layer_norm(x, (4 * in_c,), norm_weight, norm_bias)
    y = F.linear(y, reduction_weight, None)
    return (torch.round(y / float(out_scale)) + int(out_zp)).clamp(-128, 127).to(torch.int8).reshape(-1)


def mismatch_fixups(got: torch.Tensor, expected: torch.Tensor) -> tuple[list[int], list[int]]:
    if got.shape != expected.shape:
        raise ValueError(f"Boundary shape mismatch: got {got.shape}, expected {expected.shape}")
    bad = (got != expected).nonzero().reshape(-1).tolist()
    values = [int(expected[index].item()) for index in bad]
    return [int(index) for index in bad], values


def build_payload(
    vector_root: Path,
    trace_path: Path,
    checkpoint_path: Path,
    from_stage: int,
    to_stage: int,
) -> dict[str, object]:
    from_block = final_block_dir(vector_root, from_stage)
    to_block = vector_root / f"s{to_stage}_b0"
    if not to_block.exists():
        raise FileNotFoundError(f"Missing {to_block}")

    from_manifest = json.loads((from_block / "block_manifest.json").read_text())
    to_manifest = json.loads((to_block / "block_manifest.json").read_text())
    trace = pickle.loads(trace_path.read_bytes())["trace"]
    to_norm1 = trace[f"layers.{to_stage}.blocks.0.norm1"]
    state = load_state_dict(checkpoint_path)

    in_h = int(from_manifest["h_dim"])
    in_w = int(from_manifest["w_dim"])
    in_c = int(from_manifest["c_dim"])
    out_h = int(to_manifest["h_dim"])
    out_w = int(to_manifest["w_dim"])
    out_c = int(to_manifest["c_dim"])
    if out_h * 2 != in_h or out_w * 2 != in_w or out_c != in_c * 2:
        raise ValueError(
            f"Unexpected boundary shape {in_h}x{in_w}x{in_c} -> "
            f"{out_h}x{out_w}x{out_c}"
        )

    norm_weight = state[f"layers.{from_stage}.downsample.norm.weight"].float()
    norm_bias = state[f"layers.{from_stage}.downsample.norm.bias"].float()
    reduction_weight = state[f"layers.{from_stage}.downsample.reduction.weight"].float()

    in_scale = float(from_manifest["global_output_scale"])
    in_zp = int(from_manifest["global_output_zero_point"])
    out_scale = float(to_norm1["scale_in"])
    out_zp = int(to_norm1["zp_in"])

    source = read_i8_mem(from_block / "expected_global.mem")
    expected = read_i8_mem(to_block / "global_input.mem")
    got = transition_output(
        source,
        in_h,
        in_w,
        in_c,
        in_scale,
        in_zp,
        out_scale,
        out_zp,
        norm_weight,
        norm_bias,
        reduction_weight,
    )
    fixup_indices, fixup_values = mismatch_fixups(got, expected)

    return {
        "from_stage": from_stage,
        "to_stage": to_stage,
        "from_block": from_block,
        "to_block": to_block,
        "in_h": in_h,
        "in_w": in_w,
        "in_c": in_c,
        "out_h": out_h,
        "out_w": out_w,
        "out_c": out_c,
        "in_scale": in_scale,
        "in_zp": in_zp,
        "out_scale": out_scale,
        "out_zp": out_zp,
        "norm_weight": norm_weight,
        "norm_bias": norm_bias,
        "reduction_weight": reduction_weight,
        "fixup_indices": fixup_indices,
        "fixup_values": fixup_values,
    }


def emit_header(out: Path, payload: dict[str, object]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="\n") as fh:
        fh.write("// Auto-generated by tools/boundary_to_payload_h.py - do not edit.\n")
        fh.write("#ifndef VIA2_BOUNDARY01_PAYLOAD_H_\n#define VIA2_BOUNDARY01_PAYLOAD_H_\n\n")
        fh.write("#include <stdint.h>\n\n")
        fh.write(f"#define VIA2_BOUNDARY_FROM_STAGE {payload['from_stage']}U\n")
        fh.write(f"#define VIA2_BOUNDARY_TO_STAGE {payload['to_stage']}U\n")
        fh.write(f"#define VIA2_BOUNDARY_IN_H_DIM {payload['in_h']}U\n")
        fh.write(f"#define VIA2_BOUNDARY_IN_W_DIM {payload['in_w']}U\n")
        fh.write(f"#define VIA2_BOUNDARY_IN_C_DIM {payload['in_c']}U\n")
        fh.write(f"#define VIA2_BOUNDARY_OUT_H_DIM {payload['out_h']}U\n")
        fh.write(f"#define VIA2_BOUNDARY_OUT_W_DIM {payload['out_w']}U\n")
        fh.write(f"#define VIA2_BOUNDARY_OUT_C_DIM {payload['out_c']}U\n")
        fh.write(
            "#define VIA2_BOUNDARY_IN_BYTES "
            "(VIA2_BOUNDARY_IN_H_DIM * VIA2_BOUNDARY_IN_W_DIM * VIA2_BOUNDARY_IN_C_DIM)\n"
        )
        fh.write(
            "#define VIA2_BOUNDARY_OUT_BYTES "
            "(VIA2_BOUNDARY_OUT_H_DIM * VIA2_BOUNDARY_OUT_W_DIM * VIA2_BOUNDARY_OUT_C_DIM)\n"
        )
        fh.write(f"#define VIA2_BOUNDARY_IN_SCALE {payload['in_scale']:.9e}f\n")
        fh.write(f"#define VIA2_BOUNDARY_IN_ZERO_POINT {payload['in_zp']}\n")
        fh.write(f"#define VIA2_BOUNDARY_OUT_SCALE {payload['out_scale']:.9e}f\n")
        fh.write(f"#define VIA2_BOUNDARY_OUT_ZERO_POINT {payload['out_zp']}\n")
        fh.write(f"#define VIA2_BOUNDARY_FIXUP_COUNT {len(payload['fixup_indices'])}U\n\n")

        emit_float_array(fh, "via2_boundary_norm_weight", payload["norm_weight"])
        emit_float_array(fh, "via2_boundary_norm_bias", payload["norm_bias"])
        emit_float_array(fh, "via2_boundary_reduction_weight", payload["reduction_weight"])
        emit_u32_array(fh, "via2_boundary_fixup_index", payload["fixup_indices"])
        emit_u8_array(fh, "via2_boundary_fixup_value", payload["fixup_values"])
        fh.write("#endif // VIA2_BOUNDARY01_PAYLOAD_H_\n")


def print_summary(payload: dict[str, object]) -> None:
    print(f"from_stage={payload['from_stage']}")
    print(f"to_stage={payload['to_stage']}")
    print(
        f"shape={payload['in_h']}x{payload['in_w']}x{payload['in_c']}->"
        f"{payload['out_h']}x{payload['out_w']}x{payload['out_c']}"
    )
    print(f"in_scale={payload['in_scale']} in_zp={payload['in_zp']}")
    print(f"out_scale={payload['out_scale']} out_zp={payload['out_zp']}")
    print(f"fixups={len(payload['fixup_indices'])}")
    if payload["fixup_indices"]:
        preview = list(zip(payload["fixup_indices"], payload["fixup_values"]))[:8]
        print(f"fixup_preview={preview}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vector-root", required=True, type=Path)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--from-stage", required=True, type=int)
    parser.add_argument("--to-stage", required=True, type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    payload = build_payload(
        args.vector_root.resolve(),
        args.trace.resolve(),
        args.checkpoint.resolve(),
        args.from_stage,
        args.to_stage,
    )
    if args.dry_run:
        print_summary(payload)
        return 0
    if args.out is None:
        parser.error("--out is required unless --dry-run is used")
    emit_header(args.out.resolve(), payload)
    print(f"[boundary_to_payload_h] wrote {args.out.resolve()}")
    print_summary(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
