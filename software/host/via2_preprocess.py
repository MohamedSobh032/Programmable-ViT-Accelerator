#!/usr/bin/env python3
"""Image preprocessing and patch embedding for ViA2 host/app runs."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any


DEFAULT_TRACE = Path("sw_simulation_final") / "quant_trace.pkl"
DEFAULT_CHECKPOINT = Path("sw_simulation_final") / "swin_cifar10_best.pth"
DEFAULT_VECTOR_ROOT = Path("software_verifications") / "top" / "full_swin_vectors"
DEFAULT_MEAN = (0.4914, 0.4822, 0.4465)
DEFAULT_STD = (0.2470, 0.2435, 0.2616)
IMG_SIZE = 224
PATCH_SIZE = 4
EMBED_DIM = 96


def clean_line(line: str) -> str:
    return line.strip().split("//")[0].strip()


def read_mem_bytes(path: Path) -> bytes:
    out = bytearray()
    for line in path.read_text().splitlines():
        line = clean_line(line)
        if line:
            out.append(int(line, 16) & 0xFF)
    return bytes(out)


def write_mem_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{byte:02x}\n" for byte in data), encoding="utf-8")


def load_checkpoint_state(path: Path) -> dict[str, Any]:
    import torch

    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict):
        if "model" in obj and isinstance(obj["model"], dict):
            return obj["model"]
        if "state_dict" in obj and isinstance(obj["state_dict"], dict):
            return obj["state_dict"]
    return obj


def resize_shorter_edge(image, size: int):
    from PIL import Image

    width, height = image.size
    if width == size and height == size:
        return image
    if width < height:
        new_width = size
        new_height = round(height * size / width)
    else:
        new_height = size
        new_width = round(width * size / height)
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    return image.resize((new_width, new_height), resampling)


def center_crop(image, size: int):
    width, height = image.size
    left = max((width - size) // 2, 0)
    top = max((height - size) // 2, 0)
    return image.crop((left, top, left + size, top + size))


def image_to_tensor(
    path: Path,
    img_size: int = IMG_SIZE,
    mean_values: tuple[float, float, float] = DEFAULT_MEAN,
    std_values: tuple[float, float, float] = DEFAULT_STD,
):
    import torch
    from PIL import Image

    image = Image.open(path).convert("RGB")
    image = center_crop(resize_shorter_edge(image, img_size), img_size)
    raw = torch.tensor(list(image.tobytes()), dtype=torch.uint8)
    raw = raw.view(img_size, img_size, 3).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(mean_values, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(std_values, dtype=torch.float32).view(3, 1, 1)
    return ((raw - mean) / std).unsqueeze(0)


def trace_input_tensor(trace_path: Path = DEFAULT_TRACE):
    payload = pickle.loads(trace_path.read_bytes())
    return payload["input_image"].float()


def stage0_quant_params(trace_path: Path = DEFAULT_TRACE) -> tuple[float, int]:
    payload = pickle.loads(trace_path.read_bytes())
    info = payload["trace"]["layers.0.blocks.0.norm1"]
    return float(info["scale_in"]), int(info["zp_in"])


def patch_embed_activation(
    image_tensor,
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    trace_path: Path = DEFAULT_TRACE,
) -> bytes:
    import torch
    import torch.nn.functional as F

    state = load_checkpoint_state(checkpoint_path)
    x = F.conv2d(
        image_tensor.float(),
        state["patch_embed.proj.weight"].float(),
        state["patch_embed.proj.bias"].float(),
        stride=PATCH_SIZE,
    )
    x = x.flatten(2).transpose(1, 2)
    x = F.layer_norm(
        x,
        (EMBED_DIM,),
        state["patch_embed.norm.weight"].float(),
        state["patch_embed.norm.bias"].float(),
    )

    scale, zero_point = stage0_quant_params(trace_path)
    q = (torch.round(x / scale) + zero_point).clamp(-128, 127).to(torch.int8)
    return bytes((int(value) & 0xFF) for value in q.reshape(-1).tolist())


def compare_bytes(got: bytes, expected: bytes, max_print: int = 8) -> int:
    mismatches = 0
    for idx, (g, e) in enumerate(zip(got, expected)):
        if g != e:
            if mismatches < max_print:
                gs = g if g < 128 else g - 256
                es = e if e < 128 else e - 256
                print(f"[via2_preprocess] mismatch idx={idx} got={gs} exp={es}")
            mismatches += 1
    mismatches += abs(len(got) - len(expected))
    return mismatches


def main() -> int:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="Input image file.")
    source.add_argument(
        "--trace-input",
        action="store_true",
        help="Use the saved quant_trace.pkl input image for reproducibility checks.",
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--trace", type=Path, default=DEFAULT_TRACE)
    parser.add_argument("--vector-root", type=Path, default=DEFAULT_VECTOR_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--output-mem",
        type=Path,
        help="Optional byte-per-line .mem output for inspection.",
    )
    parser.add_argument(
        "--check-vector",
        action="store_true",
        help="Compare against s0_b0/global_input.mem.",
    )
    parser.add_argument(
        "--max-mismatches",
        type=int,
        default=0,
        help="Allowed mismatches when --check-vector is used.",
    )
    args = parser.parse_args()

    image_tensor = (
        trace_input_tensor(args.trace.resolve())
        if args.trace_input
        else image_to_tensor(args.image.resolve())
    )
    activation = patch_embed_activation(
        image_tensor=image_tensor,
        checkpoint_path=args.checkpoint.resolve(),
        trace_path=args.trace.resolve(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(activation)
    print(f"[via2_preprocess] wrote {args.output} ({len(activation)} bytes)")

    if args.output_mem is not None:
        write_mem_bytes(args.output_mem, activation)
        print(f"[via2_preprocess] wrote {args.output_mem}")

    if args.check_vector:
        expected = read_mem_bytes(
            args.vector_root.resolve() / "s0_b0" / "global_input.mem"
        )
        mismatches = compare_bytes(activation, expected)
        status = "PASS" if mismatches <= args.max_mismatches else "FAIL"
        print(
            f"[via2_preprocess] vector check {status}: "
            f"mismatches={mismatches} allowed={args.max_mismatches}"
        )
        if mismatches > args.max_mismatches:
            return 1

    metadata = {
        "shape": [56, 56, EMBED_DIM],
        "bytes": len(activation),
        "source": "trace" if args.trace_input else str(args.image),
    }
    print("[via2_preprocess] " + json.dumps(metadata))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
