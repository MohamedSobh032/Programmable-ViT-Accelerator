#!/usr/bin/env python3
"""Image preprocessing and patch embedding for ViA2 host/app runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_TRACE = Path("sw_simulation_final") / "quant_trace.json"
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
    npz_path = path.with_suffix(".npz")
    if not npz_path.exists():
        raise FileNotFoundError(
            f"NumPy weights not found at {npz_path}. "
            "Run convert_weights.py first to convert the .pth checkpoint."
        )
    return dict(np.load(str(npz_path), allow_pickle=False))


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
    use_accel: bool = True,
):
    if use_accel:
        try:
            import via2_accel_wrapper
            if via2_accel_wrapper.is_available():
                return via2_accel_wrapper.preprocess_image(path, img_size, mean_values, std_values)
        except ImportError:
            pass

    import numpy as np
    from PIL import Image

    image = Image.open(path).convert("RGB")
    image = center_crop(resize_shorter_edge(image, img_size), img_size)
    raw = np.frombuffer(image.tobytes(), dtype=np.uint8).reshape(img_size, img_size, 3)
    raw = raw.transpose(2, 0, 1).astype(np.float32) / 255.0
    mean = np.array(mean_values, dtype=np.float32).reshape(3, 1, 1)
    std = np.array(std_values, dtype=np.float32).reshape(3, 1, 1)
    return ((raw - mean) / std)[np.newaxis, ...]


def trace_input_tensor(trace_path: Path = DEFAULT_TRACE):
    """Load the original PyTorch input tensor (before PatchEmbed) from the trace."""
    payload = json.loads(trace_path.read_text())
    val = payload["input_image"]
    if hasattr(val, "numpy"):
        val = val.numpy()
    return np.array(val, dtype=np.float32)


def _quant_trace_source(trace_path: Path, slim_trace_path: Path | None = None) -> Path:
    if slim_trace_path is not None and slim_trace_path.exists():
        return slim_trace_path
    return trace_path


def stage0_quant_params(
    trace_path: Path = DEFAULT_TRACE,
    slim_trace_path: Path | None = None,
) -> tuple[float, int]:
    src = _quant_trace_source(trace_path, slim_trace_path)
    cache_key = str(src.resolve())
    cached = _stage0_quant_cache.get(cache_key)
    if cached is not None:
        return cached

    payload = json.loads(src.read_text())
    info = payload["trace"]["layers.0.blocks.0.norm1"]
    cached = (float(info["scale_in"]), int(info["zp_in"]))
    _stage0_quant_cache[cache_key] = cached
    return cached


_stage0_quant_cache: dict[str, tuple[float, int]] = {}
_patch_param_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _patch_params(
    state: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cache_key = id(state)
    cached = _patch_param_cache.get(cache_key)
    if cached is not None:
        return cached

    cached = (
        np.ascontiguousarray(state["patch_embed.proj.weight"], dtype=np.float32),
        np.ascontiguousarray(state["patch_embed.proj.bias"], dtype=np.float32),
        np.ascontiguousarray(state["patch_embed.norm.weight"], dtype=np.float32),
        np.ascontiguousarray(state["patch_embed.norm.bias"], dtype=np.float32),
    )
    _patch_param_cache[cache_key] = cached
    return cached


def patch_embed_activation(
    image_tensor,
    state: dict[str, np.ndarray],
    trace_path: Path = DEFAULT_TRACE,
    slim_trace_path: Path | None = None,
    use_accel: bool = True,
    patch_precision: str | None = None,
) -> bytes:
    weight, bias, norm_weight, norm_bias = _patch_params(state)
    scale, zero_point = stage0_quant_params(trace_path, slim_trace_path)
    precision = (patch_precision or "exact").lower()
    if precision != "exact":
        raise ValueError(f"Unsupported patch precision: {precision}; use exact")

    # Use C+NEON accelerator when available (~2x faster than numpy)
    # Note: may produce 1-2 off-by-1 vs golden due to ARM float rounding
    if use_accel:
        try:
            import via2_accel_wrapper
            if via2_accel_wrapper.is_available():
                return via2_accel_wrapper.patch_embed(
                    image_tensor, weight, bias, norm_weight, norm_bias,
                    scale, zero_point, PATCH_SIZE, EMBED_DIM,
                )
        except ImportError:
            pass

    # Fallback: numpy path (float32 matches golden exactly)
    B, C_in, H, W = image_tensor.shape
    H_out, W_out = H // PATCH_SIZE, W // PATCH_SIZE
    
    patches = image_tensor.reshape(B, C_in, H_out, PATCH_SIZE, W_out, PATCH_SIZE)
    patches = patches.transpose(0, 2, 4, 1, 3, 5)
    patches = patches.reshape(B, H_out * W_out, C_in * PATCH_SIZE * PATCH_SIZE)

    weight_2d = weight.reshape(EMBED_DIM, -1)
    x = patches @ weight_2d.T + bias

    # LayerNorm over embed_dim
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    x = (x - mean) / np.sqrt(var + 1e-5) * norm_weight + norm_bias

    # Quantize
    q = np.clip(np.round(x / scale) + zero_point, -128, 127).astype(np.int8)
    return q.view(np.uint8).tobytes()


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
        help="Use the saved quant_trace.json input image for reproducibility checks.",
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--trace", type=Path, default=DEFAULT_TRACE)
    parser.add_argument("--slim-trace", type=Path)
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
    state = load_checkpoint_state(args.checkpoint.resolve())
    activation = patch_embed_activation(
        image_tensor=image_tensor,
        state=state,
        trace_path=args.trace.resolve(),
        slim_trace_path=args.slim_trace.resolve() if args.slim_trace else None,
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
