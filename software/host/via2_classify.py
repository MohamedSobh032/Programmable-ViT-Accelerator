#!/usr/bin/env python3
"""Final Swin classifier head for ViA2 host/app runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_VECTOR_ROOT = Path("software_verifications") / "top" / "full_swin_vectors"
DEFAULT_CHECKPOINT = Path("sw_simulation_final") / "swin_cifar10_best.pth"
DEFAULT_LABELS = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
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


def read_activation(path: Path) -> bytes:
    if path.suffix.lower() == ".mem":
        return read_mem_bytes(path)
    return path.read_bytes()


def load_labels(path: Path | None) -> list[str]:
    if path is None:
        return list(DEFAULT_LABELS)
    labels = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return [label for label in labels if label]


def load_checkpoint_state(path: Path) -> dict[str, Any]:
    import numpy as np

    npz_path = path.with_suffix(".npz")
    if not npz_path.exists():
        raise FileNotFoundError(
            f"NumPy weights not found at {npz_path}. "
            f"Run convert_weights.py first to convert the .pth checkpoint."
        )
    return dict(np.load(str(npz_path), allow_pickle=False))


def final_block_manifest(vector_root: Path) -> dict[str, Any]:
    cache_key = str(vector_root.resolve())
    cached = _final_manifest_cache.get(cache_key)
    if cached is not None:
        return cached

    stages: set[int] = set()
    for path in vector_root.iterdir():
        if not path.is_dir():
            continue
        name = path.name
        if name.startswith("s") and "_b" in name:
            stage_text = name[1 : name.index("_b")]
            if stage_text.isdigit():
                stages.add(int(stage_text))
    if not stages:
        raise FileNotFoundError(f"No stage block directories found in {vector_root}")

    stage = max(stages)
    blocks: list[int] = []
    for path in vector_root.glob(f"s{stage}_b*"):
        suffix = path.name.split("_b", 1)[1]
        if suffix.isdigit():
            blocks.append(int(suffix))
    if not blocks:
        raise FileNotFoundError(f"No final-stage blocks found in {vector_root}")

    manifest_path = vector_root / f"s{stage}_b{max(blocks)}" / "block_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _final_manifest_cache[cache_key] = manifest
    return manifest


_final_manifest_cache: dict[str, dict[str, Any]] = {}
_classifier_param_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _classifier_params(
    state: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cache_key = id(state)
    cached = _classifier_param_cache.get(cache_key)
    if cached is not None:
        return cached

    cached = (
        np.ascontiguousarray(state["norm.weight"], dtype=np.float32),
        np.ascontiguousarray(state["norm.bias"], dtype=np.float32),
        np.ascontiguousarray(state["head.weight"], dtype=np.float32),
        np.ascontiguousarray(state["head.bias"], dtype=np.float32),
    )
    _classifier_param_cache[cache_key] = cached
    return cached


def classify_activation(
    activation: bytes,
    manifest: dict[str, Any],
    state: dict[str, np.ndarray],
    labels: list[str],
    topk: int,
) -> dict[str, Any]:
    import numpy as np
    height = int(manifest["h_dim"])
    width = int(manifest["w_dim"])
    c_dim = int(manifest["c_dim"])
    expected_bytes = height * width * c_dim
    if len(activation) != expected_bytes:
        raise ValueError(
            f"final activation has {len(activation)} bytes, expected {expected_bytes} "
            f"for {height}x{width}x{c_dim}"
        )

    scale = float(manifest["global_output_scale"])
    zero_point = int(manifest["global_output_zero_point"])
    
    raw = np.frombuffer(activation, dtype=np.uint8).astype(np.int16)
    raw[raw >= 128] -= 256
    x_q = raw.astype(np.float32).reshape(1, height * width, c_dim)
    x = (x_q - zero_point) * scale

    norm_weight, norm_bias, head_weight, head_bias = _classifier_params(state)

    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    x = (x - mean) / np.sqrt(var + 1e-5) * norm_weight + norm_bias

    pooled = x.transpose(0, 2, 1).mean(axis=-1)
    logits = (pooled @ head_weight.T + head_bias).ravel()

    e = np.exp(logits - logits.max())
    probs = e / e.sum()

    k = min(max(1, topk), logits.size)
    indices = np.argsort(probs)[::-1][:k]
    top = []
    for rank, idx in enumerate(indices.tolist(), start=1):
        prob = probs[idx]
        label = labels[idx] if idx < len(labels) else f"class_{idx}"
        top.append(
            {
                "rank": rank,
                "class_index": int(idx),
                "label": label,
                "probability": float(prob),
                "logit": float(logits[idx]),
            }
        )

    pred_idx = int(indices[0])
    return {
        "shape": [height, width, c_dim],
        "scale": scale,
        "zero_point": zero_point,
        "predicted_class": pred_idx,
        "predicted_label": labels[pred_idx] if pred_idx < len(labels) else f"class_{pred_idx}",
        "logits": [float(value) for value in logits.tolist()],
        "topk": top,
    }


def print_result(result: dict[str, Any]) -> None:
    print(
        "[via2_classify] predicted "
        f"{result['predicted_class']}:{result['predicted_label']}"
    )
    for item in result["topk"]:
        print(
            "[via2_classify] "
            f"top{item['rank']} class={item['class_index']} "
            f"label={item['label']} prob={item['probability']:.6f} "
            f"logit={item['logit']:.6f}"
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("activation", type=Path)
    parser.add_argument("--vector-root", type=Path, default=DEFAULT_VECTOR_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    labels = load_labels(args.labels)
    state = load_checkpoint_state(args.checkpoint.resolve())
    result = classify_activation(
        activation=read_activation(args.activation),
        manifest=final_block_manifest(args.vector_root.resolve()),
        state=state,
        labels=labels,
        topk=args.topk,
    )
    print_result(result)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"[via2_classify] wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
