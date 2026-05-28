#!/usr/bin/env python3
"""Final Swin classifier head for ViA2 host/app runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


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
    import torch

    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict):
        if "model" in obj and isinstance(obj["model"], dict):
            return obj["model"]
        if "state_dict" in obj and isinstance(obj["state_dict"], dict):
            return obj["state_dict"]
    return obj


def final_block_manifest(vector_root: Path) -> dict[str, Any]:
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
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def classify_activation(
    activation: bytes,
    manifest: dict[str, Any],
    checkpoint_path: Path,
    labels: list[str],
    topk: int,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    state = load_checkpoint_state(checkpoint_path)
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
    signed = [value if value < 128 else value - 256 for value in activation]
    x_q = torch.tensor(signed, dtype=torch.float32).view(1, height * width, c_dim)
    x = (x_q - zero_point) * scale

    norm_weight = state["norm.weight"].float()
    norm_bias = state["norm.bias"].float()
    head_weight = state["head.weight"].float()
    head_bias = state["head.bias"].float()

    x = F.layer_norm(x, (c_dim,), norm_weight, norm_bias)
    pooled = x.transpose(1, 2).mean(dim=-1)
    logits = F.linear(pooled, head_weight, head_bias).reshape(-1)
    probs = F.softmax(logits, dim=0)

    k = min(max(1, topk), logits.numel())
    values, indices = torch.topk(probs, k=k)
    top = []
    for rank, (prob, idx) in enumerate(zip(values.tolist(), indices.tolist()), start=1):
        label = labels[idx] if idx < len(labels) else f"class_{idx}"
        top.append(
            {
                "rank": rank,
                "class_index": int(idx),
                "label": label,
                "probability": float(prob),
                "logit": float(logits[idx].item()),
            }
        )

    pred_idx = int(indices[0].item())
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
    result = classify_activation(
        activation=read_activation(args.activation),
        manifest=final_block_manifest(args.vector_root.resolve()),
        checkpoint_path=args.checkpoint.resolve(),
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
