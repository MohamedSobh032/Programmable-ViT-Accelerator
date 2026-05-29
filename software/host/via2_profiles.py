#!/usr/bin/env python3
"""Model-profile defaults for ViA2 host applications."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


CIFAR10_LABELS = (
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


@dataclass(frozen=True)
class ModelProfile:
    name: str
    display_name: str
    vector_root: Path
    checkpoint: Path
    trace: Path
    labels: tuple[str, ...]
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    image_size: int = 224
    stage0_shape: tuple[int, int, int] = (56, 56, 96)
    final_shape: tuple[int, int, int] = (7, 7, 768)

    @property
    def num_classes(self) -> int:
        return len(self.labels)


PROFILES = {
    "cifar10": ModelProfile(
        name="cifar10",
        display_name="CIFAR-10 Swin-Tiny INT8",
        vector_root=Path("software_verifications") / "top" / "full_swin_vectors",
        checkpoint=Path("sw_simulation_final") / "swin_cifar10_best.npz",
        trace=Path("sw_simulation_final") / "quant_trace.json",
        labels=CIFAR10_LABELS,
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2470, 0.2435, 0.2616),
    )
}


def get_profile(name: str) -> ModelProfile:
    key = name.lower()
    try:
        return PROFILES[key]
    except KeyError as exc:
        choices = ", ".join(sorted(PROFILES))
        raise ValueError(f"unknown profile '{name}'. Available profiles: {choices}") from exc


def profile_names() -> list[str]:
    return sorted(PROFILES)
