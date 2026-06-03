"""
Forward-hook profiler for the Swin Transformer pipeline.

It keeps hook setup, calibration passes, aggregation, and cleanup in one
place so the rest of the code can just ask for the collected stats.

Usage
-----
    from profiler import SwinProfiler

    profiler = SwinProfiler(model)
    profiler.register_hooks()
    profiler.run_calibration(val_loader)
    agg = profiler.aggregate()
    profiler.remove_hooks()
    registry = profiler.module_registry
"""

from __future__ import annotations

import collections
import os
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import DEVICE, CALIB_BATCHES, CKPT_PATH


# ──────────────────────────────────────────────────────────────────────────────
# SwinProfiler
# ──────────────────────────────────────────────────────────────────────────────

class SwinProfiler:
    """Collect activation and weight stats for Swin block sub-modules."""

    # Constructor

    def __init__(self, model: nn.Module) -> None:
        """Store the model and set up the stat buffers and hook bookkeeping."""
        self._model: nn.Module = model

        # Raw per-batch buffers filled by the hooks
        self._profile_stats: dict[str, dict[str, list[float]]] = (
            collections.defaultdict(lambda: {
                "act_min":  [],
                "act_max":  [],
                "act_std":  [],
                "act_mean": [],
            })
        )

        # Hook handles kept around for cleanup
        self._hook_handles: list[Any] = []

        # Module registry filled by register_hooks
        self.module_registry: dict[str, nn.Module] = {}

    # Hook builder

    def _make_hook(self, key: str):
        """Build a forward hook that records activation stats for ``key``."""
        def hook(module: nn.Module, inp: Any, output: Any) -> None:
            # Some layers return tuples; use the first tensor.
            tensor = output[0] if isinstance(output, tuple) else output
            if not isinstance(tensor, torch.Tensor):
                return
            data = tensor.detach().float()
            self._profile_stats[key]["act_min"].append(data.min().item())
            self._profile_stats[key]["act_max"].append(data.max().item())
            self._profile_stats[key]["act_std"].append(data.std().item())
            self._profile_stats[key]["act_mean"].append(data.mean().item())
        return hook

    # Hook registration

    def register_hooks(self) -> None:
        """Attach hooks to the Swin blocks and the sub-modules we track."""
        layers_attr = getattr(self._model, "layers", None)
        if layers_attr is None:
            raise AttributeError(
                "Model has no 'layers' attribute. "
                "Make sure this is a timm Swin Transformer."
            )

        for layer_idx, basic_layer in enumerate(layers_attr):
            blocks_attr = getattr(basic_layer, "blocks", None)
            if blocks_attr is None:
                continue

            for block_idx, blk in enumerate(blocks_attr):
                prefix = f"L{layer_idx}_B{block_idx}"

                # LayerNorm hooks
                for norm_name in ("norm1", "norm2"):
                    norm = getattr(blk, norm_name, None)
                    if norm is not None:
                        key = f"{prefix}.{norm_name}"
                        self.module_registry[key] = norm
                        self._hook_handles.append(
                            norm.register_forward_hook(self._make_hook(key))
                        )

                # Attention hooks
                attn = getattr(blk, "attn", None)
                if attn is not None:
                    for sub_name in ("qkv", "proj", "softmax", "attn_drop"):
                        sub = getattr(attn, sub_name, None)
                        if sub is not None:
                            key = f"{prefix}.attn.{sub_name}"
                            self.module_registry[key] = sub
                            self._hook_handles.append(
                                sub.register_forward_hook(self._make_hook(key))
                            )

                # MLP hooks
                mlp = getattr(blk, "mlp", None)
                if mlp is not None:
                    for sub_name in ("fc1", "act", "fc2"):
                        sub = getattr(mlp, sub_name, None)
                        if sub is not None:
                            key = f"{prefix}.mlp.{sub_name}"
                            self.module_registry[key] = sub
                            self._hook_handles.append(
                                sub.register_forward_hook(self._make_hook(key))
                            )

                # DropPath hook
                dp = getattr(blk, "drop_path", None)
                if dp is not None:
                    key = f"{prefix}.drop_path"
                    self.module_registry[key] = dp
                    self._hook_handles.append(
                        dp.register_forward_hook(self._make_hook(key))
                    )

        print(
            f"Registered {len(self._hook_handles)} forward hooks on "
            f"{len(self.module_registry)} sub-modules."
        )

    # Calibration pass

    def run_calibration(self, val_loader: DataLoader) -> None:
        """Run a few validation batches to fill the activation buffers."""
        if os.path.exists(CKPT_PATH):
            self._model.load_state_dict(
                torch.load(CKPT_PATH, map_location=DEVICE)
            )
            print("Loaded best checkpoint for profiling.")

        self._model.eval()
        with torch.no_grad():
            for batch_idx, (imgs, _) in enumerate(val_loader):
                if batch_idx >= CALIB_BATCHES:
                    break
                imgs = imgs.to(DEVICE)
                _    = self._model(imgs)

        print(f"Profiling complete. Calibration batches used: {CALIB_BATCHES}")
        print(f"Sub-modules profiled: {len(self._profile_stats)}")

    # Aggregation

    def aggregate(self) -> dict[str, dict[str, Any]]:
        """Collapse the collected lists into per-module summary stats."""
        aggregated: dict[str, dict[str, Any]] = {}

        for key, st in self._profile_stats.items():
            act_min  = float(np.mean(st["act_min"]))
            act_max  = float(np.mean(st["act_max"]))
            act_std  = float(np.mean(st["act_std"]))
            act_mean = float(np.mean(st["act_mean"]))

            abs_max   = max(abs(act_min), abs(act_max))
            dyn_range = act_max - act_min

            aggregated[key] = {
                "act_min":   act_min,
                "act_max":   act_max,
                "act_std":   act_std,
                "act_mean":  act_mean,
                "abs_max":   abs_max,
                "dyn_range": dyn_range,
            }

            # Weight stats only exist for modules with weights
            mod = self.module_registry.get(key)
            if mod is not None and hasattr(mod, "weight") and mod.weight is not None:
                w = mod.weight.detach().float()
                aggregated[key]["w_min"]     = w.min().item()
                aggregated[key]["w_max"]     = w.max().item()
                aggregated[key]["w_std"]     = w.std().item()
                aggregated[key]["w_abs_max"] = w.abs().max().item()
            else:
                aggregated[key]["w_min"]     = None
                aggregated[key]["w_max"]     = None
                aggregated[key]["w_std"]     = None
                aggregated[key]["w_abs_max"] = None

        return aggregated

    # Cleanup

    def remove_hooks(self) -> None:
        """Remove every registered forward hook and clear the handles."""
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()
        print("All forward hooks removed.")
