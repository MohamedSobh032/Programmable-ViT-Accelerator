"""
profiler.py
-----------
State-managed forward-hook profiler for the Swin Transformer pipeline.

Single Responsibility: owns the entire activation-statistics collection
lifecycle — hook registration, calibration forward passes, raw-stat
aggregation, and hook cleanup.

All mutable state (profile_stats, hook_handles, module_registry) is
encapsulated inside ``SwinProfiler`` to prevent cross-module side effects.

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
    """
    Collects per-module activation (and weight) statistics for every
    sub-module inside every ``SwinTransformerBlock`` of a timm Swin model.

    Lifecycle
    ---------
    1. ``register_hooks()``   — walk the model and attach forward hooks.
    2. ``run_calibration()``  — run ``CALIB_BATCHES`` forward passes over the
                                validation loader to populate raw statistics.
    3. ``aggregate()``        — collapse per-batch lists into scalar summaries
                                (mean, std, dynamic range, weight stats).
    4. ``remove_hooks()``     — detach all hook handles to restore the model.

    Attributes
    ----------
    module_registry : dict[str, nn.Module]
        Maps every hooked module key (e.g. ``"L0_B0.norm1"``) to the
        corresponding ``nn.Module`` instance.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(self, model: nn.Module) -> None:
        """
        Parameters
        ----------
        model : nn.Module
            The timm Swin Transformer model to profile.
        """
        self._model: nn.Module = model

        # Raw per-batch lists filled by forward hooks
        self._profile_stats: dict[str, dict[str, list[float]]] = (
            collections.defaultdict(lambda: {
                "act_min":  [],
                "act_max":  [],
                "act_std":  [],
                "act_mean": [],
            })
        )

        # Registered hook handles (needed for cleanup)
        self._hook_handles: list[Any] = []

        # key → nn.Module map (populated by register_hooks)
        self.module_registry: dict[str, nn.Module] = {}

    # ------------------------------------------------------------------
    # Hook construction
    # ------------------------------------------------------------------

    def _make_hook(self, key: str):
        """
        Return a forward hook closure that records activation statistics
        for the sub-module identified by ``key``.

        The hook handles tuple outputs (some timm layers return
        ``(tensor, ...)``), extracts the first tensor, and appends scalar
        min / max / std / mean to the raw stats buffer.

        Parameters
        ----------
        key : str
            Unique identifier for the sub-module (e.g. ``"L0_B0.norm1"``).
        """
        def hook(module: nn.Module, inp: Any, output: Any) -> None:
            # Unwrap tuple outputs — take the first element if needed
            tensor = output[0] if isinstance(output, tuple) else output
            if not isinstance(tensor, torch.Tensor):
                return
            data = tensor.detach().float()
            self._profile_stats[key]["act_min"].append(data.min().item())
            self._profile_stats[key]["act_max"].append(data.max().item())
            self._profile_stats[key]["act_std"].append(data.std().item())
            self._profile_stats[key]["act_mean"].append(data.mean().item())
        return hook

    # ------------------------------------------------------------------
    # Hook registration
    # ------------------------------------------------------------------

    def register_hooks(self) -> None:
        """
        Walk all ``BasicLayer → SwinTransformerBlock`` instances and attach
        forward hooks to every monitored sub-module:

        - ``norm1``, ``norm2``  (LayerNorm)
        - ``attn.qkv``, ``attn.proj``, ``attn.softmax``, ``attn.attn_drop``
        - ``mlp.fc1``, ``mlp.act``, ``mlp.fc2``
        - ``drop_path``

        Raises
        ------
        AttributeError
            If the model has no ``layers`` attribute (not a timm Swin model).
        """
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

                # LayerNorm 1 & 2 ─────────────────────────────────────
                for norm_name in ("norm1", "norm2"):
                    norm = getattr(blk, norm_name, None)
                    if norm is not None:
                        key = f"{prefix}.{norm_name}"
                        self.module_registry[key] = norm
                        self._hook_handles.append(
                            norm.register_forward_hook(self._make_hook(key))
                        )

                # Attention sub-modules ───────────────────────────────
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

                # MLP sub-modules ─────────────────────────────────────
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

                # DropPath (residual stochastic depth) ────────────────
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

    # ------------------------------------------------------------------
    # Calibration pass
    # ------------------------------------------------------------------

    def run_calibration(self, val_loader: DataLoader) -> None:
        """
        Run up to ``CALIB_BATCHES`` forward passes over ``val_loader``
        to populate the raw activation statistics buffers.

        Loads the best saved checkpoint from ``CKPT_PATH`` before
        calibration when the file exists.

        Parameters
        ----------
        val_loader : DataLoader
            Validation DataLoader; only the first ``CALIB_BATCHES``
            batches are consumed.
        """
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

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------

    def aggregate(self) -> dict[str, dict[str, Any]]:
        """
        Collapse per-batch lists into scalar summary statistics and derive
        quantization parameters for both activation and weight tensors.

        Computed fields per module key
        --------------------------------
        * ``act_min``, ``act_max``, ``act_std``, ``act_mean`` — mean over batches
        * ``abs_max``   — max(|act_min|, |act_max|)
        * ``dyn_range`` — act_max − act_min
        * ``w_min``, ``w_max``, ``w_std``, ``w_abs_max`` — weight stats if
          the module has a weight tensor; otherwise ``None``.

        Returns
        -------
        aggregated : dict[str, dict[str, Any]]
            Fully aggregated statistics keyed by module name.
        """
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

            # Weight statistics (only for modules with a weight tensor)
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

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def remove_hooks(self) -> None:
        """
        Detach and clear all registered forward hooks.

        Should be called after calibration is complete to avoid
        interference with subsequent inference or evaluation runs.
        """
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()
        print("All forward hooks removed.")
