"""
quant_ops.py
------------
Math-heavy library of post-training quantization (PTQ) operations.

Single Responsibility: owns all quantization-related mathematics —
SQNR / MSE metric computation, the six quantization technique
implementations, and the simulation runner that evaluates every
technique across every profiled module.

Contents
--------
* ``compute_sqnr``           — Signal-to-Quantization-Noise Ratio (dB)
* ``compute_mse``            — Mean Squared Error
* ``quant_sym_minmax``       — Technique 1: uniform symmetric min-max
* ``quant_asym_minmax``      — Technique 2: uniform asymmetric min-max
* ``quant_percentile_sym``   — Technique 3: percentile-clipped symmetric
* ``quant_kl_sym``           — Technique 4: KL-divergence minimisation
* ``quant_pow2_sym``         — Technique 5: power-of-two scale symmetric
* ``quant_per_channel_sym``  — Technique 6: per-output-channel symmetric
* ``run_ptq_simulation``     — end-to-end simulation driver

Usage
-----
    from quant_ops import run_ptq_simulation
    ptq_results = run_ptq_simulation(module_registry, agg_stats)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from config import (
    BIT_WIDTHS,
    ACT_TECHNIQUES,
    WEIGHT_TECHNIQUES,
    KL_N_BINS,
    KL_N_CANDIDATES,
    PERCENTILE_CLIP,
    ACT_SAMPLE_SIZE,
)


# ──────────────────────────────────────────────────────────────────────────────
# Metric helpers
# ──────────────────────────────────────────────────────────────────────────────

def compute_sqnr(original: torch.Tensor, quantized: torch.Tensor) -> float:
    """
    Compute the Signal-to-Quantization-Noise Ratio in decibels.

    SQNR = 10 · log₁₀(E[x²] / E[(x − x̂)²])

    Returns ``float("inf")`` when the noise power is below 1e-14 (lossless).

    Parameters
    ----------
    original  : torch.Tensor  — FP32 reference tensor.
    quantized : torch.Tensor  — Quantized-then-dequantized tensor.
    """
    signal = original.pow(2).mean()
    noise  = (original - quantized).pow(2).mean()
    if noise < 1e-14:
        return float("inf")
    return 10.0 * math.log10((signal / noise).item())


def compute_mse(original: torch.Tensor, quantized: torch.Tensor) -> float:
    """
    Compute Mean Squared Error between ``original`` and ``quantized``.

    Parameters
    ----------
    original  : torch.Tensor
    quantized : torch.Tensor
    """
    return (original - quantized).pow(2).mean().item()


# ──────────────────────────────────────────────────────────────────────────────
# Internal helper
# ──────────────────────────────────────────────────────────────────────────────

def _qsym(x: torch.Tensor, bits: int, scale: float) -> torch.Tensor:
    """
    Core symmetric quantize–dequantize given a pre-computed scale.

    Grid: {−qmax, …, 0, …, qmax} where qmax = 2^(bits-1) − 1.

    Parameters
    ----------
    x     : torch.Tensor — Input tensor.
    bits  : int          — Bit-width (e.g. 8, 6, 4).
    scale : float        — Quantization step size.
    """
    qmax = 2 ** (bits - 1) - 1
    return (x / scale).round().clamp(-qmax, qmax) * scale


# ──────────────────────────────────────────────────────────────────────────────
# Quantization technique library
# ──────────────────────────────────────────────────────────────────────────────

def quant_sym_minmax(
    x: torch.Tensor, bits: int
) -> tuple[torch.Tensor, float, float]:
    """
    Technique 1 — Uniform symmetric, min-max scale (zero-point = 0).

    Scale = abs_max(x) / qmax.  Simple and hardware-friendly; vulnerable
    to outliers that inflate the range.

    Returns
    -------
    xq        : torch.Tensor — Quantized tensor.
    scale     : float
    zero_point: float        — Always 0.0 for symmetric schemes.
    """
    qmax  = 2 ** (bits - 1) - 1
    scale = x.abs().max().clamp(min=1e-8).item() / qmax
    xq    = _qsym(x, bits, scale)
    return xq, scale, 0.0


def quant_asym_minmax(
    x: torch.Tensor, bits: int
) -> tuple[torch.Tensor, float, float]:
    """
    Technique 2 — Uniform asymmetric, min-max range, integer zero-point.

    Captures offset distributions (e.g. ReLU outputs) more efficiently
    than symmetric quantization at the cost of a non-zero zero-point.

    Returns
    -------
    xq        : torch.Tensor
    scale     : float
    zero_point: float        — Integer zero-point in the quantized domain.
    """
    levels = 2 ** bits - 1
    x_min  = x.min().item()
    x_max  = x.max().item()
    span   = max(x_max - x_min, 1e-8)
    scale  = span / levels
    zp     = int(round(-x_min / scale))
    zp     = max(0, min(levels, zp))
    xq     = ((x / scale + zp).round().clamp(0, levels) - zp) * scale
    return xq, scale, float(zp)


def quant_percentile_sym(
    x: torch.Tensor, bits: int, pct: float = PERCENTILE_CLIP
) -> tuple[torch.Tensor, float, float]:
    """
    Technique 3 — Symmetric with percentile clipping to suppress outliers.

    The saturation threshold is set to the ``pct``-th percentile of |x|,
    discarding extreme values that would otherwise widen the range.

    Parameters
    ----------
    pct : float — Percentile clip level (default ``PERCENTILE_CLIP = 99.9``).
    """
    clip  = torch.quantile(x.abs().float(), pct / 100.0).clamp(min=1e-8).item()
    qmax  = 2 ** (bits - 1) - 1
    scale = clip / qmax
    xq    = _qsym(x, bits, scale)
    return xq, scale, 0.0


def quant_kl_sym(
    x: torch.Tensor, bits: int, n_candidates: int = KL_N_CANDIDATES
) -> tuple[torch.Tensor, float, float]:
    """
    Technique 4 — KL-divergence minimisation (TensorRT-style).

    Searches ``n_candidates`` saturation thresholds to find the one that
    minimises KL(P_float ‖ P_quant) over a histogram of the activation
    distribution.  Effective at preserving the distributional shape for
    activations with heavy tails.

    Parameters
    ----------
    n_candidates : int — Number of threshold candidates to evaluate.
                         Larger values give finer resolution at higher cost.
    """
    qmax    = 2 ** (bits - 1) - 1
    abs_max = x.abs().max().item()
    if abs_max < 1e-8:
        return x.clone(), 1e-8, 0.0

    hist   = torch.histc(x.float(), bins=KL_N_BINS, min=-abs_max, max=abs_max)
    hist   = hist + 1e-9                   # Laplace smoothing
    p_norm = hist / hist.sum()

    best_kl   = float("inf")
    best_clip = abs_max

    candidates = torch.linspace(abs_max * 0.30, abs_max, n_candidates)
    bin_width  = 2.0 * abs_max / KL_N_BINS
    mid_bin    = KL_N_BINS // 2

    for clip_val in candidates.tolist():
        clip_bins = max(1, int(clip_val / bin_width))
        lo_idx    = mid_bin - clip_bins     # first kept bin (lower half)
        hi_idx    = mid_bin + clip_bins     # last  kept bin + 1

        q = hist.clone()
        # Collapse out-of-range mass into boundary bins
        if lo_idx > 0:
            q[lo_idx]    += q[:lo_idx].sum()
            q[:lo_idx]    = 0.0
        if hi_idx < KL_N_BINS:
            q[hi_idx - 1] += q[hi_idx:].sum()
            q[hi_idx:]     = 0.0
        q_sum = q.sum()
        if q_sum < 1e-12:
            continue
        q_norm = q / q_sum

        # KL only over bins where both p and q are non-zero
        mask = (p_norm > 1e-12) & (q_norm > 1e-12)
        kl   = (p_norm[mask] * (p_norm[mask] / q_norm[mask]).log()).sum().item()

        if kl < best_kl:
            best_kl   = kl
            best_clip = clip_val

    scale = best_clip / qmax
    xq    = _qsym(x, bits, scale)
    return xq, scale, 0.0


def quant_pow2_sym(
    x: torch.Tensor, bits: int
) -> tuple[torch.Tensor, float, float]:
    """
    Technique 5 — Power-of-two scale symmetric.

    Constrains the scale to the nearest power of two, replacing
    floating-point multiplications with logical bit-shifts on FPGA.
    Scale is rounded *up* (ceil) to avoid under-ranging.

    Hardware benefit: requantisation reduces to a shift register,
    eliminating one multiplier per processing element.
    """
    qmax    = 2 ** (bits - 1) - 1
    abs_max = x.abs().max().clamp(min=1e-8).item()
    log2_sc = math.log2(abs_max / qmax)
    scale   = 2.0 ** math.ceil(log2_sc)   # round up → never under-ranges
    xq      = _qsym(x, bits, scale)
    return xq, scale, 0.0


def quant_per_channel_sym(
    w: torch.Tensor, bits: int
) -> tuple[torch.Tensor, float, float]:
    """
    Technique 6 — Per-output-channel symmetric (weights only).

    Each output neuron receives its own scale factor, minimising the impact
    of channel-wise magnitude imbalances that occur in projection layers.
    Falls back to per-tensor ``quant_sym_minmax`` for 1-D tensors.

    Parameters
    ----------
    w    : torch.Tensor — Weight tensor (dim ≥ 2 for per-channel behaviour).
    bits : int          — Bit-width.
    """
    if w.dim() < 2:
        return quant_sym_minmax(w, bits)
    qmax   = 2 ** (bits - 1) - 1
    scales = (
        w.abs()
        .amax(dim=list(range(1, w.dim())), keepdim=True)
        .clamp(min=1e-8) / qmax
    )
    wq = (w / scales).round().clamp(-qmax, qmax) * scales
    return wq, scales.mean().item(), 0.0


# ──────────────────────────────────────────────────────────────────────────────
# Technique dispatch tables
# ──────────────────────────────────────────────────────────────────────────────

_ACT_FN: dict[str, Any] = {
    "sym_minmax":     quant_sym_minmax,
    "asym_minmax":    quant_asym_minmax,
    "percentile_sym": quant_percentile_sym,
    "kl_sym":         quant_kl_sym,
    "pow2_sym":       quant_pow2_sym,
}

_WGT_FN: dict[str, Any] = {
    "sym_minmax":      lambda w, b: quant_sym_minmax(w.flatten(), b),
    "asym_minmax":     lambda w, b: quant_asym_minmax(w.flatten(), b),
    "percentile_sym":  lambda w, b: quant_percentile_sym(w.flatten(), b),
    "pow2_sym":        lambda w, b: quant_pow2_sym(w.flatten(), b),
    "per_channel_sym": quant_per_channel_sym,
}


# ──────────────────────────────────────────────────────────────────────────────
# Simulation runner
# ──────────────────────────────────────────────────────────────────────────────

def run_ptq_simulation(
    module_registry: dict[str, Any],
    agg_stats: dict[str, dict[str, Any]],
) -> dict[str, dict[int, dict[str, Any]]]:
    """
    Evaluate all activation and weight quantization techniques at every
    bit-width for every profiled module.

    For each module a synthetic activation sample of ``ACT_SAMPLE_SIZE``
    points is drawn from a Gaussian matched to the measured mean and std,
    then clamped to the measured [act_min, act_max] range.  This gives a
    representative but deterministic proxy for the real activations.

    Parameters
    ----------
    module_registry : dict[str, nn.Module]
        Maps module keys to their ``nn.Module`` instances.
    agg_stats : dict[str, dict]
        Per-module aggregated statistics produced by ``SwinProfiler.aggregate()``.

    Returns
    -------
    ptq_results : dict[str, dict[int, dict]]
        Structure::

            ptq_results[module_key][bits] = {
                "act_results":   {tech: {"sqnr", "mse", "scale", "zero_point"}},
                "best_act_tech": str,
                "sqnr_act":      float,   # convenience alias
                "mse_act":       float,
                "wgt_results":   {tech: {"sqnr", "mse", "scale"}} | None,
                "best_wgt_tech": str | None,
                "sqnr_wgt":      float | None,
                "mse_wgt":       float | None,
            }
    """
    ptq_results: dict[str, dict[int, dict[str, Any]]] = {}

    for key, mod in module_registry.items():
        ptq_results[key] = {}
        s        = agg_stats.get(key, {})
        act_min  = s.get("act_min",   -1.0)
        act_max  = s.get("act_max",    1.0)
        act_std  = s.get("act_std",    0.3)
        act_mean = s.get("act_mean",   0.0)

        # Synthetic activation sample: Gaussian clamped to measured range
        rng = torch.randn(ACT_SAMPLE_SIZE) * max(act_std, 1e-6) + act_mean
        rng = rng.clamp(act_min, act_max)

        has_weight = (
            mod is not None
            and hasattr(mod, "weight")
            and mod.weight is not None
        )
        w_cpu = mod.weight.detach().float().cpu() if has_weight else None

        for bits in BIT_WIDTHS:

            # ── Activation techniques ──────────────────────────────────
            act_results: dict[str, dict[str, Any]] = {}
            for tech in ACT_TECHNIQUES:
                fn = _ACT_FN[tech]
                try:
                    xq, sc, zp = fn(rng, bits)
                    act_results[tech] = {
                        "sqnr":       compute_sqnr(rng, xq),
                        "mse":        compute_mse(rng, xq),
                        "scale":      float(sc),
                        "zero_point": float(zp),
                    }
                except Exception as exc:  # noqa: BLE001
                    act_results[tech] = {
                        "sqnr":       -999.0,
                        "mse":        float("inf"),
                        "scale":      0.0,
                        "zero_point": 0.0,
                        "error":      str(exc),
                    }

            best_act = max(act_results, key=lambda t: act_results[t]["sqnr"])

            # ── Weight techniques ──────────────────────────────────────
            wgt_results: dict[str, dict[str, Any]] | None = None
            best_wgt:    str | None                       = None

            if w_cpu is not None:
                wgt_results = {}
                for tech in WEIGHT_TECHNIQUES:
                    fn = _WGT_FN[tech]
                    try:
                        out   = fn(w_cpu, bits)
                        wq    = out[0].flatten()
                        sc    = out[1]
                        w_ref = w_cpu.flatten()
                        wgt_results[tech] = {
                            "sqnr":  compute_sqnr(w_ref, wq),
                            "mse":   compute_mse(w_ref, wq),
                            "scale": float(sc),
                        }
                    except Exception as exc:  # noqa: BLE001
                        wgt_results[tech] = {
                            "sqnr":  -999.0,
                            "mse":   float("inf"),
                            "scale": 0.0,
                            "error": str(exc),
                        }
                best_wgt = max(wgt_results, key=lambda t: wgt_results[t]["sqnr"])

            ptq_results[key][bits] = {
                "act_results":   act_results,
                "best_act_tech": best_act,
                "sqnr_act":      act_results[best_act]["sqnr"],
                "mse_act":       act_results[best_act]["mse"],
                "wgt_results":   wgt_results,
                "best_wgt_tech": best_wgt,
                "sqnr_wgt":      wgt_results[best_wgt]["sqnr"] if wgt_results else None,
                "mse_wgt":       wgt_results[best_wgt]["mse"]  if wgt_results else None,
            }

    print("PTQ simulation complete — 5 activation + 5 weight techniques evaluated.")
    _print_sample(ptq_results)
    return ptq_results


# ──────────────────────────────────────────────────────────────────────────────
# Internal print helper
# ──────────────────────────────────────────────────────────────────────────────

def _print_sample(ptq_results: dict) -> None:
    """Print a quick 3-module sample of PTQ results to stdout."""
    for k in list(ptq_results.keys())[:3]:
        print(f"{k}:")
        for b in BIT_WIDTHS:
            e       = ptq_results[k][b]
            wgt_str = (
                f"  | best_wgt={e['best_wgt_tech']:18s}  "
                f"wgt-SQNR={e['sqnr_wgt']:6.1f} dB"
                if e["sqnr_wgt"] is not None
                else ""
            )
            print(
                f"  {b}-bit  best_act={e['best_act_tech']:18s}  "
                f"act-SQNR={e['sqnr_act']:6.1f} dB{wgt_str}"
            )
        print()
