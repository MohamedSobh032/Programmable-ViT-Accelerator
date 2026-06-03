"""
recommender.py
--------------
Heuristic, data-driven bit-width recommendation engine for the Swin-PTQ
pipeline.

Single Responsibility: classifies profiled sub-modules into functional
categories and applies SQNR-threshold logic to select the optimal bit-width
and quantization technique for each module.

Key components
--------------
* ``classify_module``   — maps a module key string to a category tag
* ``recommend_bits``    — per-module decision logic (non-linear floors +
                          SQNR-threshold cascade)
* ``build_recommendations`` — apply ``recommend_bits`` to all modules and
                              return the full recommendations dict

Usage
-----
    from recommender import build_recommendations
    recommendations = build_recommendations(module_registry, ptq_results, agg)
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import torch.nn as nn

from config import SQNR_THRESH, NONLINEAR_FLOOR


# ──────────────────────────────────────────────────────────────────────────────
# Module classification
# ──────────────────────────────────────────────────────────────────────────────

def classify_module(key: str) -> str:
    """
    Return a short category tag for a module identified by ``key``.

    Category tags
    -------------
    ``"norm"``      — LayerNorm (norm1 / norm2)
    ``"softmax"``   — Attention softmax
    ``"act"``       — GELU activation (mlp.act)
    ``"qkv"``       — QKV projection
    ``"attn_proj"`` — Attention output projection
    ``"fc1"``       — MLP first linear layer
    ``"fc2"``       — MLP second linear layer
    ``"drop_path"`` — Stochastic depth / residual path
    ``"other"``     — Unrecognised sub-module

    Parameters
    ----------
    key : str
        Module key string, e.g. ``"L0_B1.attn.qkv"``.
    """
    if "norm1" in key or "norm2" in key:
        return "norm"
    if "softmax" in key:
        return "softmax"
    if ".act" in key:
        return "act"          # GELU
    if "qkv" in key:
        return "qkv"
    if "attn.proj" in key:
        return "attn_proj"
    if "mlp.fc1" in key:
        return "fc1"
    if "mlp.fc2" in key:
        return "fc2"
    if "drop_path" in key:
        return "drop_path"
    return "other"


# ──────────────────────────────────────────────────────────────────────────────
# Per-module recommendation logic
# ──────────────────────────────────────────────────────────────────────────────

def recommend_bits(
    key: str,
    ptq_res: dict[int, dict[str, Any]],
    agg_stats: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """
    Produce a rich recommendation for a single module.

    Decision flow
    -------------
    1. If the module belongs to a non-linear category (``NONLINEAR_FLOOR``),
       apply the minimum bit-width floor regardless of SQNR and build an
       explanatory justification string.
    2. Otherwise perform a cascading SQNR threshold check:
       * 4-bit if best act SQNR @ 4-bit ≥ ``SQNR_THRESH[4]``
       * 6-bit if best act SQNR @ 6-bit ≥ ``SQNR_THRESH[6]``
       * 8-bit otherwise (with per-channel weight note where applicable)

    Parameters
    ----------
    key      : str  — Module identifier (e.g. ``"L0_B0.norm1"``).
    ptq_res  : dict — Per-module PTQ results from ``run_ptq_simulation``.
    agg_stats: dict — Per-module aggregated stats from ``SwinProfiler.aggregate()``.

    Returns
    -------
    rec : dict with keys
        ``bits``          — Recommended bit-width (4, 6, or 8).
        ``best_act_tech`` — Best activation quantization technique at ``bits``.
        ``best_wgt_tech`` — Best weight technique at ``bits`` (or ``None``).
        ``justification`` — Human-readable, fully data-driven explanation.
    """
    cat = classify_module(key)
    s   = agg_stats.get(key, {})

    dyn_range = s.get("dyn_range",  0.0)
    act_std   = s.get("act_std",    0.0)
    w_abs_max = s.get("w_abs_max",  None)

    # Convenience inner accessors
    def _sqnr(b: int) -> float:
        return ptq_res.get(b, {}).get("sqnr_act", -999.0)

    def _sqnr_wgt(b: int):
        return ptq_res.get(b, {}).get("sqnr_wgt", None)

    def _best_act(b: int) -> str:
        return ptq_res.get(b, {}).get("best_act_tech", "N/A")

    def _best_wgt(b: int):
        return ptq_res.get(b, {}).get("best_wgt_tech", None)

    sq8, sq6, sq4 = _sqnr(8), _sqnr(6), _sqnr(4)
    bt8, bt6, bt4 = _best_act(8), _best_act(6), _best_act(4)
    wq8 = _sqnr_wgt(8)
    bw8 = _best_wgt(8)

    # ── Non-linear floor check ────────────────────────────────────────────
    nl_floor = NONLINEAR_FLOOR.get(cat, None)
    if nl_floor is not None:
        bits = nl_floor
        if cat == "norm":
            just = (
                f"Non-linear (LayerNorm): requires integer mean+variance+inv-sqrt pipeline. "
                f"Measured act dynamic range = {dyn_range:.3f}, act std = {act_std:.3f}. "
                f"Best act SQNR at 8-bit = {sq8:.1f} dB via {bt8}. "
                f"At 4-bit the same technique yields only {sq4:.1f} dB — insufficient to "
                f"preserve the sub-token normalisation statistics; 8-bit floor enforced."
            )
        elif cat == "softmax":
            just = (
                f"Non-linear (Softmax/exp): output bounded in [0,1], but the exponential "
                f"is sensitive to pre-softmax logit shifts. "
                f"Measured act dynamic range = {dyn_range:.3f}. "
                f"Best act SQNR at 8-bit = {sq8:.1f} dB ({bt8}), drops to {sq4:.1f} dB at 4-bit. "
                f"An 8-bit LUT for exp() addresses [0..255] is the standard FPGA mapping; "
                f"4-bit (16 entries) collapses distinct probability levels."
            )
        elif cat == "act":
            just = (
                f"Non-linear (GELU): piecewise-linear LUT approximation. "
                f"Measured input range [{s.get('act_min', 0):.3f}, {s.get('act_max', 0):.3f}], "
                f"std = {act_std:.3f}. "
                f"Best act SQNR at 6-bit = {sq6:.1f} dB ({bt6}) — 64 LUT entries cover the "
                f"[-3,3] GELU range with <1% relative error. "
                f"4-bit ({sq4:.1f} dB, 16 entries) introduces visible discontinuities."
            )
        else:
            just = (
                f"Non-linear module; {nl_floor}-bit floor applied. "
                f"act SQNR@{nl_floor}b = {_sqnr(nl_floor):.1f} dB."
            )
        return {
            "bits":          bits,
            "best_act_tech": _best_act(bits),
            "best_wgt_tech": _best_wgt(bits),
            "justification": just,
        }

    # ── Linear / parametric modules: SQNR-driven decision ────────────────
    # Check whether per-channel weight quantization beats per-tensor
    pc_wgt_sqnr = (
        (ptq_res.get(8, {}).get("wgt_results") or {})
        .get("per_channel_sym", {})
        .get("sqnr", None)
    )
    pt_wgt_sqnr = (
        (ptq_res.get(8, {}).get("wgt_results") or {})
        .get("sym_minmax", {})
        .get("sqnr", None)
    )
    channel_gain = (
        pc_wgt_sqnr - pt_wgt_sqnr
        if (pc_wgt_sqnr is not None and pt_wgt_sqnr is not None)
        else 0.0
    )

    wgt_note = ""
    if w_abs_max is not None:
        wgt_note = (
            f" Weight abs-max = {w_abs_max:.4f}; best weight technique at 8-bit = {bw8} "
            f"(SQNR = {wq8:.1f} dB)."
            + (
                f" Per-channel quantization improves weight SQNR by {channel_gain:.1f} dB "
                f"over per-tensor at 8-bit — indicates channel-wise outliers."
                if channel_gain > 1.5
                else ""
            )
        )

    if sq4 >= SQNR_THRESH[4]:
        bits = 4
        just = (
            f"4-bit feasible: best act SQNR at 4-bit = {sq4:.1f} dB "
            f"(threshold {SQNR_THRESH[4]} dB) "
            f"using '{bt4}' — dynamic range {dyn_range:.3f}, std {act_std:.3f}. "
            f"8-bit achieves {sq8:.1f} dB ({bt8}); the 4-bit gap is tolerable."
            + wgt_note
        )
    elif sq6 >= SQNR_THRESH[6]:
        bits = 6
        just = (
            f"6-bit selected: act SQNR at 6-bit = {sq6:.1f} dB "
            f"(threshold {SQNR_THRESH[6]} dB) "
            f"using '{bt6}'. At 4-bit SQNR drops to {sq4:.1f} dB — below threshold. "
            f"Dynamic range = {dyn_range:.3f}, std = {act_std:.3f}."
            + wgt_note
        )
    elif sq8 >= SQNR_THRESH[8]:
        bits = 8
        just = (
            f"8-bit required: act SQNR at 6-bit = {sq6:.1f} dB "
            f"(< threshold {SQNR_THRESH[6]} dB). "
            f"Best 8-bit technique '{bt8}' achieves {sq8:.1f} dB. "
            f"Dynamic range {dyn_range:.3f} is wide — "
            f"aggressive compression risks accuracy loss."
            + wgt_note
        )
    else:
        bits = 8
        just = (
            f"8-bit fallback (even 8-bit SQNR = {sq8:.1f} dB is marginal). "
            f"Dynamic range {dyn_range:.3f}; "
            f"consider per-channel or mixed-precision strategies."
            + wgt_note
        )

    return {
        "bits":          bits,
        "best_act_tech": _best_act(bits),
        "best_wgt_tech": _best_wgt(bits),
        "justification": just,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Bulk driver
# ──────────────────────────────────────────────────────────────────────────────

def build_recommendations(
    module_registry: dict[str, Any],
    ptq_results:     dict[str, dict[int, dict[str, Any]]],
    agg_stats:       dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """
    Apply ``recommend_bits`` to every profiled module and return the
    complete recommendations dictionary.

    Parameters
    ----------
    module_registry : dict[str, nn.Module]
        Keyed module registry from ``SwinProfiler``.
    ptq_results : dict
        Simulation output from ``run_ptq_simulation``.
    agg_stats : dict
        Aggregated statistics from ``SwinProfiler.aggregate()``.

    Returns
    -------
    recommendations : dict[str, dict]
        One entry per module key, each with
        ``bits``, ``best_act_tech``, ``best_wgt_tech``, ``justification``.
    """
    recommendations: dict[str, dict[str, Any]] = {}
    for key in module_registry:
        recommendations[key] = recommend_bits(
            key,
            ptq_results.get(key, {}),
            agg_stats,
        )

    # Summary print
    bit_counts = Counter(v["bits"] for v in recommendations.values())
    print("Bit-width distribution across all monitored sub-modules:")
    for b in sorted(bit_counts):
        print(f"  {b}-bit : {bit_counts[b]} modules")
    print()

    # Sample justifications
    for k in list(recommendations.keys())[:4]:
        r = recommendations[k]
        print(f"[{k}]")
        print(f"  → {r['bits']}-bit | act: {r['best_act_tech']} | wgt: {r['best_wgt_tech']}")
        print(f"  {r['justification'][:120]}...")
        print()

    return recommendations
