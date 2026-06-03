"""
Bit-width recommendation helpers for the Swin-PTQ pipeline.

The module groups profiler outputs into simple categories and uses SQNR
thresholds to pick a bit-width and quantization technique for each one.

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
    """Map a module key to a short category tag."""
    if "norm1" in key or "norm2" in key:
        return "norm"
    if "softmax" in key:
        return "softmax"
    if ".act" in key:
        return "act"          # GELU activation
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
    """Pick a bit-width and explain the choice for one module."""
    cat = classify_module(key)
    s   = agg_stats.get(key, {})

    dyn_range = s.get("dyn_range",  0.0)
    act_std   = s.get("act_std",    0.0)
    w_abs_max = s.get("w_abs_max",  None)

    # Small helpers for reading the PTQ results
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

    # Non-linear floor check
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

    # Linear and parametric modules: SQNR-driven decision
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
    """Apply the recommendation logic to every profiled module."""
    recommendations: dict[str, dict[str, Any]] = {}
    for key in module_registry:
        recommendations[key] = recommend_bits(
            key,
            ptq_results.get(key, {}),
            agg_stats,
        )

    # Print a short summary
    bit_counts = Counter(v["bits"] for v in recommendations.values())
    print("Bit-width distribution across all monitored sub-modules:")
    for b in sorted(bit_counts):
        print(f"  {b}-bit : {bit_counts[b]} modules")
    print()

    # Show a few sample justifications
    for k in list(recommendations.keys())[:4]:
        r = recommendations[k]
        print(f"[{k}]")
        print(f"  → {r['bits']}-bit | act: {r['best_act_tech']} | wgt: {r['best_wgt_tech']}")
        print(f"  {r['justification'][:120]}...")
        print()

    return recommendations
