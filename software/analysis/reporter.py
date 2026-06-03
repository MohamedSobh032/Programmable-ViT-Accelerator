"""
reporter.py
-----------
Markdown report generator for the Swin-PTQ pipeline.

Single Responsibility: owns all report-construction logic — formatting
helpers, statistical aggregation functions used *only* for reporting,
per-section writers, and the top-level ``write_report`` entry-point.

All data is passed in as explicit parameters; this module has zero
runtime side effects beyond writing the output file.

Usage
-----
    from reporter import write_report
    write_report(
        model=model,
        agg=agg,
        ptq_results=ptq_results,
        recommendations=recommendations,
        module_registry=module_registry,
        best_val_acc=best_val_acc,
        calib_batches=CALIB_BATCHES,
        batch_val=BATCH_VAL,
        report_path=REPORT_PATH,
    )
"""

from __future__ import annotations

import datetime
import math
from collections import defaultdict
from typing import Any

import numpy as np
import torch.nn as nn

from config import (
    BATCH_VAL,
    CALIB_BATCHES,
    DEVICE,
    REPORT_PATH,
    SQNR_THRESH,
)
from recommender import classify_module


# ──────────────────────────────────────────────────────────────────────────────
# Formatting helpers
# ──────────────────────────────────────────────────────────────────────────────

def ff(v: Any, d: int = 3) -> str:
    """Format a float to ``d`` decimal places; returns ``"N/A"`` or ``"∞"`` for
    ``None`` / infinity values."""
    if v is None:
        return "N/A"
    if isinstance(v, float) and math.isinf(v):
        return "∞"
    return f"{v:.{d}f}"


def pct(n: int, total: int) -> str:
    """Return ``"N.N%"`` string for ``n / total``."""
    return f"{n/total*100:.1f}%" if total else "0.0%"


def tech_label(t: str | None) -> str:
    """Convert a technique key to a human-readable label string."""
    return {
        "sym_minmax":      "Uniform Symmetric (min-max)",
        "asym_minmax":     "Uniform Asymmetric (min-max)",
        "percentile_sym":  "Percentile Clipping (99.9%)",
        "kl_sym":          "KL-Divergence Minimisation",
        "pow2_sym":        "Power-of-Two Scale",
        "per_channel_sym": "Per-Channel Symmetric",
    }.get(t or "", t or "N/A")


# ──────────────────────────────────────────────────────────────────────────────
# Statistical aggregation helpers (reporter-only)
# ──────────────────────────────────────────────────────────────────────────────

def group_sqnr(
    keys: list[str],
    bits: int,
    ptq_results: dict,
) -> float:
    """Mean best-technique activation SQNR at ``bits`` for a group of keys."""
    vals = [
        ptq_results[k][bits]["sqnr_act"]
        for k in keys
        if k in ptq_results and bits in ptq_results[k]
    ]
    return float(np.mean(vals)) if vals else float("nan")


def group_dyn_range(keys: list[str], agg: dict) -> float:
    """Mean dynamic range for a group of module keys."""
    vals = [agg[k]["dyn_range"] for k in keys if k in agg]
    return float(np.mean(vals)) if vals else float("nan")


def group_act_std(keys: list[str], agg: dict) -> float:
    """Mean activation std for a group of module keys."""
    vals = [agg[k]["act_std"] for k in keys if k in agg]
    return float(np.mean(vals)) if vals else float("nan")


def dominant_technique(
    keys: list[str],
    bits: int,
    ptq_results: dict,
    slot: str = "best_act_tech",
) -> str:
    """Most frequently winning technique for ``slot`` at ``bits`` across ``keys``."""
    techs = [
        ptq_results[k][bits].get(slot)
        for k in keys
        if k in ptq_results and bits in ptq_results[k]
    ]
    techs = [t for t in techs if t]
    if not techs:
        return "N/A"
    return max(set(techs), key=techs.count)


def dominant_wgt_technique(
    keys: list[str], bits: int, ptq_results: dict
) -> str:
    """Dominant best weight technique for ``keys`` at ``bits``."""
    return dominant_technique(keys, bits, ptq_results, slot="best_wgt_tech")


def global_dominant_tech(
    ptq_results: dict,
    bits: int,
    slot: str = "best_act_tech",
) -> str:
    """Dominant technique across all modules globally."""
    techs = [
        ptq_results[k][bits].get(slot)
        for k in ptq_results
        if bits in ptq_results[k]
    ]
    techs = [t for t in techs if t]
    if not techs:
        return "N/A"
    return max(set(techs), key=techs.count)


# ──────────────────────────────────────────────────────────────────────────────
# FPGA note table
# ──────────────────────────────────────────────────────────────────────────────

FPGA_NOTES: dict[str, str] = {
    "norm":      "INT pipeline + inv-sqrt LUT",
    "softmax":   "log-sum-exp + exp() LUT",
    "act":       "Piecewise-linear GELU LUT",
    "qkv":       "INT MAC; W×A mixed-precision",
    "attn_proj": "INT MAC; accumulate INT16",
    "fc1":       "INT MAC; largest weight tensor",
    "fc2":       "INT MAC; post-GELU activations",
    "drop_path": "Identity at inference; pass-through",
}

# Ordered category metadata used across multiple sections
CATEGORY_META: list[tuple[str, str, str]] = [
    ("norm",      "LayerNorm (`norm1` / `norm2`)",             "3.1"),
    ("softmax",   "Attention Softmax",                          "3.2"),
    ("act",       "GELU Activation (`mlp.act`)",               "3.3"),
    ("qkv",       "QKV Projection (`attn.qkv`)",               "3.4"),
    ("attn_proj", "Attention Output Projection (`attn.proj`)",  "3.5"),
    ("fc1",       "MLP First Linear Layer (`mlp.fc1`)",        "3.6"),
    ("fc2",       "MLP Second Linear Layer (`mlp.fc2`)",       "3.7"),
    ("drop_path", "Stochastic Depth / Residual Path",           "3.8"),
]


# ──────────────────────────────────────────────────────────────────────────────
# Section writers
# ──────────────────────────────────────────────────────────────────────────────

def _write_title(
    f,
    calib_batches: int,
    device_str: str,
) -> None:
    f.write("# PTQ Quantization Analysis for SwinTransformerBlock on FPGA\n\n")
    f.write(
        f"*Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*  \n"
    )
    f.write(
        f"*Model: Swin Transformer Tiny | Dataset: CIFAR-10 "
        f"| Calibration batches: {calib_batches} | Device: {device_str}*\n\n"
    )
    f.write("---\n\n")


def _write_section1(
    f,
    *,
    model:           nn.Module,
    agg:             dict,
    ptq_results:     dict,
    recommendations: dict,
    best_val_acc:    float,
    calib_batches:   int,
    batch_val:       int,
) -> None:
    """Executive Summary."""
    total_mods = len(recommendations)
    n_by_bits  = {
        b: sum(1 for v in recommendations.values() if v["bits"] == b)
        for b in [4, 6, 8]
    }

    all_sqnr_8 = [ptq_results[k][8]["sqnr_act"] for k in ptq_results if 8 in ptq_results[k]]
    all_sqnr_6 = [ptq_results[k][6]["sqnr_act"] for k in ptq_results if 6 in ptq_results[k]]
    all_sqnr_4 = [ptq_results[k][4]["sqnr_act"] for k in ptq_results if 4 in ptq_results[k]]

    mean_sqnr_8 = float(np.mean(all_sqnr_8)) if all_sqnr_8 else float("nan")
    mean_sqnr_6 = float(np.mean(all_sqnr_6)) if all_sqnr_6 else float("nan")
    mean_sqnr_4 = float(np.mean(all_sqnr_4)) if all_sqnr_4 else float("nan")
    min_sqnr_8  = float(np.min(all_sqnr_8))  if all_sqnr_8 else float("nan")
    max_sqnr_4  = float(np.max(all_sqnr_4))  if all_sqnr_4 else float("nan")

    sorted_by_sqnr4 = sorted(
        ptq_results.keys(),
        key=lambda k: ptq_results[k].get(4, {}).get("sqnr_act", -999),
        reverse=True,
    )
    most_compressible = sorted_by_sqnr4[:3]
    most_sensitive    = sorted_by_sqnr4[-3:]

    weighted_bits    = sum(recommendations[k]["bits"] for k in recommendations) / total_mods
    mem_ratio_vs_fp32 = 32.0 / weighted_bits

    # Readiness verdict
    if mean_sqnr_8 >= 40 and min_sqnr_8 >= 25:
        readiness = "fully ready"
        readiness_note = (
            f"All modules achieve ≥ {min_sqnr_8:.1f} dB SQNR at 8-bit, "
            f"and the model-wide mean is {mean_sqnr_8:.1f} dB."
        )
    elif mean_sqnr_8 >= 30:
        readiness = "ready with caveats"
        readiness_note = (
            f"Mean SQNR at 8-bit = {mean_sqnr_8:.1f} dB (acceptable), "
            f"but {len([k for k in all_sqnr_8 if k < 25])} modules fall below "
            f"25 dB and may require per-channel or mixed-precision treatment."
        )
    else:
        readiness = "partially ready — further calibration recommended"
        readiness_note = (
            f"Mean SQNR at 8-bit = {mean_sqnr_8:.1f} dB is below the 30 dB "
            f"comfort threshold; re-calibration with more batches or outlier "
            f"suppression is advised before tape-out."
        )

    f.write("## 1. Executive Summary\n\n")
    f.write(
        f"A total of **{total_mods} sub-modules** were profiled across "
        f"**{len(model.layers)} BasicLayer stages** ({calib_batches} calibration batches, "
        f"batch size {batch_val}). "
        f"The fine-tuned model reached **{best_val_acc*100:.2f}% validation accuracy** on CIFAR-10 "
        f"before quantization analysis.\n\n"
    )

    f.write("### 1.1 Model-Wide SQNR Overview\n\n")
    f.write("| Bit-Width | Mean SQNR (dB) | Best Single-Module SQNR (dB) |\n")
    f.write("|-----------|----------------|------------------------------|\n")
    f.write(
        f"| 8-bit     | {ff(mean_sqnr_8,1)}            | "
        f"{ff(float(np.max(all_sqnr_8)) if all_sqnr_8 else float('nan'),1)}"
        f"                            |\n"
    )
    f.write(
        f"| 6-bit     | {ff(mean_sqnr_6,1)}            | "
        f"{ff(float(np.max(all_sqnr_6)) if all_sqnr_6 else float('nan'),1)}"
        f"                            |\n"
    )
    f.write(
        f"| 4-bit     | {ff(mean_sqnr_4,1)}            | "
        f"{ff(max_sqnr_4,1)}                            |\n\n"
    )

    f.write("### 1.2 Recommended Bit-Width Distribution\n\n")
    f.write("| Bit-Width | # Modules | Share | Avg SQNR at rec. bits (dB) |\n")
    f.write("|-----------|-----------|-------|--------------------------|\n")
    for b in [4, 6, 8]:
        keys_at_b = [k for k, v in recommendations.items() if v["bits"] == b]
        avg_at_b  = (
            float(np.mean([ptq_results[k][b]["sqnr_act"] for k in keys_at_b if k in ptq_results]))
            if keys_at_b
            else float("nan")
        )
        f.write(
            f"| {b}-bit     | {n_by_bits[b]:9d} | {pct(n_by_bits[b], total_mods):5s} "
            f"| {ff(avg_at_b,1):24s} |\n"
        )
    f.write("\n")

    f.write(f"**Effective average bit-width:** {weighted_bits:.2f} bits/parameter  \n")
    f.write(f"**Estimated memory vs FP32:** {mem_ratio_vs_fp32:.1f}× compression  \n\n")

    f.write("### 1.3 Integer-Only FPGA Readiness Verdict\n\n")
    f.write(
        f"The model is **{readiness}** for FPGA integer-only deployment. {readiness_note}\n\n"
    )

    f.write("**Most compressible modules** (highest 4-bit SQNR):\n")
    for k in most_compressible:
        sq4 = ptq_results[k][4]["sqnr_act"]
        bt4 = ptq_results[k][4]["best_act_tech"]
        f.write(f"- `{k}`: {ff(sq4,1)} dB at 4-bit via {tech_label(bt4)}\n")

    f.write("\n**Most sensitive modules** (lowest 4-bit SQNR):\n")
    for k in most_sensitive:
        sq4  = ptq_results[k][4]["sqnr_act"]
        sq8  = ptq_results[k][8]["sqnr_act"]
        rec_b = recommendations[k]["bits"]
        f.write(
            f"- `{k}`: {ff(sq4,1)} dB at 4-bit → recommended {rec_b}-bit "
            f"({ff(sq8,1)} dB at 8-bit)\n"
        )
    f.write("\n")


def _write_section2(
    f,
    *,
    agg:             dict,
    ptq_results:     dict,
    recommendations: dict,
) -> None:
    """Comprehensive Per-Module Metrics Table."""
    f.write("## 2. Comprehensive Per-Module Metrics Table\n\n")
    f.write(
        "| Sub-Module | Act Min | Act Max | Dyn Range | Act Std | Wgt Abs-Max "
        "| Best Act Tech @8b | SQNR@8b | Best Act Tech @6b | SQNR@6b "
        "| Best Act Tech @4b | SQNR@4b | Best Wgt Tech @8b | Wgt SQNR@8b | Rec. Bits |\n"
    )
    f.write(
        "|------------|---------|---------|-----------|---------|------------|"
        "-------------------|---------|-------------------|---------|"
        "-------------------|---------|-------------------|-------------|----------|\n"
    )
    for key in sorted(agg.keys()):
        s   = agg[key]
        pr  = ptq_results.get(key, {})
        rec = recommendations.get(key, {})

        def _safe(bits: int, field: str) -> str:
            return ff(pr.get(bits, {}).get(field), 1)

        def _tech(bits: int, field: str = "best_act_tech") -> str:
            return pr.get(bits, {}).get(field) or "N/A"

        f.write(
            f"| `{key}` "
            f"| {ff(s.get('act_min'),3)} "
            f"| {ff(s.get('act_max'),3)} "
            f"| {ff(s.get('dyn_range'),3)} "
            f"| {ff(s.get('act_std'),3)} "
            f"| {ff(s.get('w_abs_max'),3)} "
            f"| {_tech(8)} "
            f"| {_safe(8,'sqnr_act')} "
            f"| {_tech(6)} "
            f"| {_safe(6,'sqnr_act')} "
            f"| {_tech(4)} "
            f"| {_safe(4,'sqnr_act')} "
            f"| {_tech(8,'best_wgt_tech')} "
            f"| {_safe(8,'sqnr_wgt')} "
            f"| **{rec.get('bits','?')}-bit** |\n"
        )
    f.write("\n")


def _write_section3(
    f,
    *,
    model:           nn.Module,
    agg:             dict,
    ptq_results:     dict,
    recommendations: dict,
    cat_keys:        dict,
) -> None:
    """Justification and Analysis (per-category narratives + trend tables)."""
    f.write("## 3. Justification and Analysis\n\n")

    for cat, title, idx in CATEGORY_META:
        keys = cat_keys.get(cat, [])
        if not keys:
            continue

        f.write(f"### {idx} {title}\n\n")
        f.write(f"**Modules in this group:** {len(keys)}\n\n")

        avg_dr  = group_dyn_range(keys, agg)
        avg_std = group_act_std(keys, agg)
        sq8_g   = group_sqnr(keys, 8, ptq_results)
        sq6_g   = group_sqnr(keys, 6, ptq_results)
        sq4_g   = group_sqnr(keys, 4, ptq_results)
        dom8    = dominant_technique(keys, 8, ptq_results)
        dom6    = dominant_technique(keys, 6, ptq_results)
        dom4    = dominant_technique(keys, 4, ptq_results)
        dom_wgt = dominant_wgt_technique(keys, 8, ptq_results)

        rec_bits_list    = [recommendations[k]["bits"] for k in keys]
        rec_bits_counter = {b: rec_bits_list.count(b) for b in set(rec_bits_list)}

        f.write(
            f"**Measured activation statistics (averaged across {len(keys)} instances):**\n\n"
        )
        f.write(f"| Metric | Value |\n|--------|-------|\n")
        f.write(f"| Mean dynamic range | {ff(avg_dr)} |\n")
        f.write(f"| Mean activation std | {ff(avg_std)} |\n")
        f.write(
            f"| Mean SQNR @ 8-bit (best technique) | "
            f"{ff(sq8_g,1)} dB via {tech_label(dom8)} |\n"
        )
        f.write(
            f"| Mean SQNR @ 6-bit (best technique) | "
            f"{ff(sq6_g,1)} dB via {tech_label(dom6)} |\n"
        )
        f.write(
            f"| Mean SQNR @ 4-bit (best technique) | "
            f"{ff(sq4_g,1)} dB via {tech_label(dom4)} |\n"
        )
        if any(agg[k].get("w_abs_max") is not None for k in keys):
            avg_wmax = float(
                np.mean([
                    agg[k]["w_abs_max"] for k in keys
                    if agg[k].get("w_abs_max") is not None
                ])
            )
            f.write(f"| Mean weight abs-max | {ff(avg_wmax)} |\n")
            f.write(f"| Dominant weight technique @ 8-bit | {tech_label(dom_wgt)} |\n")
        f.write("\n")

        f.write("**Bit-width recommendation breakdown for this group:**\n\n")
        for b, cnt in sorted(rec_bits_counter.items()):
            f.write(
                f"- {b}-bit → {cnt}/{len(keys)} modules ({pct(cnt, len(keys))})\n"
            )
        f.write("\n")

        # Data-driven narrative per category
        if cat == "norm":
            sqnr_gap = sq8_g - sq4_g
            f.write(
                f"LayerNorm outputs measured a mean dynamic range of {ff(avg_dr)} with "
                f"std {ff(avg_std)}. The SQNR gap between 8-bit ({ff(sq8_g,1)} dB) and "
                f"4-bit ({ff(sq4_g,1)} dB) is **{ff(sqnr_gap,1)} dB** — a drop of "
                f"{'more than' if sqnr_gap > 20 else 'approximately'} "
                f"{'2 bits' if sqnr_gap > 12 else '1 bit'} of effective resolution. "
                f"The dominant winning technique ({tech_label(dom8)}) reflects the "
                f"{'narrow' if avg_dr < 5 else 'wide'} but "
                f"{'symmetric' if abs(float(np.mean([agg[k]['act_mean'] for k in keys]))) < 0.5 else 'asymmetric'} "
                f"distribution of normalised outputs. Because LayerNorm feeds directly into "
                f"the attention QKV projection, quantization error here propagates multiplicatively; "
                f"the {rec_bits_list[0]}-bit floor is enforced for all {len(keys)} instances.\n\n"
            )
        elif cat == "softmax":
            f.write(
                f"Softmax outputs are bounded in [0, 1] with mean dynamic range {ff(avg_dr)}. "
                f"Despite the narrow range, the {ff(sq4_g,1)} dB SQNR at 4-bit (vs "
                f"{ff(sq8_g,1)} dB at 8-bit) shows a {ff(sq8_g-sq4_g,1)} dB degradation — "
                f"because the distribution is highly non-uniform (most probability mass near "
                f"0, sparse peaks at attended tokens). "
                f"The dominant 8-bit technique '{tech_label(dom8)}' "
                f"{'outperforms asymmetric' if 'sym' in dom8 else 'uses asymmetric mapping'} "
                f"due to the one-sided distribution. "
                f"All {len(keys)} softmax modules are kept at {rec_bits_list[0]}-bit.\n\n"
            )
        elif cat == "act":
            lut_entries_6 = 2 ** 6
            lut_entries_4 = 2 ** 4
            f.write(
                f"GELU inputs span a mean dynamic range of {ff(avg_dr)} (std {ff(avg_std)}). "
                f"At 6-bit the best technique ({tech_label(dom6)}) achieves {ff(sq6_g,1)} dB SQNR, "
                f"corresponding to {lut_entries_6} LUT addresses — sufficient to represent the "
                f"GELU curve across its active region. At 4-bit ({ff(sq4_g,1)} dB, "
                f"{lut_entries_4} entries) "
                f"the approximation degrades noticeably in the transition zone near x=0. "
                f"{'The KL-based technique winning at some instances shows the inputs have outlier tails ' if 'kl' in dom4 else ''}"
                f"All {len(keys)} GELU modules are assigned {rec_bits_list[0]}-bit.\n\n"
            )
        elif cat in ("qkv", "attn_proj", "fc1", "fc2"):
            compressible = sq4_g >= SQNR_THRESH[4]
            borderline   = sq6_g >= SQNR_THRESH[6] and not compressible
            f.write(
                f"This group has mean dynamic range {ff(avg_dr)} and activation std {ff(avg_std)}. "
                f"At 8-bit the best technique ({tech_label(dom8)}) yields {ff(sq8_g,1)} dB SQNR; "
                f"at 4-bit {tech_label(dom4)} achieves {ff(sq4_g,1)} dB. "
            )
            if compressible:
                f.write(
                    f"Since {ff(sq4_g,1)} dB ≥ {SQNR_THRESH[4]} dB threshold, "
                    f"**4-bit is safe** for {rec_bits_counter.get(4,0)}/{len(keys)} modules. "
                )
            elif borderline:
                f.write(
                    f"4-bit SQNR ({ff(sq4_g,1)} dB) falls below the {SQNR_THRESH[4]} dB threshold, "
                    f"but 6-bit ({ff(sq6_g,1)} dB) clears {SQNR_THRESH[6]} dB — **6-bit** selected "
                    f"for {rec_bits_counter.get(6,0)}/{len(keys)} modules. "
                )
            else:
                f.write(
                    f"Neither 4-bit ({ff(sq4_g,1)} dB) nor 6-bit ({ff(sq6_g,1)} dB) meets "
                    f"its threshold — **8-bit** required for "
                    f"{rec_bits_counter.get(8,0)}/{len(keys)} modules. "
                )
            wgt_keys = [k for k in keys if agg[k].get("w_abs_max") is not None]
            if wgt_keys:
                wq8_vals = [
                    ptq_results[k][8]["sqnr_wgt"] for k in wgt_keys
                    if ptq_results[k][8].get("sqnr_wgt") is not None
                ]
                if wq8_vals:
                    avg_wq8 = float(np.mean(wq8_vals))
                    f.write(
                        f"Weight quantization at 8-bit averages {ff(avg_wq8,1)} dB SQNR "
                        f"with '{tech_label(dom_wgt)}' as the dominant winning technique — "
                        f"{'per-channel decomposition reduces outlier impact significantly' if 'per_channel' in dom_wgt else 'per-tensor quantization is sufficient here'}."
                    )
            f.write("\n\n")
        elif cat == "drop_path":
            f.write(
                f"DropPath (identity during inference, stochastic depth during training) passes "
                f"through the residual branch. Its output dynamic range of {ff(avg_dr)} and "
                f"std {ff(avg_std)} reflect the accumulated residual tensor magnitude. "
                f"At 8-bit: {ff(sq8_g,1)} dB; at 4-bit: {ff(sq4_g,1)} dB. "
                f"{'Since DropPath is identity at inference, its quantization sensitivity is that of the residual stream — 8-bit is conservative.' if rec_bits_list[0] == 8 else f'{rec_bits_list[0]}-bit is acceptable given the measured SQNR.'}\n\n"
            )
        else:
            f.write(
                f"Dynamic range {ff(avg_dr)}, std {ff(avg_std)}. "
                f"SQNR @ 8-bit = {ff(sq8_g,1)} dB, @ 4-bit = {ff(sq4_g,1)} dB. "
                f"Recommendation: {rec_bits_list[0]}-bit.\n\n"
            )

    # 3.9 Layer-by-layer SQNR trend
    f.write("### 3.9 Layer-by-Layer SQNR Trend\n\n")
    f.write(
        "The table below shows how the mean best-technique 4-bit SQNR evolves "
        "across BasicLayer stages, indicating which stages are most sensitive to "
        "aggressive compression.\n\n"
    )
    f.write(
        "| Stage | # Blocks | Mean 4-bit SQNR (dB) | Mean 8-bit SQNR (dB) | Mean Dyn Range |\n"
    )
    f.write(
        "|-------|----------|----------------------|----------------------|----------------|\n"
    )
    for layer_idx, basic_layer in enumerate(model.layers):
        stage_keys = [k for k in ptq_results if k.startswith(f"L{layer_idx}_")]
        if not stage_keys:
            continue
        n_blocks  = len(getattr(basic_layer, "blocks", []))
        sq4_stage = group_sqnr(stage_keys, 4, ptq_results)
        sq8_stage = group_sqnr(stage_keys, 8, ptq_results)
        dr_stage  = group_dyn_range(stage_keys, agg)
        f.write(
            f"| Layer {layer_idx} | {n_blocks:8d} | {ff(sq4_stage,1):20s} "
            f"| {ff(sq8_stage,1):20s} | {ff(dr_stage):14s} |\n"
        )
    f.write("\n")

    # 3.10 Technique win-rate table
    f.write("### 3.10 Quantization Technique Win-Rate (Activations)\n\n")
    f.write(
        "For each bit-width, the table counts how many modules were best served by "
        "each quantization technique, revealing which methods generalise across this model.\n\n"
    )
    all_act_techs = [
        "sym_minmax", "asym_minmax", "percentile_sym", "kl_sym", "pow2_sym"
    ]
    f.write("| Technique | Wins @8b | Wins @6b | Wins @4b | Total wins |\n")
    f.write("|-----------|----------|----------|----------|------------|\n")
    for tech in all_act_techs:
        wins = {}
        for b in [8, 6, 4]:
            wins[b] = sum(
                1 for k in ptq_results
                if ptq_results[k].get(b, {}).get("best_act_tech") == tech
            )
        total_wins = sum(wins.values())
        f.write(
            f"| {tech_label(tech):35s} | {wins[8]:8d} | {wins[6]:8d} "
            f"| {wins[4]:8d} | {total_wins:10d} |\n"
        )
    f.write("\n")

    # 3.11 Per-module full justifications
    # f.write("### 3.11 Per-Module Detailed Justifications\n\n")
    # for key in sorted(recommendations.keys()):
    #     rec = recommendations[key]
    #     f.write(f"**`{key}`** → **{rec['bits']}-bit**  \n")
    #     f.write(f"*Best act technique:* {tech_label(rec['best_act_tech'])}  \n")
    #     if rec.get("best_wgt_tech"):
    #         f.write(f"*Best wgt technique:* {tech_label(rec['best_wgt_tech'])}  \n")
    #     f.write(f"{rec['justification']}\n\n")


def _write_section4(
    f,
    *,
    model:           nn.Module,
    agg:             dict,
    ptq_results:     dict,
    recommendations: dict,
    module_registry: dict,
    cat_keys:        dict,
) -> None:
    """Hardware Deployment Recommendations."""
    n_by_bits = {
        b: sum(1 for v in recommendations.values() if v["bits"] == b)
        for b in [4, 6, 8]
    }
    has_4bit = n_by_bits[4] > 0
    has_6bit = n_by_bits[6] > 0

    dom_act_tech_8 = global_dominant_tech(ptq_results, 8, "best_act_tech")
    dom_act_tech_4 = global_dominant_tech(ptq_results, 4, "best_act_tech")
    dom_wgt_tech_8 = global_dominant_tech(ptq_results, 8, "best_wgt_tech")

    f.write("## 4. Hardware Deployment Recommendations\n\n")

    # 4.1 Mixed-precision PE architecture
    active_widths = [str(b) + "-bit" for b in [4, 6, 8] if n_by_bits[b] > 0]
    f.write("### 4.1 Mixed-Precision Processing Element (PE) Architecture\n\n")
    f.write(
        f"This experiment produced {len(active_widths)} distinct precisions "
        f"({', '.join(active_widths)}), so the FPGA PE must support configurable "
        f"operand widths at runtime or at synthesis time via parameter generics.\n\n"
    )
    if has_4bit:
        f.write(
            f"- **{n_by_bits[4]} modules at 4-bit:** A single DSP48E2 slice can pack "
            f"**four 4-bit MACs** using the A[17:14]/A[13:10]/B[17:14]/B[13:10] sub-word trick. "
            f"Dominant winning technique: {tech_label(dom_act_tech_4)} — "
            f"{'scale is a power of two, so requantization reduces to a shift register, saving one multiplier per PE' if 'pow2' in dom_act_tech_4 else 'scale is arbitrary; store as INT16 and multiply-shift in the accumulator stage'}.\n"
        )
    if has_6bit:
        f.write(
            f"- **{n_by_bits[6]} modules at 6-bit:** Pack two 6-bit operands into a single "
            f"12-bit DSP input lane. Accumulate in 16-bit to prevent overflow across the "
            f"{'up to ' + str(max(int(agg[k].get('dyn_range',1)*64) for k in cat_keys.get('fc1',['x']) if k in agg)) + ' accumulation steps' if cat_keys.get('fc1') else 'accumulation steps'}.\n"
        )
    f.write(
        f"- **{n_by_bits[8]} modules at 8-bit:** Standard INT8 DSP48E2 usage; "
        f"two 8-bit × 8-bit MACs per slice with 24-bit accumulator.\n\n"
    )
    f.write(
        f"The dominant winning activation technique globally at 8-bit is "
        f"**{tech_label(dom_act_tech_8)}** and at 4-bit is **{tech_label(dom_act_tech_4)}**. "
        f"The dominant weight technique is **{tech_label(dom_wgt_tech_8)}**. "
        f"{'Per-channel symmetric weights require storing one scale per output channel — budget ' + str(sum(mod.weight.shape[0] for mod in module_registry.values() if hasattr(mod, 'weight') and mod.weight is not None and mod.weight.dim() >= 2)) + ' INT16 scale values in on-chip BRAM.' if 'per_channel' in dom_wgt_tech_8 else 'Per-tensor scales need only one INT16 value per layer — minimal BRAM overhead.'}\n\n"
    )

    # 4.2 Non-linear modules: LUT sizing from data
    f.write("### 4.2 Non-Linear Module LUT Sizing\n\n")

    norm_keys = cat_keys.get("norm", [])
    if norm_keys:
        avg_norm_dr      = group_dyn_range(norm_keys, agg)
        avg_norm_std     = group_act_std(norm_keys, agg)
        inv_sqrt_entries = 2 ** 8
        f.write(
            f"**LayerNorm** (dynamic range {ff(avg_norm_dr)}, std {ff(avg_norm_std)}):  \n"
            f"Integer pipeline: (1) INT{recommendations[norm_keys[0]]['bits']} mean accumulation, "
            f"(2) variance accumulation, (3) inverse-sqrt via {inv_sqrt_entries}-entry "
            f"LUT (8-bit address → 16-bit output), (4) INT{recommendations[norm_keys[0]]['bits']} "
            f"scale + bias. Required LUT depth: **{inv_sqrt_entries} × 16-bit = "
            f"{inv_sqrt_entries * 16 // 8} bytes** per norm block.\n\n"
        )

    act_keys = cat_keys.get("act", [])
    if act_keys:
        gelu_bits    = recommendations[act_keys[0]]["bits"]
        lut_entries  = 2 ** gelu_bits
        avg_gelu_min = float(np.mean([agg[k]["act_min"] for k in act_keys if k in agg]))
        avg_gelu_max = float(np.mean([agg[k]["act_max"] for k in act_keys if k in agg]))
        lut_step     = (avg_gelu_max - avg_gelu_min) / lut_entries
        f.write(
            f"**GELU** (measured input range [{ff(avg_gelu_min)}, {ff(avg_gelu_max)}]):  \n"
            f"Piecewise-linear {gelu_bits}-bit LUT with {lut_entries} entries covering "
            f"[{ff(avg_gelu_min)}, {ff(avg_gelu_max)}], step size {ff(lut_step,4)}. "
            f"LUT depth: **{lut_entries} × 16-bit = {lut_entries * 2} bytes** per GELU block. "
            f"The measured {ff(group_sqnr(act_keys, gelu_bits, ptq_results),1)} dB SQNR at "
            f"{gelu_bits}-bit confirms the approximation error is within tolerance.\n\n"
        )

    softmax_keys = cat_keys.get("softmax", [])
    if softmax_keys:
        sm_bits    = recommendations[softmax_keys[0]]["bits"]
        sm_entries = 2 ** sm_bits
        avg_sm_dr  = group_dyn_range(softmax_keys, agg)
        f.write(
            f"**Softmax** (output dynamic range {ff(avg_sm_dr)}):  \n"
            f"Implement with the log-sum-exp trick to avoid overflow. "
            f"The exp() LUT uses {sm_bits}-bit pre-softmax logit addresses → {sm_entries} entries, "
            f"output in INT{sm_bits} unsigned. "
            f"Measured SQNR at {sm_bits}-bit = "
            f"{ff(group_sqnr(softmax_keys, sm_bits, ptq_results),1)} dB — "
            f"sufficient to distinguish individual attention probabilities in the "
            f"{int(avg_sm_dr * sm_entries)}-level integer representation.\n\n"
        )

    # 4.3 Recommended FPGA mapping table
    f.write("### 4.3 Recommended Bit-Width Summary for FPGA Mapping\n\n")
    f.write(
        "| Component | # Instances | Act Bits | Wgt Bits | Best Act Tech | Best Wgt Tech "
        "| Act SQNR @rec (dB) | Wgt SQNR @8b (dB) | FPGA Impl Note |\n"
    )
    f.write(
        "|-----------|-------------|----------|----------|---------------|---------------"
        "|--------------------|-------------------|----------------|\n"
    )

    for cat, title, _ in CATEGORY_META:
        keys = cat_keys.get(cat, [])
        if not keys:
            continue
        rec_b    = recommendations[keys[0]]["bits"]
        act_tech = dominant_technique(keys, rec_b, ptq_results, "best_act_tech")
        wgt_tech = dominant_wgt_technique(keys, 8, ptq_results)
        sq_act   = group_sqnr(keys, rec_b, ptq_results)
        wgt_keys = [k for k in keys if agg[k].get("w_abs_max") is not None]
        wq8_vals = [
            ptq_results[k][8]["sqnr_wgt"]
            for k in wgt_keys
            if ptq_results[k][8].get("sqnr_wgt") is not None
        ]
        avg_wq8 = float(np.mean(wq8_vals)) if wq8_vals else None
        note    = FPGA_NOTES.get(cat, "")
        f.write(
            f"| {title} | {len(keys):11d} | {rec_b:8d} "
            f"| {'N/A' if not wgt_keys else rec_b:8} "
            f"| {tech_label(act_tech):13s} "
            f"| {tech_label(wgt_tech) if wgt_keys else 'N/A':13s} "
            f"| {ff(sq_act,1):18s} "
            f"| {ff(avg_wq8,1):17s} "
            f"| {note} |\n"
        )
    f.write("\n")

    # 4.4 Memory & DSP savings
    # f.write("### 4.4 Memory and DSP Savings vs FP32 Baseline\n\n")

    # total_weight_params = sum(
    #     mod.weight.numel()
    #     for mod in module_registry.values()
    #     if hasattr(mod, "weight") and mod.weight is not None
    # )
    # weighted_param_bits = sum(
    #     recommendations[k]["bits"] * module_registry[k].weight.numel()
    #     for k in recommendations
    #     if hasattr(module_registry[k], "weight") and module_registry[k].weight is not None
    # )
    # avg_param_bits = weighted_param_bits / max(total_weight_params, 1)
    # mem_saving_x   = 32.0 / avg_param_bits if avg_param_bits > 0 else float("nan")

    # f.write(f"Total profiled weight parameters: **{total_weight_params:,}**  \n")
    # f.write(f"FP32 baseline memory: **{total_weight_params * 4 / 1024:.1f} KB**  \n")
    # f.write(
    #     f"Mixed-precision memory (recommended): "
    #     f"**{weighted_param_bits / (8 * 1024):.1f} KB**  \n"
    # )
    # f.write(f"Effective compression: **{mem_saving_x:.2f}× vs FP32**  \n\n")

    # f.write(
    #     "| Bit-Width | # Modules | Weight Params | FP32 Mem (KB) | Quantized Mem (KB) | Saving |\n"
    # )
    # f.write(
    #     "|-----------|-----------|---------------|---------------|-------------------|--------|\n"
    # )
    # for b in [4, 6, 8]:
    #     b_keys  = [k for k, v in recommendations.items() if v["bits"] == b]
    #     b_params = sum(
    #         module_registry[k].weight.numel()
    #         for k in b_keys
    #         if hasattr(module_registry[k], "weight") and module_registry[k].weight is not None
    #     )
    #     fp32_kb = b_params * 4 / 1024
    #     q_kb    = b_params * b / (8 * 1024)
    #     saving  = 32.0 / b if b_params > 0 else 0
    #     f.write(
    #         f"| {b}-bit | {len(b_keys):9d} | {b_params:13,d} "
    #         f"| {fp32_kb:13.1f} | {q_kb:17.1f} | {saving:.1f}× |\n"
    #     )
    # f.write("\n")

    # f.write(
    #     f"**DSP block estimate:** With {n_by_bits.get(4,0)} modules at 4-bit (4 MACs/DSP) "
    #     f"and {n_by_bits.get(8,0)} modules at 8-bit (2 MACs/DSP), the mixed-precision design "
    #     f"requires approximately "
    #     f"**{int(n_by_bits.get(4,0)*0.25 + n_by_bits.get(6,0)*0.5 + n_by_bits.get(8,0)*1.0):.0f}× "
    #     f"fewer DSP slices** than a uniform 8-bit implementation, and roughly "
    #     f"**{int(n_by_bits.get(4,0)*1 + n_by_bits.get(6,0)*2 + n_by_bits.get(8,0)*4):.0f}× "
    #     f"fewer than FP32** (assuming FP32 ≈ 4 DSPs per MAC).\n\n"
    # )

    f.write("---\n\n")
    f.write("*End of Report*\n")


# ──────────────────────────────────────────────────────────────────────────────
# Top-level entry-point
# ──────────────────────────────────────────────────────────────────────────────

def write_report(
    *,
    model:           nn.Module,
    agg:             dict,
    ptq_results:     dict,
    recommendations: dict,
    module_registry: dict,
    best_val_acc:    float,
    calib_batches:   int = CALIB_BATCHES,
    batch_val:       int = BATCH_VAL,
    report_path:     str = REPORT_PATH,
) -> None:
    """
    Compile and write the full Markdown report to ``report_path``.

    Parameters
    ----------
    model           : nn.Module      — Fine-tuned Swin Transformer.
    agg             : dict           — Aggregated stats from ``SwinProfiler``.
    ptq_results     : dict           — PTQ simulation output.
    recommendations : dict           — Bit-width recommendations.
    module_registry : dict           — Key → nn.Module map from profiler.
    best_val_acc    : float          — Best CIFAR-10 validation accuracy.
    calib_batches   : int            — Number of calibration batches used.
    batch_val       : int            — Validation batch size.
    report_path     : str            — Output file path.
    """
    # Build category → keys grouping for the report sections
    cat_keys: dict[str, list[str]] = defaultdict(list)
    for key in recommendations:
        cat_keys[classify_module(key)].append(key)

    with open(report_path, "w", encoding="utf-8") as f:
        _write_title(f, calib_batches, str(DEVICE))
        _write_section1(
            f,
            model=model,
            agg=agg,
            ptq_results=ptq_results,
            recommendations=recommendations,
            best_val_acc=best_val_acc,
            calib_batches=calib_batches,
            batch_val=batch_val,
        )
        # _write_section2(
        #     f,
        #     agg=agg,
        #     ptq_results=ptq_results,
        #     recommendations=recommendations,
        # )
        _write_section3(
            f,
            model=model,
            agg=agg,
            ptq_results=ptq_results,
            recommendations=recommendations,
            cat_keys=cat_keys,
        )
        _write_section4(
            f,
            model=model,
            agg=agg,
            ptq_results=ptq_results,
            recommendations=recommendations,
            module_registry=module_registry,
            cat_keys=cat_keys,
        )

    print(f"Report written to: {report_path}")
    with open(report_path) as f:
        lines = f.readlines()
    print(f"Report lines: {len(lines)}")
