#!/usr/bin/env python3
"""
visualize_quant_trace.py
========================
Standalone hardware-engineer-oriented log generator for quantized Swin-Transformer traces.

Usage:
    python visualize_quant_trace.py [trace_file.pkl] [output.log]

Defaults:
    trace_file : quant_trace.pkl
    output.log : quant_trace.log

Output:
    A structured .log file — NO terminal output except a single completion line.
"""

import sys
import pickle
import torch
from pathlib import Path
from datetime import datetime

# ─── CLI args ─────────────────────────────────────────────────────────────────
TRACE_FILE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("quant_trace.pkl")
LOG_FILE   = Path(sys.argv[2]) if len(sys.argv) > 2 else TRACE_FILE.with_suffix(".log")

# ─── Helpers ──────────────────────────────────────────────────────────────────

def _fmt_bytes(n: int) -> str:
    """Human-readable byte count."""
    if n >= 1024 ** 2:
        return f"{n / 1024**2:.3f} MB"
    if n >= 1024:
        return f"{n / 1024:.3f} KB"
    return f"{n} B"

def _fmt_shape(s) -> str:
    if s is None:
        return "N/A"
    return "(" + ", ".join(str(d) for d in s) + ")"

def _flatten_numeric(v):
    """Recursively flatten any nested list / tensor into a flat list of Python floats."""
    if v is None:
        return []
    # PyTorch tensor
    if hasattr(v, 'detach'):
        return v.detach().cpu().reshape(-1).tolist()
    # Plain scalar
    if isinstance(v, (int, float)):
        return [float(v)]
    # List or tuple — recurse
    if isinstance(v, (list, tuple)):
        out = []
        for item in v:
            out.extend(_flatten_numeric(item))
        return out
    # Fallback: try float cast
    try:
        return [float(v)]
    except (TypeError, ValueError):
        return []

def _fmt_scale(v) -> str:
    """Format a scale / zero-point value of any shape for log output."""
    if v is None:
        return "N/A"
    flat = _flatten_numeric(v)
    if len(flat) == 0:
        return repr(v)
    if len(flat) == 1:
        return f"{flat[0]:.8g}"
    if len(flat) <= 8:
        return "[" + ", ".join(f"{x:.6g}" for x in flat) + "]"
    return f"[min={min(flat):.6g}, max={max(flat):.6g}, len={len(flat)}]"

def _dtype_to_hw(dtype_str: str) -> str:
    """Map PyTorch dtype string to hardware-friendly label."""
    mapping = {
        "torch.float32": "float32 (FP32)",
        "torch.float16": "float16 (FP16)",
        "torch.int64":   "int64   (ACCUM)",
        "torch.int32":   "int32   (INT32)",
        "torch.int8":    "int8    (SIGNED)",
        "torch.uint8":   "uint8   (UNSIGNED)",
    }
    return mapping.get(dtype_str, dtype_str)

def _tensor_stats_block(td, indent=4) -> list:
    """Return lines describing a tensor_summary dict."""
    pad = " " * indent
    if td is None:
        return [f"{pad}(not available)"]
    lines = []
    lines.append(f"{pad}Shape   : {_fmt_shape(td.get('shape'))}")
    lines.append(f"{pad}Dtype   : {_dtype_to_hw(td.get('dtype',''))}")
    lines.append(f"{pad}Min     : {td.get('min', 'N/A'):.6g}")
    lines.append(f"{pad}Max     : {td.get('max', 'N/A'):.6g}")
    lines.append(f"{pad}Mean    : {td.get('mean','N/A'):.6g}")
    # Sample values — first 16 elements flattened
    data = td.get('data')
    if data is not None:
        flat = data.detach().cpu().reshape(-1)
        n_show = min(16, flat.numel())
        vals = [str(int(v)) if data.dtype in (torch.int8, torch.uint8, torch.int32, torch.int64)
                else f"{float(v):.5g}"
                for v in flat[:n_show]]
        ellipsis = " ..." if flat.numel() > n_show else ""
        lines.append(f"{pad}Sample  : [{', '.join(vals)}{ellipsis}]")
    return lines

def _sep(char="─", width=90) -> str:
    return char * width

def _header(title: str, char="═", width=90) -> list:
    bar = char * width
    return [bar, f"  {title}", bar]

# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    # Load trace
    if not TRACE_FILE.exists():
        sys.exit(f"ERROR: trace file not found: {TRACE_FILE}")

    with open(TRACE_FILE, "rb") as f:
        payload = pickle.load(f)

    trace    = payload["trace"]
    memory   = payload["memory"]
    logits   = payload.get("logits")
    pred_cls = payload.get("predicted_class")

    lines = []

    # ── File header ──────────────────────────────────────────────────────────
    lines += _header("QUANTIZED SWIN-TRANSFORMER  ·  HARDWARE VALIDATION TRACE LOG")
    lines.append(f"  Generated    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"  Trace source : {TRACE_FILE}")
    lines.append(f"  Traced layers: {len(trace)}")
    if pred_cls is not None:
        lines.append(f"  Predicted cls: {pred_cls}")
    if logits is not None:
        lines.append(f"  Logit range  : [{logits.min().item():.4f}, {logits.max().item():.4f}]")
    lines.append("")

    # ── Memory summary ────────────────────────────────────────────────────────
    lines += _header("MEMORY SUMMARY", char="═")
    lines.append(f"  Total parameter memory   : {_fmt_bytes(memory.get('total_param_bytes', 0))}")
    lines.append(f"  Total activation memory  : {_fmt_bytes(memory.get('total_activation_bytes', 0))}")
    lines.append(f"  Peak activation memory   : {_fmt_bytes(memory.get('peak_activation_bytes', 0))}")
    lines.append("")

    # Per-layer memory table
    lines.append("  Per-Layer Memory Breakdown:")
    lines.append(f"  {'Layer Name':<55} {'Weights':>12} {'Bias':>10} {'Activations':>14}")
    lines.append("  " + _sep("-", 95))
    per_layer = memory.get("per_layer", {})
    for lname, lmem in per_layer.items():
        short = lname[-54:] if len(lname) > 54 else lname
        lines.append(
            f"  {short:<55} "
            f"{_fmt_bytes(lmem.get('weight',0)):>12} "
            f"{_fmt_bytes(lmem.get('bias',0)):>10} "
            f"{_fmt_bytes(lmem.get('activation',0)):>14}"
        )
    lines.append("")

    # ── Per-module detail ─────────────────────────────────────────────────────
    lines += _header("PER-MODULE DETAIL", char="═")
    lines.append("")

    for idx, (mod_name, entry) in enumerate(trace.items()):
        mod_type = entry.get("module_type", "Unknown")

        lines.append(_sep("─"))
        lines.append(f"  [{idx:03d}]  {mod_name}")
        lines.append(f"         Type   : {mod_type}")
        lines.append(_sep("─"))

        # ── I/O Shape & Dtype ─────────────────────────────────────────────
        lines.append("  ── I/O ──────────────────────────────────────────────────────")
        lines.append(f"  Input  Shape : {_fmt_shape(entry.get('input_shape'))}")
        lines.append(f"  Input  DType : {_dtype_to_hw(entry.get('input_dtype',''))}")
        lines.append(f"  Output Shape : {_fmt_shape(entry.get('output_shape'))}")
        lines.append(f"  Output DType : {_dtype_to_hw(entry.get('output_dtype',''))}")
        lines.append("")

        # ── Precision summary ─────────────────────────────────────────────
        lines.append("  ── Precision Summary ────────────────────────────────────────")
        if mod_type in ("QConv2d", "QLinear"):
            lines.append("  Input  precision    : uint8  (0..255, asymmetric per-tensor)")
            lines.append("  Weight precision    : int8   (-127..127, symmetric per-channel)")
            lines.append("  Bias   precision    : int32  (includes zero-point correction)")
            lines.append("  Accum  precision    : int64  (mandatory for overflow safety)")
            lines.append("  Output precision    : uint8  (0..255, asymmetric per-tensor)")
        elif mod_type == "QIntGELU":
            lines.append("  Input  precision    : int8   (-128..127, asymmetric per-tensor)")
            lines.append("  Polynomial accum    : int32/int64 (quadratic product)")
            lines.append("  Output precision    : int8   (-128..127, asymmetric per-tensor)")
        elif mod_type == "QIntSoftmax":
            lines.append("  Input  precision    : int8   (signed, used for log2-domain exp)")
            lines.append("  Exp2   accum        : int64  (q_exp, fixed-point 2^n_exp scale)")
            lines.append("  Output precision    : float32  (power-of-2 probs renormalized)")
            lines.append("  Attention bits      : 4-bit (attn_q ∈ [0, 15])")
        elif mod_type == "QIntLayerNorm":
            lines.append("  Input  precision    : uint8  PTF per-channel (0..255)")
            lines.append("  Variance accum      : int64  (C*m2 - m1^2 requires int64)")
            lines.append("  Affine (gamma,beta) : float32 (folded into integer constants)")
            lines.append("  Output precision    : uint8  (0..255, asymmetric per-tensor)")
        lines.append("")

        # ── Quantization parameters ───────────────────────────────────────
        lines.append("  ── Quantization Parameters ──────────────────────────────────")
        s_in  = entry.get("scale_in")
        zp_in = entry.get("zp_in")
        s_out = entry.get("scale_out")
        zp_out= entry.get("zp_out")
        s_w   = entry.get("scale_w")
        zp_w  = entry.get("zp_w")
        alpha = entry.get("alpha")

        lines.append(f"  scale_in     : {_fmt_scale(s_in)}")
        lines.append(f"  zp_in        : {zp_in if zp_in is not None else 'N/A'}")
        lines.append(f"  scale_out    : {_fmt_scale(s_out)}")
        lines.append(f"  zp_out       : {zp_out if zp_out is not None else 'N/A'}")
        if s_w is not None:
            lines.append(f"  scale_w      : {_fmt_scale(s_w)}")
        if zp_w is not None:
            lines.append(f"  zp_w         : {_fmt_scale(zp_w)}")
        if alpha is not None:
            lines.append(f"  alpha (PTF)  : {_fmt_scale(alpha)}")
        else:
            lines.append(f"  alpha (PTF)  : not applicable for {mod_type}")
        lines.append("")

        # ── Dyadic requantization parameters ──────────────────────────────
        m_int_td = entry.get("m_int")
        shift_td = entry.get("shift")
        if m_int_td is not None and shift_td is not None:
            lines.append(f"  m_int        : {_fmt_scale(m_int_td.get('data') if isinstance(m_int_td, dict) else m_int_td)}")
            lines.append(f"  shift (n)    : {_fmt_scale(shift_td.get('data') if isinstance(shift_td, dict) else shift_td)}")
            lines.append(f"    → hardware op: (acc * m_int + round_offset) >> shift  +  zp_out")
        lines.append("")

        # ── Weights ───────────────────────────────────────────────────────
        if entry.get("weight_shape") is not None:
            lines.append("  ── Weight Parameters ────────────────────────────────────────")
            lines.append(f"  FP32 weight  shape : {_fmt_shape(entry['weight_shape'])}")
            lines.append(f"  FP32 weight  dtype : {_dtype_to_hw(entry.get('weight_dtype',''))}")
            lines.append(f"  Weight bit-width   : {entry.get('weight_bits', 'N/A')}-bit")
            lines.append(f"  Weight memory      : {_fmt_bytes(entry.get('weight_mem_bytes',0))}")
            for l in _tensor_stats_block(entry.get("weight_data"), indent=4):
                lines.append(l)
            lines.append("")

        # ── Bias ──────────────────────────────────────────────────────────
        if entry.get("bias_shape") is not None:
            lines.append("  ── Bias Parameters ──────────────────────────────────────────")
            lines.append(f"  Bias shape         : {_fmt_shape(entry['bias_shape'])}")
            lines.append(f"  Bias dtype         : {_dtype_to_hw(entry.get('bias_dtype',''))}")
            lines.append(f"  Bias memory        : {_fmt_bytes(entry.get('bias_mem_bytes',0))}")
            for l in _tensor_stats_block(entry.get("bias_data"), indent=4):
                lines.append(l)
            lines.append("")

        # ── Quantized tensors (CRITICAL — actual hardware integers) ───────
        lines.append("  ── QUANTIZED TENSORS  [HARDWARE INTEGER REPRESENTATIONS] ─────")

        lines.append("  >> Quantized Input  (what hardware feeds into MAC unit):")
        for l in _tensor_stats_block(entry.get("q_input"), indent=6):
            lines.append(l)
        lines.append("")

        if entry.get("q_weights") is not None:
            lines.append("  >> Quantized Weights (integer kernel loaded into MAC):")
            for l in _tensor_stats_block(entry.get("q_weights"), indent=6):
                lines.append(l)
            lines.append("")

        if entry.get("q_bias") is not None:
            lines.append("  >> Quantized Bias   (int32 bias pre-loaded into accumulator):")
            for l in _tensor_stats_block(entry.get("q_bias"), indent=6):
                lines.append(l)
            lines.append("")

        lines.append("  >> Quantized Output (integer result from MAC / re-quantizer):")
        for l in _tensor_stats_block(entry.get("q_output"), indent=6):
            lines.append(l)
        lines.append("")

        # ── Activation memory ─────────────────────────────────────────────
        lines.append("  ── Activation Memory ────────────────────────────────────────")
        lines.append(f"  Input  activation  : {_fmt_bytes(entry.get('act_in_bytes', 0))}")
        lines.append(f"  Output activation  : {_fmt_bytes(entry.get('act_out_bytes', 0))}")
        lines.append("")

    # ── Final summary footer ──────────────────────────────────────────────────
    lines += _header("END OF TRACE", char="═")
    lines.append(f"  Modules logged   : {len(trace)}")
    lines.append(f"  Param memory     : {_fmt_bytes(memory.get('total_param_bytes', 0))}")
    lines.append(f"  Activation mem   : {_fmt_bytes(memory.get('total_activation_bytes', 0))}")
    lines.append(f"  Peak activation  : {_fmt_bytes(memory.get('peak_activation_bytes', 0))}")
    lines.append("")

    # ── Write log file ────────────────────────────────────────────────────────
    LOG_FILE.write_text("\n".join(lines), encoding="utf-8")
    # Single completion print to terminal (required for usability)
    print(f"Log written → {LOG_FILE}  ({len(lines)} lines)")


if __name__ == "__main__":
    main()
