#!/usr/bin/env python3
"""
hw_trace_tool.py
================
Unified hardware validation tool for quantized Swin-Transformer traces.

Reads quant_trace.pkl produced by quant_swin_hw.ipynb and operates in two modes:

MODE: summary  (default)
    Generates a full hardware-oriented .log file covering all traced modules:
    precision flow, memory usage, quantization metadata, tensor statistics,
    sample integer values, and hardware validation notes.

MODE: module
    Generates three files for a single selected module:
      <module>_inputs_weights_biases.hex  — quantized tensors in HEX
      <module>_outputs.hex                — quantized output tensor in HEX
      <module>_summary.log                — human-readable precision + hardware notes

Usage
-----
  # Full trace summary log:
  python hw_trace_tool.py --mode summary

  # Dump a specific module (interactive if --module omitted):
  python hw_trace_tool.py --mode module --module layers.0.blocks.0.attn.qkv

  # Custom trace file and output directory:
  python hw_trace_tool.py --mode module --trace my_trace.pkl --module layers.0.blocks.0.attn.qkv --outdir hw_dump/

Defaults
--------
  --trace  : quant_trace.pkl
  --outdir : .
  --log    : quant_trace.log  (summary mode only)
"""

import sys
import struct
import pickle
import argparse
from pathlib import Path
from datetime import datetime

import torch


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — LOW-LEVEL HEX UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def _to_unsigned(value: int, bit_width: int) -> int:
    """Signed integer → unsigned two's-complement representation."""
    return int(value) & ((1 << bit_width) - 1)


def _int_to_hex(value: int, bit_width: int) -> str:
    """Zero-padded uppercase hex string (two's-complement for negatives)."""
    hex_digits = (bit_width + 3) // 4
    return f"0x{_to_unsigned(value, bit_width):0{hex_digits}X}"


def _float_to_hex_ieee754(value: float) -> str:
    """Float32 IEEE-754 big-endian hex representation. e.g. 1.0 → 0x3F800000"""
    return "0x" + struct.pack(">f", float(value)).hex().upper()


def _bit_width_of_dtype(dtype) -> int:
    mapping = {
        torch.uint8: 8, torch.int8: 8, torch.int16: 16,
        torch.int32: 32, torch.int64: 64, torch.float32: 32, torch.float16: 16,
        "torch.uint8": 8, "torch.int8": 8, "torch.int16": 16,
        "torch.int32": 32, "torch.int64": 64, "torch.float32": 32, "torch.float16": 16,
    }
    return mapping.get(dtype, 8)


def tensor_to_hex(tensor: torch.Tensor, bit_width: int = None) -> list:
    """Convert all tensor elements to hex strings (C-contiguous order)."""
    if bit_width is None:
        bit_width = _bit_width_of_dtype(tensor.dtype)
    flat = tensor.detach().cpu().contiguous().reshape(-1)
    if tensor.dtype in (torch.float32, torch.float16):
        return [_float_to_hex_ieee754(v.item()) for v in flat]
    return [_int_to_hex(int(v.item()), bit_width) for v in flat]


def format_tensor_hex_block(tensor: torch.Tensor, bit_width: int = None,
                             values_per_line: int = 16, indent: str = "    ") -> list:
    """
    Format tensor as structured hex lines preserving shape.
    1-D: plain rows; 2-D: one matrix row per line; 3-D: dim-0 slices;
    4-D: (out_ch, in_ch) pairs (OIHW layout); 5-D+: leading-dim slices.
    """
    if bit_width is None:
        bit_width = _bit_width_of_dtype(tensor.dtype)
    hex_vals = tensor_to_hex(tensor, bit_width)
    shape    = list(tensor.shape)
    ndim     = len(shape)
    lines    = []

    def _chunk(flat_slice, row_label=""):
        for start in range(0, len(flat_slice), values_per_line):
            chunk = flat_slice[start:start + values_per_line]
            label = row_label if start == 0 else " " * len(row_label)
            lines.append(f"{indent}{label}  " + "  ".join(chunk))

    if ndim == 0:
        lines.append(f"{indent}{hex_vals[0]}")
    elif ndim == 1:
        _chunk(hex_vals)
    elif ndim == 2:
        rows, cols = shape
        for r in range(rows):
            _chunk(hex_vals[r*cols:(r+1)*cols], row_label=f"[{r:>5}]")
    elif ndim == 3:
        d0, d1, d2 = shape
        for i in range(d0):
            lines.append(f"{indent}[{i}]:")
            for j in range(d1):
                row = hex_vals[(i*d1+j)*d2:(i*d1+j+1)*d2]
                _chunk(row, row_label=f"  [{j:>4}]")
            lines.append("")
    elif ndim == 4:
        oc, ic, kh, kw = shape
        for o in range(oc):
            lines.append(f"{indent}[out_ch={o:>4}]")
            for i in range(ic):
                lines.append(f"{indent}  [in_ch={i:>4}]")
                for r in range(kh):
                    base = ((o*ic+i)*kh+r)*kw
                    _chunk(hex_vals[base:base+kw], row_label=f"    [r{r}]")
            lines.append("")
    else:
        stride = tensor.numel() // shape[0]
        for i in range(shape[0]):
            lines.append(f"{indent}[{i}]:")
            lines.extend(format_tensor_hex_block(tensor[i], bit_width, values_per_line, indent+"  "))
            lines.append("")
    return lines


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — SHARED FORMATTING HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _sep(char="─", width=90) -> str:
    return char * width


def _header(title: str, char="═", width=90) -> list:
    bar = char * width
    return [bar, f"  {title}", bar]


def _fmt_bytes(n: int) -> str:
    n = n or 0
    if n >= 1024**2: return f"{n/1024**2:.3f} MB"
    if n >= 1024:    return f"{n/1024:.3f} KB"
    return f"{n} B"


def _fmt_shape(s) -> str:
    if s is None: return "N/A"
    return "(" + ", ".join(str(d) for d in s) + ")"


def _flatten_numeric(v) -> list:
    if v is None: return []
    if hasattr(v, "detach"): return v.detach().cpu().reshape(-1).tolist()
    if isinstance(v, (int, float)): return [float(v)]
    if isinstance(v, (list, tuple)):
        out = []
        for item in v: out.extend(_flatten_numeric(item))
        return out
    try: return [float(v)]
    except (TypeError, ValueError): return []


def _fmt_scale(v) -> str:
    if v is None: return "N/A"
    flat = _flatten_numeric(v)
    if not flat: return repr(v)
    if len(flat) == 1: return f"{flat[0]:.10g}"
    if len(flat) <= 8: return "[" + ", ".join(f"{x:.8g}" for x in flat) + "]"
    return f"[min={min(flat):.8g}, max={max(flat):.8g}, mean={sum(flat)/len(flat):.8g}, len={len(flat)}]"


def _dtype_to_hw(dtype_str: str) -> str:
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
    pad = " " * indent
    if td is None: return [f"{pad}(not available)"]
    lines = [
        f"{pad}Shape   : {_fmt_shape(td.get('shape'))}",
        f"{pad}Dtype   : {_dtype_to_hw(td.get('dtype',''))}",
        f"{pad}Min     : {td.get('min','N/A'):.6g}",
        f"{pad}Max     : {td.get('max','N/A'):.6g}",
        f"{pad}Mean    : {td.get('mean','N/A'):.6g}",
    ]
    data = td.get("data")
    if data is not None:
        flat   = data.detach().cpu().reshape(-1)
        n_show = min(16, flat.numel())
        vals   = [str(int(v)) if data.dtype in (torch.int8, torch.uint8, torch.int32, torch.int64)
                  else f"{float(v):.5g}" for v in flat[:n_show]]
        ell    = " ..." if flat.numel() > n_show else ""
        lines.append(f"{pad}Sample  : [{', '.join(vals)}{ell}]")
    return lines


def _get_tensor(td) -> "torch.Tensor | None":
    if td is None: return None
    if isinstance(td, dict): return td.get("data")
    if isinstance(td, torch.Tensor): return td
    return None


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — MODULE SELECTION
# ══════════════════════════════════════════════════════════════════════════════

def select_module(trace: dict, requested: "str | None") -> "tuple[str, dict]":
    """Return (module_name, entry_dict). Interactive fallback if requested is None."""
    names = list(trace.keys())
    if requested is not None:
        if requested not in trace:
            matches = [n for n in names if requested.lower() in n.lower()]
            if len(matches) == 1:
                return matches[0], trace[matches[0]]
            if len(matches) > 1:
                print(f"Ambiguous match for '{requested}':")
                for m in matches: print(f"  {m}")
                sys.exit("Please be more specific.")
            sys.exit(f"ERROR: Module '{requested}' not found.\nAvailable: {names}")
        return requested, trace[requested]

    print("\nAvailable modules in trace:")
    print(f"  {'#':>4}  {'Type':<22}  Module Name")
    print("  " + "─" * 72)
    for idx, (name, entry) in enumerate(trace.items()):
        mtype = entry.get("module_type", "?")
        print(f"  {idx:>4}  {mtype:<22}  {name}")
    print()
    raw = input("Enter module number or name: ").strip()
    if raw.isdigit():
        idx = int(raw)
        if idx < 0 or idx >= len(names):
            sys.exit(f"ERROR: Index {idx} out of range (0–{len(names)-1}).")
        return names[idx], trace[names[idx]]
    return select_module(trace, raw)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — MODE 1: FULL TRACE SUMMARY LOG
# ══════════════════════════════════════════════════════════════════════════════

def _precision_summary_lines(mod_type: str) -> list:
    if mod_type == "QLinear":
        return [
            "  Input  : uint8  [0..255] asymmetric per-tensor",
            "  Weight : int8   [-127..127] symmetric per-channel (zp_w=0)",
            "  Bias   : int32  (includes no zp correction; forward subtracts z_x before MAC)",
            "  Accum  : int64  (mandatory; worst case = in_features × 127 × 127 > INT32_MAX)",
            "  Output : int8   clamped to [-128..127]",
        ]
    if mod_type == "QIntLayerNorm":
        return [
            "  Input  : int8   asymmetric per-tensor",
            "  Variance: int64  C*m2 - m1^2 (INT64 to avoid overflow for large C)",
            "  sqrt   : float32 (unavoidable — hardware requires fp32 sqrt unit)",
            "  Affine : fixed-point: (num * M_gamma) / C_sigma >> n_gamma * sign_gamma + b_int",
            "  Output : int8   clamped to [-128..127]",
        ]
    if mod_type == "QIntGELU":
        return [
            "  Input  : int8   asymmetric per-tensor",
            "  LUT    : 256-entry int8 table (exact GELU at every INT8 input)",
            "  Lookup : idx = (x + 128).clamp(0, 255) — zero float ops",
            "  Output : int8   clamped to [-128..127]",
        ]
    if mod_type == "QIntSoftmax":
        return [
            "  Input  : int8   signed (logits)",
            "  q_bar  : int64  (q - q_max).clamp(floor_factor * q_ln2, 0)",
            "  q_exp  : int64  LUT-indexed exponentials × 2^N_EXP (N_EXP=23)",
            "  S      : int64  per-row sum of q_exp",
            "  Output : (q_exp int64, S int64) — normalisation deferred to AxV step",
        ]
    return ["  (no precision detail available)"]


def write_summary_log(payload: dict, log_path: Path) -> None:
    trace    = payload["trace"]
    memory   = payload["memory"]
    logits   = payload.get("logits")
    pred_cls = payload.get("predicted_class")
    meta     = payload.get("metadata", {})
    lines    = []

    lines += _header("QUANTIZED SWIN-TRANSFORMER  ·  HARDWARE VALIDATION TRACE LOG")
    lines.append(f"  Generated    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"  Model        : {meta.get('model_type', 'N/A')}")
    lines.append(f"  Trace source : {log_path.with_suffix('.pkl').name}")
    lines.append(f"  Traced layers: {len(trace)}")
    if pred_cls is not None:
        lines.append(f"  Predicted cls: {pred_cls}")
    if logits is not None:
        lines.append(f"  Logit range  : [{logits.min().item():.4f}, {logits.max().item():.4f}]")
    lines.append(f"  Seed         : {meta.get('seed', 'N/A')}")
    lines.append("")

    # ── Memory summary ─────────────────────────────────────────────────────
    lines += _header("MEMORY SUMMARY", char="═")
    lines.append(f"  Total parameter memory   : {_fmt_bytes(memory.get('total_param_bytes', 0))}")
    lines.append(f"  Total activation memory  : {_fmt_bytes(memory.get('total_activation_bytes', 0))}")
    lines.append(f"  Peak activation memory   : {_fmt_bytes(memory.get('peak_activation_bytes', 0))}")
    lines.append("")
    lines.append(f"  {'Layer Name':<56} {'Weights':>12} {'Bias':>10} {'Activations':>14}")
    lines.append("  " + _sep("-", 96))
    for lname, lmem in memory.get("per_layer", {}).items():
        short = lname[-55:] if len(lname) > 55 else lname
        lines.append(
            f"  {short:<56} "
            f"{_fmt_bytes(lmem.get('weight',0)):>12} "
            f"{_fmt_bytes(lmem.get('bias',0)):>10} "
            f"{_fmt_bytes(lmem.get('activation',0)):>14}"
        )
    lines.append("")

    # ── Per-module detail ──────────────────────────────────────────────────
    lines += _header("PER-MODULE DETAIL", char="═")
    lines.append("")

    for idx, (mod_name, entry) in enumerate(trace.items()):
        mod_type = entry.get("module_type", "Unknown")
        lines.append(_sep("─"))
        lines.append(f"  [{idx:03d}]  {mod_name}")
        lines.append(f"         Type   : {mod_type}")
        lines.append(_sep("─"))

        lines.append("  ── I/O ──────────────────────────────────────────────────────────")
        lines.append(f"  Input  Shape : {_fmt_shape(entry.get('input_shape'))}")
        lines.append(f"  Input  DType : {_dtype_to_hw(entry.get('input_dtype',''))}")
        lines.append(f"  Output Shape : {_fmt_shape(entry.get('output_shape'))}")
        lines.append(f"  Output DType : {_dtype_to_hw(entry.get('output_dtype',''))}")
        lines.append("")

        lines.append("  ── Precision Summary ────────────────────────────────────────────")
        lines.extend(_precision_summary_lines(mod_type))
        lines.append("")

        lines.append("  ── Quantization Parameters ──────────────────────────────────────")
        s_in   = entry.get("scale_in")
        zp_in  = entry.get("zp_in")
        s_out  = entry.get("scale_out")
        zp_out = entry.get("zp_out")
        s_w    = entry.get("scale_w")
        zp_w   = entry.get("zp_w")
        alpha  = entry.get("alpha")
        lines.append(f"  scale_in     : {_fmt_scale(s_in)}")
        lines.append(f"  zp_in        : {zp_in if zp_in is not None else 'N/A'}")
        lines.append(f"  scale_out    : {_fmt_scale(s_out)}")
        lines.append(f"  zp_out       : {zp_out if zp_out is not None else 'N/A'}")
        if s_w is not None:  lines.append(f"  scale_w      : {_fmt_scale(s_w)}")
        if zp_w is not None: lines.append(f"  zp_w         : {_fmt_scale(zp_w)}")
        if alpha is not None:
            lines.append(f"  alpha (PTF)  : {_fmt_scale(alpha)}")
        lines.append("")

        m_int_td = entry.get("m_int")
        shift_td = entry.get("shift")
        if m_int_td is not None and shift_td is not None:
            lines.append("  ── Dyadic Requantization ────────────────────────────────────────")
            m_data = m_int_td.get("data") if isinstance(m_int_td, dict) else m_int_td
            s_data = shift_td.get("data") if isinstance(shift_td, dict) else shift_td
            lines.append(f"  m_int (Q31)  : {_fmt_scale(m_data)}")
            lines.append(f"  shift (n)    : {_fmt_scale(s_data)}")
            lines.append(f"  Rounding     : {entry.get('rounding_mode','N/A')} — always +half")
            lines.append(f"  Hardware op  : (acc * M_int + 2^(shift-1)) >> shift  +  zp_out")
            lines.append("")

        if entry.get("weight_shape"):
            lines.append("  ── Weight Parameters ────────────────────────────────────────────")
            lines.append(f"  Shape        : {_fmt_shape(entry['weight_shape'])}")
            lines.append(f"  DType        : {_dtype_to_hw(entry.get('weight_dtype',''))}")
            lines.append(f"  Bits         : {entry.get('weight_bits','N/A')}")
            lines.append(f"  Memory (fp32): {_fmt_bytes(entry.get('weight_mem_bytes',0))}")
            lines.append("")

        lines.append("  ── Quantized Tensors (Hardware Integer Representations) ─────────")
        lines.append("  >> Input:")
        lines.extend(_tensor_stats_block(entry.get("q_input"), indent=6))
        lines.append("")
        if entry.get("q_weights"):
            lines.append("  >> Weights (int8 per-channel):")
            lines.extend(_tensor_stats_block(entry.get("q_weights"), indent=6))
            lines.append("")
        if entry.get("q_bias"):
            lines.append("  >> Bias (int32 pre-loaded into accumulator):")
            lines.extend(_tensor_stats_block(entry.get("q_bias"), indent=6))
            lines.append("")
        lines.append("  >> Output:")
        lines.extend(_tensor_stats_block(entry.get("q_output"), indent=6))
        lines.append("")

        lines.append("  ── Activation Memory ────────────────────────────────────────────")
        lines.append(f"  Input  : {_fmt_bytes(entry.get('act_in_bytes', 0))}")
        lines.append(f"  Output : {_fmt_bytes(entry.get('act_out_bytes', 0))}")
        lines.append("")

        # Module-specific extras
        if mod_type == "QIntLayerNorm":
            lines.append("  ── LayerNorm Integer Constants ──────────────────────────────────")
            lines.append(f"  C (channels) : {entry.get('ln_C','N/A')}")
            for key, label in [("ln_M_gamma","M_gamma (Q30)"), ("ln_n_gamma","n_gamma (shift)"),
                                ("ln_sign_gamma","sign_gamma"), ("ln_b_int","b_int")]:
                lines.extend(_tensor_stats_block(entry.get(key), indent=4))
            lines.append("")
        elif mod_type == "QIntGELU":
            lines.append("  ── GELU LUT ─────────────────────────────────────────────────────")
            lut = entry.get("gelu_lut")
            if lut and lut.get("data") is not None:
                flat = lut["data"].reshape(-1)
                sample = [str(int(v)) for v in flat[:16]]
                lines.append(f"  LUT[0..15]   : [{', '.join(sample)}, ...]")
                lines.append(f"  LUT shape    : {_fmt_shape(lut.get('shape'))}")
            lines.append("")
        elif mod_type == "QIntSoftmax":
            lines.append("  ── Softmax Parameters ───────────────────────────────────────────")
            lines.append(f"  q_ln2        : {entry.get('softmax_q_ln2','N/A')}")
            lines.append(f"  N_EXP        : {entry.get('softmax_N_EXP','N/A')}")
            lines.append(f"  floor_factor : {entry.get('softmax_floor_factor','N/A')}")
            lines.append(f"  q_bar_min    : {entry.get('softmax_q_bar_min','N/A')}")
            S_td = entry.get("softmax_S")
            if S_td:
                lines.append(f"  S (row sums) : min={S_td.get('min',0):.0f}, max={S_td.get('max',0):.0f}")
            lines.append("")

    lines += _header("END OF TRACE", char="═")
    lines.append(f"  Modules logged   : {len(trace)}")
    lines.append(f"  Param memory     : {_fmt_bytes(memory.get('total_param_bytes', 0))}")
    lines.append(f"  Activation mem   : {_fmt_bytes(memory.get('total_activation_bytes', 0))}")
    lines.append(f"  Peak activation  : {_fmt_bytes(memory.get('peak_activation_bytes', 0))}")
    lines.append("")

    log_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Log written → {log_path}  ({len(lines)} lines)")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — MODE 2: SINGLE MODULE HEX DUMP
# ══════════════════════════════════════════════════════════════════════════════

def _param_hex_lines(label: str, val, is_float: bool = True, indent: str = "  ") -> list:
    flat = _flatten_numeric(val)
    if not flat:
        return [f"{indent}{label:<22} : N/A"]
    if is_float:
        hex_list   = [_float_to_hex_ieee754(x) for x in flat]
        float_list = [f"{x:.8g}" for x in flat]
    else:
        hex_list   = [_int_to_hex(int(x), 32) for x in flat]
        float_list = [str(int(x)) for x in flat]
    lines = []
    if len(flat) == 1:
        lines.append(f"{indent}{label:<22} : {hex_list[0]}  ({float_list[0]})")
    elif len(flat) <= 8:
        lines.append(f"{indent}{label:<22} : " + "  ".join(hex_list))
        lines.append(f"{indent}{'':22}   (" + ", ".join(float_list) + ")")
    else:
        lines.append(f"{indent}{label:<22} : [per-channel, {len(flat)} values]")
        for start in range(0, len(flat), 8):
            chunk_h = hex_list[start:start+8]
            chunk_f = float_list[start:start+8]
            lines.append(f"{indent}  [{start:>4}] " + "  ".join(chunk_h))
            lines.append(f"{indent}         (" + ", ".join(chunk_f) + ")")
    lines.append("")
    return lines


def write_inputs_weights_biases_hex(entry: dict, mod_name: str, out_path: Path) -> None:
    """Write <module>_inputs_weights_biases.hex with full HEX-encoded integer data."""
    mod_type = entry.get("module_type", "Unknown")
    lines    = []

    lines += _header(f"MODULE: {mod_name}  |  TYPE: {mod_type}")
    lines.append(f"  Generated  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"  File       : {out_path.name}")
    lines.append(f"  Purpose    : Quantized INPUT / WEIGHTS / BIASES for hardware MAC verification")
    lines.append("")

    lines += _header("QUANTIZATION PARAMETERS (scales as IEEE-754 float32, integers as 2's-complement)", char="-")
    lines.append("")
    lines.extend(_param_hex_lines("scale_in",   entry.get("scale_in"),  is_float=True))
    lines.extend(_param_hex_lines("zp_in",      entry.get("zp_in"),     is_float=False))
    lines.extend(_param_hex_lines("scale_out",  entry.get("scale_out"), is_float=True))
    lines.extend(_param_hex_lines("zp_out",     entry.get("zp_out"),    is_float=False))
    lines.extend(_param_hex_lines("scale_w",    entry.get("scale_w"),   is_float=True))
    lines.extend(_param_hex_lines("zp_w",       entry.get("zp_w"),      is_float=False))
    if entry.get("alpha") is not None:
        lines.extend(_param_hex_lines("alpha (PTF)", entry["alpha"], is_float=True))
    m_td = entry.get("m_int")
    s_td = entry.get("shift")
    if m_td is not None:
        m_data = m_td.get("data") if isinstance(m_td, dict) else m_td
        lines.extend(_param_hex_lines("m_int (Q31)", m_data, is_float=False))
    if s_td is not None:
        s_data = s_td.get("data") if isinstance(s_td, dict) else s_td
        lines.extend(_param_hex_lines("shift (n)",  s_data, is_float=False))

    # ── Quantized input ──────────────────────────────────────────────────────
    lines.append("")
    lines += _header("QUANTIZED INPUT TENSOR", char="-")
    qi = _get_tensor(entry.get("q_input"))
    if qi is None:
        lines.append("  (not available)")
    else:
        bw = _bit_width_of_dtype(qi.dtype)
        lines.append(f"  Shape    : {_fmt_shape(list(qi.shape))}")
        lines.append(f"  Dtype    : {qi.dtype}  ({bw}-bit)")
        lines.append(f"  Elements : {qi.numel()}")
        lines.append(f"  Range    : [{int(qi.min())},  {int(qi.max())}]")
        lines.append(f"  Layout   : C-contiguous row-major, same order as torch.Tensor.reshape(-1)")
        lines.append("")
        lines.extend(format_tensor_hex_block(qi, bit_width=bw, indent="  "))

    # ── Quantized weights ────────────────────────────────────────────────────
    lines.append("")
    lines += _header("QUANTIZED WEIGHT TENSOR", char="-")
    qw = _get_tensor(entry.get("q_weights"))
    if qw is None:
        lines.append("  (not present — elementwise module has no learnable weights)")
    else:
        bw    = _bit_width_of_dtype(qw.dtype)
        shape = list(qw.shape)
        lines.append(f"  Shape    : {_fmt_shape(shape)}")
        lines.append(f"  Dtype    : {qw.dtype}  ({bw}-bit)")
        lines.append(f"  Elements : {qw.numel()}")
        lines.append(f"  Range    : [{int(qw.min())},  {int(qw.max())}]")
        if len(shape) == 2:
            lines.append(f"  Layout   : [out_features={shape[0]}, in_features={shape[1]}]  row-major")
        elif len(shape) == 4:
            lines.append(f"  Layout   : OIHW  [out_ch={shape[0]}, in_ch={shape[1]}, kH={shape[2]}, kW={shape[3]}]")
        lines.append("")
        lines.extend(format_tensor_hex_block(qw, bit_width=bw, indent="  "))

    # ── Quantized bias ───────────────────────────────────────────────────────
    lines.append("")
    lines += _header("QUANTIZED BIAS TENSOR", char="-")
    qb = _get_tensor(entry.get("q_bias"))
    if qb is None:
        lines.append("  (not present)")
    else:
        qb_int = qb.to(torch.int64)
        lines.append(f"  Shape    : {_fmt_shape(list(qb_int.shape))}")
        lines.append(f"  Dtype    : int64 (bias in accumulated-scale units)")
        lines.append(f"  Elements : {qb_int.numel()}")
        lines.append(f"  Range    : [{int(qb_int.min())},  {int(qb_int.max())}]")
        lines.append(f"  Note     : Pre-loaded into int64 accumulator before MAC loop")
        lines.append("")
        lines.extend(format_tensor_hex_block(qb_int, bit_width=64, indent="  "))

    lines.append("")
    lines += _header("END OF FILE")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_outputs_hex(entry: dict, mod_name: str, out_path: Path) -> None:
    """Write <module>_outputs.hex with exact integer output tensor."""
    mod_type = entry.get("module_type", "Unknown")
    lines    = []

    lines += _header(f"MODULE: {mod_name}  |  TYPE: {mod_type}")
    lines.append(f"  Generated  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"  File       : {out_path.name}")
    lines.append(f"  Purpose    : Quantized OUTPUT for hardware result verification")
    lines.append("")

    lines += _header("OUTPUT QUANTIZATION PARAMETERS", char="-")
    s_out  = entry.get("scale_out")
    zp_out = entry.get("zp_out")
    if s_out is not None:
        lines.append(f"  scale_out  : {_float_to_hex_ieee754(s_out)}  ({s_out:.10g})")
    else:
        lines.append("  scale_out  : N/A")
    if zp_out is not None:
        lines.append(f"  zp_out     : {_int_to_hex(int(zp_out), 32)}  ({int(zp_out)})")
    else:
        lines.append("  zp_out     : N/A")
    lines.append("")
    lines.append("  Real value reconstruction:  x_real = (x_int - zp_out) * scale_out")
    lines.append("")

    lines += _header("QUANTIZED OUTPUT TENSOR", char="-")
    qo = _get_tensor(entry.get("q_output"))
    if qo is None:
        lines.append("  (not available)")
    else:
        bw    = _bit_width_of_dtype(qo.dtype)
        shape = list(qo.shape)
        lines.append(f"  Shape    : {_fmt_shape(shape)}")
        lines.append(f"  Dtype    : {qo.dtype}  ({bw}-bit)")
        lines.append(f"  Elements : {qo.numel()}")
        lines.append(f"  Range    : [{int(qo.min())},  {int(qo.max())}]")
        if len(shape) == 4:
            lines.append(f"  Layout   : NCHW  [B={shape[0]}, C={shape[1]}, H={shape[2]}, W={shape[3]}]")
        elif len(shape) == 3:
            lines.append(f"  Layout   : [B={shape[0]}, seq={shape[1]}, feat={shape[2]}]")
        elif len(shape) == 2:
            lines.append(f"  Layout   : [B={shape[0]}, feat={shape[1]}]")
        lines.append(f"  Ordering : C-contiguous row-major (same as torch.Tensor.reshape(-1))")
        lines.append("")
        if qo.numel() > 4096:
            lines.append(f"  NOTE: {qo.numel()} elements. Output grouped by leading dimensions.")
            lines.append("")
        lines.extend(format_tensor_hex_block(qo, bit_width=bw, indent="  "))

    lines.append("")
    lines += _header("END OF FILE")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_module_summary_log(entry: dict, mod_name: str,
                             hex_in_path: Path, hex_out_path: Path,
                             out_path: Path) -> None:
    """Write <module>_summary.log — hardware validation guide for one module."""
    mod_type = entry.get("module_type", "Unknown")
    lines    = []

    lines += _header(f"HARDWARE VALIDATION SUMMARY  ·  {mod_name}")
    lines.append(f"  Generated   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"  Module name : {mod_name}")
    lines.append(f"  Module type : {mod_type}")
    lines.append(f"  Companion files:")
    lines.append(f"    Input/Weights/Biases HEX : {hex_in_path.name}")
    lines.append(f"    Output activations HEX   : {hex_out_path.name}")
    lines.append(f"    This summary             : {out_path.name}")
    lines.append("")

    # A. Overview
    lines += _header("A.  MODULE OVERVIEW", char="─")
    lines.append(f"  Module type  : {mod_type}")
    lines.append(f"  Input shape  : {_fmt_shape(entry.get('input_shape'))}")
    lines.append(f"  Input dtype  : {entry.get('input_dtype','N/A')}")
    lines.append(f"  Output shape : {_fmt_shape(entry.get('output_shape'))}")
    lines.append(f"  Output dtype : {entry.get('output_dtype','N/A')}")
    w_sh = entry.get("weight_shape")
    b_sh = entry.get("bias_shape")
    if w_sh:
        lines.append(f"  Weight shape : {_fmt_shape(w_sh)}  ({entry.get('weight_bits',8)}-bit)")
        lines.append(f"  Weight mem   : {_fmt_bytes(entry.get('weight_mem_bytes',0))}")
    if b_sh:
        lines.append(f"  Bias shape   : {_fmt_shape(b_sh)}")
        lines.append(f"  Bias mem     : {_fmt_bytes(entry.get('bias_mem_bytes',0))}")
    lines.append(f"  Act in mem   : {_fmt_bytes(entry.get('act_in_bytes',0))}")
    lines.append(f"  Act out mem  : {_fmt_bytes(entry.get('act_out_bytes',0))}")
    lines.append("")

    # B. Precision
    lines += _header("B.  PRECISION DETAILS", char="─")
    lines.extend(_precision_summary_lines(mod_type))
    lines.append("")

    # C. Quantization scheme
    lines += _header("C.  QUANTIZATION SCHEME", char="─")
    s_in   = entry.get("scale_in")
    zp_in  = entry.get("zp_in")
    s_out  = entry.get("scale_out")
    zp_out = entry.get("zp_out")
    s_w    = entry.get("scale_w")

    if mod_type == "QLinear":
        lines.append(f"  Input : asymmetric per-tensor")
        lines.append(f"    scale_in = {_fmt_scale(s_in)}")
        lines.append(f"    zp_in    = {zp_in}")
        lines.append(f"    encode   : q = clamp(round(x / s_in) + zp_in,  INT8_MIN, INT8_MAX)")
        lines.append(f"    decode   : x = (q - zp_in) * s_in")
        lines.append("")
        lines.append(f"  Weight : symmetric per-channel (zp_w=0)")
        lines.append(f"    scale_w  = {_fmt_scale(s_w)}")
        lines.append(f"    encode   : w_int[oc] = clamp(round(W[oc] / s_w[oc]), -127, 127)")
        lines.append("")
        lines.append(f"  Output : asymmetric per-tensor")
        lines.append(f"    scale_out = {_fmt_scale(s_out)}")
        lines.append(f"    zp_out    = {zp_out}")
        m_td = entry.get("m_int")
        s_td = entry.get("shift")
        if m_td is not None:
            m_data = m_td.get("data") if isinstance(m_td, dict) else m_td
            s_data = s_td.get("data") if isinstance(s_td, dict) else s_td
            lines.append(f"    ratio  = s_in * s_w / s_out  (per output channel)")
            lines.append(f"    m_int  = {_fmt_scale(m_data)}  (Q31 fixed-point mantissa)")
            lines.append(f"    shift  = {_fmt_scale(s_data)}")
            lines.append(f"    result = (acc * m_int + 2^(shift-1)) >> shift  +  zp_out")
    elif mod_type == "QIntLayerNorm":
        lines.append(f"  Input : asymmetric per-tensor  scale_in={_fmt_scale(s_in)}  zp_in={zp_in}")
        lines.append(f"  Output: asymmetric per-tensor  scale_out={_fmt_scale(s_out)}  zp_out={zp_out}")
        lines.append(f"  C     : {entry.get('ln_C','N/A')}")
    elif mod_type == "QIntGELU":
        lines.append(f"  Input : asymmetric per-tensor  scale_in={_fmt_scale(s_in)}  zp_in={zp_in}")
        lines.append(f"  Output: asymmetric per-tensor  scale_out={_fmt_scale(s_out)}  zp_out={zp_out}")
        lines.append(f"  LUT   : 256-entry int8 table (exact true GELU)")
        lines.append(f"  Lookup: idx = (x_int + 128).clamp(0, 255)  →  lut[idx]")
    elif mod_type == "QIntSoftmax":
        lines.append(f"  Input : signed int8 logits  scale_in={_fmt_scale(s_in)}")
        lines.append(f"  Output: (q_exp int64, S int64) — NOT a standard quant output")
        lines.append(f"  q_ln2={entry.get('softmax_q_ln2','N/A')}, N_EXP={entry.get('softmax_N_EXP','N/A')}")
    lines.append("")

    # D. Hardware datapath
    lines += _header("D.  HARDWARE DATAPATH SEQUENCE", char="─")
    if mod_type == "QLinear":
        lines.append("  1. q = x_int - z_x                     (centre: uint8 → signed int8)")
        lines.append("  2. w = w_int  (int8, per-channel quantized weights)")
        lines.append("  3. acc = matmul(q, w.T)  + b_int        (int64 accumulation)")
        lines.append("  4. scaled = acc * M_int                  (int64 × int64 → int64)")
        lines.append("  5. y = (scaled + 2^(shift-1)) >> shift  (round-half-up)")
        lines.append("  6. y = y + zp_out                        (add output zero-point)")
        lines.append("  7. y = clamp(y, INT8_MIN, INT8_MAX)      (saturation)")
        lines.append("")
        lines.append("  Accumulator overflow check:")
        in_sh = entry.get("input_shape")
        if in_sh:
            in_feat = in_sh[-1] if in_sh else "K"
            lines.append(f"    max acc ≈ {in_feat} × 127 × 127 ≈ {in_feat}×16129")
            lines.append(f"    INT32_MAX = 2147483647 → requires int64 if {in_feat} > 133165")
    elif mod_type == "QIntLayerNorm":
        lines.append("  1. q_c = x_int - z_x                    (int64 centred)")
        lines.append("  2. m1  = sum(q_c)                        (int64)")
        lines.append("  3. m2  = sum(q_c^2)                      (int64)")
        lines.append("  4. var = (C*m2 - m1^2).clamp(0)          (int64)")
        lines.append("  5. C_sigma = isqrt(var).clamp(1)         (int64)")
        lines.append("  6. num = C * q_c - m1                    (int64)")
        lines.append("  7. prod = num * M_gamma                   (int64)")
        lines.append("  8. prod_d = floor(prod / C_sigma)         (int64)")
        lines.append("  9. y = ((prod_d + 2^(n_gamma-1)) >> n_gamma) * sign_gamma + b_int")
        lines.append(" 10. y = y + zp_out; clamp(INT8_MIN, INT8_MAX)")
        lines.append("")
        lines.append("  NOTE: isqrt is pure integer. The FP32 sqrt in the original implementation")
        lines.append("        is replaced by integer Newton-Raphson here.")
    elif mod_type == "QIntGELU":
        lines.append("  1. idx = (x_int + 128).clamp(0, 255)    (index into LUT)")
        lines.append("  2. y   = lut_gelu[idx]                   (int8 table lookup)")
        lines.append("  LUT built from exact GELU evaluation at freeze() time.")
    elif mod_type == "QIntSoftmax":
        lines.append("  1. q     = x_int.long()")
        lines.append("  2. q_max = amax(q, dim=-1)               (per-row max)")
        lines.append("  3. q_bar = (q - q_max).clamp(q_bar_min, 0)")
        lines.append("  4. idx   = (q_bar - q_bar_min).clamp(0, lut_size-1)")
        lines.append("  5. q_exp = lut_exp[idx]                   (int64 exponentials)")
        lines.append("  6. S     = sum(q_exp, dim=-1)             (int64 per-row sum)")
        lines.append("  Normalisation: AxV step in QWindowAttention")
        lines.append("    acc_av   = q_exp @ v_int                (int64 matmul)")
        lines.append("    av_normed = round(acc_av / S)           (integer division)")
    lines.append("")

    # E. Validation guide
    lines += _header("E.  HOW TO USE THE HEX FILES", char="─")
    lines.append(f"  {hex_in_path.name}")
    lines.append("    Feed [QUANTIZED INPUT] into hardware input buffer.")
    if w_sh:
        lines.append("    Load [QUANTIZED WEIGHTS] into weight SRAM / register file.")
    if b_sh:
        lines.append("    Pre-load [QUANTIZED BIAS] into int64 accumulator bias register.")
    lines.append("    All scale/zp parameters in [QUANTIZATION PARAMETERS] section (IEEE-754 hex).")
    lines.append("")
    lines.append(f"  {hex_out_path.name}")
    lines.append("    Expected output integers from MAC + requantize pipeline.")
    lines.append("    Compare hardware output registers element-by-element.")
    lines.append("    Mismatch indicates:")
    lines.append("      (a) incorrect integer arithmetic / overflow")
    lines.append("      (b) wrong scale/zp during requantization")
    lines.append("      (c) saturation/clamping at wrong pipeline stage")
    lines.append("")
    lines.append("  Element ordering in both files: C-contiguous row-major")
    lines.append("  (same as torch.Tensor.contiguous().reshape(-1) order)")
    lines.append("")
    lines += _header("END OF SUMMARY")
    out_path.write_text("\n".join(lines), encoding="utf-8")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — CLI ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Hardware trace tool for quantized Swin-Transformer.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    ap.add_argument("--mode",   default="summary", choices=["summary", "module"],
                    help="summary: full trace log | module: single-module HEX dump")
    ap.add_argument("--trace",  default="quant_trace.pkl",
                    help="Path to the .pkl trace file  (default: quant_trace.pkl)")
    ap.add_argument("--module", default=None,
                    help="[module mode] Module name or partial name. Omit for interactive selection.")
    ap.add_argument("--outdir", default=".",
                    help="Output directory  (default: current directory)")
    ap.add_argument("--log",    default=None,
                    help="[summary mode] Output .log filename (default: <trace>.log)")
    return ap.parse_args()


def main() -> None:
    args       = parse_args()
    trace_path = Path(args.trace)
    out_dir    = Path(args.outdir)

    if not trace_path.exists():
        sys.exit(f"ERROR: trace file not found: {trace_path}")

    out_dir.mkdir(parents=True, exist_ok=True)

    with open(trace_path, "rb") as f:
        payload = pickle.load(f)

    trace = payload.get("trace", {})
    if not trace:
        sys.exit("ERROR: trace payload contains no module entries.")

    if args.mode == "summary":
        log_path = Path(args.log) if args.log else (out_dir / trace_path.with_suffix(".log").name)
        write_summary_log(payload, log_path)

    else:  # module mode
        mod_name, entry = select_module(trace, args.module)
        safe_name  = mod_name.replace(".", "_").replace("/", "_")
        p_hex_in   = out_dir / f"{safe_name}_inputs_weights_biases.hex"
        p_hex_out  = out_dir / f"{safe_name}_outputs.hex"
        p_summary  = out_dir / f"{safe_name}_summary.log"

        write_inputs_weights_biases_hex(entry, mod_name, p_hex_in)
        write_outputs_hex(entry, mod_name, p_hex_out)
        write_module_summary_log(entry, mod_name, p_hex_in, p_hex_out, p_summary)

        print(f"\n  Module  : {mod_name}  ({entry.get('module_type','?')})")
        print(f"  Written : {p_hex_in}")
        print(f"           {p_hex_out}")
        print(f"           {p_summary}")


if __name__ == "__main__":
    main()
