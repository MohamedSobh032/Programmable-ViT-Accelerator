#!/usr/bin/env python3
"""
trace_single_module.py
======================
Fine-grained hardware validation dumper for a SINGLE quantized module.

Reads the .pkl trace file produced by the notebook's inference cell and writes
three output files for the chosen module:

  <module>_inputs_weights_biases.hex  — full quantized tensors in HEX (inputs, weights, biases)
  <module>_outputs.hex                — full quantized output tensor in HEX
  <module>_summary.log                — human-readable precision + validation notes

Usage
-----
  # Select by name:
  python trace_single_module.py --module patch_embed.proj

  # Select by name with custom trace file:
  python trace_single_module.py --trace my_trace.pkl --module patch_embed.proj

  # Interactive selection (no --module given):
  python trace_single_module.py --trace quant_trace.pkl

  # Override output directory:
  python trace_single_module.py --module patch_embed.proj --outdir hw_dump/

Defaults
--------
  --trace  : quant_trace.pkl  (current directory)
  --outdir : .                (current directory, prefixed with module name)
"""

import argparse
import pickle
import sys
import struct
from datetime import datetime
from pathlib import Path

import torch

# ══════════════════════════════════════════════════════════════════════════════
# 1. LOW-LEVEL HEX UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def _to_unsigned(value: int, bit_width: int) -> int:
    """
    Convert a signed integer to its unsigned two's-complement representation
    for the given bit width, so negative values display as expected hex patterns.

    Examples (8-bit):
        -1  → 0xFF
        -128 → 0x80
        127 → 0x7F
        0   → 0x00
    """
    mask = (1 << bit_width) - 1
    return int(value) & mask


def _int_to_hex(value: int, bit_width: int) -> str:
    """
    Return a zero-padded uppercase hex string for `value` at `bit_width` resolution.
    Negative values are shown in two's-complement form.

    bit_width → hex digits:
        8  → 2   (e.g. 0xFF)
        16 → 4   (e.g. 0x00FF)
        32 → 8   (e.g. 0x000000FF)
        64 → 16  (e.g. 0x00000000000000FF)
    """
    hex_digits = (bit_width + 3) // 4          # ceil(bits / 4)
    unsigned   = _to_unsigned(value, bit_width)
    return f"0x{unsigned:0{hex_digits}X}"


def _float_to_hex_ieee754(value: float) -> str:
    """
    Encode a float32 as its 4-byte IEEE-754 hex representation.
    Used for scale / zero-point values in the HEX file header.
    Example: 1.0 → 0x3F800000
    """
    packed = struct.pack(">f", float(value))    # big-endian float32
    return "0x" + packed.hex().upper()


def _bit_width_of_dtype(dtype) -> int:
    """Return bit-width for a given torch dtype or dtype string."""
    mapping = {
        torch.uint8:   8,
        torch.int8:    8,
        torch.int16:  16,
        torch.int32:  32,
        torch.int64:  64,
        torch.float32: 32,
        torch.float16: 16,
        "torch.uint8":   8,
        "torch.int8":    8,
        "torch.int16":  16,
        "torch.int32":  32,
        "torch.int64":  64,
        "torch.float32": 32,
        "torch.float16": 16,
    }
    return mapping.get(dtype, 8)   # default 8-bit if unknown


def tensor_to_hex(tensor: torch.Tensor, bit_width: int = None) -> list:
    """
    Convert every element of `tensor` to a hex string.

    Parameters
    ----------
    tensor    : torch.Tensor  (any shape, integer or float dtype)
    bit_width : int | None    — override bit width; inferred from dtype if None

    Returns
    -------
    list[str]  — flat list of hex strings, one per element, in C-contiguous order.
    """
    if bit_width is None:
        bit_width = _bit_width_of_dtype(tensor.dtype)

    flat = tensor.detach().cpu().contiguous().reshape(-1)

    if tensor.dtype in (torch.float32, torch.float16):
        # Represent floats as their IEEE-754 bit pattern
        return [_float_to_hex_ieee754(v.item()) for v in flat]
    else:
        return [_int_to_hex(v.item(), bit_width) for v in flat]


def format_tensor_hex_block(tensor: torch.Tensor,
                             bit_width: int = None,
                             values_per_line: int = 16,
                             indent: str = "    ") -> list:
    """
    Format a tensor as structured hex lines, respecting its shape.

    Layout rules
    ------------
    - 1-D  :  plain rows of `values_per_line` elements.
    - 2-D  :  one row of the matrix per line (or split if row > values_per_line).
    - 3-D  :  grouped by dim-0 slices with blank-line separators.
    - 4-D  :  grouped by (out_channel, in_channel) pairs — matches OIHW conv layout.
    - 5-D+ :  grouped by leading dimension slices.

    Returns
    -------
    list[str]  — formatted lines (no trailing newline).
    """
    if bit_width is None:
        bit_width = _bit_width_of_dtype(tensor.dtype)

    hex_vals = tensor_to_hex(tensor, bit_width)
    shape    = list(tensor.shape)
    ndim     = len(shape)

    lines = []

    def _chunk_line(flat_slice, row_label=""):
        """Break a flat list into fixed-width rows, optionally labelled."""
        for start in range(0, len(flat_slice), values_per_line):
            chunk = flat_slice[start : start + values_per_line]
            label = row_label if start == 0 else " " * len(row_label)
            lines.append(f"{indent}{label}  " + "  ".join(chunk))

    if ndim == 0:
        lines.append(f"{indent}{hex_vals[0]}")

    elif ndim == 1:
        # 1-D: just rows
        _chunk_line(hex_vals)

    elif ndim == 2:
        # 2-D (QLinear weights: [out, in])
        rows, cols = shape
        for r in range(rows):
            row_hex = hex_vals[r * cols : (r + 1) * cols]
            label   = f"[{r:>5}]"
            _chunk_line(row_hex, row_label=label)

    elif ndim == 3:
        # 3-D: dim0 slices
        d0, d1, d2 = shape
        stride_0 = d1 * d2
        for i in range(d0):
            lines.append(f"{indent}[{i}]:")
            for j in range(d1):
                row_hex = hex_vals[i * stride_0 + j * d2 :
                                   i * stride_0 + j * d2 + d2]
                label   = f"  [{j:>4}]"
                _chunk_line(row_hex, row_label=label)
            lines.append("")

    elif ndim == 4:
        # 4-D (QConv2d weights: [out_ch, in_ch, kH, kW])
        oc, ic, kh, kw = shape
        row_stride = kw
        slice_stride = kh * kw
        block_stride = ic * kh * kw
        for o in range(oc):
            lines.append(f"{indent}[out_ch={o:>4}]")
            for i in range(ic):
                lines.append(f"{indent}  [in_ch={i:>4}]  (kH x kW = {kh} x {kw})")
                for h in range(kh):
                    base   = o * block_stride + i * slice_stride + h * row_stride
                    row_hex = hex_vals[base : base + kw]
                    label   = f"    [kH={h}]"
                    _chunk_line(row_hex, row_label=label)
            lines.append("")

    else:
        # 5-D+: recurse on leading dimension
        stride = tensor.numel() // shape[0]
        for i in range(shape[0]):
            lines.append(f"{indent}[{i}]:")
            sub = tensor[i]
            sub_lines = format_tensor_hex_block(
                sub, bit_width=bit_width,
                values_per_line=values_per_line, indent=indent + "  ")
            lines.extend(sub_lines)
            lines.append("")

    return lines


# ══════════════════════════════════════════════════════════════════════════════
# 2. FORMATTING HELPERS (shared with summary log)
# ══════════════════════════════════════════════════════════════════════════════

def _sep(char="─", width=88) -> str:
    return char * width


def _header(title: str, char="═", width=88) -> list:
    bar = char * width
    return [bar, f"  {title}", bar]


def _fmt_bytes(n: int) -> str:
    if n >= 1024 ** 2:
        return f"{n / 1024 ** 2:.3f} MB"
    if n >= 1024:
        return f"{n / 1024:.3f} KB"
    return f"{n} B"


def _fmt_shape(s) -> str:
    if s is None:
        return "N/A"
    return "(" + ", ".join(str(d) for d in s) + ")"


def _flatten_numeric(v) -> list:
    """Recursively flatten nested lists / tensors to a flat list of floats."""
    if v is None:
        return []
    if hasattr(v, "detach"):
        return v.detach().cpu().reshape(-1).tolist()
    if isinstance(v, (int, float)):
        return [float(v)]
    if isinstance(v, (list, tuple)):
        out = []
        for item in v:
            out.extend(_flatten_numeric(item))
        return out
    try:
        return [float(v)]
    except (TypeError, ValueError):
        return []


def _fmt_scale(v) -> str:
    if v is None:
        return "N/A"
    flat = _flatten_numeric(v)
    if not flat:
        return repr(v)
    if len(flat) == 1:
        return f"{flat[0]:.10g}"
    if len(flat) <= 8:
        return "[" + ", ".join(f"{x:.8g}" for x in flat) + "]"
    return (f"[min={min(flat):.8g}, max={max(flat):.8g}, "
            f"mean={sum(flat)/len(flat):.8g}, len={len(flat)}]")


def _dtype_label(dtype_str: str) -> str:
    mapping = {
        "torch.float32": "float32",
        "torch.float16": "float16",
        "torch.int64":   "int64",
        "torch.int32":   "int32",
        "torch.int16":   "int16",
        "torch.int8":    "int8",
        "torch.uint8":   "uint8",
    }
    return mapping.get(dtype_str, dtype_str)


def _get_tensor(td) -> torch.Tensor | None:
    """Extract the torch.Tensor stored inside a tensor_summary dict."""
    if td is None:
        return None
    if isinstance(td, dict):
        return td.get("data")
    if isinstance(td, torch.Tensor):
        return td
    return None


# ══════════════════════════════════════════════════════════════════════════════
# 3. MODULE SELECTION
# ══════════════════════════════════════════════════════════════════════════════

def select_module(trace: dict, requested: str | None) -> tuple[str, dict]:
    """
    Return (module_name, entry_dict) for the requested module.
    If `requested` is None, print a numbered list and prompt the user.
    Raises SystemExit if the name is not found.
    """
    names = list(trace.keys())

    if requested is not None:
        if requested not in trace:
            # Try case-insensitive / partial match
            matches = [n for n in names if requested.lower() in n.lower()]
            if len(matches) == 1:
                print(f"  [info] Matched '{matches[0]}' for query '{requested}'")
                return matches[0], trace[matches[0]]
            if len(matches) > 1:
                print(f"  [warn] Ambiguous query '{requested}'. Candidates:")
                for m in matches:
                    print(f"         {m}")
                sys.exit("ERROR: Provide a more specific --module name.")
            sys.exit(f"ERROR: Module '{requested}' not found in trace.\n"
                     f"       Available: {names}")
        return requested, trace[requested]

    # Interactive fallback
    print("\nAvailable modules in trace:")
    print(f"  {'#':>4}  {'Type':<18}  Module Name")
    print("  " + "─" * 70)
    for idx, (name, entry) in enumerate(trace.items()):
        mtype = entry.get("module_type", "?")
        print(f"  {idx:>4}  {mtype:<18}  {name}")

    print()
    raw = input("Enter module number or name: ").strip()

    if raw.isdigit():
        idx = int(raw)
        if idx < 0 or idx >= len(names):
            sys.exit(f"ERROR: Index {idx} out of range (0–{len(names)-1}).")
        return names[idx], trace[names[idx]]
    else:
        return select_module(trace, raw)   # recurse with name


# ══════════════════════════════════════════════════════════════════════════════
# 4. HEX FILE 1 — INPUTS, WEIGHTS, BIASES
# ══════════════════════════════════════════════════════════════════════════════

def write_inputs_weights_biases_hex(entry: dict, mod_name: str,
                                    out_path: Path) -> None:
    """
    Write <module>_inputs_weights_biases.hex

    Sections
    --------
    [HEADER]                  — module metadata + quant params as HEX
    [QUANTIZED INPUT]         — full input tensor in HEX
    [QUANTIZED WEIGHTS]       — full weight tensor in HEX (if present)
    [QUANTIZED BIAS]          — full bias tensor  in HEX (if present)
    """
    mod_type = entry.get("module_type", "Unknown")
    lines    = []

    # ── HEADER ───────────────────────────────────────────────────────────────
    lines += _header(f"MODULE: {mod_name}  |  TYPE: {mod_type}", char="=")
    lines.append(f"  Generated  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"  File       : {out_path.name}")
    lines.append(f"  Purpose    : Quantized INPUT / WEIGHTS / BIASES for hardware MAC verification")
    lines.append("")

    # Quant params as HEX
    lines += _header("QUANTIZATION PARAMETERS", char="-")
    lines.append("  [All float scales encoded as IEEE-754 float32 hex | integers as 2's-complement]")
    lines.append("")

    def _param_line(label, val, is_float=True):
        flat = _flatten_numeric(val)
        if not flat:
            lines.append(f"  {label:<20} : N/A")
            return
        if is_float:
            hex_list = [_float_to_hex_ieee754(x) for x in flat]
        else:
            hex_list = [_int_to_hex(int(x), 32) for x in flat]
        float_list = [f"{x:.8g}" for x in flat]
        if len(flat) == 1:
            lines.append(f"  {label:<20} : {hex_list[0]}  ({float_list[0]})")
        elif len(flat) <= 8:
            lines.append(f"  {label:<20} : " + "  ".join(hex_list))
            lines.append(f"  {'':20}   (" + ", ".join(float_list) + ")")
        else:
            lines.append(f"  {label:<20} : [per-channel, {len(flat)} values]")
            for start in range(0, len(flat), 8):
                chunk_h = hex_list[start:start+8]
                chunk_f = float_list[start:start+8]
                lines.append(f"    [{start:>5}] " + "  ".join(chunk_h))
                lines.append(f"           (" + ", ".join(chunk_f) + ")")
        lines.append("")

    _param_line("scale_in",   entry.get("scale_in"),  is_float=True)
    _param_line("zp_in",      entry.get("zp_in"),     is_float=False)
    _param_line("scale_out",  entry.get("scale_out"), is_float=True)
    _param_line("zp_out",     entry.get("zp_out"),    is_float=False)
    _param_line("scale_w",    entry.get("scale_w"),   is_float=True)
    _param_line("zp_w",       entry.get("zp_w"),      is_float=False)
    if entry.get("alpha") is not None:
        _param_line("alpha (PTF)", entry["alpha"],     is_float=True)

    # Dyadic requantization parameters
    m_int_td = entry.get("m_int")
    shift_td = entry.get("shift")
    if m_int_td is not None:
        m_data = m_int_td.get("data") if isinstance(m_int_td, dict) else m_int_td
        _param_line("m_int", m_data, is_float=False)   # integer — use 2's-complement hex
    if shift_td is not None:
        s_data = shift_td.get("data") if isinstance(shift_td, dict) else shift_td
        _param_line("shift (n)", s_data, is_float=False)

    # ── QUANTIZED INPUT ───────────────────────────────────────────────────────
    lines.append("")
    lines += _header("QUANTIZED INPUT TENSOR", char="-")
    qi = _get_tensor(entry.get("q_input"))
    if qi is None:
        lines.append("  (not available — module may not have been quantized)")
    else:
        bw = _bit_width_of_dtype(qi.dtype)
        lines.append(f"  Shape      : {_fmt_shape(list(qi.shape))}")
        lines.append(f"  Dtype      : {qi.dtype}  ({bw}-bit)")
        lines.append(f"  Elements   : {qi.numel()}")
        lines.append(f"  Range      : [{qi.min().item()},  {qi.max().item()}]")
        lines.append(f"  Layout     : C-contiguous, row-major within each dimension")
        lines.append("")
        lines.append("  -- HEX VALUES (input integers fed into MAC units) --")
        lines.extend(format_tensor_hex_block(qi, bit_width=bw, indent="  "))

    # ── QUANTIZED WEIGHTS ─────────────────────────────────────────────────────
    lines.append("")
    lines += _header("QUANTIZED WEIGHT TENSOR", char="-")
    qw = _get_tensor(entry.get("q_weights"))
    if qw is None:
        lines.append("  (not present — elementwise module has no learnable weights)")
    else:
        bw = _bit_width_of_dtype(qw.dtype)
        shape = list(qw.shape)
        lines.append(f"  Shape      : {_fmt_shape(shape)}")
        lines.append(f"  Dtype      : {qw.dtype}  ({bw}-bit)")
        lines.append(f"  Elements   : {qw.numel()}")
        lines.append(f"  Range      : [{qw.min().item()},  {qw.max().item()}]")
        if len(shape) == 4:
            lines.append(f"  Layout     : OIHW  [out_channels={shape[0]}, in_channels={shape[1]}, "
                          f"kH={shape[2]}, kW={shape[3]}]")
        elif len(shape) == 2:
            lines.append(f"  Layout     : [out_features={shape[0]}, in_features={shape[1]}]")
        lines.append("")
        lines.append("  -- HEX VALUES (integer weights loaded into MAC kernels) --")
        lines.extend(format_tensor_hex_block(qw, bit_width=bw, indent="  "))

    # ── QUANTIZED BIAS ────────────────────────────────────────────────────────
    lines.append("")
    lines += _header("QUANTIZED BIAS TENSOR", char="-")
    qb = _get_tensor(entry.get("q_bias"))
    if qb is None:
        lines.append("  (not present — bias is None OR module has no bias term)")
    else:
        # Bias is stored as float (int32-range) — convert to int32 for display
        qb_int = qb.to(torch.int32) if qb.dtype == torch.float32 else qb
        bw = 32
        lines.append(f"  Shape      : {_fmt_shape(list(qb_int.shape))}")
        lines.append(f"  Dtype      : int32 (stored as float32 in PyTorch for F.conv/linear compat)")
        lines.append(f"  Elements   : {qb_int.numel()}")
        lines.append(f"  Range      : [{qb_int.min().item()},  {qb_int.max().item()}]")
        lines.append(f"  Note       : Includes zero-point correction: b_int = round(bias/s_b) + w_sum*(128-zp_x)")
        lines.append("")
        lines.append("  -- HEX VALUES (int32 bias pre-loaded into accumulator) --")
        lines.extend(format_tensor_hex_block(qb_int, bit_width=bw, indent="  "))

    lines.append("")
    lines += _header("END OF FILE", char="=")

    out_path.write_text("\n".join(lines), encoding="utf-8")


# ══════════════════════════════════════════════════════════════════════════════
# 5. HEX FILE 2 — OUTPUT ACTIVATIONS
# ══════════════════════════════════════════════════════════════════════════════

def write_outputs_hex(entry: dict, mod_name: str, out_path: Path) -> None:
    """
    Write <module>_outputs.hex

    Contains the full quantized output tensor in HEX, structured by shape,
    with header information to allow direct comparison against hardware output.
    """
    mod_type = entry.get("module_type", "Unknown")
    lines    = []

    lines += _header(f"MODULE: {mod_name}  |  TYPE: {mod_type}", char="=")
    lines.append(f"  Generated  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"  File       : {out_path.name}")
    lines.append(f"  Purpose    : Quantized OUTPUT for hardware result verification")
    lines.append("")

    # Output quant params (re-quantization reference)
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

    # Output tensor
    lines += _header("QUANTIZED OUTPUT TENSOR", char="-")
    qo = _get_tensor(entry.get("q_output"))
    if qo is None:
        lines.append("  (not available)")
    else:
        bw     = _bit_width_of_dtype(qo.dtype)
        shape  = list(qo.shape)
        n_elem = qo.numel()

        lines.append(f"  Shape      : {_fmt_shape(shape)}")
        lines.append(f"  Dtype      : {qo.dtype}  ({bw}-bit)")
        lines.append(f"  Elements   : {n_elem}")
        lines.append(f"  Range      : [{qo.min().item()},  {qo.max().item()}]")

        # Explain layout for common shapes
        if len(shape) == 4:
            lines.append(f"  Layout     : NCHW  [batch={shape[0]}, channels={shape[1]}, "
                          f"H={shape[2]}, W={shape[3]}]")
        elif len(shape) == 3:
            lines.append(f"  Layout     : [batch={shape[0]}, seq_len={shape[1]}, features={shape[2]}]")
        elif len(shape) == 2:
            lines.append(f"  Layout     : [batch={shape[0]}, features={shape[1]}]")

        lines.append("")

        # For large tensors, emit a spatial/token map note
        if n_elem > 4096:
            lines.append(f"  NOTE: {n_elem} elements total. Output is grouped by leading dimensions.")
            lines.append(f"        Each row of hex values corresponds to the innermost dimension.")
            lines.append("")

        lines.append("  -- HEX VALUES (output integers, exact hardware output representation) --")
        lines.extend(format_tensor_hex_block(qo, bit_width=bw, indent="  "))

    lines.append("")
    lines += _header("END OF FILE", char="=")

    out_path.write_text("\n".join(lines), encoding="utf-8")


# ══════════════════════════════════════════════════════════════════════════════
# 6. SUMMARY LOG FILE
# ══════════════════════════════════════════════════════════════════════════════

def write_summary_log(entry: dict, mod_name: str,
                      hex_in_path: Path, hex_out_path: Path,
                      out_path: Path) -> None:
    """
    Write <module>_summary.log

    Human-readable hardware validation guide for this module.
    """
    mod_type = entry.get("module_type", "Unknown")
    lines    = []

    # ── File header ──────────────────────────────────────────────────────────
    lines += _header(f"HARDWARE VALIDATION SUMMARY  ·  {mod_name}", char="═")
    lines.append(f"  Generated   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"  Module name : {mod_name}")
    lines.append(f"  Module type : {mod_type}")
    lines.append("")
    lines.append("  Companion files:")
    lines.append(f"    Input/Weights/Biases HEX : {hex_in_path.name}")
    lines.append(f"    Output activations HEX   : {hex_out_path.name}")
    lines.append(f"    This summary             : {out_path.name}")
    lines.append("")

    # ── A. Module overview ───────────────────────────────────────────────────
    lines += _header("A.  MODULE OVERVIEW", char="─")
    in_sh  = entry.get("input_shape")
    out_sh = entry.get("output_shape")
    lines.append(f"  Module name    : {mod_name}")
    lines.append(f"  Module type    : {mod_type}")
    lines.append(f"  Input  shape   : {_fmt_shape(in_sh)}")
    lines.append(f"  Input  dtype   : {_dtype_label(entry.get('input_dtype',''))}")
    lines.append(f"  Output shape   : {_fmt_shape(out_sh)}")
    lines.append(f"  Output dtype   : {_dtype_label(entry.get('output_dtype',''))}")
    lines.append("")

    # Weight / bias geometry
    w_sh = entry.get("weight_shape")
    b_sh = entry.get("bias_shape")
    if w_sh:
        lines.append(f"  Weight shape   : {_fmt_shape(w_sh)}")
        lines.append(f"  Weight dtype   : {_dtype_label(entry.get('weight_dtype',''))}")
        lines.append(f"  Weight memory  : {_fmt_bytes(entry.get('weight_mem_bytes', 0))}")
    if b_sh:
        lines.append(f"  Bias shape     : {_fmt_shape(b_sh)}")
        lines.append(f"  Bias memory    : {_fmt_bytes(entry.get('bias_mem_bytes', 0))}")
    lines.append(f"  Activation in  : {_fmt_bytes(entry.get('act_in_bytes', 0))}")
    lines.append(f"  Activation out : {_fmt_bytes(entry.get('act_out_bytes', 0))}")
    lines.append("")

    # ── B. Precision details ─────────────────────────────────────────────────
    lines += _header("B.  PRECISION DETAILS", char="─")

    if mod_type in ("QConv2d", "QLinear"):
        lines.append("  Input  precision    : uint8  — unsigned 8-bit  [0 .. 255]")
        lines.append("                        Note: before MAC, input is shifted by -128,")
        lines.append("                        producing a signed range ~[-128 .. 127] for GEMM.")
        lines.append("  Weight precision    : int8   — signed 8-bit    [-127 .. 127]")
        lines.append("                        Clipped to [-127, 127] to avoid INT8_MIN edge case.")
        lines.append("  Bias   precision    : int32  — 32-bit signed accumulator pre-load.")
        lines.append("                        Value includes zero-point correction term.")
        lines.append("  MAC accumulation    : int64  — 64-bit signed accumulator.")
        lines.append("                        Required: worst case = K*K*C_in * 127 * 127.")
        lines.append("  Re-quantization     : int64 → uint8 via dyadic fixed-point (requantize).")
        lines.append("  Output precision    : uint8  — unsigned 8-bit  [0 .. 255]")
    elif mod_type == "QIntGELU":
        lines.append("  Input  precision    : int8   — signed 8-bit    [-128 .. 127]")
        lines.append("  Polynomial compute  : int32/int64 — quadratic intermediate products.")
        lines.append("                        (q_p + q_b)^2 + q_c computed in integer domain.")
        lines.append("  Re-quantization     : int64 → int8 via dyadic fixed-point.")
        lines.append("  Output precision    : int8   — signed 8-bit    [-128 .. 127]")
    elif mod_type == "QIntSoftmax":
        lines.append("  Input  precision    : int8   — signed 8-bit, used as log2-domain argument.")
        lines.append("  Exp2 accumulation   : int64  — q_exp scaled by 2^n_exp (n_exp=23).")
        lines.append("  Attention output    : 4-bit log2-power index (attn_q ∈ [0, 15]).")
        lines.append("  Final output        : float32 renormalized probabilities in [0, 1].")
        lines.append("                        NOTE: output in .hex file is float32 IEEE-754.")
    elif mod_type == "QIntLayerNorm":
        lines.append("  Input  precision    : uint8  — unsigned 8-bit  [0 .. 255]  (PTF scaled).")
        lines.append("  PTF alpha           : per-channel power-of-2 exponent (bit-shift at runtime).")
        lines.append("  Variance accum      : int64  — (C*m2 - m1^2) can overflow int32 for large C.")
        lines.append("  Affine (γ, β)       : float32 parameters, folded into integer const_1/const_2.")
        lines.append("  Affine multiply     : fixed-point: n2 * x_bar >> n1  (avoids float in inner loop).")
        lines.append("  Output precision    : uint8  — unsigned 8-bit  [0 .. 255]")
    lines.append("")

    # ── C. Quantization scheme ───────────────────────────────────────────────
    lines += _header("C.  QUANTIZATION SCHEME", char="─")

    s_in   = entry.get("scale_in")
    zp_in  = entry.get("zp_in")
    s_out  = entry.get("scale_out")
    zp_out = entry.get("zp_out")
    s_w    = entry.get("scale_w")
    zp_w   = entry.get("zp_w")
    alpha  = entry.get("alpha")

    if mod_type in ("QConv2d", "QLinear"):
        lines.append("  Input quantization:")
        lines.append("    Scheme    : ASYMMETRIC  (zero-point ≠ 0 in general)")
        lines.append("    Granularity: PER-TENSOR (single scale and zp for entire activation map)")
        lines.append(f"    scale_in  : {_fmt_scale(s_in)}")
        lines.append(f"    zp_in     : {_fmt_scale(zp_in)}")
        lines.append(f"    Encode    : q_int = clamp(round(x / scale_in) + zp_in, 0, 255)")
        lines.append(f"    Decode    : x_real = (q_int - zp_in) * scale_in")
        lines.append("")
        lines.append("  Weight quantization:")
        lines.append("    Scheme    : SYMMETRIC   (zero-point = 0 nominally)")
        lines.append("    Granularity: PER-CHANNEL (one scale per output channel / neuron)")
        lines.append(f"    scale_w   : {_fmt_scale(s_w)}")
        lines.append(f"    zp_w      : {_fmt_scale(zp_w)}")
        lines.append(f"    Encode    : w_int[oc] = clamp(round(W[oc] / scale_w[oc]), -127, 127)")
        lines.append("")
        lines.append("  Output quantization:")
        lines.append("    Scheme    : ASYMMETRIC  PER-TENSOR")
        lines.append(f"    scale_out : {_fmt_scale(s_out)}")
        lines.append(f"    zp_out    : {_fmt_scale(zp_out)}")
        lines.append(f"    Encode    : y_int = clamp(requantize(acc, ratio[oc], zp_out), 0, 255)")
        lines.append(f"    ratio     = scale_in * scale_w / scale_out  [per output channel]")
        m_int_td = entry.get("m_int")
        shift_td = entry.get("shift")
        if m_int_td is not None and shift_td is not None:
            m_data = m_int_td.get("data") if isinstance(m_int_td, dict) else m_int_td
            s_data = shift_td.get("data") if isinstance(shift_td, dict) else shift_td
            lines.append(f"    m_int     : {_fmt_scale(m_data)}  [Q31 fixed-point mantissa]")
            lines.append(f"    shift (n) : {_fmt_scale(s_data)}  [right-shift count]")
            lines.append(f"    hw op     : (acc * m_int + round_offset) >> shift  +  zp_out")
        lines.append("")
        lines.append("  Bias quantization:")
        lines.append("    scale_b[oc] = scale_in * scale_w[oc]")
        lines.append("    b_int[oc]   = round(bias[oc] / scale_b[oc]) + zp_correction[oc]")
        lines.append("    zp_correction[oc] = w_sum[oc] * (128 - zp_in)  [absorbs asymmetric offset]")
    elif mod_type == "QIntGELU":
        lines.append("  Input quantization:")
        lines.append("    Scheme    : ASYMMETRIC  PER-TENSOR  (signed int8)")
        lines.append(f"    scale_in  : {_fmt_scale(s_in)}")
        lines.append(f"    zp_in     : {_fmt_scale(zp_in)}")
        lines.append("")
        lines.append("  GELU polynomial constants (fixed at init, all integers):")
        lines.append("    a=-0.2888, b=-1.769, c=1.0  → q_b, q_c, q_max computed from scale.")
        lines.append("")
        lines.append("  Output quantization:")
        lines.append("    Scheme    : ASYMMETRIC  PER-TENSOR  (signed int8)")
        lines.append(f"    scale_out : {_fmt_scale(s_out)}")
        lines.append(f"    zp_out    : {_fmt_scale(zp_out)}")
        m_int_td = entry.get("m_int")
        shift_td = entry.get("shift")
        if m_int_td is not None and shift_td is not None:
            m_data = m_int_td.get("data") if isinstance(m_int_td, dict) else m_int_td
            s_data = shift_td.get("data") if isinstance(shift_td, dict) else shift_td
            lines.append(f"    m_int     : {_fmt_scale(m_data)}  [Q31 fixed-point mantissa, scalar]")
            lines.append(f"    shift (n) : {_fmt_scale(s_data)}  [right-shift count, scalar]")
            lines.append(f"    hw op     : (acc * m_int + round_offset) >> shift  +  zp_out")
    elif mod_type == "QIntSoftmax":
        lines.append("  Input quantization:")
        lines.append("    Scheme    : PER-TENSOR signed int8")
        lines.append(f"    scale_in  : {_fmt_scale(s_in)}")
        lines.append("  Output      : NOT standard quant — power-of-2 log2 probabilities.")
        lines.append("    attn_q ∈ [0, 15]  →  attn = 2^(attn_q - 15),  renormalized to sum=1.")
    elif mod_type == "QIntLayerNorm":
        lines.append("  Input quantization:")
        lines.append("    Scheme    : ASYMMETRIC  PER-CHANNEL via PTF (Power-of-Two Factor)")
        lines.append("    Granularity: PER-CHANNEL with binary-shift alpha per channel")
        lines.append(f"    scale_in  : {_fmt_scale(s_in)}  (base scale; each channel uses scale_in * 2^alpha[c])")
        lines.append(f"    zp_in     : {_fmt_scale(zp_in)}")
        if alpha is not None:
            lines.append(f"    alpha     : {_fmt_scale(alpha)}")
        lines.append("")
        lines.append("  Output quantization:")
        lines.append("    Scheme    : ASYMMETRIC  PER-TENSOR  (uint8)")
        lines.append(f"    scale_out : {_fmt_scale(s_out)}")
        lines.append(f"    zp_out    : {_fmt_scale(zp_out)}")
    lines.append("")

    # ── D. Parameter details ─────────────────────────────────────────────────
    lines += _header("D.  PARAMETER MEMORY DETAILS", char="─")

    if w_sh:
        bw = entry.get("weight_bits", 8)
        n_w = 1
        for d in w_sh:
            n_w *= d
        lines.append(f"  Weight tensor:")
        lines.append(f"    Shape          : {_fmt_shape(w_sh)}")
        lines.append(f"    Elements       : {n_w}")
        lines.append(f"    Bit-width      : {bw}-bit (stored as fp32 in PyTorch; quantized at inference)")
        lines.append(f"    FP32 memory    : {_fmt_bytes(entry.get('weight_mem_bytes', 0))}")
        lines.append(f"    INT8 footprint : {_fmt_bytes(n_w * bw // 8)}  (hardware storage)")
        lines.append("")
    if b_sh:
        n_b = b_sh[0] if b_sh else 0
        lines.append(f"  Bias tensor:")
        lines.append(f"    Shape          : {_fmt_shape(b_sh)}")
        lines.append(f"    Elements       : {n_b}")
        lines.append(f"    Precision      : int32 (effective 32-bit after zp_correction)")
        lines.append(f"    Memory         : {_fmt_bytes(entry.get('bias_mem_bytes', 0))}")
        lines.append("")

    # ── E. Hardware validation notes ─────────────────────────────────────────
    lines += _header("E.  HARDWARE VALIDATION NOTES", char="─")

    if mod_type in ("QConv2d", "QLinear"):
        lines.append("  Integer ranges to verify on hardware:")
        lines.append("    Input (pre-shift)  : [0, 255]  unsigned 8-bit")
        lines.append("    Input (post-shift) : [-128, 127]  after subtracting 128 from each element")
        lines.append("    Weights            : [-127, 127]  signed 8-bit (clipped to avoid -128)")
        lines.append("    Bias               : int32 range  (pre-loaded into accumulator register)")
        lines.append("    Accumulator        : int64  (hardware must support 64-bit accumulation)")
        lines.append("    Output             : [0, 255]  after requantize + clamp")
        lines.append("")
        lines.append("  MAC operation (per output element):")
        if mod_type == "QConv2d":
            lines.append("    acc = sum_{ic,kh,kw}( x_shifted[ic,h+kh,w+kw] * w_int[oc,ic,kh,kw] )")
        else:
            lines.append("    acc = sum_{in_feat}( x_shifted[in_feat] * w_int[out_feat, in_feat] )")
        lines.append("    acc += b_int[oc]")
        lines.append("    y_int = requantize(acc, ratio[oc], zp_out)")
        lines.append("    y_int = clamp(y_int, 0, 255)")
        lines.append("")
        lines.append("  Requantize (dyadic fixed-point — NO float divide on hardware):")
        lines.append("    ratio  = scale_in * scale_w[oc] / scale_out")
        lines.append("    ratio  → (mantissa, exponent) via frexp")
        lines.append("    m_int  = round(mantissa * 2^31)   [31-bit fixed-point mantissa]")
        lines.append("    n      = 31 - exponent             [right-shift count]")
        lines.append("    result = (acc * m_int + round_offset) >> n  + zp_out")
        lines.append("")
        lines.append("  Saturation / clamping behavior:")
        lines.append("    Accumulator : int64 — no saturation expected for typical network sizes.")
        lines.append("    Output clamp: hard clamp to [0, 255] AFTER requantize.")
        lines.append("    Any hardware output outside [0,255] indicates a quantization error.")
        lines.append("")
        lines.append("  Memory layout / ordering assumption:")
        if mod_type == "QConv2d":
            lines.append("    Input  tensor : NCHW  [batch, channel, height, width]")
            lines.append("    Weight tensor : OIHW  [out_ch, in_ch, kernel_h, kernel_w]")
            lines.append("    Output tensor : NCHW  [batch, channel, height, width]")
        else:
            lines.append("    Input  tensor : [..., in_features]   (last dim = feature)")
            lines.append("    Weight tensor : [out_features, in_features]")
            lines.append("    Output tensor : [..., out_features]")
    elif mod_type == "QIntGELU":
        lines.append("  Integer datapath sequence:")
        lines.append("    1. x_int = clamp(round(x / s_x) + zp_x,  -128, 127)   → signed int8")
        lines.append("    2. q     = clamp(round(x / s),  -q_max, q_max)         → argument of poly")
        lines.append("    3. q_l   = (|q| + q_b)^2 + q_c                         → quadratic output")
        lines.append("    4. q_erf = sign(q) * q_l                                → signed poly")
        lines.append("    5. q_out = x_int * (q_erf + q_c)                        → GELU product")
        lines.append("    6. y_int = requantize(-q_out.long(), ratio, zp_y)        → int8 output")
        lines.append("  Expected output range: [-128, 127]  signed int8.")
        lines.append("  GELU output is always ≥ 0 for positive inputs (saturation at 127 possible).")
    elif mod_type == "QIntSoftmax":
        lines.append("  Integer datapath sequence:")
        lines.append("    1. q_int = round(x / s_x).long()")
        lines.append("    2. q_bar = (q_int - q_max).clamp(floor_factor * q_ln2)")
        lines.append("    3. z     = floor(q_bar / q_ln2)       — integer exponent")
        lines.append("    4. q_p   = q_bar - z * q_ln2          — residual in [0, q_ln2)")
        lines.append("    5. q_l   = (q_p + q_b)^2 + q_c        — 2^q_p polynomial approx")
        lines.append("    6. q_exp = q_l << (23 - z)  [or >>]   — full exp2 value (int64)")
        lines.append("    7. q_sum = sum(q_exp) along softmax dim")
        lines.append("    8. attn_q = clamp(15 - floor(log2(q_sum / q_exp)), 0, 15)")
        lines.append("    9. Output = 2^(attn_q - 15) / sum(2^(attn_q - 15))")
        lines.append("  HEX output file contains IEEE-754 float32 (final renormalized probabilities).")
    elif mod_type == "QIntLayerNorm":
        lines.append("  Integer datapath sequence:")
        lines.append("    1. x_int = clamp(round(x / (s_x * 2^alpha)) + zp_x,  0, 255)")
        lines.append("    2. x_bar = (x_int - zp_x) * 2^alpha                    → int64 re-scaled")
        lines.append("    3. m1    = sum(x_bar,    dim=-1)                        → int64")
        lines.append("    4. m2    = sum(x_bar^2,  dim=-1)                        → int64")
        lines.append("    5. var   = (C * m2 - m1^2).clamp(0).float()             → fp32 variance*C^2")
        lines.append("    6. std   = sqrt(var + eps)                              → fp32 (unavoidable)")
        lines.append("    7. a     = const_1 / std   where const_1 = C * gamma / s_y")
        lines.append("    8. b     = const_2 - a * m1 / C")
        lines.append("    9. n2 * x_bar >> n1  + round(b * 2^n1)  → integer affine result")
        lines.append("   10. y_int = clamp(result + zp_y, 0, 255)")
        lines.append("  NOTE: sqrt() in step 6 is float32 — hardware needs an fp32 sqrt unit.")
        lines.append("  All other steps are integer-only (add, multiply, shift, clamp).")
        lines.append("  Expected output range: [0, 255]  unsigned int8.")
    lines.append("")

    # ── F. File cross-reference ───────────────────────────────────────────────
    lines += _header("F.  HOW TO USE THE HEX FILES", char="─")
    lines.append(f"  {hex_in_path.name}")
    lines.append("    Feed the [QUANTIZED INPUT] section into the hardware input buffer.")
    if w_sh:
        lines.append("    Load [QUANTIZED WEIGHTS] into the weight SRAM / register file.")
    if b_sh:
        lines.append("    Pre-load [QUANTIZED BIAS] into the int32 accumulator bias register.")
    lines.append("    All QUANTIZATION PARAMETERS are provided as IEEE-754 hex for reference.")
    lines.append("")
    lines.append(f"  {hex_out_path.name}")
    lines.append("    Contains the EXPECTED output integers from the MAC + requantize pipeline.")
    lines.append("    Compare hardware output registers against these values element-by-element.")
    lines.append("    Any mismatch indicates either:")
    lines.append("      (a) incorrect integer arithmetic (overflow, wrong shift count),")
    lines.append("      (b) wrong scale/zp applied during requantization, or")
    lines.append("      (c) saturation/clamping applied at the wrong stage.")
    lines.append("")
    lines.append("  Tensor element ordering in both files:")
    lines.append("    C-contiguous (row-major) — same as PyTorch default layout.")
    lines.append("    Elements are in the same order as torch.Tensor.reshape(-1).")
    lines.append("")

    lines += _header("END OF SUMMARY", char="═")

    out_path.write_text("\n".join(lines), encoding="utf-8")


# ══════════════════════════════════════════════════════════════════════════════
# 7. MAIN
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    ap = argparse.ArgumentParser(
        description="Dump fine-grained HEX + summary files for a single quantized module.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    ap.add_argument("--trace",  default="quant_trace.pkl",
                    help="Path to the .pkl trace file  (default: quant_trace.pkl)")
    ap.add_argument("--module", default=None,
                    help="Module name (or partial name) to dump.  "
                         "Omit for interactive selection.")
    ap.add_argument("--outdir", default=".",
                    help="Output directory for the three generated files  (default: .)")
    return ap.parse_args()


def main():
    args    = parse_args()
    trace_path = Path(args.trace)
    out_dir    = Path(args.outdir)

    if not trace_path.exists():
        sys.exit(f"ERROR: trace file not found: {trace_path}")

    out_dir.mkdir(parents=True, exist_ok=True)

    # Load trace
    with open(trace_path, "rb") as f:
        payload = pickle.load(f)

    trace = payload.get("trace", {})
    if not trace:
        sys.exit("ERROR: trace payload contains no module entries.")

    # Select module
    mod_name, entry = select_module(trace, args.module)

    # Build output paths — sanitise module name for filenames
    safe_name = mod_name.replace(".", "_").replace("/", "_")
    p_hex_in  = out_dir / f"{safe_name}_inputs_weights_biases.hex"
    p_hex_out = out_dir / f"{safe_name}_outputs.hex"
    p_summary = out_dir / f"{safe_name}_summary.log"

    # Write all three files
    write_inputs_weights_biases_hex(entry, mod_name, p_hex_in)
    write_outputs_hex(entry, mod_name, p_hex_out)
    write_summary_log(entry, mod_name, p_hex_in, p_hex_out, p_summary)

    # Single-line completion report
    print(f"\n  Module  : {mod_name}  ({entry.get('module_type','?')})")
    print(f"  Written : {p_hex_in}")
    print(f"           {p_hex_out}")
    print(f"           {p_summary}")


if __name__ == "__main__":
    main()
