"""
trace/builders.py
=================
Per-module trace-entry builder functions.

Each ``_build_*_entry`` function accepts the captured input/output tensors
and the frozen module, then returns a fully populated dictionary that
conforms to the hardware validation trace schema.

All tensor payloads are wrapped in :func:`_make_tensor_summary` dicts so
the serialized pickle carries both metadata (shape, dtype, min/max/mean)
and the raw tensor data for hex-dump verification.
"""

from __future__ import annotations

import torch


# ---------------------------------------------------------------------------
# Tensor summary helper
# ---------------------------------------------------------------------------

def _make_tensor_summary(t: torch.Tensor) -> dict | None:
    """
    Return a compact summary dict for tensor *t*.

    The dict carries both statistical metadata and the raw tensor (detached,
    on CPU) so downstream tooling can perform exact hex-level comparisons.

    Parameters
    ----------
    t : torch.Tensor or None

    Returns
    -------
    dict or None
    """
    if t is None:
        return None
    t = t.detach().cpu()
    return {
        "shape": tuple(t.shape),
        "dtype": str(t.dtype),
        "min":   float(t.float().min()),
        "max":   float(t.float().max()),
        "mean":  float(t.float().mean()),
        "data":  t,
    }


# ---------------------------------------------------------------------------
# QLinear trace entry
# ---------------------------------------------------------------------------

def _build_qlinear_entry(
    module_name: str,
    mod,                   # QLinear
    x_in:  torch.Tensor,
    y_out: torch.Tensor,
) -> dict:
    """
    Build a full trace entry for one ``QLinear`` module.

    Parameters
    ----------
    module_name : str
        Dotted module path within the model.
    mod : QLinear
        Frozen quantized linear layer.
    x_in : torch.Tensor
        Captured input tensor (CPU, original dtype from hook).
    y_out : torch.Tensor
        Captured output tensor (CPU).

    Returns
    -------
    dict
        Hardware validation trace entry.
    """
    w_bytes       = mod.weight.numel() * mod.weight.element_size()
    b_bytes       = mod.bias.numel() * mod.bias.element_size() if mod.bias is not None else 0
    act_in_bytes  = x_in.numel()  * x_in.element_size()
    act_out_bytes = y_out.numel() * y_out.element_size()

    # Reconstruct integer input for the trace
    x_int             = (x_in.long() - mod.z_x.cpu().long()).to(torch.int8)
    q_input_tensor    = x_int.detach().cpu()
    q_weights_tensor  = mod.w_int.detach().cpu() if mod.w_int is not None else None
    q_bias_tensor     = mod.b_int.detach().cpu() if mod.b_int is not None else None
    q_output_tensor   = y_out.detach().cpu()

    return {
        "module_type":          "QLinear",
        "input_shape":          tuple(x_in.shape),
        "input_dtype":          str(x_in.dtype),
        "input_layout":         "(..., in_features) C-contiguous",
        "output_shape":         tuple(y_out.shape),
        "output_dtype":         str(y_out.dtype),
        "output_layout":        "(..., out_features) C-contiguous",
        "scale_in":             mod.s_x.item() if mod.s_x is not None else None,
        "zp_in":                int(mod.z_x.item()) if mod.z_x is not None else None,
        "scale_out":            mod.s_y.item() if mod.s_y is not None else None,
        "zp_out":               int(mod.z_y.item()) if mod.z_y is not None else None,
        "scale_w":              mod.s_w.detach().cpu() if mod.s_w is not None else None,
        "zp_w":                 mod.z_w.detach().cpu() if mod.z_w is not None else None,
        "alpha":                None,
        "q_input":              _make_tensor_summary(q_input_tensor),
        "q_weights":            _make_tensor_summary(q_weights_tensor),
        "q_bias":               _make_tensor_summary(q_bias_tensor),
        "q_output":             _make_tensor_summary(q_output_tensor),
        "weight_shape":         tuple(mod.weight.shape),
        "weight_dtype":         str(mod.weight.dtype),
        "weight_bits":          8,
        "weight_mem_bytes":     w_bytes,
        "bias_shape":           tuple(mod.bias.shape) if mod.bias is not None else None,
        "bias_dtype":           "torch.int64",
        "bias_mem_bytes":       b_bytes,
        "m_int":                _make_tensor_summary(mod.M_req.detach().cpu())     if mod.M_req     is not None else None,
        "shift":                _make_tensor_summary(mod.shift_req.detach().cpu()) if mod.shift_req is not None else None,
        "rounding_mode":        "round_half_up",
        "saturation_mode":      "clamp_int8",
        "accumulator_bitwidth": 64,
        "act_in_bytes":         act_in_bytes,
        "act_out_bytes":        act_out_bytes,
        "tensor_layout":        "row_major_C_contiguous",
    }


# ---------------------------------------------------------------------------
# QIntLayerNorm trace entry
# ---------------------------------------------------------------------------

def _build_qintlayernorm_entry(
    module_name: str,
    mod,
    x_in:  torch.Tensor,
    y_out: torch.Tensor,
) -> dict:
    """Build a full trace entry for one ``QIntLayerNorm`` module."""
    act_in_bytes  = x_in.numel()  * x_in.element_size()
    act_out_bytes = y_out.numel() * y_out.element_size()
    return {
        "module_type":          "QIntLayerNorm",
        "input_shape":          tuple(x_in.shape),
        "input_dtype":          str(x_in.dtype),
        "input_layout":         "(..., C) C-contiguous",
        "output_shape":         tuple(y_out.shape),
        "output_dtype":         str(y_out.dtype),
        "output_layout":        "(..., C) C-contiguous",
        "scale_in":             mod.s_x.item() if mod.s_x is not None else None,
        "zp_in":                int(mod.z_x.item()) if mod.z_x is not None else None,
        "scale_out":            mod.s_y.item() if mod.s_y is not None else None,
        "zp_out":               int(mod.z_y.item()) if mod.z_y is not None else None,
        "scale_w":              None,
        "zp_w":                 None,
        "alpha":                None,
        "q_input":              _make_tensor_summary(x_in.detach().cpu()),
        "q_weights":            None,
        "q_bias":               None,
        "q_output":             _make_tensor_summary(y_out.detach().cpu()),
        "weight_shape":         None,
        "weight_dtype":         None,
        "weight_bits":          None,
        "weight_mem_bytes":     0,
        "bias_shape":           None,
        "bias_dtype":           None,
        "bias_mem_bytes":       0,
        "m_int":                _make_tensor_summary(mod.M_gamma.detach().cpu()) if mod.M_gamma is not None else None,
        "shift":                _make_tensor_summary(mod.n_gamma.detach().cpu()) if mod.n_gamma is not None else None,
        "rounding_mode":        "round_half_up",
        "saturation_mode":      "clamp_int8",
        "accumulator_bitwidth": 64,
        "act_in_bytes":         act_in_bytes,
        "act_out_bytes":        act_out_bytes,
        "tensor_layout":        "row_major_C_contiguous",
        # LayerNorm-specific hardware registers
        "ln_C":                 mod.C,
        "ln_M_gamma":           _make_tensor_summary(mod.M_gamma.detach().cpu())    if mod.M_gamma    is not None else None,
        "ln_n_gamma":           _make_tensor_summary(mod.n_gamma.detach().cpu())    if mod.n_gamma    is not None else None,
        "ln_sign_gamma":        _make_tensor_summary(mod.sign_gamma.detach().cpu()) if mod.sign_gamma is not None else None,
        "ln_b_int":             _make_tensor_summary(mod.b_int.detach().cpu())      if mod.b_int      is not None else None,
    }


# ---------------------------------------------------------------------------
# QIntGELU trace entry
# ---------------------------------------------------------------------------

def _build_qintgelu_entry(
    module_name: str,
    mod,
    x_in:  torch.Tensor,
    y_out: torch.Tensor,
) -> dict:
    """Build a full trace entry for one ``QIntGELU`` module."""
    act_in_bytes  = x_in.numel()  * x_in.element_size()
    act_out_bytes = y_out.numel() * y_out.element_size()
    return {
        "module_type":          "QIntGELU",
        "input_shape":          tuple(x_in.shape),
        "input_dtype":          str(x_in.dtype),
        "input_layout":         "(..., C) C-contiguous",
        "output_shape":         tuple(y_out.shape),
        "output_dtype":         str(y_out.dtype),
        "output_layout":        "(..., C) C-contiguous",
        "scale_in":             mod.s_x.item() if mod.s_x is not None else None,
        "zp_in":                int(mod.z_x.item()) if mod.z_x is not None else None,
        "scale_out":            mod.s_y.item() if mod.s_y is not None else None,
        "zp_out":               int(mod.z_y.item()) if mod.z_y is not None else None,
        "scale_w":              None,
        "zp_w":                 None,
        "alpha":                None,
        "q_input":              _make_tensor_summary(x_in.detach().cpu()),
        "q_weights":            None,
        "q_bias":               None,
        "q_output":             _make_tensor_summary(y_out.detach().cpu()),
        "weight_shape":         None,
        "weight_dtype":         None,
        "weight_bits":          None,
        "weight_mem_bytes":     0,
        "bias_shape":           None,
        "bias_dtype":           None,
        "bias_mem_bytes":       0,
        "m_int":                None,
        "shift":                None,
        "rounding_mode":        "lut_exact",
        "saturation_mode":      "clamp_int8",
        "accumulator_bitwidth": 8,
        "act_in_bytes":         act_in_bytes,
        "act_out_bytes":        act_out_bytes,
        "tensor_layout":        "row_major_C_contiguous",
        "gelu_lut":             _make_tensor_summary(mod._lut_gelu.detach().cpu()) if mod._lut_gelu is not None else None,
    }


# ---------------------------------------------------------------------------
# QIntSoftmax trace entry
# ---------------------------------------------------------------------------

def _build_qintsoftmax_entry(
    module_name:  str,
    mod,
    x_in:         torch.Tensor,
    q_exp_out:    torch.Tensor,
    S_out:        torch.Tensor,
) -> dict:
    """Build a full trace entry for one ``QIntSoftmax`` module."""
    act_in_bytes  = x_in.numel()     * x_in.element_size()
    act_out_bytes = q_exp_out.numel() * q_exp_out.element_size()
    return {
        "module_type":              "QIntSoftmax",
        "input_shape":              tuple(x_in.shape),
        "input_dtype":              str(x_in.dtype),
        "input_layout":             "(..., N) C-contiguous",
        "output_shape":             tuple(q_exp_out.shape),
        "output_dtype":             str(q_exp_out.dtype),
        "output_layout":            "(..., N) C-contiguous",
        "scale_in":                 mod.s_x.item() if mod.s_x is not None else None,
        "zp_in":                    0,
        "scale_out":                None,
        "zp_out":                   None,
        "scale_w":                  None,
        "zp_w":                     None,
        "alpha":                    None,
        "q_input":                  _make_tensor_summary(x_in.detach().cpu()),
        "q_weights":                None,
        "q_bias":                   None,
        "q_output":                 _make_tensor_summary(q_exp_out.detach().cpu()),
        "weight_shape":             None,
        "weight_dtype":             None,
        "weight_bits":              None,
        "weight_mem_bytes":         0,
        "bias_shape":               None,
        "bias_dtype":               None,
        "bias_mem_bytes":           0,
        "m_int":                    None,
        "shift":                    None,
        "rounding_mode":            "lut_exact",
        "saturation_mode":          "none",
        "accumulator_bitwidth":     64,
        "act_in_bytes":             act_in_bytes,
        "act_out_bytes":            act_out_bytes,
        "tensor_layout":            "row_major_C_contiguous",
        "softmax_q_ln2":            mod.q_ln2,
        "softmax_N_EXP":            mod._N_EXP,
        "softmax_floor_factor":     mod.floor_factor,
        "softmax_lut_exp":          _make_tensor_summary(mod._lut_exp.detach().cpu()) if mod._lut_exp is not None else None,
        "softmax_q_bar_min":        mod._q_bar_min,
        "softmax_S":                _make_tensor_summary(S_out.detach().cpu()),
    }
