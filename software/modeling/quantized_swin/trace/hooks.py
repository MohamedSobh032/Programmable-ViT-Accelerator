"""
trace/hooks.py
==============
Forward hooks for the hardware-validation trace.

``register_trace_hooks`` attaches callbacks to each quantized module, then
the callbacks capture inputs and outputs for the trace builders.
"""

from __future__ import annotations

from collections import OrderedDict

import torch.nn as nn

from quantized_swin.layers.linear    import QLinear
from quantized_swin.layers.layernorm import QIntLayerNorm
from quantized_swin.layers.gelu      import QIntGELU
from quantized_swin.layers.softmax   import QIntSoftmax
from quantized_swin.trace.builders   import (
    _build_qlinear_entry,
    _build_qintlayernorm_entry,
    _build_qintgelu_entry,
    _build_qintsoftmax_entry,
)

# ---------------------------------------------------------------------------
# Module-level state
# ---------------------------------------------------------------------------

#: Ordered dict filled by hooks during the inference pass.
#: Keys are dotted module names; values are trace entry dicts.
_trace_cache: OrderedDict = OrderedDict()

#: Hook handles returned by ``register_forward_hook``.
#: Callers should remove them after collection.
_hook_handles: list = []


# ---------------------------------------------------------------------------
# Hook registration
# ---------------------------------------------------------------------------

def register_trace_hooks(model: nn.Module) -> None:
    """
    Register forward hooks on all traceable quantized modules.

    Existing hooks and cached entries are cleared first, so it is safe to
    call this more than once.

    Parameters
    ----------
    model : nn.Module
        A ``SwinTransformer`` (or any ``nn.Module`` hierarchy) that has been
        frozen and is ready for quantized inference.
    """
    global _trace_cache, _hook_handles
    _trace_cache.clear()
    for h in _hook_handles:
        h.remove()
    _hook_handles.clear()

    # One closure per module type.

    def _qlinear_hook(mod, inp, out, name: str):
        x_in  = inp[0].detach().cpu()
        y_out = (
            out.detach().cpu()
            if not isinstance(out, tuple)
            else out[0].detach().cpu()
        )
        _trace_cache[name] = _build_qlinear_entry(name, mod, x_in, y_out)

    def _qln_hook(mod, inp, out, name: str):
        x_in  = inp[0].detach().cpu()
        y_out = (
            out.detach().cpu()
            if not isinstance(out, tuple)
            else out[0].detach().cpu()
        )
        _trace_cache[name] = _build_qintlayernorm_entry(name, mod, x_in, y_out)

    def _qgelu_hook(mod, inp, out, name: str):
        x_in  = inp[0].detach().cpu()
        y_out = (
            out.detach().cpu()
            if not isinstance(out, tuple)
            else out[0].detach().cpu()
        )
        _trace_cache[name] = _build_qintgelu_entry(name, mod, x_in, y_out)

    def _qsoftmax_hook(mod, inp, out, name: str):
        x_in = inp[0].detach().cpu()
        if isinstance(out, tuple) and len(out) == 2:
            q_exp = out[0].detach().cpu()
            S     = out[1].detach().cpu()
        else:
            q_exp = out.detach().cpu()
            S     = q_exp.sum(dim=-1, keepdim=True).cpu()
        _trace_cache[name] = _build_qintsoftmax_entry(name, mod, x_in, q_exp, S)

    # Attach hooks to every matching submodule.
    for mname, mod in model.named_modules():
        if isinstance(mod, QLinear):
            _hook_handles.append(
                mod.register_forward_hook(
                    lambda m, i, o, n=mname: _qlinear_hook(m, i, o, n)
                )
            )
        elif isinstance(mod, QIntLayerNorm):
            _hook_handles.append(
                mod.register_forward_hook(
                    lambda m, i, o, n=mname: _qln_hook(m, i, o, n)
                )
            )
        elif isinstance(mod, QIntGELU):
            _hook_handles.append(
                mod.register_forward_hook(
                    lambda m, i, o, n=mname: _qgelu_hook(m, i, o, n)
                )
            )
        elif isinstance(mod, QIntSoftmax):
            _hook_handles.append(
                mod.register_forward_hook(
                    lambda m, i, o, n=mname: _qsoftmax_hook(m, i, o, n)
                )
            )
