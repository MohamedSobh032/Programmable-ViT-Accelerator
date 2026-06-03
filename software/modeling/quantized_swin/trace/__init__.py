"""
quantized_swin.trace
====================
Trace helpers for the hardware-validation pass.

The package provides hook registration and per-module builders that turn one
inference pass into a serializable trace payload.
"""

from quantized_swin.trace.builders import (
    _make_tensor_summary,
    _build_qlinear_entry,
    _build_qintlayernorm_entry,
    _build_qintgelu_entry,
    _build_qintsoftmax_entry,
)
from quantized_swin.trace.hooks import (
    register_trace_hooks,
    _trace_cache,
    _hook_handles,
)

__all__ = [
    "_make_tensor_summary",
    "_build_qlinear_entry",
    "_build_qintlayernorm_entry",
    "_build_qintgelu_entry",
    "_build_qintsoftmax_entry",
    "register_trace_hooks",
    "_trace_cache",
    "_hook_handles",
]
