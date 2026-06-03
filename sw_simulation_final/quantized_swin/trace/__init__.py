"""
quantized_swin.trace
====================
Hardware-validation trace infrastructure.

Provides forward-hook registration utilities and per-module entry builders
that together produce a fully serializable trace payload describing every
quantized operation performed during a single inference pass.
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
