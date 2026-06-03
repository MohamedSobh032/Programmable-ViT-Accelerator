"""
core/observers.py
=================
``MinMaxObserver`` — stateful running min/max tracker used during the
calibration pass to compute per-tensor and per-channel quantization
parameters (scale and zero-point).

Two quantization modes are supported:

* ``"per_tensor"``          — asymmetric, maps the full floating-point range
                              to the entire integer code-book.  Zero-point may
                              be non-zero.  Used for activations.
* ``"per_channel_weight"``  — symmetric, forces zero-point to 0 per output
                              channel.  Eliminates the ``z_w * Σx`` correction
                              term from the MAC accumulator.
"""

import torch
from quantized_swin.core.bit_types import BitType


class MinMaxObserver:
    """
    Tracks the running minimum and maximum of tensors presented via
    :meth:`update`, then derives the affine quantization parameters
    ``(scale, zero_point)`` on demand.

    Parameters
    ----------
    mode : {"per_tensor", "per_channel_weight"}
        Granularity of the statistics.
    """

    def __init__(self, mode: str = "per_tensor") -> None:
        self.mode    = mode
        self.min_val = None
        self.max_val = None
        self.eps     = torch.finfo(torch.float32).eps

    # ------------------------------------------------------------------
    # Statistics accumulation
    # ------------------------------------------------------------------

    def update(self, v: torch.Tensor) -> None:
        """
        Incorporate tensor *v* into the running min/max statistics.

        Parameters
        ----------
        v : torch.Tensor
            Arbitrary-shape floating-point tensor.  Detached and cast to
            ``float32`` before processing.
        """
        v = v.detach().float()
        if self.mode == "per_channel_weight":
            flat    = v.reshape(v.shape[0], -1)
            cur_min = flat.min(dim=1).values
            cur_max = flat.max(dim=1).values
        else:
            cur_min = v.min().unsqueeze(0)
            cur_max = v.max().unsqueeze(0)

        self.min_val = cur_min if self.min_val is None else torch.min(self.min_val, cur_min)
        self.max_val = cur_max if self.max_val is None else torch.max(self.max_val, cur_max)

    # ------------------------------------------------------------------
    # Parameter derivation
    # ------------------------------------------------------------------

    def compute_scale_zp(self, bit_type: BitType):
        """
        Derive ``(scale, zero_point)`` from the accumulated statistics.

        Per-channel weights use a **symmetric** mapping (``zero_point = 0``)
        while per-tensor activations use an **asymmetric** mapping that
        exploits the full integer range.

        Parameters
        ----------
        bit_type : BitType
            Target integer representation.

        Returns
        -------
        scale : torch.Tensor
            Float scale factor (shape ``(C,)`` for per-channel, ``(1,)``
            for per-tensor).
        zero_pt : torch.Tensor
            Integer zero-point (``long`` dtype, same shape as scale).
        """
        qmin, qmax = bit_type.lower_bound, bit_type.upper_bound

        if self.mode == "per_channel_weight":
            # Symmetric: zero_point = 0 — eliminates the z_w * Σx correction
            # term in the MAC accumulator path.
            abs_max = torch.max(-self.min_val, self.max_val)
            scale   = (abs_max / float(qmax)).clamp(self.eps)
            zero_pt = torch.zeros_like(scale).long()
        else:
            # Asymmetric: maps [min_val, max_val] → [qmin, qmax] to avoid
            # wasting integer codes on unused regions of the distribution.
            scale   = ((self.max_val - self.min_val) / float(qmax - qmin)).clamp(self.eps)
            zero_pt = (qmin - torch.round(self.min_val / scale)).clamp(qmin, qmax).long()

        return scale, zero_pt
