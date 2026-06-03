"""
core/observers.py
=================
Running min/max observers used during calibration to get scale and zero-point.

Two modes are supported:

* ``"per_tensor"``         — asymmetric mapping for activations.
* ``"per_channel_weight"`` — symmetric mapping for per-output-channel weights.
"""

import torch
from quantized_swin.core.bit_types import BitType


class MinMaxObserver:
    """
    Tracks min/max values from tensors passed to :meth:`update`, then
    derives ``(scale, zero_point)`` when asked.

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
    # Stats collection
    # ------------------------------------------------------------------

    def update(self, v: torch.Tensor) -> None:
        """
        Fold tensor *v* into the running min/max statistics.

        Parameters
        ----------
        v : torch.Tensor
            Any floating-point tensor shape.  It is detached and cast to
            ``float32`` before being used.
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
    # Scale / zero-point derivation
    # ------------------------------------------------------------------

    def compute_scale_zp(self, bit_type: BitType):
        """
        Derive ``(scale, zero_point)`` from the collected stats.

        Per-channel weights stay symmetric with ``zero_point = 0``. Per-
        tensor activations use the full integer range with an asymmetric map.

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
            # Symmetric path: ``zero_point = 0`` so the MAC path does not need
            # the ``z_w * Σx`` correction term.
            abs_max = torch.max(-self.min_val, self.max_val)
            scale   = (abs_max / float(qmax)).clamp(self.eps)
            zero_pt = torch.zeros_like(scale).long()
        else:
            # Asymmetric path: map ``[min_val, max_val]`` onto ``[qmin, qmax]``
            # instead of leaving integer codes on the table.
            scale   = ((self.max_val - self.min_val) / float(qmax - qmin)).clamp(self.eps)
            zero_pt = (qmin - torch.round(self.min_val / scale)).clamp(qmin, qmax).long()

        return scale, zero_pt
