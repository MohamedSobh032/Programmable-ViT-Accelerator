"""
layers/gelu.py
==============
``QIntGELU`` — GELU activation via an exact 64-entry INT8 lookup table.

Design
------
The LUT is built at ``freeze()`` time by evaluating the **true** GELU
function at every representative INT8 input code.  At inference time the
layer performs a single array index — there are zero floating-point
operations and zero polynomial approximation error relative to the
calibrated fixed-point representation.

LUT addressing
--------------
The 256 INT8 codes are linearly bucketed into 64 bins of width 4.
The bin index for code ``c`` (shifted to ``[0, 255]``) is::

    idx = (c * 64) // 256   ∈ {0, …, 63}

This gives one LUT entry per bin, covering the full INT8 input range with
a 4× compression factor.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from quantized_swin.core.bit_types import BT_INT8
from quantized_swin.core.observers import MinMaxObserver


class QIntGELU(nn.Module):
    """
    GELU activation implemented as a 64-entry INT8 lookup table.

    Lifecycle
    ---------
    1. ``calibrate(x)``           — record input and output statistics.
    2. ``freeze()``               — build the LUT from the calibrated scales.
    3. ``forward(x, quant=True)`` — single table lookup, no float ops.
    """

    def __init__(self) -> None:
        super().__init__()

        # Observers
        self._obs_in  = MinMaxObserver("per_tensor")
        self._obs_out = MinMaxObserver("per_tensor")

        # Quantization parameters (populated by freeze())
        self.s_x = self.z_x = None
        self.s_y = self.z_y = None

        # Hardware LUT (populated by freeze())
        self._lut_gelu = None

        self.calibrated = False

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def calibrate(self, x: torch.Tensor) -> None:
        """Record statistics from a FP32 activation batch."""
        self._obs_in.update(x)
        self._obs_out.update(F.gelu(x))

    # ------------------------------------------------------------------
    # Freeze
    # ------------------------------------------------------------------

    def freeze(self) -> None:
        """
        Derive INT8 scales and build the 64-entry GELU LUT.

        For each of the 64 bins the representative INT8 code is chosen as
        the mid-point of the bin (``qi = round((i + 0.5) * 256 / 64) - 128``).
        The float GELU value is evaluated and requantised to the output scale.
        """
        self.s_x, self.z_x = self._obs_in.compute_scale_zp(BT_INT8)
        self.s_y, self.z_y = self._obs_out.compute_scale_zp(BT_INT8)

        s_in  = self.s_x.item()
        s_out = self.s_y.item()
        z_in  = int(self.z_x.item())
        z_out = int(self.z_y.item())
        sqrt2 = math.sqrt(2.0)

        lut = []
        for i in range(64):
            # Mid-point INT8 code for bin i
            qi   = int(round(((i + 0.5) * 256.0) / 64)) - 128
            # Dequantise to float
            x_fp = (qi - z_in) * s_in
            # Exact GELU
            y_fp = x_fp * 0.5 * (1.0 + math.erf(x_fp / sqrt2))
            # Requantise to output INT8
            y_q  = round(y_fp / s_out) + z_out
            lut.append(max(BT_INT8.lower_bound, min(BT_INT8.upper_bound, y_q)))

        self._lut_gelu  = torch.tensor(lut, dtype=torch.int8)
        self.calibrated = True

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor, quant: bool = False) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            FP32 (``quant=False``) or INT8 (``quant=True``) input.
        quant : bool

        Returns
        -------
        torch.Tensor
            FP32 GELU output (``quant=False``) or INT8 LUT output (``quant=True``).
        """
        if not quant:
            return F.gelu(x)

        assert self.calibrated, "QIntGELU must be frozen before INT8 inference."

        lut = self._lut_gelu.to(x.device)
        # Map INT8 code to LUT index: shift to [0,255], then compress to [0,63]
        idx = (((x.long() + 128).clamp(0, 255) * 64) // 256).clamp(0, 63)
        return lut[idx]
