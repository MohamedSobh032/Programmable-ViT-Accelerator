"""
layers/gelu.py
==============
``QIntGELU`` maps GELU through a 64-entry INT8 lookup table.

The table is built at ``freeze()`` time by evaluating the real GELU curve at
one representative code per bin. At inference time the layer just does a
table lookup, with no floating-point work.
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

        # Track input and output ranges.
        self._obs_in  = MinMaxObserver("per_tensor")
        self._obs_out = MinMaxObserver("per_tensor")

        # Quantization parameters filled in by freeze().
        self.s_x = self.z_x = None
        self.s_y = self.z_y = None

        # LUT built during freeze().
        self._lut_gelu = None

        self.calibrated = False

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def calibrate(self, x: torch.Tensor) -> None:
        """Record stats from one FP32 activation batch."""
        self._obs_in.update(x)
        self._obs_out.update(F.gelu(x))

    # ------------------------------------------------------------------
    # Freeze
    # ------------------------------------------------------------------

    def freeze(self) -> None:
        """
        Derive the INT8 scales and build the 64-entry GELU LUT.

        Each bin uses its midpoint code, then the true GELU value is evaluated
        and requantized to the output scale.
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
            # Use the midpoint code for this bin.
            qi   = int(round(((i + 0.5) * 256.0) / 64)) - 128
            # Dequantize back to float.
            x_fp = (qi - z_in) * s_in
            # Evaluate the real GELU curve.
            y_fp = x_fp * 0.5 * (1.0 + math.erf(x_fp / sqrt2))
            # Quantize back to the output INT8 scale.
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
        # Turn the INT8 code into a 64-entry LUT index.
        idx = (((x.long() + 128).clamp(0, 255) * 64) // 256).clamp(0, 63)
        return lut[idx]
