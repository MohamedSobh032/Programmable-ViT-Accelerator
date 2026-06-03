"""
models/mlp.py
=============
``QMlp`` — quantized MLP block: ``QLinear → QIntGELU → QLinear``.

Scale alignment
---------------
After ``freeze()``, the input quantization parameters of ``fc2`` are
overridden to match the **output** quantization parameters of ``act``
(``QIntGELU``).  Without this linkage, a mismatch between the GELU output
scale and the fc2 input scale can accumulate up to ±128-code error in the
accumulator — a catastrophic degradation on narrow INT8 ranges.

The overwrite also recomputes ``fc2.b_int``, ``fc2.ratio``, ``fc2.M_req``,
and ``fc2.shift_req`` to stay consistent with the updated scale/zero-point.
This is mathematically equivalent to the original single-file implementation
and must not be changed.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from quantized_swin.layers.linear  import QLinear
from quantized_swin.layers.gelu    import QIntGELU
from quantized_swin.utils.arithmetic import compute_requant_fixed_point


class QMlp(nn.Module):
    """
    Quantized MLP block (fc1 → GELU → fc2) used inside each Swin block.

    Parameters
    ----------
    in_features : int
        Input feature dimension.
    hidden_features : int
        Intermediate projection dimension (typically ``4 * in_features``).
    out_features : int
        Output feature dimension (typically ``== in_features``).
    drop : float
        Dropout probability (applied in FP32 mode only; identity in INT8 mode).
    """

    def __init__(
        self,
        in_features:     int,
        hidden_features: int,
        out_features:    int,
        drop:            float = 0.0,
    ) -> None:
        super().__init__()
        self.fc1  = QLinear(in_features, hidden_features)
        self.act  = QIntGELU()
        self.fc2  = QLinear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def calibrate(self, x_fp: torch.Tensor) -> None:
        """
        Calibrate all three sub-modules from a FP32 activation batch.

        The calibration is performed sequentially through the block to
        ensure observers see the correct distribution at each stage.
        """
        h = F.linear(x_fp, self.fc1.weight, self.fc1.bias)
        self.fc1.calibrate(x_fp)
        self.act.calibrate(h)
        self.fc2.calibrate(F.gelu(h))

    # ------------------------------------------------------------------
    # Freeze
    # ------------------------------------------------------------------

    def freeze(self) -> None:
        """
        Freeze all sub-modules and align fc2 input scale to GELU output.

        The alignment step re-derives ``fc2.b_int``, ``fc2.ratio``,
        ``fc2.M_req``, and ``fc2.shift_req`` using ``act.s_y`` / ``act.z_y``
        as the effective input scale/zero-point for fc2.
        """
        self.fc1.freeze()
        self.act.freeze()
        self.fc2.freeze()

        # Link fc2 input quantization to GELU output quantization
        s_gelu = self.act.s_y.clone()
        z_gelu = self.act.z_y.clone()
        self.fc2.s_x  = s_gelu
        self.fc2.z_x  = z_gelu
        self.fc2.zp_x = z_gelu

        # Re-derive fc2 bias (now uses s_gelu instead of fc2._obs_in scale)
        if self.fc2.bias is not None:
            s_b = (s_gelu * self.fc2.s_w).view(-1)
            self.fc2.b_int = torch.round(self.fc2.bias / s_b).long()
        else:
            self.fc2.b_int = torch.zeros(self.fc2.w_int.shape[0], dtype=torch.long)

        # Re-derive fc2 requantization hardware registers
        self.fc2.ratio = (
            (s_gelu * self.fc2.s_w.view(-1)) / self.fc2.s_y.clamp(1e-12)
        )
        self.fc2.M_req, self.fc2.shift_req = compute_requant_fixed_point(self.fc2.ratio)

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
            FP32 (``quant=False``) or INT8 (``quant=True``) output.
        """
        if not quant:
            return self.fc2(F.gelu(self.fc1(x)))

        x = self.fc1(x, quant=True)
        x = self.act(x, quant=True)
        return self.fc2(x, quant=True)
