"""
models/mlp.py
=============
``QMlp`` is the quantized MLP block: ``QLinear → QIntGELU → QLinear``.

After ``freeze()``, ``fc2`` reuses the output scale and zero-point from the
GELU block so the two layers stay aligned.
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
        Calibrate all three submodules from one FP32 activation batch.

        The pass runs through the block in order so each observer sees the
        right distribution.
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
        Freeze all submodules and align the fc2 input scale to the GELU output.

        The alignment step re-derives ``fc2.b_int``, ``fc2.ratio``,
        ``fc2.M_req``, and ``fc2.shift_req`` using ``act.s_y`` / ``act.z_y``
        as the effective input scale and zero-point for fc2.
        """
        self.fc1.freeze()
        self.act.freeze()
        self.fc2.freeze()

        # Reuse the GELU output quantization for the fc2 input.
        s_gelu = self.act.s_y.clone()
        z_gelu = self.act.z_y.clone()
        self.fc2.s_x  = s_gelu
        self.fc2.z_x  = z_gelu
        self.fc2.zp_x = z_gelu

        # Re-derive the fc2 bias with the GELU output scale.
        if self.fc2.bias is not None:
            s_b = (s_gelu * self.fc2.s_w).view(-1)
            self.fc2.b_int = torch.round(self.fc2.bias / s_b).long()
        else:
            self.fc2.b_int = torch.zeros(self.fc2.w_int.shape[0], dtype=torch.long)

        # Recompute the fc2 requantization registers.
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
