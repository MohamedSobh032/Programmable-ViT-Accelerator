"""
layers/layernorm.py
===================
``QIntLayerNorm`` is the integer LayerNorm used on the hardware path.

Variance stays in integer math, reciprocal square root comes from the LUT,
and gamma/beta are folded into integer registers at ``freeze()`` time.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from quantized_swin.core.bit_types import BT_INT8
from quantized_swin.core.observers import MinMaxObserver
from quantized_swin.core.luts      import isqrt_log_lut


class QIntLayerNorm(nn.LayerNorm):
    """
    Integer LayerNorm used on the hardware path (Config C).

    Lifecycle
    ---------
    1. ``calibrate(x)``          — accumulate input/output statistics.
    2. ``freeze()``              — derive INT8 scale parameters and integer
                                   gamma/beta hardware registers.
    3. ``forward(x, quant=True)`` — integer-only inference.

    Parameters
    ----------
    normalized_shape : int or sequence of int
    eps : float
        Small constant added to the variance denominator.
    """

    def __init__(self, normalized_shape, eps: float = 1e-5) -> None:
        super().__init__(normalized_shape, eps=eps)

        # Track input and output ranges.
        self._obs_in  = MinMaxObserver("per_tensor")
        self._obs_out = MinMaxObserver("per_tensor")

        # Quantization parameters.
        self.s_x = self.z_x = self.zp_x = None
        self.s_y = self.z_y = self.zp_y = None

        # Hardware configuration registers.
        self.C          = None   # number of features in the last dimension
        self.M_gamma    = None   # INT8 gamma multiplier per channel
        self.n_gamma    = None   # shared right shift for gamma
        self.sign_gamma = None   # sign mask (+1 / −1)
        self.b_int      = None   # beta already quantized to output scale

        self.calibrated = False

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def calibrate(self, x: torch.Tensor) -> None:
        """Record min/max stats from one FP32 activation batch."""
        self._obs_in.update(x)
        self._obs_out.update(
            F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        )

    # ------------------------------------------------------------------
    # Freeze
    # ------------------------------------------------------------------

    def freeze(self) -> None:
        """
        Compute the integer hardware registers from the collected stats.

        Gamma uses one shared right shift derived from the largest channel,
        so the hardware only needs a single shift value.
        """
        self.s_x, self.z_x = self._obs_in.compute_scale_zp(BT_INT8)
        self.zp_x           = self.z_x
        self.s_y, self.z_y = self._obs_out.compute_scale_zp(BT_INT8)
        self.zp_y           = self.z_y

        self.C = (
            self.normalized_shape[-1]
            if hasattr(self.normalized_shape, "__len__")
            else self.normalized_shape
        )

        gamma = self.weight.detach().float().view(-1)
        beta  = self.bias.detach().float().view(-1)

        # Convert gamma to the output scale before quantizing it.
        a_fp     = gamma / self.s_y.item()
        qbits_eff = 7  # 8-bit signed gamma leaves 7 bits for magnitude

        _, exp       = torch.frexp(a_fp.abs())
        global_exp   = exp.max()
        N_global     = int((qbits_eff - global_exp).long().clamp(0).item())
        self.n_gamma = torch.full_like(exp.long(), N_global)

        scale_factor = (1 << self.n_gamma).to(a_fp.dtype)
        M            = torch.round(a_fp * scale_factor).long()
        self.M_gamma = M.clamp(-128, 127)
        self.sign_gamma = torch.ones_like(self.M_gamma)

        # Beta is already quantized to the output scale.
        self.b_int    = torch.round(beta / self.s_y.item()).long()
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
            FP32 (``quant=False``) or INT8 (``quant=True``) output.
        """
        if not quant:
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)

        assert self.calibrated, "QIntLayerNorm must be frozen before INT8 inference."

        # Center the input by subtracting the zero-point.
        q   = x.long()
        q_c = q - self.z_x.long()
        C   = q_c.shape[-1]

        # Integer variance: C * Σ(x²) − (Σx)².
        acc_sum    = q_c.sum(dim=-1, keepdim=True)
        acc_sum_sq = (q_c * q_c).sum(dim=-1, keepdim=True)
        var        = (C * acc_sum_sq - acc_sum * acc_sum).clamp(0)

        # Use the log-addressed LUT for the reciprocal square root.
        isqrt_val = isqrt_log_lut(var, max_exp=34)

        # Normalize the activations.
        deviation = C * q_c - acc_sum
        prod      = deviation * isqrt_val

        # Fold in the fused INT8 gamma and shared shift.
        M_g = self.M_gamma.to(q_c.device)
        n_g = self.n_gamma.to(q_c.device)
        sg  = self.sign_gamma.to(q_c.device)
        b   = self.b_int.to(q_c.device)

        prod_g      = prod * M_g
        total_shift = 16 + n_g
        half_g      = torch.ones_like(total_shift) << (total_shift - 1).clamp(0)
        y_int       = (((prod_g + half_g) >> total_shift) * sg) + b
        y_int       = y_int + self.z_y.long().to(q_c.device)

        return y_int.clamp(BT_INT8.lower_bound, BT_INT8.upper_bound).to(torch.int8)
