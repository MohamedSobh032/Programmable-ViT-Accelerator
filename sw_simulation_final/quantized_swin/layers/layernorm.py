"""
layers/layernorm.py
===================
``QIntLayerNorm`` — Config-C hardware LayerNorm.

Design choices
--------------
* **Variance**:   computed in integer from the I-BERT formula
  ``C * Σ(x²) − (Σx)²`` to avoid division.
* **ISQRT**:      approximated via the log-addressed LUT from
  :func:`~quantized_swin.core.luts.isqrt_log_lut`.
* **Gamma**:      fused as a per-channel INT8 signed multiplier
  (``M_gamma``) with a global right-shift (``n_gamma``) derived from the
  leading-bit of the max absolute gamma.
* **Beta**:       pre-quantised to output scale (``b_int``).

All quantities except the input and output INT8 tensors remain in integer
arithmetic once ``freeze()`` has been called.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from quantized_swin.core.bit_types import BT_INT8
from quantized_swin.core.observers import MinMaxObserver
from quantized_swin.core.luts      import isqrt_log_lut


class QIntLayerNorm(nn.LayerNorm):
    """
    Hardware-faithful integer LayerNorm (Config C).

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

        # Observers
        self._obs_in  = MinMaxObserver("per_tensor")
        self._obs_out = MinMaxObserver("per_tensor")

        # Quantization parameters
        self.s_x = self.z_x = self.zp_x = None
        self.s_y = self.z_y = self.zp_y = None

        # Hardware configuration registers
        self.C          = None   # number of features (last dim)
        self.M_gamma    = None   # INT8 gamma multiplier per channel
        self.n_gamma    = None   # global right-shift for gamma
        self.sign_gamma = None   # sign mask (+1 / −1)
        self.b_int      = None   # pre-quantised bias (beta)

        self.calibrated = False

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def calibrate(self, x: torch.Tensor) -> None:
        """Record min/max statistics from a FP32 activation batch."""
        self._obs_in.update(x)
        self._obs_out.update(
            F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        )

    # ------------------------------------------------------------------
    # Freeze
    # ------------------------------------------------------------------

    def freeze(self) -> None:
        """
        Compute all integer hardware registers from accumulated statistics.

        The gamma quantization uses a *global* right-shift ``N_global``
        derived from the maximum absolute exponent across all gamma channels,
        ensuring uniform shift hardware (single global shift register).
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

        # Compute integer gamma: a_fp = gamma / s_y
        a_fp     = gamma / self.s_y.item()
        qbits_eff = 7  # 8-bit signed gamma → 7 bits for magnitude

        _, exp       = torch.frexp(a_fp.abs())
        global_exp   = exp.max()
        N_global     = int((qbits_eff - global_exp).long().clamp(0).item())
        self.n_gamma = torch.full_like(exp.long(), N_global)

        scale_factor = (1 << self.n_gamma).to(a_fp.dtype)
        M            = torch.round(a_fp * scale_factor).long()
        self.M_gamma = M.clamp(-128, 127)
        self.sign_gamma = torch.ones_like(self.M_gamma)

        # Pre-quantised beta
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

        # Centre input (subtract zero-point)
        q   = x.long()
        q_c = q - self.z_x.long()
        C   = q_c.shape[-1]

        # Integer variance: C * Σ(x²) − (Σx)²
        acc_sum    = q_c.sum(dim=-1, keepdim=True)
        acc_sum_sq = (q_c * q_c).sum(dim=-1, keepdim=True)
        var        = (C * acc_sum_sq - acc_sum * acc_sum).clamp(0)

        # Approximate reciprocal square root via log-addressed LUT
        isqrt_val = isqrt_log_lut(var, max_exp=34)

        # Normalise
        deviation = C * q_c - acc_sum
        prod      = deviation * isqrt_val

        # Apply fused INT8 gamma (M_gamma) with global shift (n_gamma)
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
