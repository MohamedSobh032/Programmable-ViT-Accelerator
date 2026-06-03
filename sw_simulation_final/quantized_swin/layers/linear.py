"""
layers/linear.py
================
``QLinear`` — quantized drop-in replacement for ``torch.nn.Linear``.

Quantization contract
---------------------
* **Weights**:     INT8 symmetric per-output-channel (``z_w = 0``).
* **Activations**: INT8 asymmetric per-tensor.
* **MAC**:         INT64 accumulation via double-precision matrix multiply —
                   exact simulation of 32-bit integer products without
                   hardware int32 overflow.
* **Bias**:        INT32 range, stored in accumulated-scale units
                   ``(s_x * s_w)`` per output channel so it can be added
                   directly to the accumulator.

Requantization uses pre-computed ``(M, shift)`` configuration registers
derived once at ``freeze()`` via :func:`compute_requant_fixed_point`, making
the inference path free of floating-point operations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from quantized_swin.core.bit_types   import BT_INT8
from quantized_swin.core.observers   import MinMaxObserver
from quantized_swin.utils.arithmetic import (
    compute_requant_fixed_point,
    requantize_precomputed,
)


class QLinear(nn.Linear):
    """
    Quantized linear layer (weights INT8 symmetric, activations INT8 asymmetric).

    Lifecycle
    ---------
    1. ``calibrate(x)``  — accumulate min/max statistics from FP32 activations.
    2. ``freeze()``      — derive scales/zero-points, quantize weights/bias,
                          compute ``(M, shift)`` hardware registers.
    3. ``forward(x, quant=True)``  — integer-only inference.

    Parameters
    ----------
    in_features : int
    out_features : int
    bias : bool
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__(in_features, out_features, bias)

        # Observers
        self._obs_w   = MinMaxObserver("per_channel_weight")
        self._obs_in  = MinMaxObserver("per_tensor")
        self._obs_out = MinMaxObserver("per_tensor")

        # Quantization parameters (populated by freeze())
        self.s_x = self.z_x = self.zp_x = None
        self.s_w = self.z_w = self.zp_w = None
        self.s_y = self.z_y = self.zp_y = None

        # Integer weights / bias (populated by freeze())
        self.w_int     = None   # INT8 quantized weights
        self.b_int     = None   # INT32-range quantized bias (stored as long)

        # Hardware configuration registers (populated by freeze())
        self.ratio     = None   # float scale ratio used to derive M/shift
        self.M_req     = None   # Q31 fixed-point multiplier
        self.shift_req = None   # right-shift count

        self.calibrated = False

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def calibrate(self, x: torch.Tensor) -> None:
        """
        Record statistics from one FP32 activation batch.

        Parameters
        ----------
        x : torch.Tensor
            FP32 input activation.
        """
        self._obs_w.update(self.weight)
        self._obs_in.update(x)
        self._obs_out.update(F.linear(x, self.weight, self.bias))

    # ------------------------------------------------------------------
    # Freeze (converts to integer-only inference mode)
    # ------------------------------------------------------------------

    def freeze(self) -> None:
        """
        Derive all quantization parameters and integer weights from the
        accumulated observer statistics.  Must be called before INT8 inference.
        """
        self.s_x, self.z_x  = self._obs_in.compute_scale_zp(BT_INT8)
        self.zp_x            = self.z_x
        self.s_w, self.z_w  = self._obs_w.compute_scale_zp(BT_INT8)
        self.zp_w            = self.z_w
        self.s_y, self.z_y  = self._obs_out.compute_scale_zp(BT_INT8)
        self.zp_y            = self.z_y

        # Quantize weights: symmetric per-output-channel, clamp away from
        # INT8 minimum to prevent overflow in downstream signed arithmetic.
        sw         = self.s_w.view(-1, 1)
        self.w_int = torch.round(self.weight / sw).clamp(
            BT_INT8.lower_bound + 1, BT_INT8.upper_bound
        ).to(torch.int8)

        # Quantize bias into accumulated-scale units (s_x * s_w per channel).
        # Because forward() subtracts z_x before the matmul the standard
        # z_x * Σ(w) correction term is already eliminated.
        if self.bias is not None:
            s_b        = (self.s_x * self.s_w).view(-1)
            self.b_int = torch.round(self.bias / s_b).long()
        else:
            self.b_int = torch.zeros(self.w_int.shape[0], dtype=torch.long)

        # Hardware configuration registers
        self.ratio          = (self.s_x * self.s_w.view(-1)) / self.s_y.clamp(1e-12)
        self.M_req, self.shift_req = compute_requant_fixed_point(self.ratio)
        self.calibrated     = True

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor, quant: bool = False) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            FP32 input (``quant=False``) or INT8 tensor (``quant=True``).
        quant : bool
            When *False* delegates to ``F.linear`` (FP32 mode).
            When *True* performs the full integer-only inference path.

        Returns
        -------
        torch.Tensor
            FP32 output (``quant=False``) or INT8 output (``quant=True``).
        """
        if not quant:
            return F.linear(x, self.weight, self.bias)

        assert self.calibrated, "QLinear must be frozen before INT8 inference."

        # Centre input: uint8 → signed int8 (subtract zero-point)
        q   = x.long() - self.z_x.long()

        # INT64 MAC via double-precision simulation (exact INT32 products)
        w   = self.w_int.to(torch.int64)
        acc = torch.matmul(q.double(), w.double().T).long()

        # Add int32-range bias
        acc = acc + self.b_int.to(x.device)

        # Requantize to INT8 output scale using pre-computed hardware registers
        vs    = [1] * (acc.ndim - 1) + [-1]
        y_int = requantize_precomputed(
            acc,
            self.M_req.to(x.device),
            self.shift_req.to(x.device),
            self.z_y.to(x.device),
            vs,
        )
        return y_int.clamp(BT_INT8.lower_bound, BT_INT8.upper_bound).to(torch.int8)
