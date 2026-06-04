"""
layers/softmax.py
=================
``QIntSoftmax`` is the INT8 softmax used by the attention path.

Instead of dividing at runtime, it uses one LUT for exponentials and a
second LUT for the already-normalized probability codes.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from quantized_swin.config          import APPROX_SOFTMAX_KWARGS
from quantized_swin.core.bit_types  import BT_INT8
from quantized_swin.core.observers  import MinMaxObserver
from quantized_swin.utils.arithmetic import (
    compute_requant_fixed_point,
    requantize_precomputed,
)


class QIntSoftmax(nn.Module):
    """
    Hardware-friendly softmax backed by an exp/sigma LUT pair.

    Parameters
    ----------
    dim : int
        Softmax dimension (default −1, i.e. last axis).
    vector_dim : int
        Expected length of the softmax input vectors.  Validated at runtime
        in quantized mode.  Default 49 (7 × 7 window).
    """

    _N_EXP          = 8                  # not used functionally; kept for trace schema
    _CPU_LUT_CACHE:    dict = {}
    _DEVICE_LUT_CACHE: dict = {}

    def __init__(self, dim: int = -1, vector_dim: int = 49) -> None:
        super().__init__()
        self.dim        = dim
        self.vector_dim = vector_dim
        self._obs       = MinMaxObserver("per_tensor")

        # Quantization parameters filled in by freeze().
        self.s_x               = None
        self.input_scale_ratio = None
        self.M_input           = None
        self.shift_input       = None
        self.q_ln2             = None
        self.floor_factor      = None
        self._q_bar_min        = None
        self._lut_exp          = None
        self._lut_sigma        = None

        # Pull the hardware configuration from the shared config.
        self.w                  = APPROX_SOFTMAX_KWARGS["w"]
        self.prec               = 2 ** self.w - 1
        self.input_range        = float(APPROX_SOFTMAX_KWARGS["input_range"])
        self.exp_addr_width     = APPROX_SOFTMAX_KWARGS["exp_addr_width"]
        self.sigma_addr1_width  = APPROX_SOFTMAX_KWARGS["sigma_addr1_width"]
        self.sigma_addr2_width  = APPROX_SOFTMAX_KWARGS["sigma_addr2_width"]

        # Derived constants.
        self.sum_width  = self.w + math.ceil(math.log2(self.vector_dim)) + 1
        self.n_exp      = 1 << self.exp_addr_width
        self.n_sigma1   = 1 << self.sigma_addr1_width
        self.n_sigma2   = 1 << self.sigma_addr2_width

        self.calibrated = False

    # ------------------------------------------------------------------
    # LUT construction
    # ------------------------------------------------------------------

    def _build_exp_lut(self) -> torch.Tensor:
        """
        Build the 1-D exp LUT.

        Entry ``i`` stores ``round(exp(−x_i_float) * prec)`` where
        ``x_i_float = i * step * (input_range / prec)``.
        """
        step         = float(1 << (self.w - self.exp_addr_width))
        actual_x_abs = torch.arange(self.n_exp, dtype=torch.float32) * step
        val_float    = actual_x_abs * (self.input_range / self.prec)
        return torch.round(
            torch.exp(-val_float) * self.prec
        ).clamp(0, self.prec).to(torch.int64)

    def _build_sigma_lut(self) -> torch.Tensor:
        """
        Build the 2-D sigma LUT.

        Entry ``[j, i]`` stores
        ``round(exp(−x_i_float) / sum_j_float * prec)`` so the normalized
        probability is already baked in.
        """
        elem_step = float(1 << (self.w - self.sigma_addr1_width))
        sum_step  = float(1 << (self.sum_width - self.sigma_addr2_width))

        actual_sum   = torch.arange(self.n_sigma2, dtype=torch.float32).unsqueeze(1) * sum_step
        actual_sum   = actual_sum.clamp(min=1.0)
        actual_x_abs = torch.arange(self.n_sigma1, dtype=torch.float32).unsqueeze(0) * elem_step

        val_float = actual_x_abs * (self.input_range / self.prec)
        exp_val   = torch.exp(-val_float)
        sum_float = actual_sum / self.prec
        return torch.round(
            (exp_val / sum_float) * self.prec
        ).clamp(0, self.prec).to(torch.int64)

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def calibrate(self, x: torch.Tensor) -> None:
        """Record attention-logit stats from the unmasked values."""
        self._obs.update(x)

    # ------------------------------------------------------------------
    # Freeze
    # ------------------------------------------------------------------

    def freeze(self) -> None:
        """
        Derive the input-scale adapter and populate the cached LUTs.

        The scale adapter maps raw INT8 logit codes into the LUT domain with
        a precomputed fixed-point multiplier.
        """
        self.s_x, _ = self._obs.compute_scale_zp(BT_INT8)

        lut_code_scale         = self.input_range / self.prec
        self.input_scale_ratio = (self.s_x / lut_code_scale).float().clamp(min=1e-12)
        self.M_input, self.shift_input = compute_requant_fixed_point(
            self.input_scale_ratio.reshape(1)
        )

        # Cache key covers every setting that changes the LUT contents.
        cache_key = (
            self.w,
            self.input_range,
            self.vector_dim,
            self.exp_addr_width,
            self.sigma_addr1_width,
            self.sigma_addr2_width,
        )
        if cache_key not in self.__class__._CPU_LUT_CACHE:
            self.__class__._CPU_LUT_CACHE[cache_key] = (
                self._build_exp_lut(),
                self._build_sigma_lut(),
            )

        device_key = (cache_key, str(self.s_x.device))
        if device_key not in self.__class__._DEVICE_LUT_CACHE:
            lut_exp_cpu, lut_sigma_cpu = self.__class__._CPU_LUT_CACHE[cache_key]
            self.__class__._DEVICE_LUT_CACHE[device_key] = (
                lut_exp_cpu.to(self.s_x.device),
                lut_sigma_cpu.to(self.s_x.device),
            )

        self._lut_exp, self._lut_sigma = self.__class__._DEVICE_LUT_CACHE[device_key]
        self.calibrated = True

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _scale_to_lut_domain(self, raw_x_abs: torch.Tensor) -> torch.Tensor:
        """
        Map raw ``(row_max - x)`` codes into the LUT domain with the
        precomputed scale adapter.
        """
        zero  = torch.zeros(1, dtype=torch.long, device=raw_x_abs.device)
        x_abs = requantize_precomputed(
            raw_x_abs.long(),
            self.M_input.to(raw_x_abs.device),
            self.shift_input.to(raw_x_abs.device),
            zero,
        )
        return x_abs.clamp(0, self.prec).long()

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        x:     torch.Tensor,
        quant: bool = False,
        mask:  torch.Tensor = None,
    ):
        """
        Parameters
        ----------
        x : torch.Tensor
            FP32 logits (``quant=False``) or INT8 logit codes (``quant=True``).
        quant : bool
        mask : torch.Tensor, optional
            Boolean or float mask. Positions where ``mask.abs() > 50`` are
            treated as padding and get zero probability.

        Returns
        -------
        When ``quant=False``:
            ``(softmax_probs, None)`` — standard FP32 softmax.
        When ``quant=True``:
            ``(q_prob, prob_scale)`` — LUT-normalized probability codes and a
            constant scale tensor with every entry set to ``prec``.
        """
        if not quant:
            return F.softmax(x.float(), dim=self.dim), None

        assert self.calibrated, "QIntSoftmax must be frozen before INT8 inference."
        assert x.shape[-1] == self.vector_dim, (
            f"QIntSoftmax expects vectors of length {self.vector_dim}; "
            f"got {x.shape[-1]}."
        )

        logits    = x.long()
        shape     = logits.shape
        logits_2d = logits.reshape(-1, shape[-1])

        if mask is None:
            mask_2d = torch.zeros_like(logits_2d, dtype=torch.bool)
        else:
            mask_2d = mask.to(torch.bool).reshape(-1, shape[-1])
        active_2d = ~mask_2d

        # Shift each row so the max becomes zero before the LUT lookup.
        row_max = torch.where(
            active_2d,
            logits_2d,
            torch.full_like(logits_2d, BT_INT8.lower_bound),
        ).amax(dim=-1, keepdim=True)
        raw_x_abs = (row_max - logits_2d) & self.prec
        x_abs     = self._scale_to_lut_domain(raw_x_abs)

        # Look up the exponentials.
        exp_idx = (x_abs >> (self.w - self.exp_addr_width)).clamp(0, self.n_exp - 1)
        exp_q   = self._lut_exp[exp_idx]
        exp_q   = exp_q.masked_fill(mask_2d, 0)

        # Turn the row sum into a sigma-LUT address.
        row_sum   = exp_q.sum(dim=-1).long()
        sum_idx   = (row_sum >> (self.sum_width - self.sigma_addr2_width)).clamp(0, self.n_sigma2 - 1)
        sigma_idx1 = (x_abs >> (self.w - self.sigma_addr1_width)).clamp(0, self.n_sigma1 - 1)

        # Look up the normalized probability code.
        q_prob = self._lut_sigma[
            sum_idx.unsqueeze(-1).expand_as(sigma_idx1), sigma_idx1
        ]
        q_prob = q_prob.masked_fill(mask_2d, 0)
        q_prob = q_prob.reshape(shape)

        # Return a scale tensor filled with ``prec``.
        prob_scale = torch.full_like(
            q_prob.sum(dim=self.dim, keepdim=True), self.prec, dtype=torch.long
        )
        return q_prob, prob_scale
