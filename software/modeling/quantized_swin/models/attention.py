"""
models/attention.py
===================
``QWindowAttention`` — integer-only window self-attention.

Accelerator contract
--------------------
* **QK path**:  INT64 matmul (double-precision simulation for exact INT32
                products) → ``requantize_precomputed`` → INT8 logits.
* **Softmax**:  :class:`~quantized_swin.layers.softmax.QIntSoftmax` returns
                sigma-LUT normalised probability codes in ``[0, prec]``.
* **AxV path**: INT64 matmul on ``q_prob`` codes (already normalised by the
                sigma LUT) → ``requantize_precomputed`` → INT8.
                No runtime division remains anywhere in the accelerator path.

Relative position bias
----------------------
The RPB table is stored in floating-point as an ``nn.Parameter`` (for
fine-tuning compatibility) and quantised to the attention-logit scale
``s_attn`` once at ``freeze()``, stored as ``rpb_int`` (long) for integer
addition in the quantized forward path.

Scale ratios
------------
``ratio_qk``:
    Converts the QK accumulator (in units of ``s_q^2``) to the attention-
    logit INT8 scale.  Absorbs the ``head_scale = 1/sqrt(head_dim)`` factor.

``ratio_av``:
    Converts the AxV accumulator to the block-output INT8 scale.  Absorbs
    the ``1 / softmax.prec`` normalisation factor implicit in the sigma LUT.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from quantized_swin.core.bit_types   import BT_INT8
from quantized_swin.core.observers   import MinMaxObserver
from quantized_swin.layers.linear    import QLinear
from quantized_swin.layers.softmax   import QIntSoftmax
from quantized_swin.models.windowing import to_2tuple
from quantized_swin.utils.arithmetic import (
    compute_requant_fixed_point,
    requantize_precomputed,
)


class QWindowAttention(nn.Module):
    """
    Hardware-faithful quantized window self-attention.

    Parameters
    ----------
    dim : int
        Total embedding dimension.
    window_size : int or tuple of int
        Window spatial dimensions.
    num_heads : int
        Number of attention heads.
    qkv_bias : bool
        Whether to add bias to the QKV projection.
    """

    def __init__(
        self,
        dim:         int,
        window_size,
        num_heads:   int,
        qkv_bias:    bool = True,
    ) -> None:
        super().__init__()
        self.dim       = dim
        self.window_size = to_2tuple(window_size)
        self.num_heads   = num_heads
        self.head_dim    = dim // num_heads
        self.scale       = self.head_dim ** -0.5

        Wh, Ww   = self.window_size
        num_rpb  = (2 * Wh - 1) * (2 * Ww - 1)
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(num_rpb, num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        # Relative position index buffer
        coords_h = torch.arange(Wh)
        coords_w = torch.arange(Ww)
        coords   = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))
        flat     = torch.flatten(coords, 1)
        rel      = flat[:, :, None] - flat[:, None, :]
        rel      = rel.permute(1, 2, 0).contiguous()
        rel[:, :, 0] += Wh - 1
        rel[:, :, 1] += Ww - 1
        rel[:, :, 0] *= 2 * Ww - 1
        self.register_buffer("relative_position_index", rel.sum(-1))

        # Sub-modules
        self.qkv     = QLinear(dim, dim * 3, bias=qkv_bias)
        self.proj    = QLinear(dim, dim)
        self.softmax = QIntSoftmax(
            dim=-1,
            vector_dim=self.window_size[0] * self.window_size[1],
        )

        # Observers for intermediate quantization
        self._obs_attn = MinMaxObserver("per_tensor")
        self._obs_av   = MinMaxObserver("per_tensor")

        # Quantization parameters (populated by freeze())
        self.s_attn = self.z_attn = None
        self.ratio_qk = self.M_qk = self.shift_qk = None
        self.rpb_int  = None
        self.s_av = self.z_av = None
        self.ratio_av = self.M_av = self.shift_av = None

        self.calibrated = False

    # ------------------------------------------------------------------
    # Float forward (used during calibration and FP32 evaluation)
    # ------------------------------------------------------------------

    def _float_forward(self, x: torch.Tensor, mask=None):
        """FP32 forward pass returning ``(attn_output, attn_logits)``."""
        B_, N, C = x.shape
        qkv      = (
            self.qkv(x)
            .reshape(B_, N, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        q        = q * self.scale
        attn_logits = q @ k.transpose(-2, -1)

        rpb = (
            self.relative_position_bias_table[
                self.relative_position_index.view(-1)
            ]
            .view(
                self.window_size[0] * self.window_size[1],
                self.window_size[0] * self.window_size[1],
                -1,
            )
            .permute(2, 0, 1)
            .contiguous()
        )
        attn_logits = attn_logits + rpb.unsqueeze(0)

        if mask is not None:
            nW          = mask.shape[0]
            attn_logits = (
                attn_logits.view(B_ // nW, nW, self.num_heads, N, N)
                + mask.unsqueeze(1).unsqueeze(0)
            )
            attn_logits = attn_logits.view(-1, self.num_heads, N, N)

        attn = F.softmax(attn_logits, dim=-1)
        x    = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        return x, attn_logits

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def calibrate(self, x_fp: torch.Tensor, mask=None) -> None:
        """
        Calibrate all sub-modules and intermediate quantization ranges.

        Masked logit positions (``|mask| > 50``) are excluded from the
        attention-logit observer to prevent scale inflation.
        """
        self.qkv.calibrate(x_fp)
        attn_out, attn_logits_fp = self._float_forward(x_fp, mask)

        if mask is not None and (mask.abs() > 50).any():
            nW  = mask.shape[0]
            B_  = attn_logits_fp.shape[0]
            NH  = self.num_heads
            N   = self.window_size[0] * self.window_size[1]
            lv  = attn_logits_fp.view(B_ // nW, nW, NH, N, N)
            vm  = (mask == 0).unsqueeze(0).unsqueeze(2).expand_as(lv)
            unmasked = lv[vm].unsqueeze(0)
            self._obs_attn.update(unmasked)
            self.softmax.calibrate(unmasked)
        else:
            self._obs_attn.update(attn_logits_fp)
            self.softmax.calibrate(attn_logits_fp)

        self._obs_av.update(attn_out)
        self.proj.calibrate(attn_out)

    # ------------------------------------------------------------------
    # Freeze
    # ------------------------------------------------------------------

    def freeze(self) -> None:
        """Derive all integer hardware registers from calibration data."""
        self.qkv.freeze()
        self.proj.freeze()
        self.softmax.freeze()

        self.s_attn, self.z_attn = self._obs_attn.compute_scale_zp(BT_INT8)

        # QK requantization ratio: s_q^2 * head_scale / s_attn
        s_q           = self.qkv.s_y.item()
        self.ratio_qk = torch.tensor(
            self.scale * s_q * s_q / self.s_attn.item(),
            dtype=torch.float32,
        )

        # Quantize relative position bias to attention-logit scale
        Wh, Ww = self.window_size
        N       = Wh * Ww
        rpb_fp  = (
            self.relative_position_bias_table[
                self.relative_position_index.view(-1)
            ]
            .view(N, N, -1)
            .permute(2, 0, 1)
            .contiguous()
        )
        self.rpb_int = torch.round(rpb_fp / self.s_attn.item()).long()

        # AxV requantization ratio: s_v / (s_av * prec)
        self.s_av, self.z_av = self._obs_av.compute_scale_zp(BT_INT8)
        self.ratio_av = torch.tensor(
            self.qkv.s_y.item() / max(self.s_av.item() * self.softmax.prec, 1e-12),
            dtype=torch.float32,
        )

        self.M_qk, self.shift_qk = compute_requant_fixed_point(self.ratio_qk.expand(1))
        self.M_av, self.shift_av = compute_requant_fixed_point(self.ratio_av.expand(1))
        self.calibrated = True

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        x:     torch.Tensor,
        quant: bool = False,
        mask   = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            FP32 (``quant=False``) or INT8 (``quant=True``) windowed tokens.
        quant : bool
        mask : torch.Tensor, optional
            Attention mask (float, shape ``(nW, N, N)``).

        Returns
        -------
        torch.Tensor
            FP32 (``quant=False``) or INT8 (``quant=True``) output tokens.
        """
        if not quant:
            out, _ = self._float_forward(x, mask)
            return self.proj(out, quant=False)

        assert self.calibrated, "QWindowAttention must be frozen before INT8 inference."

        B_, N, C = x.shape
        qkv_int  = (
            self.qkv(x, quant=True)
            .long()
            .reshape(B_, N, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q_int, k_int, v_int = qkv_int[0], qkv_int[1], qkv_int[2]

        # Centre: subtract output zero-point of QKV projection
        z = self.qkv.z_y.long()
        q_int = q_int - z
        k_int = k_int - z
        v_int = v_int - z

        # QK matmul: INT64 via double-precision (exact INT32 products)
        acc_qk    = torch.matmul(
            q_int.double(), k_int.transpose(-2, -1).double()
        ).long()
        logit_int = requantize_precomputed(
            acc_qk,
            self.M_qk.to(x.device),
            self.shift_qk.to(x.device),
            self.z_attn.to(x.device),
        )
        # Add quantised relative position bias
        logit_int = logit_int + self.rpb_int.to(x.device).unsqueeze(0)

        # Apply shift-window attention mask
        softmax_mask = None
        if mask is not None:
            nW        = mask.shape[0]
            logit_int = logit_int.view(B_ // nW, nW, self.num_heads, N, N)
            masked_pos = (
                (mask.abs() > 50)
                .unsqueeze(0)
                .unsqueeze(2)
                .to(logit_int.device)
            )
            softmax_mask = masked_pos.expand(B_ // nW, nW, self.num_heads, N, N)
            logit_int    = logit_int.masked_fill(masked_pos, BT_INT8.lower_bound)
            logit_int    = logit_int.view(-1, self.num_heads, N, N)
            softmax_mask = softmax_mask.contiguous().view(-1, self.num_heads, N, N)

        logit_int = logit_int.clamp(BT_INT8.lower_bound, BT_INT8.upper_bound).to(torch.int8)

        # Softmax → sigma-LUT normalised probability codes
        q_prob, prob_scale = self.softmax(logit_int, quant=True, mask=softmax_mask)

        # AxV matmul: q_prob already normalised by sigma LUT — no runtime divide
        acc_av = torch.matmul(q_prob.double(), v_int.double()).long()
        av_req = requantize_precomputed(
            acc_av,
            self.M_av.to(x.device),
            self.shift_av.to(x.device),
            self.z_av.to(x.device),
        )
        av_int = av_req.transpose(1, 2).reshape(B_, N, C)
        y_int  = av_int.clamp(BT_INT8.lower_bound, BT_INT8.upper_bound).to(torch.int8)

        return self.proj(y_int, quant=True)
