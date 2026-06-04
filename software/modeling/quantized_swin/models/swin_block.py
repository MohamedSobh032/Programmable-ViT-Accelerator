"""
models/swin_block.py
====================
``QSwinBlock`` is the quantized Swin Transformer block used on hardware.

Once ``freeze()`` runs, the block stays in integer math end to end. Residuals
are handled by separate fixed-point requantization on each branch before the
integer add.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from quantized_swin.core.bit_types    import BT_INT8
from quantized_swin.core.observers    import MinMaxObserver
from quantized_swin.layers.layernorm  import QIntLayerNorm
from quantized_swin.models.attention  import QWindowAttention
from quantized_swin.models.mlp        import QMlp
from quantized_swin.models.windowing  import to_2tuple, window_partition, window_reverse
from quantized_swin.utils.arithmetic  import (
    compute_requant_fixed_point,
    requantize_precomputed,
)


class QSwinBlock(nn.Module):
    """
    Hardware-faithful quantized Swin Transformer block.

    Parameters
    ----------
    dim : int
        Embedding dimension.
    input_resolution : tuple of int
        ``(H, W)`` spatial resolution of the input feature map.
    num_heads : int
        Number of attention heads.
    window_size : int
        Side length of the attention window.  Clamped to
        ``min(H, W)`` when the feature map is smaller than the window.
    shift_size : int
        Cyclic-shift amount for SW-MSA blocks.  ``0`` for W-MSA.
    mlp_ratio : float
        Hidden dimension multiplier for the MLP block.
    qkv_bias : bool
        Whether to add bias to QKV projection.
    drop : float
        Dropout probability (FP32 mode only).
    """

    def __init__(
        self,
        dim:              int,
        input_resolution,
        num_heads:        int,
        window_size:      int   = 7,
        shift_size:       int   = 0,
        mlp_ratio:        float = 4.0,
        qkv_bias:         bool  = True,
        drop:             float = 0.0,
    ) -> None:
        super().__init__()
        self.dim              = dim
        self.input_resolution = input_resolution
        self.num_heads        = num_heads
        self.window_size      = window_size
        self.shift_size       = shift_size
        self.quant            = False
        self.calibrating      = False
        self.last_calibrate   = False

        H, W = input_resolution
        if min(H, W) <= window_size:
            self.shift_size  = 0
            self.window_size = min(H, W)

        # Submodules.
        self.norm1 = QIntLayerNorm(dim)
        self.attn  = QWindowAttention(
            dim, to_2tuple(self.window_size), num_heads, qkv_bias=qkv_bias
        )
        self.norm2 = QIntLayerNorm(dim)
        self.mlp   = QMlp(dim, int(dim * mlp_ratio), dim, drop)

        # Build the cyclic-shift attention mask for the shifted-window case.
        if self.shift_size > 0:
            img_mask = torch.zeros(1, H, W, 1)
            h_slices = (
                slice(0, -self.window_size),
                slice(-self.window_size, -self.shift_size),
                slice(-self.shift_size, None),
            )
            w_slices = (
                slice(0, -self.window_size),
                slice(-self.window_size, -self.shift_size),
                slice(-self.shift_size, None),
            )
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1
            mask_windows = window_partition(img_mask, self.window_size).view(
                -1, self.window_size ** 2
            )
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(
                attn_mask != 0, float(-100.0)
            ).masked_fill(attn_mask == 0, float(0.0))
        else:
            attn_mask = None
        self.register_buffer("attn_mask", attn_mask)

        # Observers for the residual-add output ranges.
        self._obs_res1 = MinMaxObserver("per_tensor")
        self._obs_res2 = MinMaxObserver("per_tensor")

        # Quantization state filled in by freeze().
        self.s_res1 = self.z_res1 = None
        self.s_res2 = self.z_res2 = None
        self.M_r1a  = self.shift_r1a = None
        self.M_r1b  = self.shift_r1b = None
        self.M_r2a  = self.shift_r2a = None
        self.M_r2b  = self.shift_r2b = None

        self.calibrated = False

    # ------------------------------------------------------------------
    # Float forward (FP32 evaluation)
    # ------------------------------------------------------------------

    def _float_forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W    = self.input_resolution
        B, L, C = x.shape
        shortcut = x

        x  = F.layer_norm(x, (C,), self.norm1.weight, self.norm1.bias, self.norm1.eps)
        xv = x.view(B, H, W, C)
        if self.shift_size > 0:
            xv = torch.roll(xv, (-self.shift_size, -self.shift_size), (1, 2))
        wins = window_partition(xv, self.window_size).view(-1, self.window_size ** 2, C)
        wins = self.attn(wins, quant=False, mask=self.attn_mask)
        wins = window_reverse(
            wins.view(-1, self.window_size, self.window_size, C),
            self.window_size, H, W,
        )
        if self.shift_size > 0:
            wins = torch.roll(wins, (self.shift_size, self.shift_size), (1, 2))
        x        = shortcut + wins.view(B, L, C)
        shortcut = x

        x = F.layer_norm(x, (C,), self.norm2.weight, self.norm2.bias, self.norm2.eps)
        x = self.mlp(x, quant=False)
        return shortcut + x

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def calibrate(self, x_fp: torch.Tensor) -> torch.Tensor:
        """
        Run one FP32 pass, calibrate every submodule, and record the
        residual-output stats.

        Returns
        -------
        torch.Tensor
            FP32 block output (passed to the next block's calibration).
        """
        H, W    = self.input_resolution
        B, L, C = x_fp.shape

        n1_out = F.layer_norm(
            x_fp, (C,), self.norm1.weight, self.norm1.bias, self.norm1.eps
        )
        self.norm1.calibrate(x_fp)

        xv = n1_out.view(B, H, W, C)
        if self.shift_size > 0:
            xv = torch.roll(xv, (-self.shift_size, -self.shift_size), (1, 2))
        wins = window_partition(xv, self.window_size).view(-1, self.window_size ** 2, C)
        self.attn.calibrate(wins, self.attn_mask)
        attn_out = self.attn(wins, quant=False, mask=self.attn_mask)
        attn_out = window_reverse(
            attn_out.view(-1, self.window_size, self.window_size, C),
            self.window_size, H, W,
        )
        if self.shift_size > 0:
            attn_out = torch.roll(attn_out, (self.shift_size, self.shift_size), (1, 2))
        attn_out = attn_out.view(B, L, C)

        res1 = x_fp + attn_out
        self._obs_res1.update(res1)

        self.norm2.calibrate(res1)
        n2_out  = F.layer_norm(
            res1, (C,), self.norm2.weight, self.norm2.bias, self.norm2.eps
        )
        self.mlp.calibrate(n2_out)
        mlp_out = self.mlp(n2_out, quant=False)
        res2    = res1 + mlp_out
        self._obs_res2.update(res2)
        return res2

    # ------------------------------------------------------------------
    # Freeze
    # ------------------------------------------------------------------

    def freeze(self) -> None:
        """Derive the integer hardware registers from calibration data."""
        self.norm1.freeze()
        self.attn.freeze()
        self.norm2.freeze()
        self.mlp.freeze()

        self.s_res1, self.z_res1 = self._obs_res1.compute_scale_zp(BT_INT8)
        self.s_res2, self.z_res2 = self._obs_res2.compute_scale_zp(BT_INT8)

        # Residual-1 branch ratios
        r1a = (self.norm1.s_x     / self.s_res1.clamp(1e-12)).float()
        r1b = (self.attn.proj.s_y / self.s_res1.clamp(1e-12)).float()
        # Residual-2 branch ratios
        r2a = (self.s_res1        / self.s_res2.clamp(1e-12)).float()
        r2b = (self.mlp.fc2.s_y  / self.s_res2.clamp(1e-12)).float()

        self.M_r1a, self.shift_r1a = compute_requant_fixed_point(r1a.expand(1))
        self.M_r1b, self.shift_r1b = compute_requant_fixed_point(r1b.expand(1))
        self.M_r2a, self.shift_r2a = compute_requant_fixed_point(r2a.expand(1))
        self.M_r2b, self.shift_r2b = compute_requant_fixed_point(r2b.expand(1))

        self.calibrated = True

    # ------------------------------------------------------------------
    # Integer residual addition helper
    # ------------------------------------------------------------------

    def _int_add_requant(
        self,
        a_int8:   torch.Tensor,
        b_int8:   torch.Tensor,
        z_a:      int,
        z_b:      int,
        z_out:    int,
        M_a:      torch.Tensor,
        shift_a:  torch.Tensor,
        M_b:      torch.Tensor,
        shift_b:  torch.Tensor,
    ) -> torch.Tensor:
        """
        Integer residual addition with precomputed fixed-point requantization.

        Each branch is requantized on its own, then the output zero-point is
        counted once::

            out = requant(a − z_a, M_a, shift_a, z_out)
                  + requant(b − z_b, M_b, shift_b, z_out)
                  − z_out

        Parameters
        ----------
        a_int8, b_int8 : torch.Tensor
            INT8 shortcut and branch tensors.
        z_a, z_b, z_out : int
            Zero-points for the two inputs and the output.
        M_a, shift_a, M_b, shift_b : torch.Tensor
            Pre-computed Q31 multipliers and shift counts.

        Returns
        -------
        torch.Tensor
            INT8 residual output, clamped to ``[−128, 127]``.
        """
        dev    = a_int8.device
        a_long = a_int8.long() - z_a
        b_long = b_int8.long() - z_b
        zp_t   = torch.tensor(z_out, dtype=torch.int64, device=dev)

        a_req = requantize_precomputed(a_long, M_a.to(dev), shift_a.to(dev), zp_t)
        b_req = requantize_precomputed(b_long, M_b.to(dev), shift_b.to(dev), zp_t)
        out   = (a_req + b_req - z_out).clamp(BT_INT8.lower_bound, BT_INT8.upper_bound)
        return out.to(torch.int8)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor, quant: bool = False) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            * FP32 tensor when ``quant=False``.
            * INT8 tensor dispatched by ``BasicLayer`` when ``quant=True``.
        quant : bool
            Overridden by ``self.quant`` (set by ``model_set_quant``).

        Returns
        -------
        torch.Tensor
            Same dtype as input.
        """
        quant = quant or self.quant

        if self.calibrating and not quant:
            return self.calibrate(x)
        if not quant:
            return self._float_forward(x)

        assert self.calibrated, "QSwinBlock must be frozen before INT8 inference."
        assert x.dtype == torch.int8, (
            f"Accelerator requires INT8 input; got {x.dtype}. "
            "BasicLayer must quantise before dispatching to QSwinBlock."
        )

        H, W    = self.input_resolution
        B, L, C = x.shape
        shortcut = x

        # Run norm1 in INT8.
        x_normed = self.norm1(x, quant=True)

        # Window attention path.
        xv = x_normed.view(B, H, W, C)
        if self.shift_size > 0:
            xv = torch.roll(xv, (-self.shift_size, -self.shift_size), (1, 2))
        wins     = window_partition(xv, self.window_size).view(-1, self.window_size ** 2, C)
        wins_out = self.attn(wins, quant=True, mask=self.attn_mask)
        wins_out = window_reverse(
            wins_out.view(-1, self.window_size, self.window_size, C),
            self.window_size, H, W,
        )
        if self.shift_size > 0:
            wins_out = torch.roll(wins_out, (self.shift_size, self.shift_size), (1, 2))
        attn_out = wins_out.view(B, L, C)

        # Residual 1: add the two branches after separate requantization.
        x = self._int_add_requant(
            shortcut, attn_out,
            int(self.norm1.z_x.item()),
            int(self.attn.proj.z_y.item()),
            int(self.z_res1.item()),
            self.M_r1a, self.shift_r1a,
            self.M_r1b, self.shift_r1b,
        )

        # Run norm2 and the MLP in INT8.
        shortcut   = x
        x_normed2  = self.norm2(x, quant=True)
        mlp_out    = self.mlp(x_normed2, quant=True)

        # Residual 2: add the two branches after separate requantization.
        x = self._int_add_requant(
            shortcut, mlp_out,
            int(self.z_res1.item()),
            int(self.mlp.fc2.z_y.item()),
            int(self.z_res2.item()),
            self.M_r2a, self.shift_r2a,
            self.M_r2b, self.shift_r2b,
        )
        return x   # Return INT8 to BasicLayer.
