"""
models/swin_model.py
====================
Float and mixed-precision Swin Transformer model components.

This module provides:

* **Float components** (used as initialization base and for FP32 evaluation):
  ``DropPath``, ``Mlp``, ``PatchEmbed``, ``WindowAttention``,
  ``SwinTransformerBlock``, ``PatchMerging``.

* **``BasicLayer``** — one Swin stage.  In quantized mode it orchestrates the
  CPU ↔ accelerator data flow: quantise input → dispatch INT8 to each
  ``QSwinBlock`` → inter-block requantize (CPU) → dequantise final output.

* **``SwinTransformer``** — the full model with calibration lifecycle methods.

* **``build_swin_tiny``** — factory with optional pretrained weight loading.

* **``replace_swin_blocks``** — swaps ``SwinTransformerBlock`` instances with
  ``QSwinBlock`` instances (copying weights) to prepare for calibration.
"""

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from quantized_swin.config           import IMG_SIZE
from quantized_swin.core.bit_types   import BT_INT8
from quantized_swin.models.windowing import to_2tuple, window_partition, window_reverse
from quantized_swin.models.swin_block import QSwinBlock
from quantized_swin.utils.arithmetic  import requantize


# ---------------------------------------------------------------------------
# Float utility modules
# ---------------------------------------------------------------------------

class DropPath(nn.Module):
    """
    Stochastic depth — randomly drops entire residual branches.

    Parameters
    ----------
    drop_prob : float
        Probability of dropping a residual branch.
    """

    def __init__(self, drop_prob=None) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rt    = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        return x.div(keep_prob) * rt.floor_()


class Mlp(nn.Module):
    """
    Standard float MLP: Linear → GELU → Dropout → Linear → Dropout.

    Used by the float ``SwinTransformerBlock``.
    """

    def __init__(
        self,
        in_features:     int,
        hidden_features: int = None,
        out_features:    int = None,
        drop:            float = 0.0,
    ) -> None:
        super().__init__()
        out_features     = out_features     or in_features
        hidden_features  = hidden_features  or in_features
        self.fc1  = nn.Linear(in_features, hidden_features)
        self.act  = nn.GELU()
        self.fc2  = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.act(self.fc1(x))))


class PatchEmbed(nn.Module):
    """
    Image-to-patch embedding: Conv2d projection followed by LayerNorm.

    Parameters
    ----------
    img_size : int
    patch_size : int
    in_chans : int
    embed_dim : int
    """

    def __init__(
        self,
        img_size:  int = 224,
        patch_size: int = 4,
        in_chans:  int = 3,
        embed_dim: int = 96,
    ) -> None:
        super().__init__()
        img_size   = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        self.img_size    = img_size
        self.patch_size  = patch_size
        self.grid_size   = (img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(
            in_chans, embed_dim,
            kernel_size=patch_size, stride=patch_size,
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.proj(x).flatten(2).transpose(1, 2))


class WindowAttention(nn.Module):
    """
    Standard float window self-attention (used inside ``SwinTransformerBlock``).

    This is the *float* counterpart of ``QWindowAttention``; it retains
    the same relative position bias scheme but uses standard PyTorch
    softmax and no quantization.

    Parameters
    ----------
    dim : int
    window_size : tuple of int
    num_heads : int
    qkv_bias : bool
    attn_drop : float
    proj_drop : float
    """

    def __init__(
        self,
        dim:        int,
        window_size,
        num_heads:  int,
        qkv_bias:   bool  = True,
        attn_drop:  float = 0.0,
        proj_drop:  float = 0.0,
    ) -> None:
        super().__init__()
        self.dim         = dim
        self.window_size = window_size
        self.num_heads   = num_heads
        self.scale       = (dim // num_heads) ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(
                (2 * window_size[0] - 1) * (2 * window_size[1] - 1),
                num_heads,
            )
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        coords_h = torch.arange(window_size[0])
        coords_w = torch.arange(window_size[1])
        coords   = torch.stack(torch.meshgrid([coords_h, coords_w]))
        flat     = torch.flatten(coords, 1)
        rel      = flat[:, :, None] - flat[:, None, :]
        rel      = rel.permute(1, 2, 0).contiguous()
        rel[:, :, 0] += window_size[0] - 1
        rel[:, :, 1] += window_size[1] - 1
        rel[:, :, 0] *= 2 * window_size[1] - 1
        self.register_buffer("relative_position_index", rel.sum(-1))

        self.qkv       = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.softmax   = nn.Softmax(dim=-1)
        self.proj      = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        B_, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B_, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        q        = q * self.scale
        attn     = q @ k.transpose(-2, -1)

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
        attn = attn + rpb.unsqueeze(0)

        if mask is not None:
            nW   = mask.shape[0]
            attn = (
                attn.view(B_ // nW, nW, self.num_heads, N, N)
                + mask.unsqueeze(1).unsqueeze(0)
            )
            attn = attn.view(-1, self.num_heads, N, N)

        attn = self.attn_drop(self.softmax(attn))
        x    = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        return self.proj_drop(self.proj(x))


class SwinTransformerBlock(nn.Module):
    """
    Standard float Swin Transformer block (W-MSA or SW-MSA variant).

    Parameters
    ----------
    dim : int
    input_resolution : tuple of int
    num_heads : int
    window_size : int
    shift_size : int
    mlp_ratio : float
    qkv_bias : bool
    drop : float
    attn_drop : float
    drop_path : float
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
        attn_drop:        float = 0.0,
        drop_path:        float = 0.0,
    ) -> None:
        super().__init__()
        self.dim              = dim
        self.input_resolution = input_resolution
        self.num_heads        = num_heads
        self.window_size      = window_size
        self.shift_size       = shift_size
        self.mlp_ratio        = mlp_ratio

        if min(input_resolution) <= window_size:
            self.shift_size  = 0
            self.window_size = min(input_resolution)

        self.norm1     = nn.LayerNorm(dim)
        self.attn      = WindowAttention(
            dim, to_2tuple(self.window_size), num_heads,
            qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2     = nn.LayerNorm(dim)
        self.mlp       = Mlp(dim, int(dim * mlp_ratio), drop=drop)

        if self.shift_size > 0:
            H, W     = input_resolution
            img_mask = torch.zeros((1, H, W, 1))
            h_sl = (
                slice(0, -self.window_size),
                slice(-self.window_size, -self.shift_size),
                slice(-self.shift_size, None),
            )
            w_sl = (
                slice(0, -self.window_size),
                slice(-self.window_size, -self.shift_size),
                slice(-self.shift_size, None),
            )
            cnt = 0
            for h in h_sl:
                for w in w_sl:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1
            mw = window_partition(img_mask, self.window_size).view(-1, self.window_size ** 2)
            am = mw.unsqueeze(1) - mw.unsqueeze(2)
            am = am.masked_fill(am != 0, float(-100.0)).masked_fill(am == 0, float(0.0))
        else:
            am = None
        self.register_buffer("attn_mask", am)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W    = self.input_resolution
        B, L, C = x.shape
        sc      = x

        x  = self.norm1(x)
        xv = x.view(B, H, W, C)
        if self.shift_size > 0:
            xv = torch.roll(xv, (-self.shift_size, -self.shift_size), (1, 2))
        wins = window_partition(xv, self.window_size).view(-1, self.window_size ** 2, C)
        wins = self.attn(wins, mask=self.attn_mask)
        xv   = window_reverse(
            wins.view(-1, self.window_size, self.window_size, C),
            self.window_size, H, W,
        )
        if self.shift_size > 0:
            xv = torch.roll(xv, (self.shift_size, self.shift_size), (1, 2))
        x = sc + self.drop_path(xv.view(B, L, C))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class PatchMerging(nn.Module):
    """
    Spatial downsampling via concatenation of 2×2 neighbouring patches
    followed by a linear projection halving the channel count.

    Parameters
    ----------
    input_resolution : tuple of int
    dim : int
    """

    def __init__(self, input_resolution, dim: int) -> None:
        super().__init__()
        self.input_resolution = input_resolution
        self.dim       = dim
        self.norm      = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W    = self.input_resolution
        B, L, C = x.shape
        x = x.view(B, H, W, C)
        x = torch.cat(
            [
                x[:, 0::2, 0::2, :],
                x[:, 1::2, 0::2, :],
                x[:, 0::2, 1::2, :],
                x[:, 1::2, 1::2, :],
            ],
            dim=-1,
        )
        return self.reduction(self.norm(x.view(B, -1, 4 * C)))


# ---------------------------------------------------------------------------
# BasicLayer
# ---------------------------------------------------------------------------

class BasicLayer(nn.Module):
    """
    One Swin Transformer stage (a sequence of ``SwinTransformerBlock`` or
    ``QSwinBlock`` instances followed by optional downsampling).

    Quantized execution model
    -------------------------
    1. CPU quantises the FP32 layer input to INT8 using the first block's
       norm1 scale/zero-point.
    2. Each ``QSwinBlock`` processes INT8 on the accelerator.
    3. Between consecutive blocks the CPU performs a fixed-point
       scale-conversion (inter-block requantize) to match the next block's
       expected input scale.
    4. After the last block the CPU dequantises INT8 → FP32.
    5. PatchMerging (float) runs on the FP32 output.

    Parameters
    ----------
    dim : int
    input_resolution : tuple of int
    depth : int
    num_heads : int
    window_size : int
    mlp_ratio : float
    qkv_bias : bool
    drop : float
    attn_drop : float
    drop_path : float or list of float
    downsample : callable or None
    """

    def __init__(
        self,
        dim:              int,
        input_resolution,
        depth:            int,
        num_heads:        int,
        window_size:      int,
        mlp_ratio:        float = 4.0,
        qkv_bias:         bool  = True,
        drop:             float = 0.0,
        attn_drop:        float = 0.0,
        drop_path               = 0.0,
        downsample              = None,
    ) -> None:
        super().__init__()
        self.dim              = dim
        self.input_resolution = input_resolution
        self.depth            = depth
        self.quant            = False

        self.blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=dim,
                input_resolution=input_resolution,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=(
                    drop_path[i] if isinstance(drop_path, list) else drop_path
                ),
            )
            for i in range(depth)
        ])
        self.downsample = (
            downsample(input_resolution, dim=dim)
            if downsample is not None
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ── Float path ────────────────────────────────────────────────
        if not self.quant:
            for block in self.blocks:
                x = block(x)
            return self.downsample(x) if self.downsample is not None else x

        # ── Quantized path ────────────────────────────────────────────
        assert isinstance(self.blocks[0], QSwinBlock), (
            "replace_swin_blocks() must be called before quantized inference."
        )
        assert self.blocks[0].calibrated, (
            "QSwinBlock instances must be frozen before quantized inference."
        )

        # CPU: quantise layer input (FP32) → INT8
        s_in = self.blocks[0].norm1.s_x.item()
        z_in = self.blocks[0].norm1.z_x.item()
        x_q  = (torch.round(x / s_in) + z_in).clamp(
            BT_INT8.lower_bound, BT_INT8.upper_bound
        ).to(torch.int8)

        prev_block = None
        for block in self.blocks:
            if prev_block is not None:
                # CPU: inter-block requantize (scale of prev output → scale of next input)
                prev_c = x_q.long() - prev_block.z_res2.long()
                ratio  = torch.tensor(
                    prev_block.s_res2.item() / block.norm1.s_x.item(),
                    dtype=torch.float32,
                    device=x_q.device,
                )
                x_q = requantize(prev_c, ratio.reshape(1), block.norm1.z_x.to(x_q.device))
                x_q = x_q.clamp(BT_INT8.lower_bound, BT_INT8.upper_bound).to(torch.int8)

            x_q        = block(x_q, quant=True)   # ACCELERATOR dispatch
            prev_block = block

        # CPU: dequantise final block INT8 → FP32
        x_fp = (x_q.float() - prev_block.z_res2.item()) * prev_block.s_res2.item()
        return self.downsample(x_fp) if self.downsample is not None else x_fp


# ---------------------------------------------------------------------------
# SwinTransformer (full model)
# ---------------------------------------------------------------------------

class SwinTransformer(nn.Module):
    """
    Swin Transformer model with integrated quantization lifecycle methods.

    Parameters
    ----------
    img_size : int
    patch_size : int
    in_chans : int
    num_classes : int
    embed_dim : int
    depths : tuple of int
    num_heads : tuple of int
    window_size : int
    mlp_ratio : float
    qkv_bias : bool
    drop_rate : float
    attn_drop_rate : float
    drop_path_rate : float
    """

    def __init__(
        self,
        img_size:       int   = 224,
        patch_size:     int   = 4,
        in_chans:       int   = 3,
        num_classes:    int   = 1000,
        embed_dim:      int   = 96,
        depths              = (2, 2, 6, 2),
        num_heads           = (3, 6, 12, 24),
        window_size:    int   = 7,
        mlp_ratio:      float = 4.0,
        qkv_bias:       bool  = True,
        drop_rate:      float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_classes    = num_classes
        self.num_layers     = len(depths)
        self.embed_dim      = embed_dim
        self.quant          = False
        self.calibrate      = False
        self.last_calibrate = False

        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        self.patch_grid  = self.patch_embed.grid_size
        self.pos_drop    = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        self.layers = nn.ModuleList()
        for i in range(self.num_layers):
            self.layers.append(
                BasicLayer(
                    dim=int(embed_dim * 2 ** i),
                    input_resolution=(
                        self.patch_grid[0] // (2 ** i),
                        self.patch_grid[1] // (2 ** i),
                    ),
                    depth=depths[i],
                    num_heads=num_heads[i],
                    window_size=window_size,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[sum(depths[:i]): sum(depths[: i + 1])],
                    downsample=PatchMerging if i < self.num_layers - 1 else None,
                )
            )

        self.norm    = nn.LayerNorm(int(embed_dim * 2 ** (self.num_layers - 1)))
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.head    = nn.Linear(
            int(embed_dim * 2 ** (self.num_layers - 1)), num_classes
        )
        self.apply(self._init_weights)

    # ------------------------------------------------------------------
    # Weight initialisation
    # ------------------------------------------------------------------

    def _init_weights(self, m) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias,   0)
            nn.init.constant_(m.weight, 1.0)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pos_drop(self.patch_embed(x))
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        x = torch.flatten(self.avgpool(x.transpose(1, 2)), 1)
        return self.head(x)

    # ------------------------------------------------------------------
    # Quantization lifecycle helpers
    # ------------------------------------------------------------------

    def freeze_blocks(self) -> None:
        """Freeze all ``QSwinBlock`` instances in the model."""
        for m in self.modules():
            if isinstance(m, QSwinBlock):
                m.freeze()

    def model_open_calibrate(self) -> None:
        """Enable calibration mode on all blocks (pass 1)."""
        self.calibrate      = True
        self.last_calibrate = False
        for m in self.modules():
            if isinstance(m, QSwinBlock):
                m.calibrating    = True
                m.last_calibrate = False

    def model_open_last_calibrate(self) -> None:
        """Enable calibration mode with last-calibrate flag (pass 2)."""
        self.calibrate      = True
        self.last_calibrate = True
        for m in self.modules():
            if isinstance(m, QSwinBlock):
                m.calibrating    = True
                m.last_calibrate = True

    def model_close_calibrate(self) -> None:
        """Disable calibration mode."""
        self.calibrate      = False
        self.last_calibrate = False
        for m in self.modules():
            if isinstance(m, QSwinBlock):
                m.calibrating    = False
                m.last_calibrate = False

    def model_set_quant(self, quantize: bool) -> None:
        """Toggle quantized inference mode across the full model."""
        self.quant = quantize
        for layer in self.layers:
            if hasattr(layer, "quant"):
                layer.quant = quantize
        for m in self.modules():
            if isinstance(m, QSwinBlock):
                m.quant = quantize

    # ------------------------------------------------------------------
    # Checkpoint I/O
    # ------------------------------------------------------------------

    def save_checkpoint(self, path) -> None:
        """Save model state dict to *path*."""
        torch.save(self.state_dict(), path)

    def load_checkpoint(self, path) -> object:
        """
        Load state dict from *path*.  Accepts plain state dicts and dicts
        with ``"state_dict"`` or ``"model"`` keys.
        """
        ckpt = torch.load(path, map_location="cpu")
        sd   = ckpt.get("state_dict", ckpt.get("model", ckpt))
        info = self.load_state_dict(sd, strict=False)
        if info.missing_keys:
            print(f"  Missing keys:    {len(info.missing_keys)}")
        if info.unexpected_keys:
            print(f"  Unexpected keys: {len(info.unexpected_keys)}")
        return info


# ---------------------------------------------------------------------------
# Factory and block-replacement utilities
# ---------------------------------------------------------------------------

def build_swin_tiny(num_classes: int = 1000, pretrained: bool = False) -> SwinTransformer:
    """
    Build a Swin-Tiny model, optionally loading ImageNet pretrained weights.

    Parameters
    ----------
    num_classes : int
        Number of output classes.
    pretrained : bool
        When *True*, downloads the official Swin-Tiny checkpoint from the
        SwinTransformer GitHub release and loads all layers except ``head``.

    Returns
    -------
    SwinTransformer
    """
    model = SwinTransformer(
        img_size=IMG_SIZE,
        patch_size=4,
        in_chans=3,
        num_classes=num_classes,
        embed_dim=96,
        depths=(2, 2, 6, 2),
        num_heads=(3, 6, 12, 24),
        window_size=7,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop_path_rate=0.2 if not pretrained else 0.0,
    )
    if pretrained:
        url      = (
            "https://github.com/SwinTransformer/storage/releases/download/"
            "v1.0.0/swin_tiny_patch4_window7_224.pth"
        )
        ckpt_path = Path("swin_tiny_pretrained.pth")
        if not ckpt_path.exists():
            import urllib.request
            print("Downloading Swin-Tiny pretrained weights...")
            urllib.request.urlretrieve(url, ckpt_path)
        ckpt  = torch.load(ckpt_path, map_location="cpu")
        state = {
            k: v
            for k, v in ckpt.get("model", ckpt).items()
            if not k.startswith("head.")
        }
        model.load_state_dict(state, strict=False)
        print("Pretrained weights loaded (head excluded).")
    return model


def replace_swin_blocks(model: nn.Module) -> nn.Module:
    """
    Replace every ``SwinTransformerBlock`` inside each ``BasicLayer`` with
    a ``QSwinBlock`` instance that copies the float weights.

    This function must be called **before** calibration so that the
    calibration pass exercises the quantized code paths.

    Parameters
    ----------
    model : nn.Module
        A ``SwinTransformer`` model whose blocks have not yet been replaced.

    Returns
    -------
    nn.Module
        The same model with blocks replaced in-place.
    """
    for layer in model.modules():
        if not isinstance(layer, BasicLayer):
            continue
        for idx, block in enumerate(layer.blocks):
            if isinstance(block, QSwinBlock) or not isinstance(block, SwinTransformerBlock):
                continue
            dev = next(block.parameters()).device
            nb  = QSwinBlock(
                dim=block.dim,
                input_resolution=block.input_resolution,
                num_heads=block.num_heads,
                window_size=block.window_size,
                shift_size=block.shift_size,
                mlp_ratio=block.mlp_ratio,
                qkv_bias=True,
                drop=0.0,
            ).to(dev)
            nb.load_state_dict(block.state_dict(), strict=False)
            layer.blocks[idx] = nb
    return model
