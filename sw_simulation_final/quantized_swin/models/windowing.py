"""
models/windowing.py
===================
Shared spatial utility functions for Swin Transformer window operations.

``to_2tuple``
    Coerces a scalar or sequence to a 2-element tuple.

``window_partition``
    Rearranges a ``(B, H, W, C)`` feature map into non-overlapping windows
    of size ``window_size × window_size``.

``window_reverse``
    Reconstructs the ``(B, H, W, C)`` feature map from windowed tokens.

These helpers are used by both the float ``SwinTransformerBlock`` and the
quantized ``QSwinBlock`` / ``QWindowAttention``.
"""

import torch


def to_2tuple(x):
    """Return ``(x, x)`` if *x* is a scalar, otherwise ``tuple(x)``."""
    return tuple(x) if isinstance(x, (list, tuple)) else (x, x)


# Alias kept for backward compatibility with internal imports
_to_2tuple = to_2tuple


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """
    Partition a spatial feature map into non-overlapping windows.

    Parameters
    ----------
    x : torch.Tensor
        Shape ``(B, H, W, C)``.
    window_size : int
        Side length of each square window.

    Returns
    -------
    torch.Tensor
        Shape ``(num_windows * B, window_size, window_size, C)`` where
        ``num_windows = (H / window_size) * (W / window_size)``.
    """
    B, H, W, C = x.shape
    x = x.view(
        B,
        H // window_size, window_size,
        W // window_size, window_size,
        C,
    )
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)


def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
    """
    Reconstruct a spatial feature map from windowed tokens.

    Parameters
    ----------
    windows : torch.Tensor
        Shape ``(num_windows * B, window_size, window_size, C)``.
    window_size : int
        Side length of each square window.
    H : int
        Height of the original feature map.
    W : int
        Width of the original feature map.

    Returns
    -------
    torch.Tensor
        Shape ``(B, H, W, C)``.
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(
        B,
        H // window_size, W // window_size,
        window_size, window_size,
        -1,
    )
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
