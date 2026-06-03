"""
models/windowing.py
===================
Small spatial helpers for Swin window operations.

``to_2tuple`` turns a scalar into ``(x, x)``.
``window_partition`` splits a feature map into windows.
``window_reverse`` stitches the windows back together.
"""

import torch


def to_2tuple(x):
    """Return ``(x, x)`` for scalars, otherwise ``tuple(x)``."""
    return tuple(x) if isinstance(x, (list, tuple)) else (x, x)


# Keep the old name around for internal imports.
_to_2tuple = to_2tuple


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """
    Split a spatial feature map into non-overlapping windows.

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
    Rebuild a spatial feature map from windowed tokens.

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
