"""
core/luts.py
============
Lookup-table helpers used by the integer LayerNorm path.

``_get_log_lut`` builds and caches the reciprocal-square-root table.
``_leading_bit_pos`` finds the highest set bit using integer shifts.
``isqrt_log_lut`` ties the two together for the LayerNorm variance path.
"""

import math
import torch

# ---------------------------------------------------------------------------
# LUT cache keyed by ``(max_exp, mant_bits)``
# ---------------------------------------------------------------------------
_LOG_LUT_CACHE: dict = {}


def _get_log_lut(max_exp: int = 34, mant_bits: int = 4) -> torch.Tensor:
    """
    Build or reuse the ``65536 / sqrt(x)`` approximation LUT.

    The LUT has ``(max_exp + 1) * 2^mant_bits`` entries.  Entry at address
    ``(e, m)`` encodes the approximate reciprocal square root for the value
    reconstructed from exponent *e* and mantissa *m* using the formula::

        if e >= mant_bits:
            val = ((1 << mant_bits) | m) << (e - mant_bits)
        else:
            val = m
        val = max(val, 1)
        entry = min(round(65536 / sqrt(val)), 0xFFFF)

    Parameters
    ----------
    max_exp : int
        Largest exponent index to include.  Default 34 covers 32-bit values.
    mant_bits : int
        Mantissa bits per exponent level.  Default 4 gives 16 entries per level.

    Returns
    -------
    torch.Tensor
        1-D ``long`` tensor of length ``(max_exp + 1) * 2^mant_bits``.
    """
    key = (max_exp, mant_bits)
    if key in _LOG_LUT_CACHE:
        return _LOG_LUT_CACHE[key]

    n_mant = 1 << mant_bits
    lut    = []
    for e in range(max_exp + 1):
        for m in range(n_mant):
            if e >= mant_bits:
                val = (n_mant | m) << (e - mant_bits)
            else:
                val = m
            val = max(val, 1)
            lut.append(min(int(round(65536.0 / math.sqrt(val))), 0xFFFF))

    result = torch.tensor(lut, dtype=torch.long)
    _LOG_LUT_CACHE[key] = result
    return result


def _leading_bit_pos(x: torch.Tensor) -> torch.Tensor:
    """
    Return the position of the leading set bit for each element of *x*.

    This is the same as ``floor(log2(x))`` for positive integers, but it
    stays in integer space so it works the same on every device.

    Parameters
    ----------
    x : torch.Tensor
        Non-negative long tensor.

    Returns
    -------
    torch.Tensor
        Long tensor of the same shape as *x* with leading-bit positions.
    """
    e   = torch.zeros_like(x)
    tmp = x.clone()
    for shift in [32, 16, 8, 4, 2, 1]:
        mask = tmp >= (1 << shift)
        e[mask]   += shift
        tmp[mask] >>= shift
    return e


def isqrt_log_lut(
    var_tensor: torch.Tensor,
    max_exp: int = 34,
    mant_bits: int = 4,
) -> torch.Tensor:
    """
    Approximate integer reciprocal square root with a log-addressed LUT.

    For each element *v* in *var_tensor*:

    1. Clamp to ``[1, ∞)`` and get the leading-bit position *e*.
    2. Pull out the top ``mant_bits`` mantissa bits *m*.
    3. Look up ``lut[e * 2^mant_bits + m]`` to get ``≈ 65536 / sqrt(v)``.

    Parameters
    ----------
    var_tensor : torch.Tensor
        Non-negative integer tensor (variance values from LayerNorm).
    max_exp : int
        Must match the value used to build the LUT.  Default 34.
    mant_bits : int
        Must match the value used to build the LUT.  Default 4.

    Returns
    -------
    torch.Tensor
        Long tensor with the approximate reciprocal square-root values,
        same shape as *var_tensor*.
    """
    lut       = _get_log_lut(max_exp, mant_bits).to(var_tensor.device)
    var_pos   = var_tensor.clamp(1).long()
    e         = _leading_bit_pos(var_pos).clamp(0, max_exp)
    n_mant    = 1 << mant_bits
    shift_amt = (e - mant_bits).clamp(0)
    mant      = (var_pos >> shift_amt) & (n_mant - 1)
    addr      = (e * n_mant + mant).clamp(0, lut.numel() - 1)
    return lut[addr]
