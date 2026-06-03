"""
core/luts.py
============
Custom mathematical lookup-table (LUT) generators and address-mapping
helpers used by the hardware-faithful integer LayerNorm implementation.

``_get_log_lut``
    Builds (and caches) a LUT that approximates ``65536 / sqrt(x)`` using a
    floating-point logarithm addressing scheme with ``max_exp`` exponent
    levels and ``mant_bits`` mantissa bits per level.

``_leading_bit_pos``
    Pure-integer binary search that returns the position of the leading set
    bit of each element in a long tensor — equivalent to ``floor(log2(x))``.
    Implemented as a sequence of right-shifts so it is device-agnostic.

``isqrt_log_lut``
    Computes an approximate integer square-root reciprocal via the LUT above,
    mapping each input value to a (exponent, mantissa) address pair and
    returning the stored approximation.
"""

import math
import torch

# ---------------------------------------------------------------------------
# Module-level LUT cache  (keyed by (max_exp, mant_bits))
# ---------------------------------------------------------------------------
_LOG_LUT_CACHE: dict = {}


def _get_log_lut(max_exp: int = 34, mant_bits: int = 4) -> torch.Tensor:
    """
    Build (or retrieve from cache) the ``65536 / sqrt(x)`` approximation LUT.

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
        Maximum exponent index (inclusive).  Default 34 covers 32-bit integers.
    mant_bits : int
        Number of mantissa bits per exponent level.  Default 4 → 16 entries/level.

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

    Equivalent to ``floor(log2(x))`` for positive integers.  Implemented as
    a pure-integer binary search (sequence of conditional right-shifts) so
    it runs on any device without floating-point instructions.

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
    Approximate integer reciprocal square root via log-addressed LUT lookup.

    For each element *v* in *var_tensor*:

    1. Clamp to ``[1, ∞)`` and compute the leading-bit position *e*.
    2. Extract the top ``mant_bits`` mantissa bits *m*.
    3. Look up ``lut[e * 2^mant_bits + m]`` to obtain ``≈ 65536 / sqrt(v)``.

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
