"""
utils/arithmetic.py
===================
Pure fixed-point integer arithmetic helpers used throughout the quantized
inference stack.

All three functions implement the *dyadic requantization* transform::

    y = (acc * M + half) >> shift + zp_out

where ``M`` is a Q31 integer multiplier and ``shift`` is a non-negative
right-shift count.  The ``half`` term implements *round-half-up* rounding
without any floating-point operations.

``compute_requant_fixed_point``
    Decomposes a float ratio into ``(M, shift)`` using ``torch.frexp``.
    Intended to be called **once** at freeze time; the result is stored in
    hardware configuration registers.

``requantize``
    Performs the dyadic requantization *with* an on-the-fly float-ratio
    decomposition (calls ``torch.frexp`` at runtime).  Used only in the CPU
    inter-block scale-conversion path inside ``BasicLayer``.

``requantize_precomputed``
    Performs the dyadic requantization with **pre-loaded** ``M`` and
    ``shift`` tensors (zero ``frexp`` calls).  This is the hardware path
    used inside every quantized layer's ``forward()`` method.
"""

import torch


def compute_requant_fixed_point(ratio: torch.Tensor):
    """
    Decompose a float ratio into a Q31 integer multiplier and a shift count.

    This function is called **once** at ``freeze()`` time and its outputs are
    stored as hardware configuration registers.  At inference time only integer
    operations are needed.

    The decomposition satisfies::

        ratio ≈ M / 2^(31 + shift_correction)

    where ``M`` is a 31-bit unsigned integer (stored as ``int64``) and the
    effective right-shift is ``shift = 31 - exp`` (with ``exp`` from frexp).

    Overflow handling: if rounding ``mantissa * 2^31`` overflows to ``2^31``
    the multiplier is right-shifted by one and the exponent incremented,
    preserving the same represented ratio.

    Parameters
    ----------
    ratio : torch.Tensor
        Float tensor of scale ratios to decompose.

    Returns
    -------
    M : torch.Tensor
        Q31 integer multiplier, dtype ``int64``.
    shift : torch.Tensor
        Right-shift counts, dtype ``int64``.
    """
    ratio           = ratio.float()
    mantissa, exp   = torch.frexp(ratio)
    M               = torch.round(mantissa * (1 << 31)).long()
    overflow        = M == (1 << 31)
    if overflow.any():
        M[overflow]   = M[overflow] >> 1
        exp[overflow] = exp[overflow] + 1
    shift = (31 - exp).long()
    return M, shift


def requantize(
    acc:        torch.Tensor,
    ratio:      torch.Tensor,
    zp_out:     torch.Tensor,
    view_shape: list = None,
) -> torch.Tensor:
    """
    Float-ratio dyadic requantisation: ``acc`` (int64) → requantised int.

    Performs an on-the-fly ``frexp`` decomposition of *ratio* at runtime.
    This variant is used for the **CPU-side inter-block scale conversion**
    inside ``BasicLayer.forward()`` where the ratio changes per block pair
    and precomputation is not worth the register overhead.

    Round-half-up semantics: the ``+half`` offset is applied before the
    right-shift for both positive and negative accumulators.

    Parameters
    ----------
    acc : torch.Tensor
        Integer accumulator values.
    ratio : torch.Tensor
        Float scale ratios (scalar or per-channel vector).
    zp_out : torch.Tensor
        Output zero-point (added after shifting).
    view_shape : list, optional
        Shape to broadcast ``M``, ``shift``, ``zp_out`` to match ``acc``.
        Defaults to ``[1, 1, …, 1, -1]`` (last dimension = channel axis).

    Returns
    -------
    torch.Tensor
        Requantised integer tensor with the same shape as ``acc``.
    """
    acc      = acc.long()
    mantissa, exp = torch.frexp(ratio)
    M        = torch.round(mantissa * (1 << 31)).long()
    overflow = M == (1 << 31)
    if overflow.any():
        M[overflow]   = M[overflow] >> 1
        exp[overflow] = exp[overflow] + 1
    shift = (31 - exp).long()

    vs    = [1] * (acc.ndim - 1) + [-1] if view_shape is None else view_shape
    M     = M.view(vs)
    shift = shift.view(vs)
    zp_out = zp_out.view(vs) if zp_out.numel() > 1 else zp_out

    scaled     = acc * M                                    # int64
    has_rshift = shift >= 0
    sc         = shift.clamp(0)
    half = torch.where(
        sc > 0,
        torch.bitwise_left_shift(torch.ones_like(sc), sc - 1),
        torch.zeros_like(sc),
    )
    y_rsh = (scaled + half) >> sc                           # round-half-up
    y_lsh = scaled << (-shift).clamp(0)
    y     = torch.where(has_rshift, y_rsh, y_lsh)

    zp = (
        zp_out.long().view([1] * y.ndim)
        if zp_out.numel() == 1
        else zp_out.long().view(vs)
    )
    return y + zp


def requantize_precomputed(
    acc:        torch.Tensor,
    M:          torch.Tensor,
    shift:      torch.Tensor,
    zp_out:     torch.Tensor,
    view_shape: list = None,
) -> torch.Tensor:
    """
    Fixed-point requantisation with pre-loaded ``M`` and ``shift``.

    This is the **hardware inference path**: ``M`` and ``shift`` are
    configuration registers computed once at ``freeze()`` and stored alongside
    the layer.  Zero floating-point operations occur at runtime.

    Formula::

        scaled = acc * M                        (int64 × int64 → int64)
        half   = 1 << (shift - 1)  if shift > 0, else 0
        y      = (scaled + half) >> shift       (round-half-up)
        y     += zp_out

    Parameters
    ----------
    acc : torch.Tensor
        Integer accumulator, cast to ``int64`` internally.
    M : torch.Tensor
        Q31 multiplier (``int64``), pre-computed by
        :func:`compute_requant_fixed_point`.
    shift : torch.Tensor
        Right-shift count (``int64``), pre-computed by
        :func:`compute_requant_fixed_point`.
    zp_out : torch.Tensor
        Output zero-point added after the shift.
    view_shape : list, optional
        Broadcast shape for ``M``, ``shift``, and ``zp_out``.  Defaults to
        ``[1, …, 1, -1]``.

    Returns
    -------
    torch.Tensor
        Requantised integer tensor, same shape as ``acc``.
    """
    acc = acc.long()
    vs  = [1] * (acc.ndim - 1) + [-1] if view_shape is None else view_shape
    M_v     = M.view(vs)
    shift_v = shift.view(vs)
    zp      = zp_out.long()
    if zp.numel() > 1:
        zp = zp.view(vs)

    scaled     = acc * M_v                                  # int64 × int64 → int64
    has_rshift = shift_v >= 0
    sc         = shift_v.clamp(0)
    half = torch.where(
        sc > 0,
        torch.bitwise_left_shift(torch.ones_like(sc), sc - 1),
        torch.zeros_like(sc),
    )
    y_rsh = (scaled + half) >> sc                           # round-half-up
    y_lsh = scaled << (-shift_v).clamp(0)
    y     = torch.where(has_rshift, y_rsh, y_lsh)
    return y + zp
