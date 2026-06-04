"""
core/bit_types.py
=================
Small bit-width helper types used across the quantization stack.

The module also exposes the three standard instances used everywhere else:

* ``BT_INT8``  — 8-bit signed integer for weights and activations
* ``BT_UINT8`` — 8-bit unsigned integer for unsigned activations
* ``BT_INT32`` — 32-bit signed integer for bias accumulation
"""

import torch


class BitType:
    """
    Simple descriptor for a fixed-width integer type.

    Attributes
    ----------
    bits : int
        Total bit-width (e.g. 8, 32).
    signed : bool
        Whether the type is two's-complement signed.
    name : str
        Human-readable label, inferred from (signed, bits) when not given.
    """

    def __init__(self, bits: int, signed: bool, name: str = None) -> None:
        self.bits   = bits
        self.signed = signed
        self.name   = name or (("int" if signed else "uint") + str(bits))

    # ------------------------------------------------------------------
    # Integer range helpers
    # ------------------------------------------------------------------

    @property
    def lower_bound(self) -> int:
        """Smallest value this type can represent."""
        return -(2 ** (self.bits - 1)) if self.signed else 0

    @property
    def upper_bound(self) -> int:
        """Largest value this type can represent."""
        return 2 ** (self.bits - 1) - 1 if self.signed else 2 ** self.bits - 1

    # ------------------------------------------------------------------
    # PyTorch dtype mapping
    # ------------------------------------------------------------------

    def torch_dtype(self) -> torch.dtype:
        """Return the closest matching PyTorch scalar type."""
        if self.bits == 8 and self.signed:
            return torch.int8
        if self.bits == 8:
            return torch.uint8
        if self.bits == 32:
            return torch.int32
        return torch.int64

    def __repr__(self) -> str:  # pragma: no cover
        return f"BitType({self.name}, [{self.lower_bound}, {self.upper_bound}])"


# ---------------------------------------------------------------------------
# Shared instances
# ---------------------------------------------------------------------------

BT_INT8  = BitType(8,  True,  "int8")
BT_UINT8 = BitType(8,  False, "uint8")
BT_INT32 = BitType(32, True,  "int32")
