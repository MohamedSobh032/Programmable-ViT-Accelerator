"""
core/bit_types.py
=================
Defines the ``BitType`` descriptor and the three canonical instances used
throughout the quantization stack:

* ``BT_INT8``  — 8-bit signed integer  (weights and activations)
* ``BT_UINT8`` — 8-bit unsigned integer (unsigned activations)
* ``BT_INT32`` — 32-bit signed integer  (bias accumulation)

No third-party dependencies beyond PyTorch are required here.
"""

import torch


class BitType:
    """
    Descriptor for a fixed-width integer type.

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
    # Numeric range helpers
    # ------------------------------------------------------------------

    @property
    def lower_bound(self) -> int:
        """Minimum representable integer value."""
        return -(2 ** (self.bits - 1)) if self.signed else 0

    @property
    def upper_bound(self) -> int:
        """Maximum representable integer value."""
        return 2 ** (self.bits - 1) - 1 if self.signed else 2 ** self.bits - 1

    # ------------------------------------------------------------------
    # PyTorch dtype mapping
    # ------------------------------------------------------------------

    def torch_dtype(self) -> torch.dtype:
        """Return the closest PyTorch scalar type for this bit-type."""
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
# Canonical instances
# ---------------------------------------------------------------------------

BT_INT8  = BitType(8,  True,  "int8")
BT_UINT8 = BitType(8,  False, "uint8")
BT_INT32 = BitType(32, True,  "int32")
