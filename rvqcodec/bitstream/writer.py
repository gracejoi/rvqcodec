"""MSB-first bit packing for fixed-width unsigned integers.

Because every codebook holds a power-of-two number of entries, each code index
fits in exactly ``log2(codebook_size)`` bits. Packing them back to back removes
the padding that a naive one-byte-per-code layout would waste.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


class BitWriter:
    """Accumulate fixed-width unsigned integers into a byte string."""

    def __init__(self) -> None:
        self._acc = 0
        self._nbits = 0
        self._out = bytearray()

    def write(self, value: int, width: int) -> None:
        """Append the low ``width`` bits of ``value`` (most significant first)."""
        if width <= 0:
            raise ValueError("width must be positive")
        if value < 0 or value >= (1 << width):
            raise ValueError(f"value {value} does not fit in {width} bits")
        self._acc = (self._acc << width) | value
        self._nbits += width
        while self._nbits >= 8:
            self._nbits -= 8
            self._out.append((self._acc >> self._nbits) & 0xFF)
        self._acc &= (1 << self._nbits) - 1 if self._nbits else 0

    def getvalue(self) -> bytes:
        """Return the packed bytes, zero-padding the final partial byte."""
        out = bytearray(self._out)
        if self._nbits:
            out.append((self._acc << (8 - self._nbits)) & 0xFF)
        return bytes(out)


def pack_array(values: npt.NDArray[np.integer], width: int) -> bytes:
    """Pack a flat array of unsigned integers, each in ``width`` bits."""
    writer = BitWriter()
    for v in np.asarray(values).ravel().tolist():
        writer.write(int(v), width)
    return writer.getvalue()
