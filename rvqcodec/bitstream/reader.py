"""MSB-first bit unpacking, the inverse of :mod:`rvqcodec.bitstream.writer`."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


class BitReader:
    """Read fixed-width unsigned integers from a byte string."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._byte = 0
        self._acc = 0
        self._nbits = 0

    def read(self, width: int) -> int:
        """Read the next ``width`` bits as an unsigned integer."""
        if width <= 0:
            raise ValueError("width must be positive")
        while self._nbits < width:
            if self._byte >= len(self._data):
                raise EOFError("ran out of bits")
            self._acc = (self._acc << 8) | self._data[self._byte]
            self._byte += 1
            self._nbits += 8
        self._nbits -= width
        value = (self._acc >> self._nbits) & ((1 << width) - 1)
        return value


def unpack_array(data: bytes, count: int, width: int) -> npt.NDArray[np.int64]:
    """Unpack ``count`` values of ``width`` bits each into a flat array."""
    reader = BitReader(data)
    return np.array([reader.read(width) for _ in range(count)], dtype=np.int64)
