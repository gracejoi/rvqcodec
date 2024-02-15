"""Residual vector quantizer: a stack of codebooks over successive residuals.

Level ``i`` quantizes what levels ``0..i-1`` could not represent. Because the
levels are additive, decoding with only the first ``k`` of them yields a
lower-bitrate approximation for free -- this is what powers variable-bitrate
decoding.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .vq import VectorQuantizer

Array = npt.NDArray[np.float64]
Codes = npt.NDArray[np.int64]


@dataclass
class ResidualVectorQuantizer:
    """A cascade of :class:`VectorQuantizer` stages."""

    stages: list[VectorQuantizer]

    @property
    def n_quantizers(self) -> int:
        return len(self.stages)

    @property
    def dim(self) -> int:
        return self.stages[0].dim

    def encode(self, x: npt.NDArray[np.floating]) -> Codes:
        """Encode ``x`` (shape ``(n, dim)``) into codes of shape ``(n_q, n)``."""
        residual = np.asarray(x, dtype=np.float64).copy()
        codes = np.empty((self.n_quantizers, residual.shape[0]), dtype=np.int64)
        for i, stage in enumerate(self.stages):
            idx = stage.encode(residual)
            codes[i] = idx
            residual = residual - stage.decode(idx)
        return codes
