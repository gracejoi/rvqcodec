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

    @classmethod
    def fit(
        cls,
        x: npt.NDArray[np.floating],
        n_quantizers: int,
        codebook_size: int,
        n_iter: int = 50,
        seed: int = 0,
    ) -> ResidualVectorQuantizer:
        """Greedily fit each stage on the residual left by the previous ones."""
        residual = np.asarray(x, dtype=np.float64).copy()
        stages: list[VectorQuantizer] = []
        for i in range(n_quantizers):
            stage = VectorQuantizer.fit(residual, codebook_size, n_iter, seed + i)
            _, quantized = stage.quantize(residual)
            residual = residual - quantized
            stages.append(stage)
        return cls(stages=stages)

    def encode(self, x: npt.NDArray[np.floating]) -> Codes:
        """Encode ``x`` (shape ``(n, dim)``) into codes of shape ``(n_q, n)``."""
        residual = np.asarray(x, dtype=np.float64).copy()
        codes = np.empty((self.n_quantizers, residual.shape[0]), dtype=np.int64)
        for i, stage in enumerate(self.stages):
            idx = stage.encode(residual)
            codes[i] = idx
            residual = residual - stage.decode(idx)
        return codes

    def decode(self, codes: npt.NDArray[np.integer], n_quantizers: int | None = None) -> Array:
        """Sum the code vectors from every stage present in ``codes``.

        ``codes`` may contain fewer rows than :attr:`n_quantizers`; only the
        stages that are present contribute, giving a coarser reconstruction.
        Passing ``n_quantizers`` decodes only the first ``n_quantizers`` levels,
        which is the knob used for on-the-fly bitrate reduction.
        """
        codes = np.asarray(codes, dtype=np.int64)
        n_levels = codes.shape[0]
        if n_levels > self.n_quantizers:
            raise ValueError("more code levels than quantizers")
        if n_quantizers is not None:
            if not 1 <= n_quantizers <= n_levels:
                raise ValueError("n_quantizers must be in [1, len(codes)]")
            n_levels = n_quantizers
        out = np.zeros((codes.shape[1], self.dim), dtype=np.float64)
        for i in range(n_levels):
            out += self.stages[i].decode(codes[i])
        return out

    def quantize(self, x: npt.NDArray[np.floating]) -> tuple[Codes, Array]:
        """Return the codes and the full-depth reconstruction of ``x``."""
        codes = self.encode(x)
        return codes, self.decode(codes)
