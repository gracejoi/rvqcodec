"""Residual vector quantizer: a stack of codebooks over successive residuals."""

from __future__ import annotations

from dataclasses import dataclass

from .vq import VectorQuantizer


@dataclass
class ResidualVectorQuantizer:
    """A cascade of :class:`VectorQuantizer` stages."""

    stages: list[VectorQuantizer]

    @property
    def n_quantizers(self) -> int:
        return len(self.stages)
