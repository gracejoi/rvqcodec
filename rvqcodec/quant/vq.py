"""A single vector-quantization codebook.

The heavy lifting (nearest-neighbour search, fitting) is filled in over the
next few commits; this module currently only defines the data container.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass
class VectorQuantizer:
    """A codebook of ``codebook_size`` vectors of dimension ``dim``."""

    codebook: npt.NDArray[np.float64]

    @property
    def codebook_size(self) -> int:
        return int(self.codebook.shape[0])

    @property
    def dim(self) -> int:
        return int(self.codebook.shape[1])

    def encode(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:  # noqa: ARG002
        raise NotImplementedError("encode lands in a later commit")
