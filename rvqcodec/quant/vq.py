"""A single vector-quantization codebook."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .kmeans import kmeans

Array = npt.NDArray[np.float64]


@dataclass
class VectorQuantizer:
    """A codebook of ``codebook_size`` vectors of dimension ``dim``."""

    codebook: Array

    @property
    def codebook_size(self) -> int:
        return int(self.codebook.shape[0])

    @property
    def dim(self) -> int:
        return int(self.codebook.shape[1])

    @classmethod
    def fit(
        cls,
        x: npt.NDArray[np.floating],
        codebook_size: int,
        n_iter: int = 50,
        seed: int = 0,
    ) -> VectorQuantizer:
        """Learn a codebook from data via k-means."""
        centers, _ = kmeans(np.asarray(x, dtype=np.float64), codebook_size, n_iter, seed)
        return cls(codebook=centers)

    def encode(self, x: npt.NDArray[np.floating]) -> npt.NDArray[np.int64]:
        """Assign each row of ``x`` to its nearest codebook entry.

        Uses the expanded squared-distance identity
        ``||x||^2 - 2 x.c^T + ||c||^2`` and drops the ``||x||^2`` term (constant
        per row) so the argmin only needs a single matrix product.
        """
        x = np.asarray(x, dtype=np.float64)
        cb = self.codebook
        cb_sq = np.sum(cb * cb, axis=1)
        scores = cb_sq[None, :] - 2.0 * (x @ cb.T)
        return np.argmin(scores, axis=1).astype(np.int64)

    def decode(self, indices: npt.NDArray[np.integer]) -> Array:
        """Look up code vectors for ``indices``."""
        return self.codebook[np.asarray(indices, dtype=np.int64)]

    def quantize(self, x: npt.NDArray[np.floating]) -> tuple[npt.NDArray[np.int64], Array]:
        """Return both the indices and the quantized reconstruction of ``x``."""
        indices = self.encode(x)
        return indices, self.decode(indices)
