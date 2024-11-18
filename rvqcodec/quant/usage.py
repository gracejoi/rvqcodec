"""Diagnostics for how well a codebook is being used.

Low perplexity (few codes doing all the work) is the classic sign of codebook
collapse, so these helpers are handy both in tests and when tuning a fit.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def code_histogram(indices: npt.NDArray[np.integer], codebook_size: int) -> npt.NDArray[np.int64]:
    """Count how often each code index appears."""
    return np.bincount(np.asarray(indices).ravel(), minlength=codebook_size).astype(np.int64)


def codebook_perplexity(indices: npt.NDArray[np.integer], codebook_size: int) -> float:
    """Return ``exp(H)`` of the code distribution, in ``[1, codebook_size]``.

    A value near ``codebook_size`` means the codes are used uniformly; a value
    near ``1`` means the encoder has collapsed onto a single entry.
    """
    counts = code_histogram(indices, codebook_size).astype(np.float64)
    total = counts.sum()
    if total == 0:
        return 0.0
    probs = counts / total
    nonzero = probs[probs > 0]
    entropy = -np.sum(nonzero * np.log(nonzero))
    return float(np.exp(entropy))


def codebook_usage(indices: npt.NDArray[np.integer], codebook_size: int) -> float:
    """Fraction of codebook entries used at least once."""
    used = np.count_nonzero(code_histogram(indices, codebook_size))
    return float(used) / float(codebook_size)
