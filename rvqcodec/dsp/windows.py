"""Analysis/synthesis windows.

Only a plain Hann window is provided for now. The constant-overlap-add
(COLA) helper that the STFT relies on lands in a follow-up commit.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def hann(n: int) -> npt.NDArray[np.float64]:
    """Return an ``n``-point periodic Hann window."""
    if n < 1:
        raise ValueError("window length must be >= 1")
    k = np.arange(n, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * k / n)


# TODO: add a COLA normalisation helper before wiring up the ISTFT.
