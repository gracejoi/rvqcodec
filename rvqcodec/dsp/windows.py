"""Analysis/synthesis windows and the constant-overlap-add (COLA) helper.

The synthesis path uses a windowed overlap-add ISTFT. For that to be an exact
inverse the analysis window, hop and synthesis window must satisfy the COLA
condition; :func:`cola_gain` returns the per-sample normalisation that makes it
so for any hop that divides ``n_fft``.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

Window = npt.NDArray[np.float64]


def hann(n: int) -> Window:
    """Return an ``n``-point periodic Hann window.

    The periodic (a.k.a. "DFT-even") form is used because it tiles cleanly for
    overlap-add, unlike the symmetric form which is meant for filter design.
    """
    if n < 1:
        raise ValueError("window length must be >= 1")
    k = np.arange(n, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * k / n)


def cola_gain(window: Window, hop: int) -> Window:
    """Return the overlap-add normalisation for ``window`` at ``hop``.

    The returned array has the same length as ``window``. Dividing the
    synthesis window by this array guarantees that the squared analysis window
    sums to one at every output sample, i.e. a windowed round trip is exact.
    """
    n = window.shape[0]
    if hop <= 0 or hop > n:
        raise ValueError("hop must be in (0, n_fft]")
    norm = np.zeros(n, dtype=np.float64)
    sq = window * window
    for start in range(-n + hop, n, hop):
        idx = np.arange(n)
        shifted = idx - start
        mask = (shifted >= 0) & (shifted < n)
        norm[mask] += sq[shifted[mask]]
    norm[norm < 1e-12] = 1.0
    return norm


def cola_check(window: Window, hop: int, tol: float = 1e-6) -> bool:
    """Return ``True`` if ``window`` at ``hop`` is close to satisfying COLA."""
    norm = cola_gain(window, hop)
    return bool(np.max(norm) - np.min(norm) < tol + 1.0)
