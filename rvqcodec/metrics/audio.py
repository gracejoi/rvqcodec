"""Waveform-domain quality metrics (SNR, SI-SDR, spectral distance).

Filled in alongside the codec so round-trip tests have something to assert on.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

_EPS = 1e-8


def _as_float(x: npt.NDArray[np.floating]) -> npt.NDArray[np.float64]:
    return np.asarray(x, dtype=np.float64)
