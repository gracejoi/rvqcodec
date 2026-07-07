"""Minimal WAV reading/writing built on the standard library ``wave`` module.

Keeping this dependency-free matters for the offline-first goal: the core
package should install and run with only NumPy present.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

Signal = npt.NDArray[np.float32]


def read_wav(path: str) -> tuple[Signal, int]:
    """Read a PCM WAV file, returning float32 samples in ``[-1, 1]`` and its rate."""
    raise NotImplementedError("wav reading lands in a later commit")
