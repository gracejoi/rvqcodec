"""Helpers for slicing signals into overlapping frames.

These are used by the streaming path, which needs to buffer exactly one
``n_fft``-sample window and advance by ``hop`` samples at a time.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def frame_signal(
    x: npt.NDArray[np.floating], frame_length: int, hop: int
) -> npt.NDArray[np.float64]:
    """Return a ``(n_frames, frame_length)`` view of ``x`` (zero-padded)."""
    sig = np.asarray(x, dtype=np.float64)
    if sig.shape[0] < frame_length:
        sig = np.pad(sig, (0, frame_length - sig.shape[0]))
    n_frames = 1 + (sig.shape[0] - frame_length) // hop
    idx = np.arange(frame_length)[None, :] + hop * np.arange(n_frames)[:, None]
    return sig[idx]


def overlap_add(frames: npt.NDArray[np.floating], hop: int) -> npt.NDArray[np.float64]:
    """Reconstruct a signal from frames by overlap-add (no windowing)."""
    n_frames, frame_length = frames.shape
    out_len = (n_frames - 1) * hop + frame_length
    out = np.zeros(out_len, dtype=np.float64)
    for i in range(n_frames):
        out[i * hop : i * hop + frame_length] += frames[i]
    return out
