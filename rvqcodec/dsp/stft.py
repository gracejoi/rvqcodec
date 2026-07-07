"""Short-time Fourier transform used as the codec's analysis front end.

The transform is intentionally *causal-friendly*: frames are laid out from the
start of the signal with no centre padding, so the same code path can be driven
one hop at a time by the streaming encoder.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from .windows import hann

Spectrogram = npt.NDArray[np.complex128]
Signal = npt.NDArray[np.float64]


def num_frames(length: int, n_fft: int, hop: int) -> int:
    """Number of analysis frames covering ``length`` samples."""
    if length <= n_fft:
        return 1
    return 1 + -(-(length - n_fft) // hop)  # ceil division


def stft(x: npt.NDArray[np.floating], n_fft: int, hop: int) -> Spectrogram:
    """Compute the STFT of a 1-D signal.

    Returns a complex array of shape ``(n_frames, n_fft // 2 + 1)``.
    """
    if x.ndim != 1:
        raise ValueError("stft expects a 1-D signal")
    sig = np.asarray(x, dtype=np.float64)
    window = hann(n_fft)
    frames = num_frames(sig.shape[0], n_fft, hop)
    padded_len = (frames - 1) * hop + n_fft
    if padded_len > sig.shape[0]:
        sig = np.pad(sig, (0, padded_len - sig.shape[0]))
    out = np.empty((frames, n_fft // 2 + 1), dtype=np.complex128)
    for i in range(frames):
        start = i * hop
        out[i] = np.fft.rfft(sig[start : start + n_fft] * window)
    return out


def istft(spec: Spectrogram, hop: int, length: int | None = None) -> Signal:
    """Invert an STFT via weighted overlap-add.

    A second analysis window is applied on synthesis (so the effective weight is
    ``window ** 2``) and the result is divided by the overlap-added window power.
    For an unmodified spectrogram this reconstructs the input exactly, and it
    degrades gracefully when the spectrogram has been quantized.
    """
    frames, bins = spec.shape
    n_fft = (bins - 1) * 2
    window = hann(n_fft)
    padded_len = (frames - 1) * hop + n_fft
    acc = np.zeros(padded_len, dtype=np.float64)
    norm = np.zeros(padded_len, dtype=np.float64)
    sq = window * window
    for i in range(frames):
        start = i * hop
        frame = np.fft.irfft(spec[i], n=n_fft)
        acc[start : start + n_fft] += frame * window
        norm[start : start + n_fft] += sq
    norm[norm < 1e-12] = 1.0
    signal = acc / norm
    if length is not None:
        signal = signal[:length]
    return signal

