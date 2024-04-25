"""Waveform-domain quality metrics (SNR, SI-SDR, spectral distance).

These operate on aligned reference/estimate pairs of equal length and return
scalar decibel values (higher is better, except the spectral distance).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ..dsp.stft import stft

_EPS = 1e-8


def _as_float(x: npt.NDArray[np.floating]) -> npt.NDArray[np.float64]:
    return np.asarray(x, dtype=np.float64)


def _check_pair(
    ref: npt.NDArray[np.floating], est: npt.NDArray[np.floating]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r, e = _as_float(ref), _as_float(est)
    if r.shape != e.shape:
        raise ValueError("reference and estimate must have the same shape")
    return r, e


def snr(ref: npt.NDArray[np.floating], est: npt.NDArray[np.floating]) -> float:
    """Signal-to-noise ratio in dB."""
    r, e = _check_pair(ref, est)
    noise = np.sum((r - e) ** 2)
    return float(10.0 * np.log10((np.sum(r**2) + _EPS) / (noise + _EPS)))


def si_sdr(ref: npt.NDArray[np.floating], est: npt.NDArray[np.floating]) -> float:
    """Scale-invariant signal-to-distortion ratio in dB.

    The estimate is projected onto the reference before measuring error, so a
    constant gain difference does not count against the score.
    """
    r, e = _check_pair(ref, est)
    alpha = np.dot(e, r) / (np.dot(r, r) + _EPS)
    target = alpha * r
    noise = e - target
    return float(10.0 * np.log10((np.sum(target**2) + _EPS) / (np.sum(noise**2) + _EPS)))


def log_spectral_distance(
    ref: npt.NDArray[np.floating],
    est: npt.NDArray[np.floating],
    n_fft: int = 512,
    hop: int = 128,
) -> float:
    """Mean log-magnitude spectral distance (lower is better)."""
    r, e = _check_pair(ref, est)
    rs = np.abs(stft(r, n_fft, hop)) + _EPS
    es = np.abs(stft(e, n_fft, hop)) + _EPS
    diff = np.log(rs) - np.log(es)
    return float(np.sqrt(np.mean(diff**2)))
