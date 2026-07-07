"""Convert complex STFT frames to the real feature vectors the RVQ operates on.

The quantizer works on real vectors, so each complex spectrum of ``F`` bins is
laid out as a length-``2F`` vector of stacked real and imaginary parts. The map
is a plain bijection -- no information is dropped here; all of the loss happens
later, in the quantizer.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

Spectrogram = npt.NDArray[np.complex128]
Vectors = npt.NDArray[np.float64]


def frames_to_vectors(spec: Spectrogram) -> Vectors:
    """Map ``(n_frames, F)`` complex frames to ``(n_frames, 2F)`` real vectors."""
    return np.concatenate([spec.real, spec.imag], axis=1).astype(np.float64)


def vectors_to_frames(vectors: npt.NDArray[np.floating]) -> Spectrogram:
    """Inverse of :func:`frames_to_vectors`."""
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.shape[1] % 2 != 0:
        raise ValueError("feature dimension must be even")
    half = vectors.shape[1] // 2
    return (vectors[:, :half] + 1j * vectors[:, half:]).astype(np.complex128)


def feature_dim(n_fft: int) -> int:
    """Feature length for a given FFT size."""
    return 2 * (n_fft // 2 + 1)
