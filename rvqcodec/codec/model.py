"""The high-level codec that ties the STFT front end to the RVQ tokenizer.

Pipeline: ``waveform -> STFT -> real feature vectors -> standardise -> RVQ``.
Decoding runs the same chain in reverse. Feature standardisation is important:
the raw STFT coefficients span several orders of magnitude across frequency
bins, and a single k-means codebook clusters far better on whitened features.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..dsp.stft import istft, stft
from ..quant.rvq import ResidualVectorQuantizer
from .config import CodecConfig
from .features import frames_to_vectors, vectors_to_frames

Array = npt.NDArray[np.float64]
Codes = npt.NDArray[np.int64]


@dataclass
class Codec:
    """A fitted RVQ audio codec."""

    config: CodecConfig
    rvq: ResidualVectorQuantizer
    feature_mean: Array
    feature_scale: Array

    def _features(self, x: npt.NDArray[np.floating]) -> Array:
        spec = stft(x, self.config.n_fft, self.config.hop_length)
        vectors = frames_to_vectors(spec)
        return (vectors - self.feature_mean) / self.feature_scale

    def encode(self, x: npt.NDArray[np.floating]) -> Codes:
        """Encode a mono waveform into codes of shape ``(n_quantizers, n_frames)``."""
        return self.rvq.encode(self._features(x))
