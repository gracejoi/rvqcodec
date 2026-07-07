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

    @classmethod
    def fit(
        cls,
        signals: list[npt.NDArray[np.floating]],
        config: CodecConfig | None = None,
        n_iter: int = 50,
        seed: int = 0,
    ) -> Codec:
        """Fit a codec on a corpus of mono waveforms.

        Feature statistics are estimated across the whole corpus and then the
        residual quantizer is trained on the standardised features.
        """
        config = config or CodecConfig()
        blocks = [frames_to_vectors(stft(s, config.n_fft, config.hop_length)) for s in signals]
        features = np.concatenate(blocks, axis=0)
        mean = features.mean(axis=0)
        scale = features.std(axis=0)
        scale[scale < 1e-6] = 1.0
        whitened = (features - mean) / scale
        rvq = ResidualVectorQuantizer.fit(
            whitened, config.n_quantizers, config.codebook_size, n_iter=n_iter, seed=seed
        )
        return cls(config=config, rvq=rvq, feature_mean=mean, feature_scale=scale)

    def _features(self, x: npt.NDArray[np.floating]) -> Array:
        spec = stft(x, self.config.n_fft, self.config.hop_length)
        vectors = frames_to_vectors(spec)
        return (vectors - self.feature_mean) / self.feature_scale

    def encode(self, x: npt.NDArray[np.floating]) -> Codes:
        """Encode a mono waveform into codes of shape ``(n_quantizers, n_frames)``."""
        return self.rvq.encode(self._features(x))

    def decode(
        self,
        codes: npt.NDArray[np.integer],
        n_quantizers: int | None = None,
        length: int | None = None,
    ) -> npt.NDArray[np.float64]:
        """Reconstruct a waveform from codes.

        ``n_quantizers`` optionally decodes at a lower bitrate by using only the
        first few RVQ levels; ``length`` trims the output to an exact number of
        samples.
        """
        vectors = self.rvq.decode(codes, n_quantizers=n_quantizers)
        vectors = vectors * self.feature_scale + self.feature_mean
        spec = vectors_to_frames(vectors)
        return istft(spec, self.config.hop_length, length=length)

    def save(self, path: str) -> None:
        """Persist this fitted codec to a ``.npz`` file."""
        from .serialize import save_codec

        save_codec(path, self)

    @classmethod
    def load(cls, path: str) -> Codec:
        """Load a codec previously written with :meth:`save`."""
        from .serialize import load_codec

        return load_codec(path)
