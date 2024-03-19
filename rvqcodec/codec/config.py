"""Codec configuration.

The configuration fully determines the framing grid and the code layout, so
it is the single source of truth for bitrate accounting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CodecConfig:
    """Static configuration for an :class:`~rvqcodec.codec.model.Codec`.

    Parameters
    ----------
    sample_rate:
        Sampling rate of the audio in Hz.
    n_fft:
        STFT window / FFT size in samples.
    hop_length:
        Analysis hop in samples. Determines the frame rate.
    n_quantizers:
        Number of residual VQ stages.
    codebook_size:
        Number of entries per codebook (must be a power of two for the
        bitstream packer to be tight).
    """

    sample_rate: int = 16000
    n_fft: int = 512
    hop_length: int = 128
    n_quantizers: int = 8
    codebook_size: int = 1024

    def __post_init__(self) -> None:
        if self.hop_length <= 0 or self.hop_length > self.n_fft:
            raise ValueError("hop_length must be in (0, n_fft]")
        if self.n_quantizers < 1:
            raise ValueError("n_quantizers must be >= 1")
        if self.codebook_size < 2 or (self.codebook_size & (self.codebook_size - 1)) != 0:
            raise ValueError("codebook_size must be a power of two >= 2")

    @property
    def bits_per_code(self) -> int:
        """Bits needed to index one codebook entry."""
        return int(round(math.log2(self.codebook_size)))

    @property
    def feature_dim(self) -> int:
        """Length of the real feature vector fed to the quantizer."""
        return 2 * (self.n_fft // 2 + 1)

    @property
    def frame_rate(self) -> float:
        """Frames emitted per second."""
        return self.sample_rate / self.hop_length

    @property
    def bits_per_frame(self) -> int:
        """Total bits spent on one frame across all quantizers."""
        return self.n_quantizers * self.bits_per_code

    @property
    def bitrate_bps(self) -> float:
        """Nominal bitrate in bits per second."""
        return self.frame_rate * self.bits_per_frame

    @property
    def bitrate_kbps(self) -> float:
        """Nominal bitrate in kilobits per second."""
        return self.bitrate_bps / 1000.0
