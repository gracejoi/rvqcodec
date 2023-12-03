"""Codec configuration.

The configuration fully determines the framing grid and the code layout, so
it is the single source of truth for bitrate accounting.
"""

from __future__ import annotations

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
