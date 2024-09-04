"""Fit a codec on a small corpus, then encode and decode an in-corpus signal.

Run with::

    python examples/encode_decode.py

Everything is synthetic and deterministic, so the example is fully offline.
The codec is *fitted on representative audio* -- reconstruction fidelity then
scales smoothly with the number of residual quantizers (i.e. the bitrate).
"""

from __future__ import annotations

import numpy as np

from rvqcodec.codec import Codec, CodecConfig
from rvqcodec.metrics.audio import si_sdr, snr


def harmonic(seed: int, sr: int, seconds: float = 1.5) -> np.ndarray:
    """A tremolo'd harmonic stack -- a stand-in for voiced/musical audio."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * seconds)) / sr
    f0 = rng.uniform(120.0, 260.0)
    tone = sum((1.0 / k) * np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6)) for k in range(1, 8))
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t)
    return 0.3 * envelope * tone / (np.max(np.abs(tone)) + 1e-9)


def main() -> None:
    sr = 16000
    config = CodecConfig(
        sample_rate=sr, n_fft=512, hop_length=128, n_quantizers=8, codebook_size=256
    )

    corpus = [harmonic(i, sr) for i in range(8)]
    codec = Codec.fit(corpus, config, n_iter=30, seed=0)
    print(f"full-depth bitrate: {config.bitrate_kbps:.2f} kbps")

    signal = corpus[0]
    codes = codec.encode(signal)
    print(f"codes shape: {codes.shape} (n_quantizers, n_frames)")
    print(f"full-depth SI-SDR: {si_sdr(signal, codec.decode(codes, length=len(signal))):.2f} dB")

    print("quality vs. bitrate (fewer quantizers = lower bitrate):")
    for depth in (1, 2, 4, 8):
        recon = codec.decode(codes, n_quantizers=depth, length=signal.shape[0])
        rate = config.frame_rate * depth * config.bits_per_code / 1000.0
        print(f"  {depth} quantizers (~{rate:5.2f} kbps): SNR {snr(signal, recon):6.2f} dB")


if __name__ == "__main__":
    main()
