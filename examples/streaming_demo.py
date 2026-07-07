"""Demonstrate that chunked streaming matches a single batch call.

Run with::

    python examples/streaming_demo.py

Encodes a signal in small chunks, decodes the codes in small chunks, and checks
the streamed waveform against the batch reconstruction.
"""

from __future__ import annotations

import numpy as np

from rvqcodec import Codec, CodecConfig, StreamingDecoder, StreamingEncoder


def signal(seed: int, sr: int, seconds: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * seconds)) / sr
    f0 = rng.uniform(150.0, 250.0)
    tone = sum((1.0 / k) * np.sin(2 * np.pi * f0 * k * t) for k in range(1, 6))
    return 0.3 * tone / (np.max(np.abs(tone)) + 1e-9)


def main() -> None:
    sr = 16000
    config = CodecConfig(
        sample_rate=sr, n_fft=512, hop_length=128, n_quantizers=6, codebook_size=256
    )
    codec = Codec.fit([signal(i, sr, 1.0) for i in range(6)], config, n_iter=25, seed=0)

    x = signal(0, sr, 1.3)
    batch_codes = codec.encode(x)
    batch_wave = codec.decode(batch_codes, length=len(x))

    # stream the encode in 300-sample chunks
    enc = StreamingEncoder(codec)
    chunks = [x[i : i + 300] for i in range(0, len(x), 300)]
    stream_codes = np.concatenate([enc.push(c) for c in chunks] + [enc.flush()], axis=1)

    # stream the decode one code column at a time
    dec = StreamingDecoder(codec)
    stream_wave = np.concatenate(
        [dec.push(stream_codes[:, i : i + 1]) for i in range(stream_codes.shape[1])] + [dec.flush()]
    )
    stream_wave = stream_wave[: len(x)]

    code_agreement = float(np.mean(stream_codes[:, : batch_codes.shape[1]] == batch_codes))
    wave_diff = float(np.max(np.abs(stream_wave - batch_wave[: len(stream_wave)])))
    print(f"code columns: batch {batch_codes.shape[1]}, streamed {stream_codes.shape[1]}")
    print(f"code agreement: {code_agreement:.3%}")
    print(f"max waveform difference: {wave_diff:.2e}")


if __name__ == "__main__":
    main()
