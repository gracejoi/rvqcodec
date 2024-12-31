"""Fit a codec, save it, and report codebook usage per quantizer stage.

Run with::

    python examples/train_codebook.py

Shows how well each residual stage's codebook is exercised -- a quick sanity
check that the codebooks are not collapsing onto a few entries.
"""

from __future__ import annotations

import tempfile

import numpy as np

from rvqcodec import Codec, CodecConfig
from rvqcodec.quant.usage import codebook_perplexity, codebook_usage


def voiced(seed: int, sr: int, seconds: float = 1.5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * seconds)) / sr
    f0 = rng.uniform(110.0, 300.0)
    tone = sum((1.0 / k) * np.sin(2 * np.pi * f0 * k * t) for k in range(1, 9))
    return 0.3 * tone / (np.max(np.abs(tone)) + 1e-9)


def main() -> None:
    sr = 16000
    config = CodecConfig(
        sample_rate=sr, n_fft=512, hop_length=128, n_quantizers=6, codebook_size=256
    )
    corpus = [voiced(i, sr) for i in range(16)]
    codec = Codec.fit(corpus, config, n_iter=40, seed=0)

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as fh:
        codec.save(fh.name)
        print(f"saved codec to {fh.name}")

    codes = codec.encode(corpus[0])
    print(f"codebook size: {config.codebook_size}")
    for stage in range(config.n_quantizers):
        row = codes[stage]
        ppl = codebook_perplexity(row, config.codebook_size)
        usage = codebook_usage(row, config.codebook_size)
        print(f"  stage {stage}: perplexity {ppl:6.1f}  usage {usage:5.1%}")


if __name__ == "__main__":
    main()
