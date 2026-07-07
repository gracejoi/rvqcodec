"""Shared fixtures: synthetic audio and a small fitted codec."""

from __future__ import annotations

import numpy as np
import pytest

from rvqcodec.codec import Codec, CodecConfig

SR = 16000


def _harmonic(seed: int, seconds: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(SR * seconds)) / SR
    f0 = rng.uniform(140.0, 240.0)
    tone = sum((1.0 / k) * np.sin(2 * np.pi * f0 * k * t) for k in range(1, 6))
    return 0.3 * tone / (np.max(np.abs(tone)) + 1e-9)


@pytest.fixture
def sample_rate() -> int:
    return SR


@pytest.fixture
def corpus() -> list[np.ndarray]:
    return [_harmonic(i) for i in range(6)]


@pytest.fixture
def fitted_codec(corpus: list[np.ndarray]) -> Codec:
    cfg = CodecConfig(sample_rate=SR, n_fft=512, hop_length=128, n_quantizers=6, codebook_size=128)
    return Codec.fit(corpus, cfg, n_iter=15, seed=0)
