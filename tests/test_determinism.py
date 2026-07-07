import numpy as np

from rvqcodec.codec import Codec, CodecConfig


def _fit(seed: int) -> Codec:
    cfg = CodecConfig(n_fft=512, hop_length=128, n_quantizers=5, codebook_size=64)
    rng = np.random.default_rng(4)
    corpus = [rng.standard_normal(8000) * 0.1 for _ in range(3)]
    return Codec.fit(corpus, cfg, n_iter=12, seed=seed)


def test_same_seed_gives_identical_codebooks() -> None:
    a, b = _fit(0), _fit(0)
    for sa, sb in zip(a.rvq.stages, b.rvq.stages):
        assert np.array_equal(sa.codebook, sb.codebook)


def test_encode_is_repeatable() -> None:
    codec = _fit(0)
    x = np.random.default_rng(9).standard_normal(5000) * 0.1
    assert np.array_equal(codec.encode(x), codec.encode(x))


def test_different_seed_changes_codebooks() -> None:
    a, b = _fit(0), _fit(1)
    same = all(
        np.array_equal(sa.codebook, sb.codebook) for sa, sb in zip(a.rvq.stages, b.rvq.stages)
    )
    assert not same
