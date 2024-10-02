import numpy as np

from rvqcodec.codec import Codec, CodecConfig


def _codec() -> Codec:
    cfg = CodecConfig(n_fft=512, hop_length=128, n_quantizers=4, codebook_size=64)
    rng = np.random.default_rng(0)
    return Codec.fit([rng.standard_normal(8000) * 0.1 for _ in range(3)], cfg, n_iter=10)


def test_signal_shorter_than_one_frame() -> None:
    codec = _codec()
    x = np.zeros(100, dtype=np.float64)  # < n_fft
    codes = codec.encode(x)
    assert codes.shape == (4, 1)
    y = codec.decode(codes, length=len(x))
    assert y.shape == (100,)


def test_silence_stays_bounded() -> None:
    # a corpus-fitted codec has no dedicated "silence" code, so it maps zeros to
    # the nearest representable frame; the important property is that it stays
    # finite and small rather than blowing up.
    codec = _codec()
    x = np.zeros(4000, dtype=np.float64)
    y = codec.decode(codec.encode(x), length=len(x))
    assert np.isfinite(y).all()
    assert np.max(np.abs(y)) < 0.3


def test_single_sample() -> None:
    codec = _codec()
    codes = codec.encode(np.array([0.5]))
    assert codes.shape[1] == 1


def test_fit_on_single_signal() -> None:
    cfg = CodecConfig(n_quantizers=3, codebook_size=32)
    codec = Codec.fit([np.random.default_rng(1).standard_normal(6000) * 0.1], cfg, n_iter=8)
    assert codec.rvq.n_quantizers == 3
