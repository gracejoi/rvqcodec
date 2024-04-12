import numpy as np

from rvqcodec.codec.config import CodecConfig
from rvqcodec.codec.model import Codec


def _tone(freq: float, sr: int, seconds: float) -> np.ndarray:
    t = np.arange(int(sr * seconds)) / sr
    return 0.5 * np.sin(2 * np.pi * freq * t)


def test_codec_round_trip_recovers_tone() -> None:
    sr = 16000
    cfg = CodecConfig(sample_rate=sr, n_fft=512, hop_length=128, n_quantizers=8, codebook_size=256)
    train = [_tone(f, sr, 1.0) for f in (220.0, 330.0, 440.0, 550.0)]
    codec = Codec.fit(train, cfg, n_iter=25, seed=0)

    x = _tone(440.0, sr, 0.5)
    codes = codec.encode(x)
    assert codes.shape[0] == 8
    y = codec.decode(codes, length=x.shape[0])
    assert y.shape == x.shape

    # a pure tone in the training distribution should reconstruct closely
    corr = np.corrcoef(x[512:-512], y[512:-512])[0, 1]
    assert corr > 0.9


def test_lower_bitrate_is_worse_or_equal() -> None:
    sr = 16000
    cfg = CodecConfig(sample_rate=sr, n_fft=512, hop_length=128, n_quantizers=6, codebook_size=256)
    train = [_tone(f, sr, 1.0) for f in (200.0, 400.0, 600.0)]
    codec = Codec.fit(train, cfg, n_iter=20, seed=1)
    x = _tone(400.0, sr, 0.5)
    codes = codec.encode(x)

    full = codec.decode(codes, length=x.shape[0])
    coarse = codec.decode(codes, n_quantizers=2, length=x.shape[0])
    err_full = np.mean((x[512:-512] - full[512:-512]) ** 2)
    err_coarse = np.mean((x[512:-512] - coarse[512:-512]) ** 2)
    assert err_full <= err_coarse + 1e-9
