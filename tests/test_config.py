import math

import pytest

from rvqcodec.codec.config import CodecConfig


def test_bitrate_matches_manual_calculation() -> None:
    cfg = CodecConfig(sample_rate=16000, hop_length=128, n_quantizers=8, codebook_size=1024)
    assert cfg.frame_rate == 16000 / 128
    assert cfg.bits_per_code == 10
    assert cfg.bits_per_frame == 80
    assert cfg.bitrate_bps == pytest.approx(cfg.frame_rate * 80)
    assert cfg.bitrate_kbps == pytest.approx(cfg.bitrate_bps / 1000)


def test_feature_dim_is_even() -> None:
    cfg = CodecConfig(n_fft=512)
    assert cfg.feature_dim == 514
    assert cfg.feature_dim % 2 == 0


def test_bits_per_code_tracks_codebook_size() -> None:
    for power in range(1, 15):
        cfg = CodecConfig(codebook_size=2**power)
        assert cfg.bits_per_code == power
        assert cfg.bits_per_code == round(math.log2(cfg.codebook_size))


def test_rejects_non_power_of_two_codebook() -> None:
    with pytest.raises(ValueError):
        CodecConfig(codebook_size=1000)


def test_rejects_hop_larger_than_fft() -> None:
    with pytest.raises(ValueError):
        CodecConfig(n_fft=512, hop_length=1024)
