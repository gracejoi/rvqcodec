import numpy as np

from rvqcodec.io.wav import read_wav, write_wav


def test_wav_round_trip_mono(tmp_path) -> None:
    sr = 16000
    t = np.arange(sr) / sr
    x = (0.4 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    path = str(tmp_path / "tone.wav")
    write_wav(path, x, sr)
    y, sr_read = read_wav(path)
    assert sr_read == sr
    assert y.shape == x.shape
    # 16-bit quantization noise only
    assert np.max(np.abs(x - y)) < 1e-3


def test_wav_round_trip_stereo(tmp_path) -> None:
    sr = 8000
    left = np.linspace(-0.5, 0.5, sr, dtype=np.float32)
    right = np.linspace(0.5, -0.5, sr, dtype=np.float32)
    stereo = np.stack([left, right], axis=1)
    path = str(tmp_path / "stereo.wav")
    write_wav(path, stereo, sr)
    y, _ = read_wav(path)
    assert y.shape == (sr, 2)


def test_clipping_is_bounded(tmp_path) -> None:
    path = str(tmp_path / "loud.wav")
    write_wav(path, np.array([2.0, -2.0, 0.0], dtype=np.float32), 16000)
    y, _ = read_wav(path)
    assert y.max() <= 1.0
    assert y.min() >= -1.0
