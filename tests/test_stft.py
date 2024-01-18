import numpy as np

from rvqcodec.dsp.stft import istft, num_frames, stft


def test_num_frames_covers_signal() -> None:
    assert num_frames(512, 512, 128) == 1
    assert num_frames(513, 512, 128) == 2
    assert num_frames(1024, 512, 128) == 5


def test_stft_shape() -> None:
    x = np.random.default_rng(0).standard_normal(4096)
    spec = stft(x, n_fft=512, hop=128)
    assert spec.shape[1] == 257
    assert spec.dtype == np.complex128


def test_stft_istft_round_trip_is_near_exact() -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal(8000)
    spec = stft(x, n_fft=512, hop=128)
    y = istft(spec, hop=128, length=x.shape[0])
    assert y.shape == x.shape
    # interior samples reconstruct to floating point precision
    err = np.max(np.abs(x[512:-512] - y[512:-512]))
    assert err < 1e-9


def test_istft_on_sine_preserves_energy() -> None:
    t = np.arange(16000) / 16000.0
    x = np.sin(2 * np.pi * 440 * t)
    y = istft(stft(x, 512, 128), hop=128, length=x.shape[0])
    ratio = np.sum(y[512:-512] ** 2) / np.sum(x[512:-512] ** 2)
    assert abs(ratio - 1.0) < 1e-6
