import numpy as np

from rvqcodec.dsp.windows import cola_check, cola_gain, hann


def test_hann_is_periodic_and_bounded() -> None:
    w = hann(512)
    assert w.shape == (512,)
    assert w.min() >= 0.0
    assert w.max() <= 1.0
    # periodic Hann starts at zero
    assert w[0] == 0.0


def test_hann_rejects_bad_length() -> None:
    try:
        hann(0)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_cola_gain_is_flat_at_quarter_hop() -> None:
    w = hann(512)
    # a squared Hann window tiles to a constant at 75% overlap (hop = n_fft / 4)
    gain = cola_gain(w, 128)
    interior = gain[128:-128]
    assert np.allclose(interior, interior[0], atol=1e-9)
    assert cola_check(w, 128)
