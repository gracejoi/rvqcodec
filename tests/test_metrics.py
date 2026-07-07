import numpy as np

from rvqcodec.metrics.audio import log_spectral_distance, si_sdr, snr


def test_snr_is_infinite_for_perfect_match() -> None:
    x = np.random.default_rng(0).standard_normal(1000)
    assert snr(x, x) > 60.0


def test_si_sdr_is_scale_invariant() -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal(2000)
    est = x + 0.1 * rng.standard_normal(2000)
    plain = si_sdr(x, est)
    scaled = si_sdr(x, 3.7 * est)
    assert abs(plain - scaled) < 1e-6


def test_snr_decreases_with_noise() -> None:
    rng = np.random.default_rng(2)
    x = rng.standard_normal(4000)
    quiet = x + 0.01 * rng.standard_normal(4000)
    loud = x + 0.5 * rng.standard_normal(4000)
    assert snr(x, quiet) > snr(x, loud)


def test_spectral_distance_zero_on_identity() -> None:
    x = np.random.default_rng(3).standard_normal(4096)
    assert log_spectral_distance(x, x) < 1e-6


def test_shape_mismatch_raises() -> None:
    try:
        snr(np.zeros(10), np.zeros(11))
    except ValueError:
        return
    raise AssertionError("expected ValueError")
