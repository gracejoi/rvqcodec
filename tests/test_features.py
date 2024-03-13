import numpy as np

from rvqcodec.codec.features import feature_dim, frames_to_vectors, vectors_to_frames


def test_round_trip_is_exact() -> None:
    rng = np.random.default_rng(0)
    spec = rng.standard_normal((10, 257)) + 1j * rng.standard_normal((10, 257))
    vectors = frames_to_vectors(spec)
    assert vectors.shape == (10, 514)
    back = vectors_to_frames(vectors)
    assert np.allclose(back, spec)


def test_feature_dim_matches() -> None:
    assert feature_dim(512) == 514
    assert feature_dim(1024) == 1026


def test_odd_feature_dim_rejected() -> None:
    try:
        vectors_to_frames(np.zeros((3, 5)))
    except ValueError:
        return
    raise AssertionError("expected ValueError")
