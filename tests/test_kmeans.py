import numpy as np

from rvqcodec.quant.kmeans import kmeans


def test_kmeans_recovers_well_separated_blobs() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(loc=[-5.0, -5.0], scale=0.2, size=(100, 2))
    b = rng.normal(loc=[5.0, 5.0], scale=0.2, size=(100, 2))
    x = np.concatenate([a, b], axis=0)
    centers, labels = kmeans(x, k=2, seed=1)
    assert centers.shape == (2, 2)
    # every point in a blob shares a label
    assert len(set(labels[:100].tolist())) == 1
    assert len(set(labels[100:].tolist())) == 1


def test_kmeans_is_deterministic() -> None:
    x = np.random.default_rng(3).standard_normal((200, 4))
    c1, _ = kmeans(x, k=8, seed=7)
    c2, _ = kmeans(x, k=8, seed=7)
    assert np.array_equal(c1, c2)


def test_kmeans_handles_fewer_points_than_clusters() -> None:
    x = np.zeros((3, 2))
    centers, labels = kmeans(x, k=8, seed=0)
    assert centers.shape == (8, 2)
    assert labels.shape == (3,)
