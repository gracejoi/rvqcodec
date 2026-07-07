"""K-means clustering used to initialise VQ codebooks.

A plain Lloyd's algorithm with k-means++ seeding. It is deliberately simple and
fully deterministic given a seed so that fitted codecs are reproducible.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]


def _kmeans_pp_init(x: Array, k: int, rng: np.random.Generator) -> Array:
    """Choose ``k`` initial centres with the k-means++ strategy."""
    n = x.shape[0]
    centers = np.empty((k, x.shape[1]), dtype=np.float64)
    centers[0] = x[rng.integers(n)]
    closest = np.sum((x - centers[0]) ** 2, axis=1)
    for i in range(1, k):
        total = closest.sum()
        if total <= 0.0 or not np.isfinite(total):
            # every remaining point coincides with a chosen centre; the
            # distance-weighted sampling is undefined, so fall back to uniform.
            centers[i] = x[rng.integers(n)]
        else:
            idx = int(rng.choice(n, p=closest / total))
            centers[i] = x[idx]
        dist = np.sum((x - centers[i]) ** 2, axis=1)
        closest = np.minimum(closest, dist)
    return centers


def kmeans(
    x: Array,
    k: int,
    n_iter: int = 50,
    seed: int = 0,
    tol: float = 1e-6,
) -> tuple[Array, npt.NDArray[np.int64]]:
    """Cluster ``x`` (shape ``(n, dim)``) into ``k`` centres.

    Returns the centres and the hard assignment of each row. If there are fewer
    unique points than clusters, empty clusters are re-seeded from random rows.
    """
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    if x.shape[0] <= k:
        pad = np.repeat(x, -(-k // max(x.shape[0], 1)), axis=0)[:k]
        return pad, np.arange(x.shape[0]) % k

    centers = _kmeans_pp_init(x, k, rng)
    labels = np.zeros(x.shape[0], dtype=np.int64)
    x_sq = np.sum(x * x, axis=1)
    prev_inertia = np.inf
    for _ in range(n_iter):
        # squared distances via ||x||^2 - 2 x.c^T + ||c||^2, an (n, k) matrix
        # rather than the (n, k, dim) tensor a naive broadcast would build.
        c_sq = np.sum(centers * centers, axis=1)
        dists = x_sq[:, None] - 2.0 * (x @ centers.T) + c_sq[None, :]
        labels = np.argmin(dists, axis=1)
        inertia = float(np.maximum(dists[np.arange(x.shape[0]), labels], 0.0).sum())
        for j in range(k):
            members = x[labels == j]
            if members.shape[0] == 0:
                centers[j] = x[rng.integers(x.shape[0])]
            else:
                centers[j] = members.mean(axis=0)
        if prev_inertia - inertia < tol:
            break
        prev_inertia = inertia
    return centers, labels
