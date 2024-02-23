import numpy as np

from rvqcodec.quant.rvq import ResidualVectorQuantizer


def _mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))


def test_error_decreases_with_more_stages() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((800, 6))
    rvq = ResidualVectorQuantizer.fit(x, n_quantizers=4, codebook_size=32, seed=0)
    codes = rvq.encode(x)
    assert codes.shape == (4, 800)

    errors = []
    for depth in range(1, 5):
        recon = rvq.decode(codes[:depth])
        errors.append(_mse(x, recon))
    # each additional quantizer should not increase the error
    assert all(errors[i + 1] <= errors[i] + 1e-9 for i in range(len(errors) - 1))
    assert errors[-1] < errors[0]


def test_encode_shape_matches_quantizers() -> None:
    x = np.random.default_rng(1).standard_normal((50, 4))
    rvq = ResidualVectorQuantizer.fit(x, n_quantizers=3, codebook_size=16, seed=2)
    codes, recon = rvq.quantize(x)
    assert codes.shape == (3, 50)
    assert recon.shape == x.shape
