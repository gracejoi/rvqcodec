import numpy as np

from rvqcodec.quant.vq import VectorQuantizer


def test_encode_decode_round_trip_reduces_error() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((500, 8))
    vq = VectorQuantizer.fit(x, codebook_size=64, seed=0)
    indices, recon = vq.quantize(x)
    assert indices.shape == (500,)
    assert recon.shape == x.shape
    # quantization to 64 centres beats quantizing to the global mean
    baseline = np.mean((x - x.mean(axis=0)) ** 2)
    quantized = np.mean((x - recon) ** 2)
    assert quantized < baseline


def test_encode_picks_nearest_center() -> None:
    codebook = np.array([[0.0, 0.0], [10.0, 10.0]])
    vq = VectorQuantizer(codebook=codebook)
    x = np.array([[0.1, -0.1], [9.0, 11.0]])
    assert vq.encode(x).tolist() == [0, 1]


def test_decode_is_inverse_of_encode_on_centers() -> None:
    codebook = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    vq = VectorQuantizer(codebook=codebook)
    idx = np.array([2, 0, 1])
    assert np.array_equal(vq.decode(idx), codebook[idx])
