import numpy as np

from rvqcodec.quant.metrics import code_histogram, codebook_perplexity, codebook_usage


def test_perplexity_is_maximal_for_uniform_codes() -> None:
    codes = np.arange(256)  # each entry used exactly once
    assert codebook_perplexity(codes, 256) > 255.0
    assert codebook_usage(codes, 256) == 1.0


def test_perplexity_is_one_for_collapsed_codes() -> None:
    codes = np.zeros(1000, dtype=np.int64)
    assert codebook_perplexity(codes, 256) < 1.0001
    assert codebook_usage(codes, 256) == 1.0 / 256


def test_histogram_counts_sum_to_input() -> None:
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 32, size=500)
    hist = code_histogram(codes, 32)
    assert hist.sum() == 500
    assert hist.shape == (32,)


def test_perplexity_between_bounds() -> None:
    rng = np.random.default_rng(1)
    codes = rng.integers(0, 64, size=2000)
    ppl = codebook_perplexity(codes, 64)
    assert 1.0 <= ppl <= 64.0
