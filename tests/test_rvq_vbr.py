import numpy as np

from rvqcodec.codec import Codec
from rvqcodec.metrics.audio import snr


def test_more_quantizers_improve_in_corpus_signal(fitted_codec: Codec, corpus) -> None:
    signal = corpus[0]
    codes = fitted_codec.encode(signal)
    snrs = [
        snr(signal, fitted_codec.decode(codes, n_quantizers=d, length=len(signal)))
        for d in range(1, codes.shape[0] + 1)
    ]
    # fidelity should climb (allowing a tiny wobble) as we spend more bits
    assert snrs[-1] > snrs[0] + 3.0
    assert all(snrs[i + 1] >= snrs[i] - 0.5 for i in range(len(snrs) - 1))


def test_decode_rejects_zero_quantizers(fitted_codec: Codec, corpus) -> None:
    codes = fitted_codec.encode(corpus[0])
    try:
        fitted_codec.decode(codes, n_quantizers=0)
    except ValueError:
        return
    raise AssertionError("expected ValueError for n_quantizers=0")


def test_partial_decode_shape(fitted_codec: Codec, corpus) -> None:
    signal = corpus[1]
    codes = fitted_codec.encode(signal)
    partial = fitted_codec.decode(codes, n_quantizers=2, length=len(signal))
    assert partial.shape == (len(signal),)
    assert np.isfinite(partial).all()
