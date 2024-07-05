import numpy as np

from rvqcodec.codec.config import CodecConfig
from rvqcodec.codec.model import Codec
from rvqcodec.codec.streaming import StreamingDecoder, StreamingEncoder


def _make_codec(sr: int = 16000) -> Codec:
    cfg = CodecConfig(sample_rate=sr, n_fft=512, hop_length=128, n_quantizers=6, codebook_size=128)
    rng = np.random.default_rng(0)
    train = [rng.standard_normal(sr) * 0.1 for _ in range(3)]
    return Codec.fit(train, cfg, n_iter=15, seed=0)


def _stream_encode(codec: Codec, x: np.ndarray, chunk: int) -> np.ndarray:
    enc = StreamingEncoder(codec)
    cols = [enc.push(x[i : i + chunk]) for i in range(0, len(x), chunk)]
    cols.append(enc.flush())
    return np.concatenate([c for c in cols if c.shape[1] > 0], axis=1)


def test_streaming_encode_matches_batch() -> None:
    codec = _make_codec()
    x = np.random.default_rng(1).standard_normal(7000) * 0.1
    batch = codec.encode(x)
    for chunk in (100, 128, 333, 512, 5000):
        streamed = _stream_encode(codec, x, chunk)
        assert streamed.shape == batch.shape, chunk
        # codes agree except on equidistant ties; crucially the audio matches
        agreement = float(np.mean(streamed == batch))
        assert agreement > 0.9, (chunk, agreement)
        diff = np.max(np.abs(codec.decode(streamed) - codec.decode(batch)))
        assert diff < 1e-9, (chunk, diff)


def test_streaming_decode_matches_batch() -> None:
    codec = _make_codec()
    x = np.random.default_rng(2).standard_normal(7000) * 0.1
    codes = codec.encode(x)
    batch_wave = codec.decode(codes)

    dec = StreamingDecoder(codec)
    out = [dec.push(codes[:, i : i + 1]) for i in range(codes.shape[1])]
    out.append(dec.flush())
    streamed_wave = np.concatenate(out)
    assert streamed_wave.shape == batch_wave.shape
    assert np.max(np.abs(streamed_wave - batch_wave)) < 1e-9


def test_full_streaming_round_trip_length() -> None:
    codec = _make_codec()
    x = np.random.default_rng(3).standard_normal(4321) * 0.1
    codes = _stream_encode(codec, x, chunk=200)
    dec = StreamingDecoder(codec)
    wave = np.concatenate([dec.push(codes), dec.flush()])
    assert wave.shape[0] >= x.shape[0]
