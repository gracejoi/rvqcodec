import numpy as np
import pytest

from rvqcodec.bitstream import MAGIC
from rvqcodec.bitstream.container import dumps, load_codes, loads, save_codes
from rvqcodec.codec.config import CodecConfig


def _codes(cfg: CodecConfig, n_frames: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, cfg.codebook_size, size=(cfg.n_quantizers, n_frames)).astype(np.int64)


def test_dumps_loads_round_trip() -> None:
    cfg = CodecConfig(
        sample_rate=24000, n_fft=1024, hop_length=256, n_quantizers=4, codebook_size=512
    )
    codes = _codes(cfg, 37)
    payload = loads(dumps(codes, cfg, signal_length=9000))
    assert np.array_equal(payload.codes, codes)
    assert payload.config == cfg
    assert payload.signal_length == 9000


def test_file_round_trip(tmp_path) -> None:
    cfg = CodecConfig()
    codes = _codes(cfg, 12)
    path = str(tmp_path / "a.rvq")
    save_codes(path, codes, cfg, signal_length=1536)
    payload = load_codes(path)
    assert np.array_equal(payload.codes, codes)


def test_starts_with_magic() -> None:
    cfg = CodecConfig()
    blob = dumps(_codes(cfg, 3), cfg, 384)
    assert blob[:4] == MAGIC


def test_bad_magic_rejected() -> None:
    with pytest.raises(ValueError):
        loads(b"XXXX" + b"\x00" * 40)


def test_mismatched_quantizers_rejected() -> None:
    cfg = CodecConfig(n_quantizers=8)
    with pytest.raises(ValueError):
        dumps(np.zeros((4, 5), dtype=np.int64), cfg, 100)
