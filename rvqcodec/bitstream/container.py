"""A self-describing container for serialized RVQ codes.

Layout: a fixed 26-byte little-endian header (magic, version and the codec
parameters needed to decode) followed by the tightly bit-packed code indices.
Storing the codec parameters inline means a ``.rvq`` file is decodable on its
own, given the matching fitted codebooks.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..codec.config import CodecConfig
from . import MAGIC
from .reader import unpack_array
from .writer import pack_array

_VERSION = 1
# magic, version, sample_rate, n_fft, hop, n_quantizers, codebook_size, n_frames, signal_length
_HEADER = "<4sBIHHBIII"
_HEADER_SIZE = struct.calcsize(_HEADER)


@dataclass
class CodePayload:
    """A decoded container: the codes plus the parameters to reconstruct audio."""

    codes: npt.NDArray[np.int64]
    config: CodecConfig
    signal_length: int


def dumps(codes: npt.NDArray[np.integer], config: CodecConfig, signal_length: int) -> bytes:
    """Serialize codes and codec parameters to a byte string."""
    codes = np.asarray(codes, dtype=np.int64)
    if codes.shape[0] != config.n_quantizers:
        raise ValueError("codes do not match config.n_quantizers")
    n_frames = codes.shape[1]
    header = struct.pack(
        _HEADER,
        MAGIC,
        _VERSION,
        config.sample_rate,
        config.n_fft,
        config.hop_length,
        config.n_quantizers,
        config.codebook_size,
        n_frames,
        signal_length,
    )
    body = pack_array(codes, config.bits_per_code)
    return header + body


def loads(data: bytes) -> CodePayload:
    """Inverse of :func:`dumps`."""
    if len(data) < _HEADER_SIZE:
        raise ValueError("truncated header")
    magic, version, sr, n_fft, hop, n_q, cb, n_frames, sig_len = struct.unpack(
        _HEADER, data[:_HEADER_SIZE]
    )
    if magic != MAGIC:
        raise ValueError("bad magic; not an rvqcodec stream")
    if version != _VERSION:
        raise ValueError(f"unsupported container version {version}")
    config = CodecConfig(
        sample_rate=sr, n_fft=n_fft, hop_length=hop, n_quantizers=n_q, codebook_size=cb
    )
    flat = unpack_array(data[_HEADER_SIZE:], n_q * n_frames, config.bits_per_code)
    return CodePayload(flat.reshape(n_q, n_frames), config, int(sig_len))


def save_codes(
    path: str, codes: npt.NDArray[np.integer], config: CodecConfig, signal_length: int
) -> None:
    """Write a ``.rvq`` file."""
    with open(path, "wb") as fh:
        fh.write(dumps(codes, config, signal_length))


def load_codes(path: str) -> CodePayload:
    """Read a ``.rvq`` file."""
    with open(path, "rb") as fh:
        return loads(fh.read())
