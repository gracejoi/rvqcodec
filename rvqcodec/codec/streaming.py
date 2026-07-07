"""Chunk-by-chunk streaming wrappers around a fitted :class:`Codec`.

The streaming path is written to be bit-exact with the batch path: the encoder
lays frames on the same grid the batch STFT uses, and the decoder does a rolling
weighted overlap-add whose per-sample normalisation matches the batch ISTFT.
This lets an audio LM consume/produce codes incrementally without drift.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ..dsp.windows import hann
from .features import frames_to_vectors
from .model import Codec

Codes = npt.NDArray[np.int64]


class StreamingEncoder:
    """Turn a stream of audio chunks into RVQ code columns."""

    def __init__(self, codec: Codec) -> None:
        self._codec = codec
        self._n_fft = codec.config.n_fft
        self._hop = codec.config.hop_length
        self._window = hann(self._n_fft)
        self._buf = np.zeros(0, dtype=np.float64)
        self._emitted = 0

    def _encode_frame(self, frame: npt.NDArray[np.float64]) -> Codes:
        spec = np.fft.rfft(frame * self._window)[None, :]
        vectors = frames_to_vectors(spec)
        vectors = (vectors - self._codec.feature_mean) / self._codec.feature_scale
        return self._codec.rvq.encode(vectors)

    def push(self, chunk: npt.NDArray[np.floating]) -> Codes:
        """Feed a chunk of samples; return codes for any frames it completes."""
        self._buf = np.concatenate([self._buf, np.asarray(chunk, dtype=np.float64)])
        columns = []
        while self._buf.shape[0] >= self._n_fft:
            columns.append(self._encode_frame(self._buf[: self._n_fft]))
            self._buf = self._buf[self._hop :]
            self._emitted += 1
        if columns:
            return np.concatenate(columns, axis=1)
        return np.zeros((self._codec.config.n_quantizers, 0), dtype=np.int64)

    def flush(self) -> Codes:
        """Emit the final zero-padded frame if the tail warrants one."""
        n_q = self._codec.config.n_quantizers
        tail = self._buf.shape[0]
        needs_frame = tail > 0 and (self._emitted == 0 or tail > self._n_fft - self._hop)
        if not needs_frame:
            self._buf = np.zeros(0, dtype=np.float64)
            return np.zeros((n_q, 0), dtype=np.int64)
        frame = np.zeros(self._n_fft, dtype=np.float64)
        frame[:tail] = self._buf
        self._buf = np.zeros(0, dtype=np.float64)
        self._emitted += 1
        return self._encode_frame(frame)
