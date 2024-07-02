"""Chunk-by-chunk streaming wrappers around a fitted :class:`Codec`.

The streaming path is numerically equivalent to the batch path: the encoder
lays frames on the same grid the batch STFT uses, and the decoder does a rolling
weighted overlap-add whose per-sample normalisation matches the batch ISTFT.
Reconstructions agree to machine precision. (Individual code indices can differ
on the rare frame where two codebook entries are equidistant and the batched vs
single-frame matmul round differently -- but RVQ self-corrects, so the decoded
audio is identical.) This lets an audio LM consume/produce codes incrementally
without drift.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ..dsp.windows import hann
from .features import frames_to_vectors, vectors_to_frames
from .model import Codec

Codes = npt.NDArray[np.int64]
Signal = npt.NDArray[np.float64]
_EPS = 1e-12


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


class StreamingDecoder:
    """Turn a stream of RVQ code columns back into audio blocks.

    Each pushed frame emits exactly ``hop`` finalized samples via a rolling
    weighted overlap-add; :meth:`flush` releases the final ``n_fft - hop``
    tail samples once no more frames will overlap them.
    """

    def __init__(self, codec: Codec) -> None:
        self._codec = codec
        self._n_fft = codec.config.n_fft
        self._hop = codec.config.hop_length
        self._window = hann(self._n_fft)
        self._sq = self._window * self._window
        self._acc = np.zeros(self._n_fft, dtype=np.float64)
        self._norm = np.zeros(self._n_fft, dtype=np.float64)
        self._active = False

    def _decode_frame(self, column: npt.NDArray[np.integer]) -> Signal:
        column = np.asarray(column, dtype=np.int64).reshape(-1, 1)
        vectors = self._codec.rvq.decode(column)
        vectors = vectors * self._codec.feature_scale + self._codec.feature_mean
        spec = vectors_to_frames(vectors)
        return np.fft.irfft(spec[0], n=self._n_fft)

    def _add_frame(self, column: npt.NDArray[np.integer]) -> Signal:
        frame = self._decode_frame(column)
        self._acc += frame * self._window
        self._norm += self._sq
        self._active = True
        norm = np.where(self._norm[: self._hop] < _EPS, 1.0, self._norm[: self._hop])
        out = self._acc[: self._hop] / norm
        self._acc = np.concatenate([self._acc[self._hop :], np.zeros(self._hop)])
        self._norm = np.concatenate([self._norm[self._hop :], np.zeros(self._hop)])
        return out

    def push(self, codes: npt.NDArray[np.integer]) -> Signal:
        """Decode a batch of code columns, returning the audio they finalize."""
        codes = np.asarray(codes, dtype=np.int64)
        blocks = [self._add_frame(codes[:, i]) for i in range(codes.shape[1])]
        if blocks:
            return np.concatenate(blocks)
        return np.zeros(0, dtype=np.float64)

    def flush(self) -> Signal:
        """Release the remaining tail samples."""
        if not self._active:
            return np.zeros(0, dtype=np.float64)
        keep = self._n_fft - self._hop
        norm = np.where(self._norm[:keep] < _EPS, 1.0, self._norm[:keep])
        out = self._acc[:keep] / norm
        self._acc = np.zeros(self._n_fft, dtype=np.float64)
        self._norm = np.zeros(self._n_fft, dtype=np.float64)
        self._active = False
        return out
