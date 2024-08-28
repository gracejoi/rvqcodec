"""Minimal WAV reading/writing built on the standard library ``wave`` module.

Keeping this dependency-free matters for the offline-first goal: the core
package should install and run with only NumPy present. Only integer PCM is
supported (8/16/32-bit), which covers the vast majority of speech corpora.
"""

from __future__ import annotations

import wave

import numpy as np
import numpy.typing as npt

Signal = npt.NDArray[np.float32]

_WIDTH_DTYPE = {1: np.uint8, 2: np.int16, 4: np.int32}


def read_wav(path: str) -> tuple[Signal, int]:
    """Read a PCM WAV file.

    Returns float32 samples in ``[-1, 1]`` (shape ``(n,)`` for mono or
    ``(n, channels)`` otherwise) and the sample rate.
    """
    with wave.open(path, "rb") as wf:
        n_channels = wf.getnchannels()
        width = wf.getsampwidth()
        rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if width not in _WIDTH_DTYPE:
        raise ValueError(f"unsupported sample width: {width} bytes")

    data = np.frombuffer(raw, dtype=_WIDTH_DTYPE[width]).astype(np.float32)
    if width == 1:  # 8-bit PCM is unsigned, centred at 128
        data = (data - 128.0) / 128.0
    else:
        data = data / float(2 ** (8 * width - 1))
    signal: Signal = data
    if n_channels > 1:
        signal = data.reshape(-1, n_channels)
    return signal.astype(np.float32), rate


def write_wav(path: str, signal: npt.NDArray[np.floating], sample_rate: int) -> None:
    """Write float samples in ``[-1, 1]`` to a 16-bit PCM WAV file."""
    arr = np.asarray(signal, dtype=np.float32)
    if arr.ndim == 1:
        n_channels = 1
    elif arr.ndim == 2:
        n_channels = arr.shape[1]
    else:
        raise ValueError("signal must be 1-D or 2-D")
    clipped = np.clip(arr, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
