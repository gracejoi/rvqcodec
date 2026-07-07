"""Persist and restore a fitted :class:`Codec` as a single ``.npz`` file.

The codebooks stack into one ``(n_quantizers, codebook_size, dim)`` array, which
alongside the feature statistics and the scalar config is everything needed to
reconstruct the codec offline.
"""

from __future__ import annotations

import numpy as np

from ..quant.rvq import ResidualVectorQuantizer
from ..quant.vq import VectorQuantizer
from .config import CodecConfig
from .model import Codec


def save_codec(path: str, codec: Codec) -> None:
    """Write ``codec`` to ``path`` (a ``.npz`` archive)."""
    codebooks = np.stack([stage.codebook for stage in codec.rvq.stages], axis=0)
    cfg = codec.config
    np.savez(
        path,
        codebooks=codebooks,
        feature_mean=codec.feature_mean,
        feature_scale=codec.feature_scale,
        sample_rate=cfg.sample_rate,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        n_quantizers=cfg.n_quantizers,
        codebook_size=cfg.codebook_size,
    )


def load_codec(path: str) -> Codec:
    """Load a codec previously written by :func:`save_codec`."""
    with np.load(path) as data:
        config = CodecConfig(
            sample_rate=int(data["sample_rate"]),
            n_fft=int(data["n_fft"]),
            hop_length=int(data["hop_length"]),
            n_quantizers=int(data["n_quantizers"]),
            codebook_size=int(data["codebook_size"]),
        )
        stages = [VectorQuantizer(codebook=cb) for cb in data["codebooks"]]
        rvq = ResidualVectorQuantizer(stages=stages)
        return Codec(
            config=config,
            rvq=rvq,
            feature_mean=data["feature_mean"],
            feature_scale=data["feature_scale"],
        )
