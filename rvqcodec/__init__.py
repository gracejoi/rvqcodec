"""rvqcodec: a compact residual vector quantization audio codec.

The names below form the stable public API. Submodules
(:mod:`rvqcodec.dsp`, :mod:`rvqcodec.quant`, ...) are also importable for
lower-level use.
"""

from ._version import __version__
from .bitstream.container import load_codes, save_codes
from .codec.config import CodecConfig
from .codec.model import Codec
from .codec.streaming import StreamingDecoder, StreamingEncoder
from .quant.rvq import ResidualVectorQuantizer
from .quant.vq import VectorQuantizer

__all__ = [
    "Codec",
    "CodecConfig",
    "ResidualVectorQuantizer",
    "StreamingDecoder",
    "StreamingEncoder",
    "VectorQuantizer",
    "__version__",
    "load_codes",
    "save_codes",
]
