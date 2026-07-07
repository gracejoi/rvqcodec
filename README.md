# rvqcodec

A small residual vector quantization (RVQ) audio codec in Python, with a pure
NumPy core and an optional PyTorch backend. Built for turning waveforms into
compact discrete tokens for audio language models, and back again.

## Install

```bash
pip install -e .          # core (NumPy only)
pip install -e ".[dev]"   # + test / lint tooling
```

## Quickstart

```python
import numpy as np
from rvqcodec.codec import Codec, CodecConfig

sr = 16000
tones = [0.4 * np.sin(2 * np.pi * f * np.arange(sr) / sr) for f in (220, 330, 440)]

codec = Codec.fit(tones, CodecConfig(sample_rate=sr, n_quantizers=8, codebook_size=1024))

x = tones[0]
codes = codec.encode(x)            # (n_quantizers, n_frames) int codes
y = codec.decode(codes, length=len(x))
```

Decoding a subset of the quantizers trades quality for bitrate on the fly:

```python
low = codec.decode(codes, n_quantizers=2, length=len(x))
```

## Status

Work in progress. The DSP front end, RVQ, metrics and WAV I/O are in place;
streaming and the bitstream container are landing next.
