# Usage guide

## Fitting a codec

A codec learns its codebooks from representative audio. Give `Codec.fit` a list
of mono signals (float arrays in `[-1, 1]`):

```python
import numpy as np
from rvqcodec import Codec, CodecConfig

config = CodecConfig(
    sample_rate=16000,
    n_fft=512,
    hop_length=128,
    n_quantizers=8,
    codebook_size=1024,
)
codec = Codec.fit(corpus, config, n_iter=50, seed=0)
codec.save("codec.npz")
```

Fitting is deterministic for a fixed seed, so a saved codec reproduces exactly.

## Encoding and decoding

```python
codec = Codec.load("codec.npz")

codes = codec.encode(signal)                 # (n_quantizers, n_frames), dtype int64
recon = codec.decode(codes, length=len(signal))
```

`codes` is a plain integer array — feed the rows straight into an audio LM, or
serialise them with the bitstream container:

```python
from rvqcodec import save_codes, load_codes

save_codes("clip.rvq", codes, codec.config, signal_length=len(signal))
payload = load_codes("clip.rvq")
recon = codec.decode(payload.codes, length=payload.signal_length)
```

## Controlling bitrate

Every RVQ level is additive, so you can decode fewer of them for a lower bitrate
without re-encoding:

```python
full  = codec.decode(codes, length=n)                    # all quantizers
half  = codec.decode(codes, n_quantizers=4, length=n)    # ~half the bits
tiny  = codec.decode(codes, n_quantizers=1, length=n)    # coarsest
```

You can also store a truncated code array (`codes[:k]`) to actually shrink the
payload on disk.

## Streaming

For real-time or memory-bounded pipelines, push audio (or codes) in chunks:

```python
from rvqcodec import StreamingEncoder, StreamingDecoder

enc = StreamingEncoder(codec)
codes = np.concatenate(
    [enc.push(chunk) for chunk in chunks] + [enc.flush()], axis=1
)

dec = StreamingDecoder(codec)
audio = np.concatenate([dec.push(codes), dec.flush()])
```

Chunk boundaries do not matter: the streamed output matches a single batch call.

## Measuring quality

```python
from rvqcodec.metrics.audio import snr, si_sdr, log_spectral_distance

print(snr(signal, recon), si_sdr(signal, recon), log_spectral_distance(signal, recon))
```

## Command line

The same operations are available from the shell — see `rvqcodec --help` and the
[README](../README.md#command-line).
