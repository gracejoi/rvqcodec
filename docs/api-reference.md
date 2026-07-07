# API reference

The names below are exported from the top-level `rvqcodec` package and form the
stable public surface.

## `CodecConfig`

Immutable configuration and the single source of truth for the framing grid and
bitrate.

```python
CodecConfig(sample_rate=16000, n_fft=512, hop_length=128,
            n_quantizers=8, codebook_size=1024)
```

Properties: `feature_dim`, `frame_rate`, `bits_per_code`, `bits_per_frame`,
`bitrate_bps`, `bitrate_kbps`. `codebook_size` must be a power of two.

## `Codec`

The fitted codec.

| method | description |
| --- | --- |
| `Codec.fit(signals, config=None, n_iter=50, seed=0)` | learn a codec from a list of mono signals |
| `encode(x) -> ndarray` | waveform → `(n_quantizers, n_frames)` int codes |
| `decode(codes, n_quantizers=None, length=None) -> ndarray` | codes → waveform, optionally at reduced bitrate |
| `save(path)` / `Codec.load(path)` | persist / restore as a `.npz` file |

## `ResidualVectorQuantizer` / `VectorQuantizer`

The quantizers, usable on their own for non-audio vectors.

```python
rvq = ResidualVectorQuantizer.fit(x, n_quantizers=8, codebook_size=1024)
codes = rvq.encode(x)                      # (n_quantizers, n)
recon = rvq.decode(codes, n_quantizers=4)  # coarse reconstruction
```

## `StreamingEncoder` / `StreamingDecoder`

Chunk-by-chunk wrappers around a fitted `Codec`.

| method | description |
| --- | --- |
| `StreamingEncoder(codec).push(chunk) -> codes` | encode any completed frames in `chunk` |
| `StreamingEncoder(codec).flush() -> codes` | emit the final padded frame |
| `StreamingDecoder(codec).push(codes) -> audio` | decode the samples the codes finalize |
| `StreamingDecoder(codec).flush() -> audio` | release the trailing tail samples |

## `save_codes` / `load_codes`

Serialise codes to the self-describing `.rvq` container.

```python
save_codes(path, codes, config, signal_length)
payload = load_codes(path)   # payload.codes, payload.config, payload.signal_length
```

## Metrics (`rvqcodec.metrics.audio`)

`snr(ref, est)`, `si_sdr(ref, est)`, `log_spectral_distance(ref, est, n_fft=512, hop=128)`.

## Optional backend (`rvqcodec.backends.torch_rvq`)

`build_torch_rvq(n_quantizers, codebook_size, dim)` returns a `torch.nn.Module`
whose `forward(x)` yields `(quantized, codes, loss)` with a straight-through
estimator. Requires `pip install rvqcodec[torch]`.
