# Architecture

rvqcodec is a chain of small, independently testable stages. Audio flows down
the analysis path to integer codes and back up the synthesis path to a waveform.

```text
                 ┌─────────────────────── Codec ───────────────────────┐
 waveform ─► STFT ─► frames→vectors ─► standardise ─► ResidualVectorQuantizer ─► codes
                                                                                   │
 waveform ◄─ ISTFT ◄─ vectors→frames ◄─ un-standardise ◄──────────────────────────┘
```

## Packages

| package | responsibility |
| --- | --- |
| `rvqcodec.dsp` | windows, STFT/ISTFT, framing |
| `rvqcodec.quant` | k-means, single VQ, residual VQ, codebook usage stats |
| `rvqcodec.codec` | config, feature transform, the `Codec` model, streaming |
| `rvqcodec.bitstream` | bit packing and the `.rvq` container |
| `rvqcodec.metrics` | SNR, SI-SDR, log-spectral distance |
| `rvqcodec.io` | dependency-free WAV read/write |
| `rvqcodec.backends` | optional PyTorch differentiable RVQ |

## The analysis path

1. **STFT** (`dsp/stft.py`). A non-centred, causal-friendly STFT lays frames from
   the start of the signal so the same code drives both batch and streaming.
2. **Feature transform** (`codec/features.py`). Each complex spectrum of `F` bins
   becomes a real vector of length `2F` (stacked real/imag). This is a bijection.
3. **Standardisation** (`codec/model.py`). Features are centred and scaled by
   statistics estimated over the training corpus, which makes k-means cluster far
   better across frequency bins that span several orders of magnitude.
4. **Residual VQ** (`quant/rvq.py`). Stage *i* quantizes the residual left by
   stages `0..i-1`. Because the stages are additive, decoding a prefix of them
   gives a valid lower-bitrate reconstruction.

## The synthesis path

Decoding runs the same steps in reverse: sum the chosen code vectors, undo the
standardisation, map real vectors back to complex frames, and overlap-add via the
ISTFT. The ISTFT applies a second analysis window and divides by the overlap-added
window power, so an un-quantized round trip is exact to floating-point precision.

## Streaming

`StreamingEncoder`/`StreamingDecoder` (`codec/streaming.py`) hold exactly the
state a single frame needs: the encoder buffers one `n_fft` window and advances by
`hop`; the decoder keeps a rolling accumulator and normaliser and emits `hop`
finalized samples per frame. The result matches the batch path to machine
precision (see [design notes](design-notes.md) for the one caveat about code
ties).
