# Design notes

Some choices worth writing down, and the tradeoffs behind them.

## Why an STFT front end instead of a learned encoder

The reference codecs this project learned from (EnCodec, SNAC, HILCodec) pair a
learned convolutional encoder with the quantizer and train the whole thing
end-to-end. That is powerful but needs GPUs, large datasets and a training loop.

rvqcodec deliberately trades some fidelity for a front end that is:

- **invertible in closed form** — the STFT/ISTFT round trip is exact, so every
  bit of loss is attributable to the quantizer, which makes the codec easy to
  reason about and test;
- **dependency-free** — it runs anywhere NumPy runs, no accelerator required;
- **deterministic** — the same input always produces the same codes.

The optional PyTorch backend (`rvqcodec.backends.torch_rvq`) is the escape hatch
for anyone who does want to train codebooks (or a full encoder) with gradients.

## Fit on the target distribution

Because the quantizer is the only lossy part, quality depends entirely on how
well the codebooks cover the audio being encoded. On a corpus the codec was fit
on, SNR climbs steadily with each quantizer (roughly 11 → 14 → 21 → 36 dB for
1/2/4/8 stages on the bundled harmonic example). On audio far from the training
distribution — e.g. broadband noise with random phase — the later stages have
little structure left to capture and add little. This is expected: RVQ is a
*learned* compressor, not a universal one. Fit it on audio like what you intend
to encode.

## Standardising features

Raw STFT magnitudes span several orders of magnitude across frequency. A single
Euclidean k-means run is dominated by the loudest bins and wastes codebook
capacity. Centring and scaling each feature dimension by corpus statistics fixes
this and measurably improves codebook usage. The statistics travel with the saved
codec so decoding can undo them exactly.

## Residual quantization and variable bitrate

Each stage encodes the error of the previous ones, so the reconstruction is a sum
of code vectors. Truncating that sum is a valid (coarser) reconstruction, which is
what makes on-the-fly bitrate reduction free: no separate low-rate model, no
re-encode. It also means the *order* of the stages is meaningful — stage 0 carries
the most energy.

## Streaming equivalence, and the one caveat

The streaming path reproduces the batch reconstruction to machine precision. Code
*indices* can occasionally differ from the batch encoder on a frame where two
codebook entries are equidistant: the batched matrix multiply and the single-frame
one round the tie differently. RVQ self-corrects (the next stage absorbs the
difference), so the decoded audio is identical. The tests assert on the audio, not
on exact index equality, for this reason.

## Known limitations

- k-means fitting is `O(iters · n_frames · codebook_size · dim)` and single
  threaded; fitting large codebooks on long corpora is the slow path. `# TODO:
  revisit mini-batch k-means for large corpora.`
- Only integer-PCM WAV is supported for I/O; other containers need an external
  loader.
- Multi-channel audio is encoded by downmixing to mono in the CLI.
