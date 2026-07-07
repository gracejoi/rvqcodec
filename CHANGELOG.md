# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims to
follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0]

Initial release.

### Added

- NumPy STFT/ISTFT front end with an exact overlap-add round trip.
- Residual vector quantizer with k-means codebook fitting and variable-bitrate
  decoding (decode a prefix of the quantizers for a lower bitrate).
- `Codec` model tying the front end to the RVQ, with corpus fitting and `.npz`
  save/load.
- Streaming encoder/decoder that is numerically equivalent to the batch path.
- Self-describing `.rvq` bitstream container with tight bit packing.
- Objective metrics: SNR, SI-SDR, log-spectral distance, codebook perplexity.
- Dependency-free WAV I/O.
- `rvqcodec` command line tool (`train`/`encode`/`decode`/`info`).
- Optional PyTorch backend with a differentiable, straight-through RVQ module.

[Unreleased]: https://github.com/gracejoi/rvqcodec/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/gracejoi/rvqcodec/releases/tag/v0.1.0
