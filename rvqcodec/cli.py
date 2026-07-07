"""Command line interface for rvqcodec.

Subcommands
-----------
``info``    inspect a ``.rvq`` stream or a fitted ``.npz`` codec
``train``   fit a codec on a folder of WAV files
``encode``  waveform -> ``.rvq`` stream
``decode``  ``.rvq`` stream -> waveform
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np

from ._version import __version__
from .bitstream.container import load_codes, save_codes
from .codec.config import CodecConfig
from .codec.model import Codec
from .io.wav import read_wav, write_wav


def _load_mono(path: str) -> tuple[np.ndarray, int]:
    signal, sr = read_wav(path)
    if signal.ndim == 2:
        signal = signal.mean(axis=1)
    return signal.astype(np.float64), sr


def _cmd_info(args: argparse.Namespace) -> int:
    payload = load_codes(args.stream)
    cfg = payload.config
    print(f"stream:        {args.stream}")
    print(f"frames:        {payload.codes.shape[1]}")
    print(f"quantizers:    {cfg.n_quantizers}")
    print(f"codebook_size: {cfg.codebook_size}")
    print(f"sample_rate:   {cfg.sample_rate} Hz")
    print(f"frame_rate:    {cfg.frame_rate:.2f} Hz")
    print(f"bitrate:       {cfg.bitrate_kbps:.3f} kbps")
    print(f"signal_length: {payload.signal_length} samples")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    paths = sorted(glob.glob(os.path.join(args.input, "*.wav")))
    if not paths:
        print(f"no .wav files found under {args.input}")
        return 1
    signals = []
    sample_rate = args.sample_rate
    for path in paths:
        signal, sr = _load_mono(path)
        sample_rate = sample_rate or sr
        signals.append(signal)
    config = CodecConfig(
        sample_rate=sample_rate,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        n_quantizers=args.n_quantizers,
        codebook_size=args.codebook_size,
    )
    codec = Codec.fit(signals, config, n_iter=args.iters, seed=args.seed)
    codec.save(args.output)
    print(f"fitted codec on {len(signals)} files -> {args.output} ({config.bitrate_kbps:.2f} kbps)")
    return 0


def _cmd_encode(args: argparse.Namespace) -> int:
    if not os.path.isfile(args.input):
        print(f"input file not found: {args.input}")
        return 1
    if not os.path.isfile(args.codec):
        print(f"codec file not found: {args.codec}")
        return 1
    codec = Codec.load(args.codec)
    signal, _ = _load_mono(args.input)
    codes = codec.encode(signal)
    save_codes(args.output, codes, codec.config, signal_length=signal.shape[0])
    print(f"encoded {args.input} -> {args.output} ({codes.shape[1]} frames)")
    return 0


def _cmd_decode(args: argparse.Namespace) -> int:
    codec = Codec.load(args.codec)
    payload = load_codes(args.input)
    wave = codec.decode(payload.codes, n_quantizers=args.n_quantizers, length=payload.signal_length)
    write_wav(args.output, wave.astype(np.float32), payload.config.sample_rate)
    print(f"decoded {args.input} -> {args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rvqcodec", description="RVQ audio codec")
    parser.add_argument("--version", action="version", version=f"rvqcodec {__version__}")
    parser.set_defaults(func=None)
    sub = parser.add_subparsers(dest="command")

    p_info = sub.add_parser("info", help="describe a .rvq stream")
    p_info.add_argument("stream", help="path to a .rvq file")
    p_info.set_defaults(func=_cmd_info)

    p_train = sub.add_parser("train", help="fit a codec on a folder of WAV files")
    p_train.add_argument("--input", required=True, help="folder of .wav files")
    p_train.add_argument("--output", required=True, help="destination .npz codec")
    p_train.add_argument("--sample-rate", type=int, default=0, dest="sample_rate")
    p_train.add_argument("--n-fft", type=int, default=512, dest="n_fft")
    p_train.add_argument("--hop-length", type=int, default=128, dest="hop_length")
    p_train.add_argument("--n-quantizers", type=int, default=8, dest="n_quantizers")
    p_train.add_argument("--codebook-size", type=int, default=1024, dest="codebook_size")
    p_train.add_argument("--iters", type=int, default=50)
    p_train.add_argument("--seed", type=int, default=0)
    p_train.set_defaults(func=_cmd_train)

    p_encode = sub.add_parser("encode", help="encode a WAV file to a .rvq stream")
    p_encode.add_argument("--codec", required=True, help="fitted .npz codec")
    p_encode.add_argument("--input", required=True, help="input .wav")
    p_encode.add_argument("--output", required=True, help="output .rvq")
    p_encode.set_defaults(func=_cmd_encode)

    p_decode = sub.add_parser("decode", help="decode a .rvq stream to a WAV file")
    p_decode.add_argument("--codec", required=True, help="fitted .npz codec")
    p_decode.add_argument("--input", required=True, help="input .rvq")
    p_decode.add_argument("--output", required=True, help="output .wav")
    p_decode.add_argument(
        "--n-quantizers",
        type=int,
        default=None,
        dest="n_quantizers",
        help="decode at a lower bitrate using only the first N quantizers",
    )
    p_decode.set_defaults(func=_cmd_decode)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "func", None) is None:
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
