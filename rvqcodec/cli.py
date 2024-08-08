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

from ._version import __version__
from .bitstream.container import load_codes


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rvqcodec", description="RVQ audio codec")
    parser.add_argument("--version", action="version", version=f"rvqcodec {__version__}")
    parser.set_defaults(func=None)
    sub = parser.add_subparsers(dest="command")

    p_info = sub.add_parser("info", help="describe a .rvq stream")
    p_info.add_argument("stream", help="path to a .rvq file")
    p_info.set_defaults(func=_cmd_info)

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
