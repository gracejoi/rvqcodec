"""Command line interface for rvqcodec.

Subcommands (``train``/``encode``/``decode``/``info``) are wired up as the
underlying model gains features; for now this only exposes ``--version``.
"""

from __future__ import annotations

import argparse

from ._version import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rvqcodec", description="RVQ audio codec")
    parser.add_argument("--version", action="version", version=f"rvqcodec {__version__}")
    parser.set_defaults(func=None)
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
