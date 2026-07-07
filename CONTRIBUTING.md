# Contributing

Thanks for your interest in rvqcodec. This is a small project, so the process is
lightweight.

## Development setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

## Before you open a pull request

Run the same checks CI runs:

```bash
ruff check .
ruff format --check .
mypy rvqcodec
pytest -q --cov=rvqcodec
```

`pre-commit` runs the lint/format/type hooks automatically on commit; installing
it (above) saves you a round trip.

## Guidelines

- Keep commits focused — one logical change each.
- Add or update tests for any behaviour change; the suite runs offline and should
  stay fast and deterministic (seed your RNGs).
- Public functions get type hints and a short docstring.
- New audio-facing behaviour should come with a metric or property test, not just
  a shape check.
- Update `CHANGELOG.md` under *Unreleased* when you change behaviour.

## Reporting bugs

Open an issue using the bug report template. A minimal snippet that reproduces the
problem, plus your Python/NumPy versions, goes a long way.
