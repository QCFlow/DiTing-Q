# Contributing

English | [简体中文](CONTRIBUTING.zh-CN.md)

Use GitHub issues for reproducible bug reports and scoped feature discussions.
Include the Python, Qiskit and DiTing-Q versions, a minimal circuit, the
expected result and the actual error. Use synthetic data in public reports.

## Local setup

Create and activate a virtual environment, then run from the repository root:

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

The import package lives in `src/diting_q/`. Tests, including subprocess
checks, use the installed package; do not add the source tree to `sys.path`
or `PYTHONPATH` to bypass installation. The editable install uses live source.

Tests require no credentials or hardware. They include small, deterministic
channel calculations, model fits and local simulator fixtures. They must not
submit cloud jobs or collect a research dataset.

One optional parity test compares the ML encoder with an external,
user-supplied reference implementation. It is skipped by default. To opt in,
set `DITING_Q_REFERENCE_ROOT` to the reference directory containing
`module/machine_learning.py`. Optional Mitiq/Qermit checks use `DITING_Q_MITIQ_REFERENCE_ROOT` and
`DITING_Q_QERMIT_REFERENCE_ROOT`. No external reference source is distributed here.

## Change conventions

- Follow [CONVENTIONS.md](docs/CONVENTIONS.md) and preserve counts,
  probabilities and expectation values as distinct contracts.
- Keep credentials, vendor authentication and job submission in caller-owned
  adapters. Algorithm modules must remain usable offline.
- Preserve existing source attributions and describe changes to adapted code.
- Add regression coverage when fixing a substantive bug; reuse small fixtures.
- Keep test outputs in temporary directories and examples in `outputs/`.
- Do not change historical experimental records to make a new test pass.
- Update both language versions of documentation and the changelog for public behavior changes.

New techniques should follow [ADDING_A_TECHNIQUE.md](docs/ADDING_A_TECHNIQUE.md).
Contributions are made under this repository's GPL-3.0-only license; do not
include code or data that you are not entitled to contribute under those terms.

## Packaging checks

```bash
python -m build
python -m twine check dist/*
python tools/check_distribution.py
```

Only `diting_q` and its notices belong in the wheel. The source archive also
includes tests, documentation and contribution metadata. Build products,
caches, credentials, model binaries and research outputs are excluded.
