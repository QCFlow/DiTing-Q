# Release checklist

English | [简体中文](RELEASE_CHECKLIST.zh-CN.md)

Run from the repository root:

```bash
python -m pip install -e ".[dev]"
python -m pytest
python -m build
python -m twine check dist/*
python tools/check_distribution.py
diting-q-ml --help
diting-q-experiment --help
git diff --check
```

| Check | Requirement |
|---|---|
| Version | pyproject, package version, changelog and release tag agree |
| Wheel | Package, CLI and notices included; independently installable |
| Source archive | Source, tests, bilingual documents, configuration and contribution guide included |
| Documents | Local links and language counterparts exist; examples match APIs |
| Commit scope | No caches, generated builds, credentials, model binaries or research records |
| Licensing | Preserve GPL-3.0-only and applicable copyright, provenance and modification notices |

See [Contributing](../CONTRIBUTING.md) for development and test requirements.
