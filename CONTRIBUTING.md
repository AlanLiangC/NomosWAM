# Contributing to NomosWAM

Thank you for your interest in contributing to **NomosWAM**! We welcome bug reports, documentation improvements, benchmark extensions, and clean code contributions.

## Development Setup

```bash
# 1. Create a Python >= 3.10 virtual environment
python -m venv .venv
source .venv/bin/activate

# 2. Install editable package with dev & plotting extras
pip install -e ".[dev,plots]"
```

If you are working on a shared cluster with custom storage conventions, source the environment helper first:

```bash
source scripts/storage_env.sh
```

## Running Tests & Verification

Before opening a pull request, please verify that the unit test suite, linter, and table reproduction checks pass:

```bash
# Run unit tests (PYTEST_DISABLE_PLUGIN_AUTOLOAD avoids ROS/external plugin conflicts)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q

# Verify published tables against tracked CSV/JSON manifests
python scripts/reproduce_tables.py

# Check code formatting & lint rules
ruff check src tests scripts
```

## Contribution Guidelines

- **Keep changes focused**: Separate refactors, bug fixes, and new research components into dedicated commits or pull requests.
- **Preserve reproducibility**: Do not alter locked verification manifests under `docs/data/` unless accompanied by a complete, reproducible evaluation log and updated audit scripts.
- **Zero-overhead inference**: Any new auxiliary world-model or verifier module should remain training-only and preserve zero deployment overhead on the policy forward pass.
- **Documentation**: Update the relevant guide in `docs/` whenever adding new configurations, benchmarks, or CLI flags.
