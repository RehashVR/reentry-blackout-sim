# reentry-blackout-sim

Screening toolkit for radio blackout during planetary atmospheric re-entry.

## Overview

`reentry-blackout-sim` is a Python package for screening-level analysis of
re-entry plasma blackout: vehicle entry trajectories, exponential atmosphere
models, Sutton-Graves heat flux, RF band screening tables, and mission
configuration via YAML.

It provides isothermal exponential atmosphere defaults for Earth, Mars, and
Venus, plus standard nominal RF screening bands (VHF through Ka-band).  These
are screening defaults, not flight-certified atmospheres (not US76 /
NRLMSISE-00 / Mars-GRAM).

## Quickstart

Requires Python 3.11+ and [uv](https://github.com/astral-sh/uv).

```bash
# Sync the project (dev dependencies: pytest, ruff)
uv sync

# Run the test suite
uv run pytest

# Lint the package
uv run ruff check .

# Run the CLI
uv run reentry-blackout-sim
```

Load the baseline mission config:

```python
from reentry_blackout_sim.config import MissionConfig

mission = MissionConfig.from_yaml("configs/default_leo_capsule.yaml")
```

## License

MIT License
