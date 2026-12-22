# reentry-blackout-sim

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
[![CI](https://github.com/RehashVR/reentry-blackout-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/RehashVR/reentry-blackout-sim/actions)

An open-source Python **hypersonic atmospheric re-entry aerothermodynamics & RF plasma blackout screening tool**—featuring RK4 planar entry trajectories, Sutton-Graves stagnation heating, Saha-inspired cold-plasma slab attenuation across VHF through Ka-band, blackout window extraction, and CI-friendly mission status reporting.

## What It Models

Every stage runs deterministically from a single vehicle/entry/comms YAML config:

1. **Entry Trajectory & Heating (`trajectory.py`)** — Fixed-step RK4 planar entry integration over an isothermal exponential atmosphere (`earth_exponential`, `mars_exponential`, `venus_exponential`) with inverse-square gravity, dynamic pressure, sensed g-load, Sutton-Graves convective stagnation heat flux, and trapezoidal total heat load.
2. **Plasma Sheath & RF Attenuation (`plasma.py`)** — Dissociation-softened effective post-shock temperature, cancellation-safe Saha-inspired electron number density, antenna plasma frequency (`f_p`), electron-neutral collision frequency, and collisional cold-plasma slab attenuation (dB) across configured RF bands (`vhf`, `uhf`, `l_band`, `s_band`, `x_band`, `ka_band`).
3. **Blackout Windows & TPS Check (`blackout.py`)** — Piecewise-linear threshold duration integration and interpolated entry/exit time and altitude bounds per RF band, continuous-link availability check, TPS peak heat-flux margin evaluation, and `CLEAR` / `MARGINAL` / `BLACKOUT_RISK` classification with actionable recommendations.
4. **Report Generator & CLI (`report.py`, `cli.py`)** — `reentry-blackout-sim` CLI with ASCII-safe stdout summaries, JSON (`allow_nan=False`, mapping non-finite floats to `null` and attenuation tuples to band-keyed dicts) and Markdown exports, `--strict` mode, and CI-friendly exit codes (`0` clear or non-strict marginal, `1` blackout risk or strict marginal, `2` config/argument error).

## Quickstart

```bash
git clone [https://github.com/RehashVR/reentry-blackout-sim.git](https://github.com/RehashVR/reentry-blackout-sim.git)
cd reentry-blackout-sim
uv sync --dev

# Run against the unmitigated LEO capsule baseline (exits with code 1, BLACKOUT_RISK)
uv run reentry-blackout-sim --config configs/default_leo_capsule.yaml

# Export full results to JSON and Markdown
uv run reentry-blackout-sim --config configs/default_leo_capsule.yaml --json-out report.json --md-out report.md

# Fail on MARGINAL status in CI
uv run reentry-blackout-sim --config configs/default_leo_capsule.yaml --strict

# Generate blackout trade-study plots (saved to outputs/)
uv run python examples/blackout_sweep.py

# Run tests and linter
uv run pytest
uv run ruff check .