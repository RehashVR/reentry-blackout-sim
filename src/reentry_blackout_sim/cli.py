"""Command-line interface for reentry-blackout-sim screening.

Usage:

    reentry-blackout-sim --config configs/default_leo_capsule.yaml [--json-out report.json] [--md-out report.md] [--strict]

Exit codes:
    0 - CLEAR, or MARGINAL when --strict is not set
    1 - BLACKOUT_RISK, or MARGINAL when --strict is set
    2 - missing/unreadable/invalid YAML configuration
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml
from pydantic import ValidationError

from .config import MissionConfig
from .report import BlackoutReport, format_summary, run_assessment

DEFAULT_CONFIG = "configs/default_leo_capsule.yaml"


def _load_config(path: str | Path) -> MissionConfig:
    """Load and validate a mission config from a YAML file."""
    config_path = Path(path)
    with open(config_path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return MissionConfig(**data)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reentry-blackout-sim",
        description="Screening report for RF blackout during atmospheric re-entry.",
    )
    parser.add_argument(
        "--config",
        "-c",
        default=DEFAULT_CONFIG,
        help="Path to YAML mission config (default: %(default)s)",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to write the report as formatted JSON",
    )
    parser.add_argument(
        "--md-out",
        default=None,
        help="Optional path to write the report as UTF-8 Markdown",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat MARGINAL status as exit code 1",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI. Returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = _load_config(args.config)
    except (FileNotFoundError, OSError):
        print(f"error: cannot read config file: {args.config}", file=sys.stderr)
        return 2
    except yaml.YAMLError as exc:
        print(f"error: invalid YAML in {args.config}: {exc}", file=sys.stderr)
        return 2
    except ValidationError as exc:
        print(f"error: invalid mission config in {args.config}: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: invalid mission config in {args.config}: {exc}", file=sys.stderr)
        return 2

    report: BlackoutReport = run_assessment(config)

    print(format_summary(report))

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(report.to_dict(), handle, indent=2, allow_nan=False)
            handle.write("\n")

    if args.md_out:
        with open(args.md_out, "w", encoding="utf-8") as handle:
            handle.write(report.to_markdown())

    status = report.blackout.comms_status
    if status == "BLACKOUT_RISK":
        return 1
    if status == "MARGINAL" and args.strict:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
