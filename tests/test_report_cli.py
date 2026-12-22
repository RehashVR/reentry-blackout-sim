"""Tests for reentry_blackout_sim.report and the reentry-blackout-sim CLI."""

from __future__ import annotations

import json
from pathlib import Path

from reentry_blackout_sim.blackout import assess_blackout
from reentry_blackout_sim.config import MissionConfig
from reentry_blackout_sim.plasma import analyze_plasma
from reentry_blackout_sim.report import BlackoutReport, format_summary, run_assessment
from reentry_blackout_sim.trajectory import simulate_trajectory

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "default_leo_capsule.yaml"


def _load_config(path: str | Path) -> MissionConfig:
    return MissionConfig.from_yaml(path)


def _make_report(config: MissionConfig) -> BlackoutReport:
    trajectory = simulate_trajectory(config)
    plasma = analyze_plasma(config, trajectory=trajectory)
    blackout = assess_blackout(config, trajectory=trajectory, plasma=plasma)
    return BlackoutReport(
        config=config, trajectory=trajectory, plasma=plasma, blackout=blackout
    )


# --- run_assessment ----------------------------------------------------------


def test_run_assessment_returns_consistent_report() -> None:
    config = _load_config(CONFIG_PATH)
    report = run_assessment(config)
    assert isinstance(report, BlackoutReport)
    assert report.config.mission_name == config.mission_name
    assert len(report.trajectory.points) == len(report.plasma.points)
    assert report.blackout.comms_status == "BLACKOUT_RISK"


def test_to_dict_round_trips_through_json() -> None:
    config = _load_config(CONFIG_PATH)
    report = run_assessment(config)
    data = report.to_dict()
    payload = json.dumps(data, allow_nan=False)
    assert isinstance(payload, str)
    # plasma peak attenuation is a dict keyed by band with all configured bands
    plasma = data["plasma"]
    assert isinstance(plasma["peak_attenuation_db"], dict)
    for band in config.comms.bands:
        assert band in plasma["peak_attenuation_db"]
    assert data["blackout"]["comms_status"] == "BLACKOUT_RISK"


# --- to_markdown -------------------------------------------------------------


def test_to_markdown_contains_sections() -> None:
    config = _load_config(CONFIG_PATH)
    report = run_assessment(config)
    md = report.to_markdown()
    assert config.mission_name in md
    assert config.entry.atmosphere_profile in md
    for header in (
        "Trajectory & Heating",
        "Plasma Sheath Summary",
        "RF Blackout Windows",
        "TPS & Overall Status",
    ):
        assert header in md


# --- format_summary ----------------------------------------------------------


def test_format_summary_is_ascii() -> None:
    config = _load_config(CONFIG_PATH)
    report = run_assessment(config)
    summary = format_summary(report)
    summary.encode("ascii")  # must not raise


# --- CLI ---------------------------------------------------------------------


def test_cli_baseline_writes_outputs_and_exits_one(tmp_path: Path) -> None:
    json_out = tmp_path / "report.json"
    md_out = tmp_path / "report.md"
    from reentry_blackout_sim.cli import main

    code = main(
        [
            "--config",
            str(CONFIG_PATH),
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ]
    )
    assert code == 1  # BLACKOUT_RISK
    assert json_out.exists()
    assert md_out.exists()
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["blackout"]["comms_status"] == "BLACKOUT_RISK"
    md_text = md_out.read_text(encoding="utf-8")
    assert "TPS & Overall Status" in md_text


def test_cli_clear_config_exits_zero(tmp_path: Path) -> None:
    from reentry_blackout_sim.cli import main

    clear_cfg = tmp_path / "clear.yaml"
    clear_cfg.write_text(
        """mission_name: Clear Ka-Band Case
vehicle:
  mass_kg: 5000.0
  reference_area_m2: 12.5
  drag_coeff_cd: 1.3
  lift_to_drag: 0.0
  nose_radius_m: 1.2
  plasma_layer_thickness_m: 0.08
  antenna_attenuation_factor: 1.0
  max_allowable_heat_flux_w_m2: 5000000.0
entry:
  atmosphere_profile: earth_exponential
  initial_altitude_m: 120000.0
  initial_velocity_m_s: 7600.0
  initial_flight_path_angle_deg: -6.5
  min_altitude_m: 15000.0
  max_time_s: 600.0
  time_step_s: 0.5
comms:
  bands: ["ka_band"]
  blackout_attenuation_db: 20.0
  link_margin_degraded_db: 6.0
  max_blackout_duration_s: 180.0
""",
        encoding="utf-8",
    )
    code = main(["--config", str(clear_cfg)])
    assert code == 0  # CLEAR


def test_cli_marginal_exit_code_strict_flag(tmp_path: Path) -> None:
    from reentry_blackout_sim.cli import main

    marginal_cfg = tmp_path / "marginal.yaml"
    marginal_cfg.write_text(
        """mission_name: Marginal Case
vehicle:
  mass_kg: 5000.0
  reference_area_m2: 12.5
  drag_coeff_cd: 1.3
  lift_to_drag: 0.0
  nose_radius_m: 1.2
  plasma_layer_thickness_m: 0.08
  antenna_attenuation_factor: 1.0
  max_allowable_heat_flux_w_m2: 5000000.0
entry:
  atmosphere_profile: earth_exponential
  initial_altitude_m: 120000.0
  initial_velocity_m_s: 7600.0
  initial_flight_path_angle_deg: -6.5
  min_altitude_m: 15000.0
  max_time_s: 600.0
  time_step_s: 0.5
comms:
  bands: ["uhf", "s_band", "x_band", "ka_band"]
  blackout_attenuation_db: 20.0
  link_margin_degraded_db: 6.0
  max_blackout_duration_s: 300.0
""",
        encoding="utf-8",
    )
    code_non_strict = main(["--config", str(marginal_cfg)])
    assert code_non_strict == 0  # MARGINAL without --strict
    code_strict = main(["--config", str(marginal_cfg), "--strict"])
    assert code_strict == 1  # MARGINAL with --strict


def test_cli_missing_config_exits_two() -> None:
    from reentry_blackout_sim.cli import main

    code = main(["--config", "does_not_exist.yaml"])
    assert code == 2


def test_cli_invalid_yaml_exits_two(tmp_path: Path) -> None:
    from reentry_blackout_sim.cli import main

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("this: [unclosed\n", encoding="utf-8")
    code = main(["--config", str(bad_yaml)])
    assert code == 2
