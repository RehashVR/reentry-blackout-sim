"""Tests for reentry_blackout_sim.blackout."""

from __future__ import annotations

from pathlib import Path

import pytest

from reentry_blackout_sim.blackout import (
    assess_blackout,
    threshold_duration_s,
    threshold_window_bounds,
)
from reentry_blackout_sim.config import (
    CommsConfig,
    EntryConfig,
    MissionConfig,
    VehicleConfig,
)
from reentry_blackout_sim.plasma import PlasmaProfile
from reentry_blackout_sim.trajectory import simulate_trajectory

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "default_leo_capsule.yaml"

EXPECTED_BANDS = ("uhf", "s_band", "x_band", "ka_band")


def _make_config(**overrides):
    vehicle = VehicleConfig(
        mass_kg=overrides.pop("mass_kg", 5000.0),
        reference_area_m2=overrides.pop("reference_area_m2", 12.5),
        drag_coeff_cd=overrides.pop("drag_coeff_cd", 1.3),
        lift_to_drag=overrides.pop("lift_to_drag", 0.0),
        nose_radius_m=overrides.pop("nose_radius_m", 1.2),
        plasma_layer_thickness_m=overrides.pop("plasma_layer_thickness_m", 0.08),
        antenna_attenuation_factor=overrides.pop("antenna_attenuation_factor", 1.0),
        max_allowable_heat_flux_w_m2=overrides.pop(
            "max_allowable_heat_flux_w_m2", 1.5e6
        ),
    )
    entry = EntryConfig(
        atmosphere_profile=overrides.pop("atmosphere_profile", "earth_exponential"),
        initial_altitude_m=overrides.pop("initial_altitude_m", 120000.0),
        initial_velocity_m_s=overrides.pop("initial_velocity_m_s", 7600.0),
        initial_flight_path_angle_deg=overrides.pop(
            "initial_flight_path_angle_deg", -6.5
        ),
        min_altitude_m=overrides.pop("min_altitude_m", 15000.0),
        max_time_s=overrides.pop("max_time_s", 600.0),
        time_step_s=overrides.pop("time_step_s", 0.5),
    )
    comms = CommsConfig(
        bands=overrides.pop("bands", list(EXPECTED_BANDS)),
        blackout_attenuation_db=overrides.pop("blackout_attenuation_db", 20.0),
        link_margin_degraded_db=overrides.pop("link_margin_degraded_db", 6.0),
        max_blackout_duration_s=overrides.pop("max_blackout_duration_s", 180.0),
    )
    if overrides:
        raise TypeError(f"unexpected overrides: {overrides}")
    return MissionConfig(
        mission_name="test", vehicle=vehicle, entry=entry, comms=comms
    )


# --- threshold_duration_s ----------------------------------------------------


def test_threshold_duration_never_reaches() -> None:
    times = (0.0, 1.0, 2.0, 3.0)
    values = (1.0, 2.0, 3.0, 4.0)
    assert threshold_duration_s(times, values, 10.0) == 0.0


def test_threshold_duration_always_above() -> None:
    times = (0.0, 1.0, 2.0, 3.0)
    values = (10.0, 20.0, 30.0, 40.0)
    assert threshold_duration_s(times, values, 5.0) == 3.0


def test_threshold_duration_ramp_analytic() -> None:
    # values rise linearly 0 -> 10 over [0, 10]; threshold 5 crossed at t=5,
    # time above = 5 s
    times = (0.0, 10.0)
    values = (0.0, 10.0)
    assert threshold_duration_s(times, values, 5.0) == pytest.approx(5.0)


def test_threshold_duration_symmetric_triangle() -> None:
    # 0 -> 10 -> 0 over [0, 10]; threshold 5; above on [2.5, 7.5] = 5 s
    times = (0.0, 5.0, 10.0)
    values = (0.0, 10.0, 0.0)
    assert threshold_duration_s(times, values, 5.0) == pytest.approx(5.0)


def test_threshold_duration_single_point() -> None:
    assert threshold_duration_s((0.0,), (10.0,), 5.0) == 0.0


def test_threshold_duration_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        threshold_duration_s((0.0, 1.0), (10.0,), 5.0)


def test_threshold_duration_decreasing_times() -> None:
    with pytest.raises(ValueError):
        threshold_duration_s((0.0, 2.0, 1.0), (10.0, 20.0, 30.0), 5.0)


# --- threshold_window_bounds -------------------------------------------------


def test_threshold_window_bounds_below_everywhere() -> None:
    times = (0.0, 1.0, 2.0, 3.0)
    altitudes = (100.0, 90.0, 80.0, 70.0)
    values = (1.0, 2.0, 3.0, 4.0)
    assert threshold_window_bounds(times, altitudes, values, 10.0) == (
        None,
        None,
        None,
        None,
    )


def test_threshold_window_bounds_symmetric_pulse() -> None:
    # 0 -> 10 -> 0 over [0, 10]; threshold 5 -> entry t=2.5, exit t=7.5
    times = (0.0, 5.0, 10.0)
    altitudes = (100.0, 50.0, 0.0)
    values = (0.0, 10.0, 0.0)
    entry_t, entry_a, exit_t, exit_a = threshold_window_bounds(
        times, altitudes, values, 5.0
    )
    assert entry_t == pytest.approx(2.5)
    assert entry_a == pytest.approx(75.0)
    assert exit_t == pytest.approx(7.5)
    assert exit_a == pytest.approx(25.0)


def test_threshold_window_bounds_active_at_start() -> None:
    times = (0.0, 1.0, 2.0)
    altitudes = (100.0, 50.0, 0.0)
    values = (10.0, 5.0, 0.0)
    entry_t, entry_a, exit_t, exit_a = threshold_window_bounds(
        times, altitudes, values, 5.0
    )
    assert entry_t == 0.0
    assert entry_a == 100.0
    assert exit_t == pytest.approx(1.0)
    assert exit_a == pytest.approx(50.0)


def test_threshold_window_bounds_active_at_end() -> None:
    times = (0.0, 1.0, 2.0)
    altitudes = (100.0, 50.0, 0.0)
    values = (0.0, 5.0, 10.0)
    entry_t, entry_a, exit_t, exit_a = threshold_window_bounds(
        times, altitudes, values, 5.0
    )
    assert entry_t == pytest.approx(1.0)
    assert entry_a == pytest.approx(50.0)
    assert exit_t == 2.0
    assert exit_a == 0.0


def test_threshold_window_bounds_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        threshold_window_bounds((0.0, 1.0), (100.0,), (10.0, 20.0), 5.0)


def test_threshold_window_bounds_decreasing_times() -> None:
    with pytest.raises(ValueError):
        threshold_window_bounds((0.0, 2.0, 1.0), (100.0, 50.0, 0.0), (10.0, 20.0, 30.0), 5.0)


# --- assess_blackout ---------------------------------------------------------


def test_baseline_blackout_risk_heat_flux_exceeded() -> None:
    config = MissionConfig.from_yaml(CONFIG_PATH)
    assessment = assess_blackout(config)
    assert assessment.exceeds_heat_flux_limit is True
    assert assessment.comms_status == "BLACKOUT_RISK"

    uhf = assessment.window_for("uhf")
    s_band = assessment.window_for("s_band")
    ka_band = assessment.window_for("ka_band")
    assert uhf.is_blacked_out is True
    assert uhf.blackout_duration_s > 0.0
    assert uhf.entry_altitude_m is not None and uhf.exit_altitude_m is not None
    assert uhf.entry_altitude_m > uhf.exit_altitude_m
    assert s_band.is_blacked_out is True
    assert s_band.blackout_duration_s > 0.0
    assert ka_band.is_blacked_out is False
    assert assessment.has_continuous_link is True


def test_marginal_case() -> None:
    config = _make_config(
        max_allowable_heat_flux_w_m2=5.0e6,
        max_blackout_duration_s=300.0,
    )
    assessment = assess_blackout(config)
    assert assessment.exceeds_heat_flux_limit is False
    assert assessment.has_continuous_link is True
    assert assessment.any_band_exceeds_duration is False
    assert assessment.comms_status == "MARGINAL"


def test_clear_case() -> None:
    config = _make_config(
        bands=["ka_band"],
        max_allowable_heat_flux_w_m2=5.0e6,
    )
    assessment = assess_blackout(config)
    ka = assessment.window_for("ka_band")
    assert ka.is_blacked_out is False
    assert ka.is_degraded is False
    assert assessment.comms_status == "CLEAR"


def test_loss_of_all_links_blackout_risk() -> None:
    config = _make_config(
        bands=["uhf", "s_band"],
        max_allowable_heat_flux_w_m2=5.0e6,
        max_blackout_duration_s=300.0,
    )
    assessment = assess_blackout(config)
    assert assessment.has_continuous_link is False
    assert assessment.comms_status == "BLACKOUT_RISK"


def test_duration_limit_blackout_risk() -> None:
    config = _make_config(
        bands=["s_band", "ka_band"],
        max_allowable_heat_flux_w_m2=5.0e6,
        max_blackout_duration_s=1.0,
    )
    assessment = assess_blackout(config)
    assert assessment.any_band_exceeds_duration is True
    assert assessment.comms_status == "BLACKOUT_RISK"


def test_window_for_unknown_raises_keyerror() -> None:
    config = MissionConfig.from_yaml(CONFIG_PATH)
    assessment = assess_blackout(config)
    with pytest.raises(KeyError):
        assessment.window_for("not_a_band")


def test_mismatched_trajectory_plasma_lengths_raises() -> None:
    config = _make_config()
    trajectory = simulate_trajectory(config)
    short_plasma = PlasmaProfile(
        points=trajectory.points[:1],
        bands=tuple(config.comms.bands),
        peak_post_shock_temp_k=0.0,
        peak_electron_density_m3=0.0,
        peak_plasma_freq_hz=0.0,
        peak_plasma_altitude_m=0.0,
        peak_plasma_time_s=0.0,
        peak_attenuation_db=(),
    )
    with pytest.raises(ValueError):
        assess_blackout(config, trajectory=trajectory, plasma=short_plasma)


def test_assessment_heat_flux_margin_negative() -> None:
    config = MissionConfig.from_yaml(CONFIG_PATH)
    assessment = assess_blackout(config)
    assert assessment.heat_flux_margin_w_m2 < 0.0
    assert assessment.heat_flux_margin_w_m2 == (
        assessment.max_allowable_heat_flux_w_m2 - assessment.peak_heat_flux_w_m2
    )
