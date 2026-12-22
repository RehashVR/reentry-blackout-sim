"""Tests for reentry_blackout_sim.trajectory."""

from __future__ import annotations

import itertools
import math

import pytest

from reentry_blackout_sim.config import (
    CommsConfig,
    EntryConfig,
    MissionConfig,
    VehicleConfig,
)
from reentry_blackout_sim.constants import ATMOSPHERE_PROFILES
from reentry_blackout_sim.trajectory import (
    exponential_density_kg_m3,
    gravity_at_altitude_m_s2,
    simulate_trajectory,
    sutton_graves_heat_flux_w_m2,
)


def _make_config(**overrides):
    vehicle = VehicleConfig(
        mass_kg=overrides.pop("mass_kg", 5000.0),
        reference_area_m2=overrides.pop("reference_area_m2", 12.5),
        drag_coeff_cd=overrides.pop("drag_coeff_cd", 1.3),
        lift_to_drag=overrides.pop("lift_to_drag", 0.0),
        nose_radius_m=overrides.pop("nose_radius_m", 1.2),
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
    comms = CommsConfig(bands=["uhf"])
    if overrides:
        raise TypeError(f"unexpected overrides: {overrides}")
    return MissionConfig(
        mission_name="test", vehicle=vehicle, entry=entry, comms=comms
    )


# --- exponential_density_kg_m3 ---------------------------------------------


def test_exponential_density_at_surface() -> None:
    profile = ATMOSPHERE_PROFILES["earth_exponential"]
    assert exponential_density_kg_m3(0.0, profile) == profile.sea_level_density_kg_m3


def test_exponential_density_matches_formula() -> None:
    profile = ATMOSPHERE_PROFILES["mars_exponential"]
    for h in (0.0, 5000.0, 20000.0):
        expected = profile.sea_level_density_kg_m3 * math.exp(
            -h / profile.scale_height_m
        )
        assert exponential_density_kg_m3(h, profile) == pytest.approx(expected)


def test_exponential_density_strictly_decreases() -> None:
    profile = ATMOSPHERE_PROFILES["venus_exponential"]
    previous = math.inf
    for h in (0.0, 10000.0, 30000.0, 60000.0):
        value = exponential_density_kg_m3(h, profile)
        assert value < previous
        previous = value


def test_exponential_density_rejects_negative_altitude() -> None:
    profile = ATMOSPHERE_PROFILES["earth_exponential"]
    with pytest.raises(ValueError):
        exponential_density_kg_m3(-1.0, profile)


# --- gravity_at_altitude_m_s2 ----------------------------------------------


def test_gravity_at_surface() -> None:
    profile = ATMOSPHERE_PROFILES["earth_exponential"]
    assert gravity_at_altitude_m_s2(0.0, profile) == profile.surface_gravity_m_s2


def test_gravity_strictly_decreases() -> None:
    profile = ATMOSPHERE_PROFILES["mars_exponential"]
    previous = math.inf
    for h in (0.0, 20000.0, 60000.0, 150000.0):
        value = gravity_at_altitude_m_s2(h, profile)
        assert value < previous
        previous = value


def test_gravity_rejects_negative_altitude() -> None:
    profile = ATMOSPHERE_PROFILES["earth_exponential"]
    with pytest.raises(ValueError):
        gravity_at_altitude_m_s2(-1.0, profile)


# --- sutton_graves_heat_flux_w_m2 ------------------------------------------


def test_sutton_graves_zero_at_zero_density_or_velocity() -> None:
    assert sutton_graves_heat_flux_w_m2(0.0, 7000.0, 1.2, 1.7415e-4) == 0.0
    assert sutton_graves_heat_flux_w_m2(1.225, 0.0, 1.2, 1.7415e-4) == 0.0


def test_sutton_graves_scales_as_v_cubed() -> None:
    base = sutton_graves_heat_flux_w_m2(1.225, 7000.0, 1.2, 1.7415e-4)
    tripled = sutton_graves_heat_flux_w_m2(1.225, 21000.0, 1.2, 1.7415e-4)
    assert tripled == pytest.approx(27.0 * base)


def test_sutton_graves_scales_as_inverse_sqrt_nose_radius() -> None:
    base = sutton_graves_heat_flux_w_m2(1.225, 7000.0, 1.2, 1.7415e-4)
    larger_nose = sutton_graves_heat_flux_w_m2(1.225, 7000.0, 4.8, 1.7415e-4)
    assert larger_nose == pytest.approx(base / math.sqrt(4.0))


def test_sutton_graves_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        sutton_graves_heat_flux_w_m2(-1.0, 7000.0, 1.2, 1.7415e-4)
    with pytest.raises(ValueError):
        sutton_graves_heat_flux_w_m2(1.225, -7000.0, 1.2, 1.7415e-4)
    with pytest.raises(ValueError):
        sutton_graves_heat_flux_w_m2(1.225, 7000.0, 0.0, 1.7415e-4)
    with pytest.raises(ValueError):
        sutton_graves_heat_flux_w_m2(1.225, 7000.0, 1.2, -1.0)


# --- simulate_trajectory ----------------------------------------------------


def test_baseline_terminates_min_altitude_with_finite_positive_metrics() -> None:
    result = simulate_trajectory(_make_config())
    assert result.terminated_reason == "min_altitude"
    assert result.points
    times = [p.time_s for p in result.points]
    downranges = [p.downrange_m for p in result.points]
    assert all(b >= a for a, b in itertools.pairwise(times))
    assert all(b >= a for a, b in itertools.pairwise(downranges))
    assert math.isfinite(result.peak_heat_flux_w_m2) and result.peak_heat_flux_w_m2 > 0
    assert math.isfinite(result.total_heat_load_j_m2) and result.total_heat_load_j_m2 > 0
    assert math.isfinite(result.peak_dynamic_pressure_pa) and result.peak_dynamic_pressure_pa > 0
    assert math.isfinite(result.peak_deceleration_g) and result.peak_deceleration_g > 0
    assert result.final_altitude_m <= _make_config().entry.min_altitude_m


def test_higher_velocity_increases_peak_heat_and_deceleration() -> None:
    low = simulate_trajectory(_make_config(initial_velocity_m_s=7000.0))
    high = simulate_trajectory(_make_config(initial_velocity_m_s=8200.0))
    assert high.peak_heat_flux_w_m2 > low.peak_heat_flux_w_m2
    assert high.peak_deceleration_g > low.peak_deceleration_g


def test_steeper_angle_increases_peak_heat_and_deceleration() -> None:
    shallow = simulate_trajectory(
        _make_config(initial_flight_path_angle_deg=-6.5)
    )
    steep = simulate_trajectory(
        _make_config(initial_flight_path_angle_deg=-12.0)
    )
    assert steep.peak_deceleration_g > shallow.peak_deceleration_g
    assert steep.peak_heat_flux_w_m2 > shallow.peak_heat_flux_w_m2


def test_larger_nose_radius_decreases_peak_heat() -> None:
    small = simulate_trajectory(_make_config(nose_radius_m=0.6))
    large = simulate_trajectory(_make_config(nose_radius_m=2.4))
    assert large.peak_heat_flux_w_m2 < small.peak_heat_flux_w_m2


def test_positive_lift_lowers_peak_deceleration_and_extends_downrange() -> None:
    ballistic = simulate_trajectory(_make_config(lift_to_drag=0.0))
    lifting = simulate_trajectory(_make_config(lift_to_drag=0.3))
    assert lifting.peak_deceleration_g < ballistic.peak_deceleration_g
    assert lifting.total_downrange_m > ballistic.total_downrange_m


def test_mars_profile_runs_cleanly() -> None:
    result = simulate_trajectory(_make_config(atmosphere_profile="mars_exponential"))
    assert result.points
    assert math.isfinite(result.peak_heat_flux_w_m2) and result.peak_heat_flux_w_m2 > 0
    assert math.isfinite(result.total_heat_load_j_m2) and result.total_heat_load_j_m2 > 0
    assert math.isfinite(result.peak_deceleration_g) and result.peak_deceleration_g > 0
    assert math.isfinite(result.peak_dynamic_pressure_pa) and result.peak_dynamic_pressure_pa > 0
    assert math.isfinite(result.flight_duration_s)
    assert all(math.isfinite(p.time_s) for p in result.points)
    assert all(math.isfinite(p.altitude_m) for p in result.points)
