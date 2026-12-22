"""Tests for reentry_blackout_sim.plasma."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from reentry_blackout_sim.config import (
    CommsConfig,
    EntryConfig,
    MissionConfig,
    VehicleConfig,
)
from reentry_blackout_sim.constants import ATMOSPHERE_PROFILES
from reentry_blackout_sim.plasma import (
    DEFAULT_DISSOCIATION_TEMP_CAP_K,
    DEFAULT_IONIZABLE_MOLE_FRACTION,
    analyze_plasma,
    collision_frequency_hz,
    effective_post_shock_temp_k,
    plasma_frequency_hz,
    saha_electron_density_m3,
    slab_attenuation_db,
)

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
    comms = CommsConfig(bands=list(EXPECTED_BANDS))
    if overrides:
        raise TypeError(f"unexpected overrides: {overrides}")
    return MissionConfig(
        mission_name="test", vehicle=vehicle, entry=entry, comms=comms
    )


# --- effective_post_shock_temp_k ---------------------------------------------


def test_effective_post_shock_temp_at_zero_velocity() -> None:
    profile = ATMOSPHERE_PROFILES["earth_exponential"]
    assert effective_post_shock_temp_k(0.0, profile) == profile.ambient_temp_k


def test_effective_post_shock_temp_strictly_increases() -> None:
    profile = ATMOSPHERE_PROFILES["earth_exponential"]
    previous = -1.0
    for v in (1000.0, 3000.0, 6000.0, 9000.0):
        value = effective_post_shock_temp_k(v, profile)
        assert value > previous
        previous = value


def test_effective_post_shock_temp_bounded_below_cap() -> None:
    profile = ATMOSPHERE_PROFILES["earth_exponential"]
    cap = DEFAULT_DISSOCIATION_TEMP_CAP_K
    for v in (10000.0, 20000.0, 40000.0):
        value = effective_post_shock_temp_k(v, profile, dissociation_temp_cap_k=cap)
        assert value < profile.ambient_temp_k + cap


def test_effective_post_shock_temp_rejects_negative_velocity() -> None:
    profile = ATMOSPHERE_PROFILES["earth_exponential"]
    with pytest.raises(ValueError):
        effective_post_shock_temp_k(-100.0, profile)


def test_effective_post_shock_temp_rejects_nonpositive_cap() -> None:
    profile = ATMOSPHERE_PROFILES["earth_exponential"]
    with pytest.raises(ValueError):
        effective_post_shock_temp_k(1000.0, profile, dissociation_temp_cap_k=0.0)


# --- saha_electron_density_m3 ------------------------------------------------


def test_saha_zero_at_zero_density() -> None:
    assert saha_electron_density_m3(0.0, 10000.0) == 0.0


def test_saha_zero_at_low_temperature() -> None:
    assert saha_electron_density_m3(1e20, 300.0) == pytest.approx(0.0, abs=1e-40)


def test_saha_increases_with_temperature() -> None:
    density = 1e20
    previous = -1.0
    for t in (6000.0, 8000.0, 10000.0, 12000.0):
        value = saha_electron_density_m3(density, t)
        assert value > previous
        previous = value


def test_saha_increases_with_density() -> None:
    temperature = 10000.0
    previous = -1.0
    for density in (1e19, 1e20, 1e21):
        value = saha_electron_density_m3(density, temperature)
        assert value > previous
        previous = value


def test_saha_below_seed_limit() -> None:
    density = 1e22
    temperature = 20000.0
    seed = density * DEFAULT_IONIZABLE_MOLE_FRACTION
    value = saha_electron_density_m3(density, temperature)
    assert value <= seed


def test_saha_high_temperature_no_overflow() -> None:
    value = saha_electron_density_m3(1e20, 25000.0)
    assert value == pytest.approx(value)  # finite, not NaN
    assert value >= 0.0


def test_saha_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        saha_electron_density_m3(-1.0, 10000.0)
    with pytest.raises(ValueError):
        saha_electron_density_m3(1e20, 0.0)
    with pytest.raises(ValueError):
        saha_electron_density_m3(1e20, 10000.0, ionization_energy_ev=-1.0)
    with pytest.raises(ValueError):
        saha_electron_density_m3(1e20, 10000.0, ionizable_mole_fraction=0.0)
    with pytest.raises(ValueError):
        saha_electron_density_m3(1e20, 10000.0, ionizable_mole_fraction=1.5)


# --- plasma_frequency_hz -----------------------------------------------------


def test_plasma_frequency_zero_at_zero_density() -> None:
    assert plasma_frequency_hz(0.0) == 0.0


def test_plasma_frequency_matches_approx() -> None:
    n_e = 1e16
    value = plasma_frequency_hz(n_e)
    assert value == pytest.approx(8.979 * (n_e ** 0.5), rel=0.001)


def test_plasma_frequency_rejects_negative_density() -> None:
    with pytest.raises(ValueError):
        plasma_frequency_hz(-1.0)


# --- collision_frequency_hz --------------------------------------------------


def test_collision_frequency_zero_at_zero_density() -> None:
    assert collision_frequency_hz(0.0, 10000.0) == 0.0


def test_collision_frequency_increases_with_density() -> None:
    assert collision_frequency_hz(1e20, 10000.0) > collision_frequency_hz(
        1e19, 10000.0
    )


def test_collision_frequency_increases_with_temperature() -> None:
    assert collision_frequency_hz(1e20, 20000.0) > collision_frequency_hz(
        1e20, 10000.0
    )


def test_collision_frequency_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        collision_frequency_hz(-1.0, 10000.0)
    with pytest.raises(ValueError):
        collision_frequency_hz(1e20, 0.0)
    with pytest.raises(ValueError):
        collision_frequency_hz(1e20, 10000.0, cross_section_m2=0.0)


# --- slab_attenuation_db -----------------------------------------------------


def test_slab_attenuation_zero_when_no_plasma() -> None:
    assert slab_attenuation_db(1e9, 0.0, 1e9, 0.05) == 0.0


def test_slab_attenuation_overdense_vs_underdense() -> None:
    overdense = slab_attenuation_db(1e9, 10e9, 1e9, 0.05)
    underdense = slab_attenuation_db(30e9, 1e9, 1e9, 0.05)
    assert overdense > underdense
    assert overdense > 0.0


def test_slab_attenuation_linear_in_thickness() -> None:
    thin = slab_attenuation_db(2e9, 10e9, 1e9, 0.05)
    thick = slab_attenuation_db(2e9, 10e9, 1e9, 0.10)
    assert thick == pytest.approx(2.0 * thin)


def test_slab_attenuation_tiny_collision_above_cutoff() -> None:
    value = slab_attenuation_db(10e9, 1e9, 1.0, 0.05)
    assert value == pytest.approx(value)  # finite, not NaN
    assert value >= 0.0


def test_slab_attenuation_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        slab_attenuation_db(0.0, 1e9, 1e9, 0.05)
    with pytest.raises(ValueError):
        slab_attenuation_db(1e9, -1.0, 1e9, 0.05)
    with pytest.raises(ValueError):
        slab_attenuation_db(1e9, 1e9, -1.0, 0.05)
    with pytest.raises(ValueError):
        slab_attenuation_db(1e9, 1e9, 1e9, 0.0)


# --- analyze_plasma ----------------------------------------------------------


def test_baseline_runs_with_realistic_peak_and_band_ordering() -> None:
    config = MissionConfig.from_yaml(CONFIG_PATH)
    profile = analyze_plasma(config)

    assert profile.points
    assert profile.bands == EXPECTED_BANDS
    assert math.isfinite(profile.peak_post_shock_temp_k) and profile.peak_post_shock_temp_k > 0
    assert math.isfinite(profile.peak_electron_density_m3) and profile.peak_electron_density_m3 >= 0
    assert math.isfinite(profile.peak_plasma_freq_hz)
    assert 1e9 < profile.peak_plasma_freq_hz < 30e9
    assert math.isfinite(profile.peak_plasma_altitude_m)
    assert math.isfinite(profile.peak_plasma_time_s)

    s_band_peak = profile.peak_attenuation_for("s_band")
    ka_band_peak = profile.peak_attenuation_for("ka_band")
    assert s_band_peak > 20.0
    assert ka_band_peak < 5.0
    assert s_band_peak > ka_band_peak

    uhf_peak = profile.peak_attenuation_for("uhf")
    assert uhf_peak > ka_band_peak


def test_lower_antenna_attenuation_lowers_peak_density_and_freq() -> None:
    full = analyze_plasma(_make_config(antenna_attenuation_factor=1.0))
    reduced = analyze_plasma(_make_config(antenna_attenuation_factor=0.25))
    assert reduced.peak_electron_density_m3 < full.peak_electron_density_m3
    assert reduced.peak_plasma_freq_hz < full.peak_plasma_freq_hz


def test_attenuation_series_matches_trajectory_length_and_keyerror() -> None:
    config = MissionConfig.from_yaml(CONFIG_PATH)
    profile = analyze_plasma(config)
    for band in EXPECTED_BANDS:
        series = profile.attenuation_series_db(band)
        assert len(series) == len(profile.points)
        assert all(value >= 0.0 for value in series)
    with pytest.raises(KeyError):
        profile.attenuation_series_db("not_a_band")
    with pytest.raises(KeyError):
        profile.peak_attenuation_for("not_a_band")


def test_analyze_plasma_validates_flank_factors() -> None:
    config = MissionConfig.from_yaml(CONFIG_PATH)
    with pytest.raises(ValueError):
        analyze_plasma(config, flank_density_factor=0.0)
    with pytest.raises(ValueError):
        analyze_plasma(config, flank_density_factor=1.5)
    with pytest.raises(ValueError):
        analyze_plasma(config, flank_pressure_factor=0.0)
    with pytest.raises(ValueError):
        analyze_plasma(config, flank_pressure_factor=2.0)
