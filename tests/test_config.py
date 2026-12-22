"""Tests for reentry_blackout_sim.config and shared constants tables."""

from __future__ import annotations

import copy
import itertools
from pathlib import Path

import pytest
from pydantic import ValidationError

from reentry_blackout_sim.config import MissionConfig
from reentry_blackout_sim.constants import ATMOSPHERE_PROFILES, RF_BANDS

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "default_leo_capsule.yaml"

EXPECTED_PROFILES = {"earth_exponential", "mars_exponential", "venus_exponential"}
EXPECTED_BANDS = ["vhf", "uhf", "l_band", "s_band", "x_band", "ka_band"]


def _mission(overrides: dict | None = None) -> dict:
    base = {
        "mission_name": "test mission",
        "vehicle": {},
        "entry": {"atmosphere_profile": "earth_exponential"},
        "comms": {"bands": ["uhf", "s_band"]},
    }
    if overrides is None:
        return base
    result = copy.deepcopy(base)
    result.update(overrides)
    return result


def test_default_leo_capsule_loads() -> None:
    mission = MissionConfig.from_yaml(CONFIG_PATH)
    assert mission.mission_name == "LEO Blunt Capsule Ballistic Re-Entry Baseline"
    assert mission.vehicle.mass_kg == 5000.0
    assert mission.vehicle.reference_area_m2 == 12.5
    assert mission.vehicle.max_allowable_heat_flux_w_m2 == 1500000.0
    assert mission.entry.atmosphere_profile == "earth_exponential"
    assert mission.entry.initial_altitude_m == 120000.0
    assert mission.entry.initial_flight_path_angle_deg == -6.5
    assert mission.comms.bands == ["uhf", "s_band", "x_band", "ka_band"]
    assert mission.comms.blackout_attenuation_db == 20.0


def test_atmosphere_profiles_and_rf_bands() -> None:
    assert set(ATMOSPHERE_PROFILES) == EXPECTED_PROFILES
    for profile in ATMOSPHERE_PROFILES.values():
        assert profile.surface_gravity_m_s2 > 0
        assert profile.planet_radius_m > 0
        assert profile.sea_level_density_kg_m3 > 0
        assert profile.scale_height_m > 0
        assert profile.sutton_graves_k > 0
        assert profile.gas_gamma > 1.0
        assert profile.gas_molar_mass_kg_mol > 0
        assert profile.entry_interface_altitude_m > 0
        assert profile.ambient_temp_k > 0

    assert list(RF_BANDS) == EXPECTED_BANDS
    frequencies = [band.nominal_freq_hz for band in RF_BANDS.values()]
    assert all(freq > 0 for freq in frequencies)
    assert all(later > earlier for earlier, later in itertools.pairwise(frequencies))


def test_negative_mass_rejected() -> None:
    with pytest.raises(ValidationError):
        MissionConfig(**_mission({"vehicle": {"mass_kg": -1.0}}))


def test_initial_altitude_not_above_min_altitude_rejected() -> None:
    with pytest.raises(ValidationError):
        MissionConfig(
            **_mission(
                {
                    "entry": {
                        "atmosphere_profile": "earth_exponential",
                        "initial_altitude_m": 10000.0,
                        "min_altitude_m": 15000.0,
                    }
                }
            )
        )


def test_positive_flight_path_angle_rejected() -> None:
    with pytest.raises(ValidationError):
        MissionConfig(
            **_mission(
                {
                    "entry": {
                        "atmosphere_profile": "earth_exponential",
                        "initial_flight_path_angle_deg": 5.0,
                    }
                }
            )
        )


def test_unknown_atmosphere_profile_rejected() -> None:
    with pytest.raises(ValidationError):
        MissionConfig(**_mission({"entry": {"atmosphere_profile": "not_a_profile"}}))


def test_unknown_or_duplicate_band_rejected() -> None:
    with pytest.raises(ValidationError):
        MissionConfig(**_mission({"comms": {"bands": ["uhf", "not_a_band"]}}))
    with pytest.raises(ValidationError):
        MissionConfig(**_mission({"comms": {"bands": ["uhf", "uhf"]}}))


def test_blackout_attenuation_not_above_margin_rejected() -> None:
    with pytest.raises(ValidationError):
        MissionConfig(
            **_mission(
                {
                    "comms": {
                        "bands": ["uhf"],
                        "blackout_attenuation_db": 5.0,
                        "link_margin_degraded_db": 6.0,
                    }
                }
            )
        )


def test_extra_unknown_key_rejected() -> None:
    with pytest.raises(ValidationError):
        MissionConfig(**_mission({"extra_unknown_key": 1}))
