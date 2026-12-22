"""Mission, vehicle, entry, and communications configuration.

All models use Pydantic v2 with :data:`pydantic.ConfigDict(extra="forbid")`,
so any unknown key raises :class:`pydantic.ValidationError`.  Quantities carry
SI units: mass kg, area m^2, length m, speed m/s, angle deg, time s, heat
flux W/m^2, attenuation and margin dB, frequency Hz.  Shared constants and
screening tables live in :mod:`reentry_blackout_sim.constants`.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .constants import ATMOSPHERE_PROFILES, RF_BANDS


class VehicleConfig(BaseModel):
    """Physical and aerodynamic properties of the re-entry vehicle.

    Units: mass kg, area m^2, nose radius m, plasma-layer thickness m,
    heat flux W/m^2.  ``antenna_attenuation_factor`` is a unitless 0-1 scale
    factor applied to the link budget.
    """

    model_config = ConfigDict(extra="forbid")

    mass_kg: float = Field(default=5000.0, gt=0)
    reference_area_m2: float = Field(default=12.5, gt=0)
    drag_coeff_cd: float = Field(default=1.3, gt=0)
    lift_to_drag: float = Field(default=0.0, ge=-2.0, le=2.0)
    nose_radius_m: float = Field(default=1.2, gt=0)
    plasma_layer_thickness_m: float = Field(default=0.08, gt=0)
    antenna_attenuation_factor: float = Field(default=1.0, gt=0, le=1.0)
    max_allowable_heat_flux_w_m2: float = Field(default=1.5e6, gt=0)


class EntryConfig(BaseModel):
    """Trajectory entry conditions for a single-planet atmosphere.

    Units: altitude m, velocity m/s, flight-path angle deg, time s.
    """

    model_config = ConfigDict(extra="forbid")

    atmosphere_profile: str
    initial_altitude_m: float = Field(default=120_000.0, gt=0)
    initial_velocity_m_s: float = Field(default=7600.0, gt=0)
    initial_flight_path_angle_deg: float = Field(default=-6.5, gt=-90.0, lt=0.0)
    min_altitude_m: float = Field(default=15_000.0, ge=0.0)
    max_time_s: float = Field(default=600.0, gt=0)
    time_step_s: float = Field(default=0.5, gt=0, le=5.0)

    @field_validator("atmosphere_profile")
    @classmethod
    def _validate_atmosphere_profile(cls, value: str) -> str:
        if value not in ATMOSPHERE_PROFILES:
            raise ValueError(
                f"unknown atmosphere_profile: {value!r}; expected one of "
                f"{sorted(ATMOSPHERE_PROFILES)}"
            )
        return value

    @model_validator(mode="after")
    def _check_altitude_order(self) -> EntryConfig:
        if self.initial_altitude_m <= self.min_altitude_m:
            raise ValueError(
                "initial_altitude_m "
                f"({self.initial_altitude_m} m) must be > min_altitude_m "
                f"({self.min_altitude_m} m)"
            )
        return self


class CommsConfig(BaseModel):
    """RF communications link and blackout settings.

    Units: attenuation and margin dB, duration s.  ``bands`` is a non-empty
    list of band keys present in :data:`reentry_blackout_sim.constants.RF_BANDS`.
    """

    model_config = ConfigDict(extra="forbid")

    bands: list[str]
    blackout_attenuation_db: float = Field(default=20.0, gt=0)
    link_margin_degraded_db: float = Field(default=6.0, gt=0)
    max_blackout_duration_s: float = Field(default=180.0, ge=0)

    @field_validator("bands")
    @classmethod
    def _validate_bands(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("comms.bands must be a non-empty list")
        if len(value) != len(set(value)):
            raise ValueError(f"comms.bands contains duplicates: {value}")
        unknown = [band for band in value if band not in RF_BANDS]
        if unknown:
            raise ValueError(
                f"unknown RF bands: {unknown}; expected subset of {sorted(RF_BANDS)}"
            )
        return value

    @model_validator(mode="after")
    def _check_blackout_margin(self) -> CommsConfig:
        if self.blackout_attenuation_db <= self.link_margin_degraded_db:
            raise ValueError(
                "blackout_attenuation_db "
                f"({self.blackout_attenuation_db} dB) must be > "
                f"link_margin_degraded_db ({self.link_margin_degraded_db} dB)"
            )
        return self


class MissionConfig(BaseModel):
    """Complete mission configuration: vehicle, entry trajectory, comms link."""

    model_config = ConfigDict(extra="forbid")

    mission_name: str
    vehicle: VehicleConfig
    entry: EntryConfig
    comms: CommsConfig

    @classmethod
    def from_yaml(cls, path: str | Path) -> MissionConfig:
        """Load a mission configuration from a YAML file."""
        with open(path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        if not isinstance(data, dict):
            raise TypeError(
                f"{path}: YAML top-level must be a mapping, got {type(data).__name__}"
            )
        return cls(**data)
