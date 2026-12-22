"""Physical constants and screening tables for reentry-blackout-sim.

Units are documented with each quantity: mass kg, length m, speed m/s,
acceleration m/s^2, frequency Hz, temperature K, energy J, heat flux W/m^2,
density kg/m^3, molar mass kg/mol.

The atmosphere profiles are isothermal exponential screening defaults, not
flight-certified atmospheres (not US76 / NRLMSISE-00 / Mars-GRAM).
"""

from __future__ import annotations

from dataclasses import dataclass

# --- Physical constants -----------------------------------------------------

ELECTRON_CHARGE_C = 1.602176634e-19
"""Elementary charge, C."""

ELECTRON_MASS_KG = 9.1093837015e-31
"""Electron rest mass, kg."""

VACUUM_PERMITTIVITY_F_M = 8.8541878128e-12
"""Vacuum permittivity (electric constant), F/m."""

BOLTZMANN_CONSTANT_J_K = 1.380649e-23
"""Boltzmann constant, J/K."""

SPEED_OF_LIGHT_M_S = 2.99792458e8
"""Speed of light in vacuum, m/s."""

STANDARD_GRAVITY_M_S2 = 9.80665
"""Standard gravity, m/s^2."""

UNIVERSAL_GAS_CONSTANT = 8.314462618
"""Universal (molar) gas constant, J/(mol*K)."""


# --- RF bands --------------------------------------------------------------


@dataclass(frozen=True)
class RfBand:
    """A nominal radio-frequency screening band.

    Parameters
    ----------
    name:
        Band key used elsewhere in the package (for example ``"uhf"``).
    nominal_freq_hz:
        Nominal screening centre frequency, Hz.  Must be strictly positive.
    description:
        Human-readable description of the band's typical role.
    """

    name: str
    nominal_freq_hz: float
    description: str

    def __post_init__(self) -> None:
        if not self.nominal_freq_hz > 0:
            raise ValueError(
                f"{self.name}: nominal_freq_hz must be > 0 (got "
                f"{self.nominal_freq_hz} Hz)"
            )


RF_BANDS: dict[str, RfBand] = {
    "vhf": RfBand(
        name="vhf",
        nominal_freq_hz=0.26e9,
        description="Legacy VHF capsule voice/telemetry screening band",
    ),
    "uhf": RfBand(
        name="uhf",
        nominal_freq_hz=0.40e9,
        description="UHF proximity/beacon link",
    ),
    "l_band": RfBand(
        name="l_band",
        nominal_freq_hz=1.575e9,
        description="GNSS L1 navigation band",
    ),
    "s_band": RfBand(
        name="s_band",
        nominal_freq_hz=2.25e9,
        description="Space operations S-band downlink",
    ),
    "x_band": RfBand(
        name="x_band",
        nominal_freq_hz=8.40e9,
        description="DSN / deep-space X-band downlink",
    ),
    "ka_band": RfBand(
        name="ka_band",
        nominal_freq_hz=32.0e9,
        description="High-rate Ka-band downlink",
    ),
}
"""Standard nominal screening frequencies, Hz, in strictly increasing band order."""


# --- Atmosphere profiles ----------------------------------------------------


@dataclass(frozen=True)
class AtmosphereProfile:
    """Isothermal exponential atmosphere screening profile.

    Parameters
    ----------
    name:
        Profile key used elsewhere in the package.
    description:
        Human-readable description.
    surface_gravity_m_s2:
        Surface gravity, m/s^2.  Strictly positive.
    planet_radius_m:
        Planet radius, m.  Strictly positive.
    sea_level_density_kg_m3:
        Sea-level (surface) density, kg/m^3.  Strictly positive.
    scale_height_m:
        Exponential density scale height, m.  Strictly positive.
    sutton_graves_k:
        Sutton-Graves heat-flux coefficient, kg^1/2/m, used in
        ``q_dot = k * sqrt(rho / R_n) * V^3`` (W/m^2).  Strictly positive.
    gas_gamma:
        Dimensionless effective ratio of specific heats.  Must be > 1.0.
    gas_molar_mass_kg_mol:
        Mean gas molar mass, kg/mol.  Strictly positive.
    entry_interface_altitude_m:
        Entry interface altitude, m.  Strictly positive.
    ambient_temp_k:
        Isothermal screening temperature, K.  Strictly positive.

    Notes
    -----
    These are literature-order isothermal exponential screening defaults,
    not flight-certified atmospheres (not US76 / NRLMSISE-00 / Mars-GRAM).
    """

    name: str
    description: str
    surface_gravity_m_s2: float
    planet_radius_m: float
    sea_level_density_kg_m3: float
    scale_height_m: float
    sutton_graves_k: float
    gas_gamma: float
    gas_molar_mass_kg_mol: float
    entry_interface_altitude_m: float
    ambient_temp_k: float

    def __post_init__(self) -> None:
        positive_fields = (
            ("surface_gravity_m_s2", self.surface_gravity_m_s2),
            ("planet_radius_m", self.planet_radius_m),
            ("sea_level_density_kg_m3", self.sea_level_density_kg_m3),
            ("scale_height_m", self.scale_height_m),
            ("sutton_graves_k", self.sutton_graves_k),
            ("gas_gamma", self.gas_gamma),
            ("gas_molar_mass_kg_mol", self.gas_molar_mass_kg_mol),
            ("entry_interface_altitude_m", self.entry_interface_altitude_m),
            ("ambient_temp_k", self.ambient_temp_k),
        )
        for field_name, value in positive_fields:
            if not value > 0:
                raise ValueError(
                    f"{self.name}: {field_name} must be > 0 (got {value})"
                )
        if not self.gas_gamma > 1.0:
            raise ValueError(
                f"{self.name}: gas_gamma must be > 1.0 (got {self.gas_gamma})"
            )


ATMOSPHERE_PROFILES: dict[str, AtmosphereProfile] = {
    "earth_exponential": AtmosphereProfile(
        name="earth_exponential",
        description="Earth isothermal exponential screening atmosphere",
        surface_gravity_m_s2=9.80665,
        planet_radius_m=6_371_000.0,
        sea_level_density_kg_m3=1.225,
        scale_height_m=7200.0,
        sutton_graves_k=1.7415e-4,
        gas_gamma=1.40,
        gas_molar_mass_kg_mol=0.028964,
        entry_interface_altitude_m=120_000.0,
        ambient_temp_k=250.0,
    ),
    "mars_exponential": AtmosphereProfile(
        name="mars_exponential",
        description="Mars isothermal exponential screening atmosphere",
        surface_gravity_m_s2=3.72076,
        planet_radius_m=3_389_500.0,
        sea_level_density_kg_m3=0.020,
        scale_height_m=11_100.0,
        sutton_graves_k=1.9027e-4,
        gas_gamma=1.29,
        gas_molar_mass_kg_mol=0.04334,
        entry_interface_altitude_m=125_000.0,
        ambient_temp_k=210.0,
    ),
    "venus_exponential": AtmosphereProfile(
        name="venus_exponential",
        description="Venus isothermal exponential screening atmosphere",
        surface_gravity_m_s2=8.87,
        planet_radius_m=6_051_800.0,
        sea_level_density_kg_m3=65.0,
        scale_height_m=15_900.0,
        sutton_graves_k=1.896e-4,
        gas_gamma=1.29,
        gas_molar_mass_kg_mol=0.04345,
        entry_interface_altitude_m=200_000.0,
        ambient_temp_k=240.0,
    ),
}
"""Literature-order isothermal exponential screening defaults (not flight-certified)."""
