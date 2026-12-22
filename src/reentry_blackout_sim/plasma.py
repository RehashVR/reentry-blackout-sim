"""Post-shock plasma sheath and collisional cold-plasma RF attenuation screening.

This module computes a fast equilibrium, Saha-inspired plasma screening model
along a :mod:`reentry_blackout_sim.trajectory` entry path:

* dissociation-softened effective post-shock temperature (single effective
  ionization energy for dissociated air)
* Saha equilibrium electron density behind the shock
* electron plasma frequency and electron-neutral collision frequency
* collisional cold-plasma slab attenuation per RF band

Model assumptions (screening-level, not flight-certified):

* a frozen-shock, equilibrium Saha ionization estimate with one effective
  ionization energy (NO) and fixed ionizable mole fraction
* a plane-parallel cold-plasma slab of fixed thickness normal to the wave
* nose-to-antenna electron-density and neutral-density expansion factors
* no finite-rate chemistry (no 7-/11-species CFD), no radiative heating or
  ablation coupling, no ray-tracing or 3-D antenna pattern effects

All quantities use SI units: temperature K, pressure Pa, density m^-3,
frequency Hz, collision frequency s^-1, attenuation dB, thickness m.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import MissionConfig
from .constants import (
    ATMOSPHERE_PROFILES,
    BOLTZMANN_CONSTANT_J_K,
    ELECTRON_CHARGE_C,
    ELECTRON_MASS_KG,
    RF_BANDS,
    SPEED_OF_LIGHT_M_S,
    UNIVERSAL_GAS_CONSTANT,
    VACUUM_PERMITTIVITY_F_M,
    AtmosphereProfile,
)
from .trajectory import TrajectoryResult, simulate_trajectory

# --- Screening constants -----------------------------------------------------

PLANCK_CONSTANT_J_S = 6.62607015e-34
"""Planck constant, J*s."""

DB_PER_NEPER = 20.0 / math.log(10.0)
"""Decibel-per-neper conversion for field (amplitude) attenuation, ~8.6859 dB/Np."""

DEFAULT_IONIZATION_ENERGY_EV = 9.26
"""Effective NO ionization energy used in dissociated-air screening, eV."""

DEFAULT_IONIZABLE_MOLE_FRACTION = 0.02
"""Representative ionizable species fraction behind the shock (unitless)."""

DEFAULT_DISSOCIATION_TEMP_CAP_K = 7500.0
"""Dissociation enthalpy-sink softening scale, K."""

DEFAULT_FLANK_DENSITY_FACTOR = 1.0e-3
"""Nose-to-antenna electron-density expansion factor (unitless)."""

DEFAULT_FLANK_PRESSURE_FACTOR = 0.1
"""Nose-to-antenna neutral density factor for collision frequency (unitless)."""

DEFAULT_COLLISION_CROSS_SECTION_M2 = 1.0e-19
"""Effective electron-neutral momentum-transfer cross section, m^2."""


# --- Dataclasses -------------------------------------------------------------


@dataclass(frozen=True)
class PlasmaPoint:
    """A single plasma screening point along the trajectory."""

    time_s: float
    """Elapsed time since entry interface, s."""

    altitude_m: float
    """Altitude above the surface, m."""

    velocity_m_s: float
    """Speed, m/s."""

    post_shock_temp_k: float
    """Dissociation-softened effective post-shock temperature, K."""

    post_shock_pressure_pa: float
    """Normal-shock static pressure screening estimate, Pa."""

    neutral_number_density_m3: float
    """Shock-layer neutral density ``p_s / (k_B * T_eff)``, m^-3."""

    stagnation_electron_density_m3: float
    """Saha-inspired stagnation electron density, m^-3."""

    antenna_electron_density_m3: float
    """Expanded/scaled electron density at the antenna, m^-3."""

    plasma_freq_hz: float
    """Critical plasma frequency at the antenna, Hz."""

    collision_freq_hz: float
    """Electron-neutral collision frequency ``nu_en``, s^-1, at the antenna."""

    band_attenuation_db: tuple[tuple[str, float], ...]
    """Per-band attenuation ``(band_key, dB)``, matching ``config.comms.bands``
    order.  ``dict(point.band_attenuation_db)`` gives a mapping when needed."""


@dataclass(frozen=True)
class PlasmaProfile:
    """Aggregated plasma screening results along the trajectory."""

    points: tuple[PlasmaPoint, ...]
    """Recorded plasma points, in time order."""

    bands: tuple[str, ...]
    """RF band keys, matching ``config.comms.bands`` order."""

    peak_post_shock_temp_k: float
    """Peak dissociation-softened post-shock temperature, K."""

    peak_electron_density_m3: float
    """Peak antenna electron density, m^-3."""

    peak_plasma_freq_hz: float
    """Peak antenna plasma frequency, Hz."""

    peak_plasma_altitude_m: float
    """Altitude at peak plasma frequency, m."""

    peak_plasma_time_s: float
    """Time at peak plasma frequency, s."""

    peak_attenuation_db: tuple[tuple[str, float], ...]
    """Peak per-band attenuation ``(band_key, dB)`` over the trajectory."""

    def attenuation_series_db(self, band: str) -> tuple[float, ...]:
        """Return the per-point attenuation series (dB) for ``band``.

        Raises ``KeyError`` if ``band`` is not in :attr:`bands`.
        """
        if band not in self.bands:
            raise KeyError(
                f"band {band!r} not in configured bands: {list(self.bands)}"
            )
        return tuple(
            next(db for key, db in point.band_attenuation_db if key == band)
            for point in self.points
        )

    def peak_attenuation_for(self, band: str) -> float:
        """Return the peak attenuation (dB) for ``band`` over the trajectory.

        Raises ``KeyError`` if ``band`` is not in :attr:`bands`.
        """
        if band not in self.bands:
            raise KeyError(
                f"band {band!r} not in configured bands: {list(self.bands)}"
            )
        return max(db for key, db in self.peak_attenuation_db if key == band)


# --- Helpers -----------------------------------------------------------------


def effective_post_shock_temp_k(
    velocity_m_s: float,
    profile: AtmosphereProfile,
    dissociation_temp_cap_k: float = DEFAULT_DISSOCIATION_TEMP_CAP_K,
) -> float:
    """Dissociation-softened effective post-shock temperature, K.

    ``ambient_temp + delta_t_ideal / (1 + delta_t_ideal / cap)`` where
    ``delta_t_ideal = v^2 / (2 * c_p)`` and ``c_p = gamma/(gamma-1) * R_spec``.

    Validates ``velocity_m_s >= 0`` and ``dissociation_temp_cap_k > 0``.
    """
    if velocity_m_s < 0.0:
        raise ValueError(
            f"velocity_m_s must be >= 0.0 (got {velocity_m_s} m/s)"
        )
    if not dissociation_temp_cap_k > 0.0:
        raise ValueError(
            f"dissociation_temp_cap_k must be > 0.0 (got {dissociation_temp_cap_k} K)"
        )
    r_spec = UNIVERSAL_GAS_CONSTANT / profile.gas_molar_mass_kg_mol
    c_p = (profile.gas_gamma / (profile.gas_gamma - 1.0)) * r_spec
    delta_t_ideal = (velocity_m_s ** 2) / (2.0 * c_p)
    return profile.ambient_temp_k + delta_t_ideal / (
        1.0 + delta_t_ideal / dissociation_temp_cap_k
    )


def saha_electron_density_m3(
    neutral_density_m3: float,
    temperature_k: float,
    ionization_energy_ev: float = DEFAULT_IONIZATION_ENERGY_EV,
    ionizable_mole_fraction: float = DEFAULT_IONIZABLE_MOLE_FRACTION,
) -> float:
    """Saha-inspired equilibrium electron density, m^-3.

    Solves ``n_e^2 + k_s * n_e - k_s * n_seed = 0`` with cancellation-safe
    branches, where ``n_seed = neutral_density * ionizable_mole_fraction`` and
    ``k_s`` is the Saha prefactor times the Boltzmann exponential.

    Validates ``neutral_density_m3 >= 0``, ``temperature_k > 0``,
    ``ionization_energy_ev > 0``, and ``0 < ionizable_mole_fraction <= 1``.
    Returns ``0.0`` when ``neutral_density_m3 == 0`` or when the Boltzmann
    exponent underflows below -700.
    """
    if neutral_density_m3 < 0.0:
        raise ValueError(
            f"neutral_density_m3 must be >= 0.0 (got {neutral_density_m3} m^-3)"
        )
    if not temperature_k > 0.0:
        raise ValueError(
            f"temperature_k must be > 0.0 (got {temperature_k} K)"
        )
    if not ionization_energy_ev > 0.0:
        raise ValueError(
            f"ionization_energy_ev must be > 0.0 (got {ionization_energy_ev} eV)"
        )
    if not 0.0 < ionizable_mole_fraction <= 1.0:
        raise ValueError(
            f"ionizable_mole_fraction must be in (0, 1] "
            f"(got {ionizable_mole_fraction})"
        )
    if neutral_density_m3 == 0.0:
        return 0.0

    n_seed = neutral_density_m3 * ionizable_mole_fraction
    exponent = -(ionization_energy_ev * ELECTRON_CHARGE_C) / (
        BOLTZMANN_CONSTANT_J_K * temperature_k
    )
    if exponent < -700.0:
        return 0.0

    saha_prefactor = 2.0 * (
        (2.0 * math.pi * ELECTRON_MASS_KG * BOLTZMANN_CONSTANT_J_K * temperature_k)
        / (PLANCK_CONSTANT_J_S ** 2)
    ) ** 1.5
    k_s = saha_prefactor * math.exp(exponent)

    if k_s > n_seed:
        return (2.0 * n_seed) / (1.0 + math.sqrt(1.0 + 4.0 * n_seed / k_s))
    return 0.5 * (-k_s + math.sqrt(k_s * k_s + 4.0 * k_s * n_seed))


def plasma_frequency_hz(electron_density_m3: float) -> float:
    """Critical plasma frequency, Hz.

    ``(1 / 2*pi) * sqrt(n_e * e^2 / (eps0 * m_e))``.

    Validates ``electron_density_m3 >= 0``.
    """
    if electron_density_m3 < 0.0:
        raise ValueError(
            f"electron_density_m3 must be >= 0.0 (got {electron_density_m3} m^-3)"
        )
    return (1.0 / (2.0 * math.pi)) * math.sqrt(
        (electron_density_m3 * ELECTRON_CHARGE_C ** 2)
        / (VACUUM_PERMITTIVITY_F_M * ELECTRON_MASS_KG)
    )


def collision_frequency_hz(
    neutral_density_m3: float,
    temperature_k: float,
    cross_section_m2: float = DEFAULT_COLLISION_CROSS_SECTION_M2,
) -> float:
    """Electron-neutral collision frequency, s^-1.

    ``n_n * sigma * v_th_e`` where
    ``v_th_e = sqrt(8 * k_B * T / (pi * m_e))``.

    Validates ``neutral_density_m3 >= 0``, ``temperature_k > 0``,
    ``cross_section_m2 > 0``.
    """
    if neutral_density_m3 < 0.0:
        raise ValueError(
            f"neutral_density_m3 must be >= 0.0 (got {neutral_density_m3} m^-3)"
        )
    if not temperature_k > 0.0:
        raise ValueError(
            f"temperature_k must be > 0.0 (got {temperature_k} K)"
        )
    if not cross_section_m2 > 0.0:
        raise ValueError(
            f"cross_section_m2 must be > 0.0 (got {cross_section_m2} m^2)"
        )
    v_th_e = math.sqrt(
        (8.0 * BOLTZMANN_CONSTANT_J_K * temperature_k)
        / (math.pi * ELECTRON_MASS_KG)
    )
    return neutral_density_m3 * cross_section_m2 * v_th_e


def slab_attenuation_db(
    wave_freq_hz: float,
    plasma_freq_hz_val: float,
    collision_freq_s: float,
    layer_thickness_m: float,
) -> float:
    """Collisional cold-plasma slab attenuation, dB.

    Uses the cancellation-safe permittivity square-root form:

    ``eps_real = 1 - omega_p^2 / (omega^2 + nu^2)``,
    ``eps_imag = omega_p^2 * (nu/omega) / (omega^2 + nu^2)``,
    ``alpha = (omega / c) * sqrt(0.5 * (|eps| - eps_real))`` with the
    positive-eps_real branch using ``0.5 * eps_imag^2 / (|eps| + eps_real)``.

    Validates ``wave_freq_hz > 0``, ``plasma_freq_hz_val >= 0``,
    ``collision_freq_s >= 0``, ``layer_thickness_m > 0``.
    Returns ``0.0`` when ``plasma_freq_hz_val == 0``.
    """
    if not wave_freq_hz > 0.0:
        raise ValueError(
            f"wave_freq_hz must be > 0.0 (got {wave_freq_hz} Hz)"
        )
    if plasma_freq_hz_val < 0.0:
        raise ValueError(
            f"plasma_freq_hz_val must be >= 0.0 (got {plasma_freq_hz_val} Hz)"
        )
    if collision_freq_s < 0.0:
        raise ValueError(
            f"collision_freq_s must be >= 0.0 (got {collision_freq_s} s^-1)"
        )
    if not layer_thickness_m > 0.0:
        raise ValueError(
            f"layer_thickness_m must be > 0.0 (got {layer_thickness_m} m)"
        )
    if plasma_freq_hz_val == 0.0:
        return 0.0

    omega = 2.0 * math.pi * wave_freq_hz
    omega_p = 2.0 * math.pi * plasma_freq_hz_val
    denom = omega * omega + collision_freq_s * collision_freq_s
    eps_real = 1.0 - (omega_p * omega_p) / denom
    eps_imag = ((omega_p * omega_p) * (collision_freq_s / omega)) / denom

    eps_mag = math.hypot(eps_real, eps_imag)
    if eps_real > 0.0:
        half_term = 0.5 * (eps_imag * eps_imag) / (eps_mag + eps_real)
    else:
        half_term = 0.5 * (eps_mag - eps_real)
    alpha = (omega / SPEED_OF_LIGHT_M_S) * math.sqrt(max(0.0, half_term))

    return DB_PER_NEPER * alpha * layer_thickness_m


# --- Main analysis -----------------------------------------------------------


def analyze_plasma(
    config: MissionConfig,
    trajectory: TrajectoryResult | None = None,
    flank_density_factor: float = DEFAULT_FLANK_DENSITY_FACTOR,
    flank_pressure_factor: float = DEFAULT_FLANK_PRESSURE_FACTOR,
) -> PlasmaProfile:
    """Build a :class:`PlasmaProfile` screening estimate for ``config``.

    If ``trajectory`` is ``None``, it is produced via
    :func:`reentry_blackout_sim.trajectory.simulate_trajectory`.

    Validates ``0 < flank_density_factor <= 1`` and
    ``0 < flank_pressure_factor <= 1``.
    """
    if not 0.0 < flank_density_factor <= 1.0:
        raise ValueError(
            f"flank_density_factor must be in (0, 1] "
            f"(got {flank_density_factor})"
        )
    if not 0.0 < flank_pressure_factor <= 1.0:
        raise ValueError(
            f"flank_pressure_factor must be in (0, 1] "
            f"(got {flank_pressure_factor})"
        )

    if trajectory is None:
        trajectory = simulate_trajectory(config)

    profile = ATMOSPHERE_PROFILES[config.entry.atmosphere_profile]
    vehicle = config.vehicle
    bands = tuple(config.comms.bands)
    thickness_m = vehicle.plasma_layer_thickness_m
    antenna_factor = vehicle.antenna_attenuation_factor

    points: list[PlasmaPoint] = []
    peak_post_shock_temp_k = -1.0
    peak_electron_density_m3 = -1.0
    peak_plasma_freq_hz = -1.0
    peak_plasma_altitude_m = 0.0
    peak_plasma_time_s = 0.0
    peak_attenuation_db: dict[str, float] = {band: -1.0 for band in bands}

    for pt in trajectory.points:
        t_eff = effective_post_shock_temp_k(pt.velocity_m_s, profile)
        p_shock = (
            (2.0 / (profile.gas_gamma + 1.0))
            * pt.density_kg_m3
            * (pt.velocity_m_s ** 2)
        )
        n_neutral = p_shock / (BOLTZMANN_CONSTANT_J_K * t_eff)
        n_e_stag = saha_electron_density_m3(n_neutral, t_eff)
        n_e_ant = n_e_stag * flank_density_factor * antenna_factor
        f_p = plasma_frequency_hz(n_e_ant)
        nu_en = collision_frequency_hz(n_neutral * flank_pressure_factor, t_eff)

        band_attenuation: list[tuple[str, float]] = []
        for band in bands:
            band_f_p = RF_BANDS[band].nominal_freq_hz
            att = slab_attenuation_db(band_f_p, f_p, nu_en, thickness_m)
            band_attenuation.append((band, att))
            peak_attenuation_db[band] = max(peak_attenuation_db[band], att)

        points.append(
            PlasmaPoint(
                time_s=pt.time_s,
                altitude_m=pt.altitude_m,
                velocity_m_s=pt.velocity_m_s,
                post_shock_temp_k=t_eff,
                post_shock_pressure_pa=p_shock,
                neutral_number_density_m3=n_neutral,
                stagnation_electron_density_m3=n_e_stag,
                antenna_electron_density_m3=n_e_ant,
                plasma_freq_hz=f_p,
                collision_freq_hz=nu_en,
                band_attenuation_db=tuple(band_attenuation),
            )
        )

        peak_post_shock_temp_k = max(peak_post_shock_temp_k, t_eff)
        peak_electron_density_m3 = max(peak_electron_density_m3, n_e_ant)
        if f_p > peak_plasma_freq_hz:
            peak_plasma_freq_hz = f_p
            peak_plasma_altitude_m = pt.altitude_m
            peak_plasma_time_s = pt.time_s

    points_tuple = tuple(points)
    peak_attenuation_tuple = tuple(
        (band, peak_attenuation_db[band]) for band in bands
    )

    return PlasmaProfile(
        points=points_tuple,
        bands=bands,
        peak_post_shock_temp_k=peak_post_shock_temp_k,
        peak_electron_density_m3=peak_electron_density_m3,
        peak_plasma_freq_hz=peak_plasma_freq_hz,
        peak_plasma_altitude_m=peak_plasma_altitude_m,
        peak_plasma_time_s=peak_plasma_time_s,
        peak_attenuation_db=peak_attenuation_tuple,
    )
