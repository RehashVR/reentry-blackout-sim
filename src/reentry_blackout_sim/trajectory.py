"""Planar RK4 atmospheric entry trajectory and Sutton-Graves heating screening.

This module integrates a planar point-mass atmospheric entry trajectory using a
fixed-step fourth-order Runge-Kutta (RK4) scheme, over a non-rotating spherical
planet with an isothermal exponential atmosphere
(:mod:`reentry_blackout_sim.constants`).  It assumes a constant drag coefficient
``C_d`` and constant lift-to-drag ratio ``L/D``, and includes convective
Sutton-Graves stagnation-region heating only.

Model assumptions (screening-level, not flight-certified):

* planar (2-D) point-mass vehicle over a non-rotating spherical planet
* isothermal exponential atmosphere and inverse-square gravity
* constant ``C_d`` and constant ``L/D``
* convective Sutton-Graves stagnation heating only -- no radiative heating, no
  ablation, no 3-D / Coriolis / curvature-of-lift terms

All quantities use SI units: mass kg, length m, speed m/s, acceleration
m/s^2, angle deg/rad, time s, density kg/m^3, pressure Pa, heat flux W/m^2,
heat load J/m^2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import MissionConfig
from .constants import (
    ATMOSPHERE_PROFILES,
    STANDARD_GRAVITY_M_S2,
    AtmosphereProfile,
)


@dataclass(frozen=True)
class TrajectoryPoint:
    """A single recorded state along the entry trajectory."""

    time_s: float
    """Elapsed time since entry interface, s."""

    altitude_m: float
    """Altitude above the surface, m (clamped to >= 0)."""

    velocity_m_s: float
    """Speed, m/s (clamped to >= 0)."""

    flight_path_angle_deg: float
    """Flight-path angle, deg (negative = descending)."""

    density_kg_m3: float
    """Atmospheric density at the point, kg/m^3."""

    dynamic_pressure_pa: float
    """Dynamic pressure ``0.5 * rho * v^2``, Pa."""

    deceleration_g: float
    """Sensed aerodynamic load magnitude ``sqrt(a_drag^2 + a_lift^2)`` in
    Earth g's."""

    drag_accel_m_s2: float
    """Drag acceleration magnitude, m/s^2."""

    heat_flux_w_m2: float
    """Sutton-Graves convective stagnation heat flux, W/m^2."""

    downrange_m: float
    """Surface-projected downrange arc distance, m."""


@dataclass(frozen=True)
class TrajectoryResult:
    """Aggregated results of a trajectory integration."""

    points: tuple[TrajectoryPoint, ...]
    """Recorded trajectory points, in time order."""

    ballistic_coeff_kg_m2: float
    """``mass_kg / (drag_coeff_cd * reference_area_m2)``, kg/m^2."""

    peak_heat_flux_w_m2: float
    """Peak Sutton-Graves heat flux, W/m^2."""

    peak_heat_flux_altitude_m: float
    """Altitude at peak heat flux, m."""

    peak_heat_flux_time_s: float
    """Time at peak heat flux, s."""

    total_heat_load_j_m2: float
    """Trapezoidal time integral of heat flux, J/m^2."""

    peak_deceleration_g: float
    """Peak sensed deceleration, Earth g."""

    peak_deceleration_altitude_m: float
    """Altitude at peak deceleration, m."""

    peak_dynamic_pressure_pa: float
    """Peak dynamic pressure, Pa."""

    flight_duration_s: float
    """Time of the final recorded point, s."""

    final_altitude_m: float
    """Altitude at the final recorded point, m."""

    final_velocity_m_s: float
    """Speed at the final recorded point, m/s."""

    total_downrange_m: float
    """Downrange at the final recorded point, m."""

    terminated_reason: str
    """One of ``"min_altitude"``, ``"low_velocity"``, ``"escaped"``,
    ``"max_time"``."""


# --- Local atmosphere / gravity / heating helpers --------------------------


def exponential_density_kg_m3(altitude_m: float, profile: AtmosphereProfile) -> float:
    """Isothermal exponential density ``rho_0 * exp(-h / H)``, kg/m^3.

    Raises ``ValueError`` if ``altitude_m < 0.0``.
    """
    if altitude_m < 0.0:
        raise ValueError(
            f"altitude_m must be >= 0.0 (got {altitude_m} m)"
        )
    return profile.sea_level_density_kg_m3 * math.exp(
        -altitude_m / profile.scale_height_m
    )


def gravity_at_altitude_m_s2(altitude_m: float, profile: AtmosphereProfile) -> float:
    """Inverse-square gravity at altitude, m/s^2.

    ``surface_gravity * (planet_radius / (planet_radius + altitude)) ** 2``.

    Raises ``ValueError`` if ``altitude_m < 0.0``.
    """
    if altitude_m < 0.0:
        raise ValueError(
            f"altitude_m must be >= 0.0 (got {altitude_m} m)"
        )
    return profile.surface_gravity_m_s2 * (
        profile.planet_radius_m
        / (profile.planet_radius_m + altitude_m)
    ) ** 2


def sutton_graves_heat_flux_w_m2(
    density_kg_m3: float,
    velocity_m_s: float,
    nose_radius_m: float,
    sutton_graves_k: float,
) -> float:
    """Sutton-Graves convective stagnation heat flux, W/m^2.

    ``k * sqrt(rho / R_n) * V^3``.

    Validates ``density_kg_m3 >= 0``, ``velocity_m_s >= 0``,
    ``nose_radius_m > 0``, ``sutton_graves_k > 0``.
    """
    if density_kg_m3 < 0.0:
        raise ValueError(
            f"density_kg_m3 must be >= 0.0 (got {density_kg_m3} kg/m^3)"
        )
    if velocity_m_s < 0.0:
        raise ValueError(
            f"velocity_m_s must be >= 0.0 (got {velocity_m_s} m/s)"
        )
    if not nose_radius_m > 0.0:
        raise ValueError(
            f"nose_radius_m must be > 0.0 (got {nose_radius_m} m)"
        )
    if not sutton_graves_k > 0.0:
        raise ValueError(
            f"sutton_graves_k must be > 0.0 (got {sutton_graves_k} kg^0.5/m)"
        )
    return (
        sutton_graves_k
        * math.sqrt(density_kg_m3 / nose_radius_m)
        * (velocity_m_s ** 3)
    )


# --- Internal RK4 machinery -------------------------------------------------


def _local_conditions(
    h_eval: float,
    v_eval: float,
    profile: AtmosphereProfile,
    ballistic_coeff_kg_m2: float,
    lift_to_drag: float,
) -> tuple[float, float, float, float]:
    """Return (rho, g, a_drag, a_lift) for the evaluated state."""
    rho = exponential_density_kg_m3(h_eval, profile)
    g = gravity_at_altitude_m_s2(h_eval, profile)
    a_drag = 0.5 * rho * (v_eval ** 2) / ballistic_coeff_kg_m2
    a_lift = a_drag * lift_to_drag
    return rho, g, a_drag, a_lift


def _derivatives(
    h: float,
    v: float,
    gamma: float,
    s: float,
    profile: AtmosphereProfile,
    ballistic_coeff_kg_m2: float,
    lift_to_drag: float,
) -> tuple[float, float, float, float]:
    """Right-hand side of (h, v, gamma, s); gamma in radians."""
    h_eval = max(0.0, h)
    v_eval = max(v, 1e-6)
    r = profile.planet_radius_m + h_eval
    _rho, g, a_drag, a_lift = _local_conditions(
        h_eval, v_eval, profile, ballistic_coeff_kg_m2, lift_to_drag
    )
    dh_dt = v_eval * math.sin(gamma)
    dv_dt = -a_drag - g * math.sin(gamma)
    dgamma_dt = (
        a_lift + ((v_eval ** 2) / r - g) * math.cos(gamma)
    ) / v_eval
    ds_dt = (profile.planet_radius_m / r) * v_eval * math.cos(gamma)
    return dh_dt, dv_dt, dgamma_dt, ds_dt


def _rk4_step(
    state: tuple[float, float, float, float],
    dt: float,
    profile: AtmosphereProfile,
    ballistic_coeff_kg_m2: float,
    lift_to_drag: float,
) -> tuple[float, float, float, float]:
    """Advance ``(h, v, gamma, s)`` by one fixed-step RK4 step of size ``dt``."""
    h, v, gamma, s = state
    k1 = _derivatives(h, v, gamma, s, profile, ballistic_coeff_kg_m2, lift_to_drag)
    y2 = tuple(c + 0.5 * dt * ki for c, ki in zip(state, k1))
    k2 = _derivatives(*y2, profile, ballistic_coeff_kg_m2, lift_to_drag)
    y3 = tuple(c + 0.5 * dt * ki for c, ki in zip(state, k2))
    k3 = _derivatives(*y3, profile, ballistic_coeff_kg_m2, lift_to_drag)
    y4 = tuple(c + dt * ki for c, ki in zip(state, k3))
    k4 = _derivatives(*y4, profile, ballistic_coeff_kg_m2, lift_to_drag)
    return tuple(
        c + dt / 6.0 * (k1i + 2.0 * k2i + 2.0 * k3i + k4i)
        for c, k1i, k2i, k3i, k4i in zip(state, k1, k2, k3, k4)
    )


def simulate_trajectory(config: MissionConfig) -> TrajectoryResult:
    """Integrate a planar entry trajectory for ``config``.

    Uses fixed-step RK4 at ``config.entry.time_step_s`` and stops after
    recording the step when any termination condition is met:
    ``min_altitude``, ``low_velocity``, ``escaped``, or ``max_time``.

    The atmosphere is looked up from
    :data:`reentry_blackout_sim.constants.ATMOSPHERE_PROFILES` using
    ``config.entry.atmosphere_profile``.
    """
    profile = ATMOSPHERE_PROFILES[config.entry.atmosphere_profile]
    vehicle = config.vehicle
    entry = config.entry

    ballistic_coeff_kg_m2 = vehicle.mass_kg / (
        vehicle.drag_coeff_cd * vehicle.reference_area_m2
    )
    lift_to_drag = vehicle.lift_to_drag
    nose_radius_m = vehicle.nose_radius_m
    sutton_graves_k = profile.sutton_graves_k
    dt = entry.time_step_s

    h = entry.initial_altitude_m
    v = entry.initial_velocity_m_s
    gamma = math.radians(entry.initial_flight_path_angle_deg)
    s = 0.0
    t = 0.0
    state: tuple[float, float, float, float] = (h, v, gamma, s)

    min_altitude_m = entry.min_altitude_m
    max_time_s = entry.max_time_s
    escape_altitude_m = max(
        entry.initial_altitude_m * 1.5,
        profile.entry_interface_altitude_m * 1.5,
    )

    points: list[TrajectoryPoint] = []
    terminated_reason = "max_time"

    while True:
        h, v, gamma, s = state
        h_eval = max(0.0, h)
        v_eval = max(v, 1e-6)
        rho, _g, a_drag, a_lift = _local_conditions(
            h_eval, v_eval, profile, ballistic_coeff_kg_m2, lift_to_drag
        )
        velocity_m_s = max(0.0, v)
        points.append(
            TrajectoryPoint(
                time_s=t,
                altitude_m=max(0.0, h),
                velocity_m_s=velocity_m_s,
                flight_path_angle_deg=math.degrees(gamma),
                density_kg_m3=rho,
                dynamic_pressure_pa=0.5 * rho * (velocity_m_s ** 2),
                deceleration_g=math.sqrt(a_drag ** 2 + a_lift ** 2)
                / STANDARD_GRAVITY_M_S2,
                drag_accel_m_s2=a_drag,
                heat_flux_w_m2=sutton_graves_heat_flux_w_m2(
                    rho, v_eval, nose_radius_m, sutton_graves_k
                ),
                downrange_m=s,
            )
        )

        if h <= min_altitude_m:
            terminated_reason = "min_altitude"
            break
        if v <= 1.0:
            terminated_reason = "low_velocity"
            break
        if h > escape_altitude_m:
            terminated_reason = "escaped"
            break
        if t >= max_time_s:
            terminated_reason = "max_time"
            break

        state = _rk4_step(
            state, dt, profile, ballistic_coeff_kg_m2, lift_to_drag
        )
        t += dt

    points_tuple = tuple(points)

    peak_heat_flux_w_m2 = -1.0
    peak_heat_flux_altitude_m = 0.0
    peak_heat_flux_time_s = 0.0
    peak_deceleration_g = -1.0
    peak_deceleration_altitude_m = 0.0
    peak_dynamic_pressure_pa = -1.0
    total_heat_load_j_m2 = 0.0

    for i, p in enumerate(points_tuple):
        if p.heat_flux_w_m2 > peak_heat_flux_w_m2:
            peak_heat_flux_w_m2 = p.heat_flux_w_m2
            peak_heat_flux_altitude_m = p.altitude_m
            peak_heat_flux_time_s = p.time_s
        if p.deceleration_g > peak_deceleration_g:
            peak_deceleration_g = p.deceleration_g
            peak_deceleration_altitude_m = p.altitude_m
        peak_dynamic_pressure_pa = max(peak_dynamic_pressure_pa, p.dynamic_pressure_pa)
        if i > 0:
            prev = points_tuple[i - 1]
            total_heat_load_j_m2 += 0.5 * (
                p.heat_flux_w_m2 + prev.heat_flux_w_m2
            ) * (p.time_s - prev.time_s)

    return TrajectoryResult(
        points=points_tuple,
        ballistic_coeff_kg_m2=ballistic_coeff_kg_m2,
        peak_heat_flux_w_m2=peak_heat_flux_w_m2,
        peak_heat_flux_altitude_m=peak_heat_flux_altitude_m,
        peak_heat_flux_time_s=peak_heat_flux_time_s,
        total_heat_load_j_m2=total_heat_load_j_m2,
        peak_deceleration_g=peak_deceleration_g,
        peak_deceleration_altitude_m=peak_deceleration_altitude_m,
        peak_dynamic_pressure_pa=peak_dynamic_pressure_pa,
        flight_duration_s=points_tuple[-1].time_s,
        final_altitude_m=points_tuple[-1].altitude_m,
        final_velocity_m_s=points_tuple[-1].velocity_m_s,
        total_downrange_m=points_tuple[-1].downrange_m,
        terminated_reason=terminated_reason,
    )
