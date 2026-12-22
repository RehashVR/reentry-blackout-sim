"""RF blackout window extraction, TPS heat-flux margin, and comms/entry status screening.

This module turns a :mod:`reentry_blackout_sim.trajectory` entry path and a
:mod:`reentry_blackout_sim.plasma` screening profile into per-band blackout
windows, a TPS heat-flux margin check, and an overall communications/entry
status assessment.

Model assumptions (screening-level, not flight-certified):

* static dB link-margin thresholds per RF band (blackout and degraded-link)
* cumulative blackout/degraded duration from piecewise-linear interpolation of
  the attenuation series
* TPS check compares peak Sutton-Graves heat flux against a static allowable
* does not model antenna radiation patterns, relay satellites (e.g. TDRS), or
  ground-station line-of-sight geometry

All quantities use SI units: time s, altitude m, heat flux W/m^2, attenuation
dB, frequency Hz.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Literal

from .config import MissionConfig
from .constants import RF_BANDS
from .plasma import PlasmaProfile, analyze_plasma
from .trajectory import TrajectoryResult, simulate_trajectory

CommsStatus = Literal["CLEAR", "MARGINAL", "BLACKOUT_RISK"]
"""Overall communications/entry screening status."""

__all__ = [
    "BandWindow",
    "BlackoutAssessment",
    "CommsStatus",
    "assess_blackout",
    "threshold_duration_s",
    "threshold_window_bounds",
]


@dataclass(frozen=True)
class BandWindow:
    """Per-band blackout / degraded-link window screening result."""

    band: str
    """RF band key (matches ``config.comms.bands``)."""

    nominal_freq_hz: float
    """Nominal band frequency, Hz."""

    peak_attenuation_db: float
    """Peak attenuation over the trajectory, dB."""

    is_blacked_out: bool
    """True when cumulative time at/above blackout threshold is > 0 s."""

    is_degraded: bool
    """True when cumulative time at/above degraded-link threshold is > 0 s."""

    blackout_duration_s: float
    """Cumulative time with attenuation >= blackout threshold, s."""

    degraded_duration_s: float
    """Cumulative time with attenuation >= degraded-link threshold, s."""

    entry_time_s: float | None
    """First interpolated time reaching the blackout threshold, s."""

    exit_time_s: float | None
    """Last interpolated time at/above the blackout threshold, s."""

    entry_altitude_m: float | None
    """Interpolated altitude at ``entry_time_s``, m."""

    exit_altitude_m: float | None
    """Interpolated altitude at ``exit_time_s``, m."""

    exceeds_max_duration: bool
    """True when blackout duration exceeds ``max_blackout_duration_s``, s."""


@dataclass(frozen=True)
class BlackoutAssessment:
    """Overall blackout, TPS, and communications screening assessment."""

    band_windows: tuple[BandWindow, ...]
    """Per-band results, in ``config.comms.bands`` order."""

    blackout_attenuation_db: float
    """Blackout link-margin threshold, dB."""

    link_margin_degraded_db: float
    """Degraded-link margin threshold, dB."""

    max_blackout_duration_s: float
    """Maximum allowable cumulative blackout duration, s."""

    longest_blackout_band: str | None
    """Band with the longest blackout duration, or ``None`` if none blacks out."""

    longest_blackout_duration_s: float
    """Longest blackout duration across bands, s (0.0 if none blacks out)."""

    any_band_exceeds_duration: bool
    """True when any band's blackout duration exceeds the limit."""

    has_continuous_link: bool
    """True when at least one configured band never blacks out."""

    peak_heat_flux_w_m2: float
    """Peak Sutton-Graves heat flux from the trajectory, W/m^2."""

    max_allowable_heat_flux_w_m2: float
    """TPS allowable heat flux from the vehicle config, W/m^2."""

    heat_flux_margin_w_m2: float
    """``max_allowable - peak_heat_flux``; negative if exceeded, W/m^2."""

    exceeds_heat_flux_limit: bool
    """True when peak heat flux exceeds the TPS allowable."""

    comms_status: CommsStatus
    """``"CLEAN"`` / ``"MARGINAL"`` / ``"BLACKOUT_RISK"`` screening status."""

    recommendation: str
    """Concise actionable note reflecting the dominant driver(s)."""

    def window_for(self, band: str) -> BandWindow:
        """Return the :class:`BandWindow` for ``band``.

        Raises ``KeyError`` if ``band`` is not present in the assessment.
        """
        for window in self.band_windows:
            if window.band == band:
                return window
        raise KeyError(
            f"band {band!r} not in assessed bands: "
            f"{[w.band for w in self.band_windows]}"
        )


# --- Threshold integration helpers ------------------------------------------


def threshold_duration_s(
    times_s: tuple[float, ...],
    values: tuple[float, ...],
    threshold: float,
) -> float:
    """Cumulative piecewise-linear time spent at or above ``threshold``, s.

    Validates equal lengths and monotonically non-decreasing times.
    Returns ``0.0`` when fewer than two samples are provided.
    """
    if len(times_s) != len(values):
        raise ValueError(
            f"times_s and values must have equal length "
            f"(got {len(times_s)} and {len(values)})"
        )
    if len(times_s) < 2:
        return 0.0
    for t0, t1 in itertools.pairwise(times_s):
        if t1 < t0:
            raise ValueError(
                f"times_s must be monotonically non-decreasing "
                f"(got {t0} followed by {t1} s)"
            )

    total = 0.0
    for i in range(len(times_s) - 1):
        t0, t1 = times_s[i], times_s[i + 1]
        v0, v1 = values[i], values[i + 1]
        dt = t1 - t0
        if v0 >= threshold and v1 >= threshold:
            total += dt
        elif v0 < threshold and v1 < threshold:
            continue
        elif v0 < threshold <= v1:
            frac = (threshold - v0) / (v1 - v0)
            total += (1.0 - frac) * dt
        elif v0 >= threshold > v1:
            frac = (threshold - v0) / (v1 - v0)
            total += frac * dt
    return total


def threshold_window_bounds(
    times_s: tuple[float, ...],
    altitudes_m: tuple[float, ...],
    values: tuple[float, ...],
    threshold: float,
) -> tuple[float | None, float | None, float | None, float | None]:
    """First/last interpolated (time, altitude) at or above ``threshold``.

    Validates equal lengths of all three tuples and monotonically non-decreasing
    times. Returns ``(None, None, None, None)`` when no sample reaches the
    threshold and no interval crosses it.
    """
    if not (len(times_s) == len(altitudes_m) == len(values)):
        raise ValueError(
            "times_s, altitudes_m, and values must have equal length "
            f"(got {len(times_s)}, {len(altitudes_m)}, {len(values)})"
        )
    for t0, t1 in itertools.pairwise(times_s):
        if t1 < t0:
            raise ValueError(
                f"times_s must be monotonically non-decreasing "
                f"(got {t0} followed by {t1} s)"
            )

    n = len(times_s)

    def _cross(i: int) -> tuple[float, float] | None:
        """Interpolated (time, altitude) where interval i crosses threshold."""
        v0, v1 = values[i], values[i + 1]
        if v0 == v1:
            return None
        frac = (threshold - v0) / (v1 - v0)
        if not 0.0 <= frac <= 1.0:
            return None
        t = times_s[i] + frac * (times_s[i + 1] - times_s[i])
        a = altitudes_m[i] + frac * (altitudes_m[i + 1] - altitudes_m[i])
        return t, a

    entry: tuple[float, float] | None = None
    exit_: tuple[float, float] | None = None

    if values[0] >= threshold:
        entry = (times_s[0], altitudes_m[0])
    else:
        for i in range(n - 1):
            if values[i] < threshold <= values[i + 1]:
                crossed = _cross(i)
                if crossed is not None:
                    entry = crossed
                break

    if values[-1] >= threshold:
        exit_ = (times_s[-1], altitudes_m[-1])
    else:
        for i in range(n - 2, -1, -1):
            if values[i] >= threshold > values[i + 1]:
                crossed = _cross(i)
                if crossed is not None:
                    exit_ = crossed
                break

    if entry is None and exit_ is None:
        return (None, None, None, None)
    if entry is None:
        entry = exit_
    if exit_ is None:
        exit_ = entry
    return (entry[0], entry[1], exit_[0], exit_[1])


# --- Main assessment --------------------------------------------------------


def assess_blackout(
    config: MissionConfig,
    trajectory: TrajectoryResult | None = None,
    plasma: PlasmaProfile | None = None,
) -> BlackoutAssessment:
    """Assess RF blackout windows and TPS heat-flux margin for ``config``.

    If ``trajectory`` is ``None`` it is produced via
    :func:`reentry_blackout_sim.trajectory.simulate_trajectory`; if ``plasma``
    is ``None`` it is produced via
    :func:`reentry_blackout_sim.plasma.analyze_plasma`.

    Validates that ``trajectory`` and ``plasma`` contain the same number of
    points.
    """
    if trajectory is None:
        trajectory = simulate_trajectory(config)
    if plasma is None:
        plasma = analyze_plasma(config, trajectory=trajectory)

    if len(trajectory.points) != len(plasma.points):
        raise ValueError(
            f"trajectory and plasma must have equal point counts "
            f"(got {len(trajectory.points)} and {len(plasma.points)})"
        )

    comms = config.comms
    vehicle = config.vehicle
    bands = tuple(comms.bands)
    times_s = tuple(pt.time_s for pt in trajectory.points)
    altitudes_m = tuple(pt.altitude_m for pt in trajectory.points)

    windows: list[BandWindow] = []
    for band in bands:
        att_series = plasma.attenuation_series_db(band)
        blackout_duration = threshold_duration_s(
            times_s, att_series, comms.blackout_attenuation_db
        )
        degraded_duration = threshold_duration_s(
            times_s, att_series, comms.link_margin_degraded_db
        )
        entry_time, entry_alt, exit_time, exit_alt = threshold_window_bounds(
            times_s, altitudes_m, att_series, comms.blackout_attenuation_db
        )
        windows.append(
            BandWindow(
                band=band,
                nominal_freq_hz=RF_BANDS[band].nominal_freq_hz,
                peak_attenuation_db=plasma.peak_attenuation_for(band),
                is_blacked_out=blackout_duration > 0.0,
                is_degraded=degraded_duration > 0.0,
                blackout_duration_s=blackout_duration,
                degraded_duration_s=degraded_duration,
                entry_time_s=entry_time,
                exit_time_s=exit_time,
                entry_altitude_m=entry_alt,
                exit_altitude_m=exit_alt,
                exceeds_max_duration=blackout_duration
                > comms.max_blackout_duration_s,
            )
        )

    blackout_durations = [w.blackout_duration_s for w in windows]
    any_blackout = any(d > 0.0 for d in blackout_durations)
    if any_blackout:
        longest_index = max(
            range(len(windows)), key=lambda i: blackout_durations[i]
        )
        longest_blackout_band = windows[longest_index].band
        longest_blackout_duration_s = blackout_durations[longest_index]
    else:
        longest_blackout_band = None
        longest_blackout_duration_s = 0.0

    any_band_exceeds_duration = any(w.exceeds_max_duration for w in windows)
    has_continuous_link = any(not w.is_blacked_out for w in windows)

    peak_heat_flux_w_m2 = trajectory.peak_heat_flux_w_m2
    max_allowable_heat_flux_w_m2 = vehicle.max_allowable_heat_flux_w_m2
    heat_flux_margin_w_m2 = max_allowable_heat_flux_w_m2 - peak_heat_flux_w_m2
    exceeds_heat_flux_limit = peak_heat_flux_w_m2 > max_allowable_heat_flux_w_m2

    if (
        exceeds_heat_flux_limit
        or not has_continuous_link
        or any_band_exceeds_duration
    ):
        comms_status: CommsStatus = "BLACKOUT_RISK"
    elif any(w.is_blacked_out or w.is_degraded for w in windows):
        comms_status = "MARGINAL"
    else:
        comms_status = "CLEAR"

    clear_bands = [w.band for w in windows if not w.is_blacked_out]
    if comms_status == "CLEAR":
        recommendation = (
            "Clear passage: TPS heat-flux within limit and no configured band "
            "reaches the degraded-link threshold."
        )
    else:
        drivers: list[str] = []
        if exceeds_heat_flux_limit:
            drivers.append(
                f"TPS heat-flux limit exceeded by {abs(heat_flux_margin_w_m2):.0f} W/m^2"
            )
        if not has_continuous_link:
            drivers.append(
                "total loss of continuous link across configured bands"
            )
        if any_band_exceeds_duration:
            exceeding = [w.band for w in windows if w.exceeds_max_duration]
            drivers.append(
                f"blackout duration limit exceeded on {', '.join(exceeding)}"
            )
        if clear_bands:
            drivers.append(
                f"clear fallback band(s): {', '.join(clear_bands)}"
            )
        recommendation = "; ".join(drivers) + "."

    return BlackoutAssessment(
        band_windows=tuple(windows),
        blackout_attenuation_db=comms.blackout_attenuation_db,
        link_margin_degraded_db=comms.link_margin_degraded_db,
        max_blackout_duration_s=comms.max_blackout_duration_s,
        longest_blackout_band=longest_blackout_band,
        longest_blackout_duration_s=longest_blackout_duration_s,
        any_band_exceeds_duration=any_band_exceeds_duration,
        has_continuous_link=has_continuous_link,
        peak_heat_flux_w_m2=peak_heat_flux_w_m2,
        max_allowable_heat_flux_w_m2=max_allowable_heat_flux_w_m2,
        heat_flux_margin_w_m2=heat_flux_margin_w_m2,
        exceeds_heat_flux_limit=exceeds_heat_flux_limit,
        comms_status=comms_status,
        recommendation=recommendation,
    )
