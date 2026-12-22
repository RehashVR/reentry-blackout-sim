"""Report generation for reentry-blackout-sim screening assessments.

Assembles a :class:`TrajectoryResult`, :class:`PlasmaProfile`, and
:class:`BlackoutAssessment` into a JSON-serializable :class:`BlackoutReport`,
a Markdown rendering, and a concise ASCII-safe plain-text summary suitable for
stdout on any console code page (including Windows cp1252).

This is a reporting layer only -- it performs no physics of its own.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .blackout import BlackoutAssessment, assess_blackout
from .config import MissionConfig
from .plasma import PlasmaProfile, analyze_plasma
from .trajectory import TrajectoryResult, simulate_trajectory


@dataclass(frozen=True)
class BlackoutReport:
    """Complete screening assessment bundle."""

    config: MissionConfig
    """Mission configuration used for the assessment."""

    trajectory: TrajectoryResult
    """Planar RK4 entry trajectory results."""

    plasma: PlasmaProfile
    """Plasma sheath screening profile."""

    blackout: BlackoutAssessment
    """RF blackout and TPS status assessment."""

    def to_dict(self) -> dict[str, Any]:
        """Convert the report to a JSON-serializable dict.

        Non-finite floats (``inf``/``nan``) map to ``None`` so
        ``json.dumps(..., allow_nan=False)`` succeeds.  Per-band attenuation
        tuples become plain dicts keyed by band name.
        """
        return {
            "mission_name": self.config.mission_name,
            "atmosphere_profile": self.config.entry.atmosphere_profile,
            "bands": list(self.config.comms.bands),
            "trajectory": self._trajectory_to_dict(),
            "plasma": self._plasma_to_dict(),
            "blackout": self._blackout_to_dict(),
        }

    def _clean_float(self, value: float) -> float | None:
        """Return ``value`` if finite, else ``None``."""
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    def _trajectory_to_dict(self) -> dict[str, Any]:
        traj = self.trajectory
        return {
            "ballistic_coeff_kg_m2": self._clean_float(traj.ballistic_coeff_kg_m2),
            "peak_heat_flux_w_m2": self._clean_float(traj.peak_heat_flux_w_m2),
            "peak_heat_flux_altitude_m": self._clean_float(
                traj.peak_heat_flux_altitude_m
            ),
            "peak_heat_flux_time_s": self._clean_float(traj.peak_heat_flux_time_s),
            "total_heat_load_j_m2": self._clean_float(traj.total_heat_load_j_m2),
            "peak_deceleration_g": self._clean_float(traj.peak_deceleration_g),
            "peak_deceleration_altitude_m": self._clean_float(
                traj.peak_deceleration_altitude_m
            ),
            "peak_dynamic_pressure_pa": self._clean_float(
                traj.peak_dynamic_pressure_pa
            ),
            "flight_duration_s": self._clean_float(traj.flight_duration_s),
            "final_altitude_m": self._clean_float(traj.final_altitude_m),
            "final_velocity_m_s": self._clean_float(traj.final_velocity_m_s),
            "total_downrange_m": self._clean_float(traj.total_downrange_m),
            "terminated_reason": traj.terminated_reason,
            "points": [
                {
                    "time_s": self._clean_float(p.time_s),
                    "altitude_m": self._clean_float(p.altitude_m),
                    "velocity_m_s": self._clean_float(p.velocity_m_s),
                    "flight_path_angle_deg": self._clean_float(
                        p.flight_path_angle_deg
                    ),
                    "density_kg_m3": self._clean_float(p.density_kg_m3),
                    "dynamic_pressure_pa": self._clean_float(
                        p.dynamic_pressure_pa
                    ),
                    "deceleration_g": self._clean_float(p.deceleration_g),
                    "drag_accel_m_s2": self._clean_float(p.drag_accel_m_s2),
                    "heat_flux_w_m2": self._clean_float(p.heat_flux_w_m2),
                    "downrange_m": self._clean_float(p.downrange_m),
                }
                for p in traj.points
            ],
        }

    def _plasma_to_dict(self) -> dict[str, Any]:
        plasma = self.plasma
        return {
            "peak_post_shock_temp_k": self._clean_float(
                plasma.peak_post_shock_temp_k
            ),
            "peak_electron_density_m3": self._clean_float(
                plasma.peak_electron_density_m3
            ),
            "peak_plasma_freq_hz": self._clean_float(plasma.peak_plasma_freq_hz),
            "peak_plasma_altitude_m": self._clean_float(
                plasma.peak_plasma_altitude_m
            ),
            "peak_plasma_time_s": self._clean_float(plasma.peak_plasma_time_s),
            "peak_attenuation_db": {
                band: self._clean_float(db)
                for band, db in plasma.peak_attenuation_db
            },
            "bands": list(plasma.bands),
        }

    def _blackout_to_dict(self) -> dict[str, Any]:
        blackout = self.blackout
        windows: dict[str, dict[str, Any]] = {}
        for window in blackout.band_windows:
            windows[window.band] = {
                "band": window.band,
                "nominal_freq_hz": self._clean_float(window.nominal_freq_hz),
                "peak_attenuation_db": self._clean_float(
                    window.peak_attenuation_db
                ),
                "is_blacked_out": window.is_blacked_out,
                "is_degraded": window.is_degraded,
                "blackout_duration_s": self._clean_float(
                    window.blackout_duration_s
                ),
                "degraded_duration_s": self._clean_float(
                    window.degraded_duration_s
                ),
                "entry_time_s": self._clean_float(window.entry_time_s)
                if window.entry_time_s is not None
                else None,
                "exit_time_s": self._clean_float(window.exit_time_s)
                if window.exit_time_s is not None
                else None,
                "entry_altitude_m": self._clean_float(window.entry_altitude_m)
                if window.entry_altitude_m is not None
                else None,
                "exit_altitude_m": self._clean_float(window.exit_altitude_m)
                if window.exit_altitude_m is not None
                else None,
                "exceeds_max_duration": window.exceeds_max_duration,
            }
        return {
            "blackout_attenuation_db": self._clean_float(
                blackout.blackout_attenuation_db
            ),
            "link_margin_degraded_db": self._clean_float(
                blackout.link_margin_degraded_db
            ),
            "max_blackout_duration_s": self._clean_float(
                blackout.max_blackout_duration_s
            ),
            "longest_blackout_band": blackout.longest_blackout_band,
            "longest_blackout_duration_s": self._clean_float(
                blackout.longest_blackout_duration_s
            ),
            "any_band_exceeds_duration": blackout.any_band_exceeds_duration,
            "has_continuous_link": blackout.has_continuous_link,
            "peak_heat_flux_w_m2": self._clean_float(
                blackout.peak_heat_flux_w_m2
            ),
            "max_allowable_heat_flux_w_m2": self._clean_float(
                blackout.max_allowable_heat_flux_w_m2
            ),
            "heat_flux_margin_w_m2": self._clean_float(
                blackout.heat_flux_margin_w_m2
            ),
            "exceeds_heat_flux_limit": blackout.exceeds_heat_flux_limit,
            "comms_status": blackout.comms_status,
            "recommendation": blackout.recommendation,
            "band_windows": windows,
        }

    def to_markdown(self) -> str:
        """Render the report as a Markdown document."""
        lines: list[str] = []
        config = self.config
        trajectory = self.trajectory
        plasma = self.plasma
        blackout = self.blackout

        lines.append(f"# {config.mission_name}")
        lines.append("")
        lines.append("## Mission header")
        lines.append("")
        lines.append(
            "| Field | Value |"
        )
        lines.append("| --- | --- |")
        lines.append(
            f"| atmosphere_profile | {config.entry.atmosphere_profile} |"
        )
        lines.append(f"| bands | {', '.join(config.comms.bands)} |")
        lines.append(f"| comms_status | {blackout.comms_status} |")
        lines.append(
            f"| peak_heat_flux_w_m2 | {blackout.peak_heat_flux_w_m2:.3f} |"
        )
        lines.append(f"| has_continuous_link | {blackout.has_continuous_link} |")
        lines.append(
            f"| longest_blackout_band | {blackout.longest_blackout_band} |"
        )
        lines.append(
            f"| longest_blackout_duration_s | {blackout.longest_blackout_duration_s:.3f} |"
        )

        lines.append("")
        lines.append("## Trajectory & Heating")
        lines.append("")
        lines.append("| Field | Value |")
        lines.append("| --- | --- |")
        rows = [
            ("ballistic_coeff_kg_m2", trajectory.ballistic_coeff_kg_m2, ""),
            ("peak_heat_flux_w_m2", trajectory.peak_heat_flux_w_m2, " W/m^2"),
            ("peak_heat_flux_altitude_m", trajectory.peak_heat_flux_altitude_m, " m"),
            ("peak_heat_flux_time_s", trajectory.peak_heat_flux_time_s, " s"),
            ("total_heat_load_j_m2", trajectory.total_heat_load_j_m2, " J/m^2"),
            ("peak_deceleration_g", trajectory.peak_deceleration_g, " g"),
            ("peak_deceleration_altitude_m", trajectory.peak_deceleration_altitude_m, " m"),
            ("peak_dynamic_pressure_pa", trajectory.peak_dynamic_pressure_pa, " Pa"),
            ("flight_duration_s", trajectory.flight_duration_s, " s"),
            ("final_altitude_m", trajectory.final_altitude_m, " m"),
            ("final_velocity_m_s", trajectory.final_velocity_m_s, " m/s"),
            ("total_downrange_m", trajectory.total_downrange_m, " m"),
            ("terminated_reason", trajectory.terminated_reason, ""),
        ]
        for name, value, unit in rows:
            lines.append(f"| {name} | {value}{unit} |")

        lines.append("")
        lines.append("## Plasma Sheath Summary")
        lines.append("")
        lines.append("| Field | Value |")
        lines.append("| --- | --- |")
        plasma_rows = [
            ("peak_post_shock_temp_k", plasma.peak_post_shock_temp_k, " K"),
            ("peak_electron_density_m3", plasma.peak_electron_density_m3, " m^-3"),
            ("peak_plasma_freq_hz", plasma.peak_plasma_freq_hz, " Hz"),
            ("peak_plasma_altitude_m", plasma.peak_plasma_altitude_m, " m"),
            ("peak_plasma_time_s", plasma.peak_plasma_time_s, " s"),
        ]
        for name, value, unit in plasma_rows:
            lines.append(f"| {name} | {value:.6g}{unit} |")
        for band in config.comms.bands:
            lines.append(
                f"| peak_attenuation_db [{band}] | "
                f"{plasma.peak_attenuation_for(band):.3f} dB |"
            )

        lines.append("")
        lines.append("## RF Blackout Windows")
        lines.append("")
        lines.append(
            "| band | nominal_freq_hz | peak_attenuation_db | "
            "is_blacked_out | blackout_duration_s | degraded_duration_s | "
            "entry_time_s | exit_time_s | entry_altitude_m | exit_altitude_m | "
            "exceeds_max_duration |"
        )
        lines.append(
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
        )
        for window in blackout.band_windows:
            def _render(value: Any) -> str:
                if value is None:
                    return "N/A"
                if isinstance(value, float):
                    return f"{value:.6g}"
                return str(value)

            lines.append(
                "| "
                + " | ".join(
                    [
                        window.band,
                        f"{window.nominal_freq_hz:.6g}",
                        f"{window.peak_attenuation_db:.6g}",
                        str(window.is_blacked_out),
                        f"{window.blackout_duration_s:.6g}",
                        f"{window.degraded_duration_s:.6g}",
                        _render(window.entry_time_s),
                        _render(window.exit_time_s),
                        _render(window.entry_altitude_m),
                        _render(window.exit_altitude_m),
                        str(window.exceeds_max_duration),
                    ]
                )
                + " |"
            )

        lines.append("")
        lines.append("## TPS & Overall Status")
        lines.append("")
        lines.append("| Field | Value |")
        lines.append("| --- | --- |")
        status_rows = [
            ("peak_heat_flux_w_m2", f"{blackout.peak_heat_flux_w_m2:.3f} W/m^2"),
            ("max_allowable_heat_flux_w_m2", f"{blackout.max_allowable_heat_flux_w_m2:.3f} W/m^2"),
            ("heat_flux_margin_w_m2", f"{blackout.heat_flux_margin_w_m2:.3f} W/m^2"),
            ("exceeds_heat_flux_limit", str(blackout.exceeds_heat_flux_limit)),
            ("has_continuous_link", str(blackout.has_continuous_link)),
            ("any_band_exceeds_duration", str(blackout.any_band_exceeds_duration)),
            ("comms_status", blackout.comms_status),
            ("recommendation", blackout.recommendation),
        ]
        for name, value in status_rows:
            lines.append(f"| {name} | {value} |")

        lines.append("")
        return "\n".join(lines)


def run_assessment(config: MissionConfig) -> BlackoutReport:
    """Run trajectory, plasma, and blackout screening for ``config``.

    Returns a fully populated :class:`BlackoutReport`.
    """
    trajectory = simulate_trajectory(config)
    plasma = analyze_plasma(config, trajectory=trajectory)
    blackout = assess_blackout(
        config, trajectory=trajectory, plasma=plasma
    )
    return BlackoutReport(
        config=config,
        trajectory=trajectory,
        plasma=plasma,
        blackout=blackout,
    )


def format_summary(report: BlackoutReport) -> str:
    """Render a concise ASCII-safe plain-text summary for stdout."""
    lines: list[str] = []
    config = report.config
    trajectory = report.trajectory
    plasma = report.plasma
    blackout = report.blackout

    lines.append(f"Mission: {config.mission_name}")
    lines.append(f"Atmosphere: {config.entry.atmosphere_profile}")
    lines.append(f"Bands: {', '.join(config.comms.bands)}")
    lines.append("")
    lines.append("Trajectory & Heating:")
    lines.append(
        f"  ballistic_coeff = {trajectory.ballistic_coeff_kg_m2:.3f} kg/m^2"
    )
    lines.append(
        f"  peak_heat_flux = {trajectory.peak_heat_flux_w_m2:.3f} W/m^2 "
        f"at {trajectory.peak_heat_flux_altitude_m:.1f} m, "
        f"t = {trajectory.peak_heat_flux_time_s:.2f} s"
    )
    lines.append(
        f"  total_heat_load = {trajectory.total_heat_load_j_m2:.3f} J/m^2"
    )
    lines.append(
        f"  peak_deceleration = {trajectory.peak_deceleration_g:.3f} g "
        f"at {trajectory.peak_deceleration_altitude_m:.1f} m"
    )
    lines.append(
        f"  peak_dynamic_pressure = {trajectory.peak_dynamic_pressure_pa:.3f} Pa"
    )
    lines.append(
        f"  flight_duration = {trajectory.flight_duration_s:.2f} s, "
        f"final_altitude = {trajectory.final_altitude_m:.1f} m, "
        f"final_velocity = {trajectory.final_velocity_m_s:.1f} m/s, "
        f"downrange = {trajectory.total_downrange_m:.1f} m"
    )
    lines.append(
        f"  terminated_reason = {trajectory.terminated_reason}"
    )
    lines.append("")
    lines.append("Plasma Sheath:")
    lines.append(
        f"  peak_post_shock_temp = {plasma.peak_post_shock_temp_k:.1f} K"
    )
    lines.append(
        f"  peak_electron_density = {plasma.peak_electron_density_m3:.3e} m^-3"
    )
    lines.append(
        f"  peak_plasma_freq = {plasma.peak_plasma_freq_hz / 1e9:.3f} GHz "
        f"at {plasma.peak_plasma_altitude_m:.1f} m, "
        f"t = {plasma.peak_plasma_time_s:.2f} s"
    )
    for band in config.comms.bands:
        lines.append(
            f"  peak_attenuation [{band}] = "
            f"{plasma.peak_attenuation_for(band):.2f} dB"
        )
    lines.append("")
    lines.append("TPS & Status:")
    lines.append(
        f"  heat_flux_margin = {blackout.heat_flux_margin_w_m2:.3f} W/m^2 "
        f"(limit exceeded: {blackout.exceeds_heat_flux_limit})"
    )
    lines.append(f"  has_continuous_link = {blackout.has_continuous_link}")
    lines.append(
        f"  longest_blackout_band = {blackout.longest_blackout_band} "
        f"({blackout.longest_blackout_duration_s:.2f} s)"
    )
    lines.append(
        f"  any_band_exceeds_duration = {blackout.any_band_exceeds_duration}"
    )
    lines.append("")
    lines.append(f"Overall status: {blackout.comms_status}")
    lines.append(f"Recommendation: {blackout.recommendation}")
    return "\n".join(lines)
