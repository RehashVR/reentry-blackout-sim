"""Re-entry blackout trade-study sweep for the default LEO capsule baseline.

Writes three screening PNG figures to ``outputs/``:
  attenuation_vs_altitude.png, heating_and_plasma_profile.png,
  blackout_vs_entry_angle.png.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reentry_blackout_sim.config import MissionConfig
from reentry_blackout_sim.constants import RF_BANDS
from reentry_blackout_sim.report import BlackoutReport, run_assessment

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "default_leo_capsule.yaml"
OUTPUTS_DIR = REPO_ROOT / "outputs"

DPI = 180
FLOOR_DB = 1e-2
PLASMA_FLOOR_GHZ = 0.1


def attenuation_vs_altitude(report: BlackoutReport) -> Path:
    """RF attenuation (dB, log) vs altitude (km, inverted) per band."""
    config = report.config
    plasma = report.plasma
    altitudes_km = [p.altitude_m / 1000.0 for p in plasma.points]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for band in config.comms.bands:
        series = [max(a, FLOOR_DB) for a in plasma.attenuation_series_db(band)]
        ax.plot(altitudes_km, series, label=band, linewidth=1.5)
    ax.axhline(
        config.comms.blackout_attenuation_db,
        color="black",
        linestyle="--",
        linewidth=1,
        label=f"blackout {config.comms.blackout_attenuation_db:g} dB",
    )
    ax.axhline(
        config.comms.link_margin_degraded_db,
        color="gray",
        linestyle="--",
        linewidth=1,
        label=f"degraded {config.comms.link_margin_degraded_db:g} dB",
    )
    ax.axvline(
        plasma.peak_plasma_altitude_m / 1000.0,
        color="red",
        linestyle=":",
        linewidth=1.5,
        label=f"peak plasma {plasma.peak_plasma_altitude_m / 1000.0:.1f} km",
    )
    ax.set_yscale("log")
    ax.set_ylim(bottom=FLOOR_DB)
    ax.set_xlim(105.0, 15.0)
    ax.set_xlabel("Altitude (km, descent left to right)")
    ax.set_ylabel("RF attenuation (dB, log)")
    ax.set_title("RF attenuation vs altitude — baseline LEO capsule")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = OUTPUTS_DIR / "attenuation_vs_altitude.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


def heating_and_plasma_profile(report: BlackoutReport) -> Path:
    """Stacked time-history: plasma frequency (top) and heat flux (bottom)."""
    trajectory = report.trajectory
    plasma = report.plasma
    vehicle = report.config.vehicle
    times_s = [p.time_s for p in trajectory.points]
    plasma_ghz = [p.plasma_freq_hz / 1e9 for p in plasma.points]
    heat_flux_mw = [p.heat_flux_w_m2 / 1e6 for p in trajectory.points]
    limit_mw = vehicle.max_allowable_heat_flux_w_m2 / 1e6

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(8, 7), sharex=True
    )
    ax_top.plot(
        times_s,
        [max(v, PLASMA_FLOOR_GHZ) for v in plasma_ghz],
        label="antenna plasma frequency",
        color="C0",
        linewidth=1.5,
    )
    ax_top.set_yscale("log")
    ax_top.set_ylim(bottom=PLASMA_FLOOR_GHZ)
    for band in ("uhf", "s_band", "x_band", "ka_band"):
        f_ghz = RF_BANDS[band].nominal_freq_hz / 1e9
        ax_top.axhline(
            f_ghz,
            color="gray",
            linestyle="--",
            linewidth=1,
            label=f"{band} {f_ghz:g} GHz",
        )
    ax_top.set_ylabel("Plasma frequency (GHz, log)")
    ax_top.set_title(
        "Antenna plasma frequency and Sutton-Graves heat flux vs time"
    )
    ax_top.grid(True, which="both", alpha=0.3)
    ax_top.legend(fontsize=7, loc="upper right")

    ax_bot.plot(
        times_s, heat_flux_mw, label="stagnation heat flux", color="C1", linewidth=1.5
    )
    ax_bot.axhline(
        limit_mw, color="black", linestyle="--", linewidth=1,
        label=f"TPS limit {limit_mw:g} MW/m^2",
    )
    ax_bot.fill_between(
        times_s,
        heat_flux_mw,
        limit_mw,
        where=[h > limit_mw for h in heat_flux_mw],
        color="red",
        alpha=0.15,
        interpolate=True,
    )
    ax_bot.set_xlabel("Time (s)")
    ax_bot.set_ylabel("Heat flux (MW/m^2)")
    ax_bot.grid(True, alpha=0.3)
    ax_bot.legend(fontsize=8)
    fig.tight_layout()
    out = OUTPUTS_DIR / "heating_and_plasma_profile.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


def blackout_vs_entry_angle(config) -> Path:
    """Per-band blackout duration (s) vs initial flight-path angle (deg)."""
    angles = np.linspace(-14.0, -4.0, 21)
    bands = list(config.comms.bands)
    durations = {band: [] for band in bands}
    for angle in angles:
        entry = config.entry.model_copy(
            update={"initial_flight_path_angle_deg": float(angle)}
        )
        sweep_config = config.model_copy(update={"entry": entry})
        sweep_report = run_assessment(sweep_config)
        window_by_band = {w.band: w for w in sweep_report.blackout.band_windows}
        for band in bands:
            durations[band].append(window_by_band[band].blackout_duration_s)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for band in bands:
        ax.plot(
            angles,
            durations[band],
            marker="o",
            markersize=3,
            linewidth=1.5,
            label=band,
        )
    ax.axhline(
        config.comms.max_blackout_duration_s,
        color="black",
        linestyle="--",
        linewidth=1,
        label=f"max duration {config.comms.max_blackout_duration_s:g} s",
    )
    ax.axvline(
        -6.5, color="red", linestyle="--", linewidth=1, label="baseline angle -6.5 deg"
    )
    ax.set_xlabel("Initial flight-path angle (deg)")
    ax.set_ylabel("Blackout duration (s)")
    ax.set_title("Blackout duration vs entry angle — earth_exponential")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = OUTPUTS_DIR / "blackout_vs_entry_angle.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    config = MissionConfig.from_yaml(CONFIG_PATH)
    report = run_assessment(config)
    f1 = attenuation_vs_altitude(report)
    f2 = heating_and_plasma_profile(report)
    f3 = blackout_vs_entry_angle(config)
    print(
        f"Wrote 3 figures to {OUTPUTS_DIR}: {f1.name}, {f2.name}, {f3.name}"
    )


if __name__ == "__main__":
    main()
