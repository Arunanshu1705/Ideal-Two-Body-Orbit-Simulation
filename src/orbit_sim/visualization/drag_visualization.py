"""Publication-quality visualizations for Stage 5 (J2 + atmospheric drag).

Generates all 18 required figures under ``results/atmospheric_drag/plots/``
at 300 DPI. Earth spheres are drawn at true physical scale (R_E = 6,371 km).
Osculating element plots are explicitly labeled as instantaneous osculating
elements.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from orbit_sim.atmospheres import atmosphere as atm
from orbit_sim.experiments import drag_experiments as de
from orbit_sim.perturbations import drag_physics as dp
from orbit_sim.core.config import EARTH_RADIUS

PLOTS_DIR = de.PLOTS_DIR
M_TO_KM = 1.0e-3
S_TO_DAY = 1.0 / 86400.0


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def _draw_earth_3d(ax):
    r_km = EARTH_RADIUS * M_TO_KM
    u = np.linspace(0.0, 2.0 * np.pi, 32)
    v = np.linspace(0.0, np.pi, 24)
    x = r_km * np.outer(np.cos(u), np.sin(v))
    y = r_km * np.outer(np.sin(u), np.sin(v))
    z = r_km * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(x, y, z, color="#1f77b4", alpha=0.45, linewidth=0.2, edgecolor="#0b3c5d")


def _set_equal_3d(ax, pos_km):
    lim = max(float(np.max(np.abs(pos_km))) * 1.05, EARTH_RADIUS * M_TO_KM * 1.2)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1))


def _plot_3d_orbit(res, title, label, color, path):
    idx = np.unique(np.linspace(0, len(res.time) - 1, min(len(res.time), 2500), dtype=int))
    pos_km = res.positions[idx] * M_TO_KM
    fig = plt.figure(figsize=(7.5, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    _draw_earth_3d(ax)
    ax.plot(pos_km[:, 0], pos_km[:, 1], pos_km[:, 2], color=color, linewidth=0.75, alpha=0.85, label=label)
    _set_equal_3d(ax, pos_km)
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_zlabel("z (km)")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    return _save(fig, path)


def generate_all_drag_plots(main_rows, sens_rows, outputs):
    """Generate all 18 Stage-5 figures and return dict of name -> Path."""
    plots = {}

    res_j2, ana_j2 = outputs["j2_e0.0_i45.0_50p"]
    res_nom, ana_nom = outputs["j2drag_nominal_e0.0_i45.0_50p"]
    res_high, ana_high = outputs["j2drag_high_e0.0_i45.0_50p"]
    res_low, ana_low = outputs["j2drag_low_e0.0_i45.0_50p"]
    res_e01, ana_e01 = outputs["j2drag_nominal_e0.1_i45.0_50p"]
    res_long, ana_long = outputs["long_high_200p"]

    # 1. 3D orbit under J2 only
    plots["01_3d_orbit_j2_only"] = _plot_3d_orbit(
        res_j2, "3-D Orbit Under J2 Only (e=0, i=45°, 50 Orbits, True Scale)",
        "J2 Only", "#1f77b4", PLOTS_DIR / "01_3d_orbit_j2_only.png",
    )

    # 2. 3D orbit under J2 + atmospheric drag (200p high density)
    plots["02_3d_orbit_j2_plus_drag"] = _plot_3d_orbit(
        res_long, "3-D Orbit Under J2 + High Drag (e=0, i=45°, 200 Orbits, True Scale)",
        "J2 + High Drag", "#d62728", PLOTS_DIR / "02_3d_orbit_j2_plus_drag.png",
    )

    # 3. Altitude vs time
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for ana, lbl, col in (
        (ana_j2, "J2 Only", "#1f77b4"),
        (ana_nom, "J2 + Nominal Drag", "#2ca02c"),
        (ana_high, "J2 + High Drag", "#d62728"),
    ):
        ax.plot(ana["time_s"] * S_TO_DAY, ana["altitude_m"] * M_TO_KM, color=col, linewidth=1.2, label=lbl)
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Instantaneous Altitude (km)")
    ax.set_title("Orbital Altitude Evolution (e = 0.0, i = 45°, 50 Orbits)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)
    plots["03_altitude_vs_time"] = _save(fig, PLOTS_DIR / "03_altitude_vs_time.png")

    # 4. Semi-major axis vs time
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for ana, lbl, col in (
        (ana_j2, "J2 Only", "#1f77b4"),
        (ana_nom, "J2 + Nominal Drag", "#2ca02c"),
        (ana_high, "J2 + High Drag", "#d62728"),
    ):
        ax.plot(ana["time_s"] * S_TO_DAY, (ana["a_m"] - EARTH_RADIUS) * M_TO_KM, color=col, linewidth=1.2, label=lbl)
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Instantaneous Osculating (a - R_E) (km)")
    ax.set_title("Osculating Semi-Major Axis Decay (e = 0.0, i = 45°, 50 Orbits)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)
    plots["04_semi_major_axis_vs_time"] = _save(fig, PLOTS_DIR / "04_semi_major_axis_vs_time.png")

    # 5. Eccentricity vs time (e=0.1, i=45)
    _, ana_j2_e01 = outputs["j2_e0.1_i45.0_50p"]
    _, ana_high_e01 = outputs["j2drag_high_e0.1_i45.0_50p"]
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for ana, lbl, col in (
        (ana_j2_e01, "J2 Only (e0=0.1)", "#1f77b4"),
        (ana_e01, "J2 + Nominal Drag (e0=0.1)", "#2ca02c"),
        (ana_high_e01, "J2 + High Drag (e0=0.1)", "#d62728"),
    ):
        ax.plot(ana["time_s"] * S_TO_DAY, ana["e"], color=col, linewidth=1.1, label=lbl)
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Instantaneous Osculating Eccentricity e")
    ax.set_title("Osculating Eccentricity Evolution (e0 = 0.1, i = 45°, 50 Orbits)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)
    plots["05_eccentricity_vs_time"] = _save(fig, PLOTS_DIR / "05_eccentricity_vs_time.png")

    # 6. Mechanical energy vs time
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for ana, lbl, col in (
        (ana_j2, "J2 Only", "#1f77b4"),
        (ana_nom, "J2 + Nominal Drag", "#2ca02c"),
        (ana_high, "J2 + High Drag", "#d62728"),
    ):
        ax.plot(ana["time_s"] * S_TO_DAY, ana["epsilon_J_per_kg"] * 1e-6, color=col, linewidth=1.3, label=lbl)
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Specific Mechanical Energy ε (MJ/kg)")
    ax.set_title("Specific Mechanical Energy Over 50 Orbits (e = 0.0, i = 45°)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)
    plots["06_mechanical_energy_vs_time"] = _save(fig, PLOTS_DIR / "06_mechanical_energy_vs_time.png")

    # 7. Mechanical energy change vs time
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for ana, lbl, col in (
        (ana_j2, "J2 Only", "#1f77b4"),
        (ana_low, "J2 + Low Drag", "#9467bd"),
        (ana_nom, "J2 + Nominal Drag", "#2ca02c"),
        (ana_high, "J2 + High Drag", "#d62728"),
    ):
        ax.plot(ana["time_s"] * S_TO_DAY, ana["delta_epsilon_J_per_kg"] * 1e-3, color=col, linewidth=1.3, label=lbl)
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Mechanical Energy Change Δε (kJ/kg)")
    ax.set_title("Cumulative Specific Energy Loss Under Drag (e = 0.0, i = 45°, 50 Orbits)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)
    plots["07_mechanical_energy_change_vs_time"] = _save(fig, PLOTS_DIR / "07_mechanical_energy_change_vs_time.png")

    # 8. Angular momentum magnitude vs time
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for ana, lbl, col in (
        (ana_j2, "J2 Only", "#1f77b4"),
        (ana_nom, "J2 + Nominal Drag", "#2ca02c"),
        (ana_high, "J2 + High Drag", "#d62728"),
    ):
        ax.plot(ana["time_s"] * S_TO_DAY, (ana["h_mag"] - ana["h_mag"][0]) * 1e-6, color=col, linewidth=1.2, label=lbl)
    ax.set_xlabel("Time (days)")
    ax.set_ylabel(r"$\Delta |\mathbf{h}|$ ($\mathrm{km^2/s}$)")
    ax.set_title("Angular Momentum Magnitude Change (e = 0.0, i = 45°, 50 Orbits)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)
    plots["08_angular_momentum_mag_vs_time"] = _save(fig, PLOTS_DIR / "08_angular_momentum_mag_vs_time.png")

    # 9. h_z vs time
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for ana, lbl, col in (
        (ana_j2, "J2 Only (Conserved)", "#1f77b4"),
        (ana_nom, "J2 + Nominal Drag", "#2ca02c"),
        (ana_high, "J2 + High Drag", "#d62728"),
    ):
        ax.plot(ana["time_s"] * S_TO_DAY, (ana["h_z"] - ana["h_z"][0]) * 1e-6, color=col, linewidth=1.2, label=lbl)
    ax.set_xlabel("Time (days)")
    ax.set_ylabel(r"$\Delta h_z$ ($\mathrm{km^2/s}$)")
    ax.set_title(r"Axial Angular Momentum ($h_z$) Decay Under Drag (e = 0.0, i = 45°)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)
    plots["09_hz_vs_time"] = _save(fig, PLOTS_DIR / "09_hz_vs_time.png")

    # 10. Atmospheric density vs altitude
    alts_m = np.linspace(150e3, 800e3, 200)
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for name, col in (("low", "#9467bd"), ("nominal", "#2ca02c"), ("high", "#d62728")):
        cfg = atm.get_atmosphere_config(name)
        rhos = [atm.atmospheric_density(h, cfg) for h in alts_m]
        ax.semilogy(alts_m * M_TO_KM, rhos, color=col, linewidth=1.5, label=f"{name.title()} (H={cfg.scale_height_m*1e-3:.1f} km)")
    ax.set_xlabel("Altitude (km)")
    ax.set_ylabel(r"Atmospheric Density $\rho$ ($\mathrm{kg/m^3}$)")
    ax.set_title("Exponential Atmospheric Density Profiles (Anchored at 400 km)")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)
    plots["10_density_vs_altitude"] = _save(fig, PLOTS_DIR / "10_density_vs_altitude.png")

    # 11. Drag acceleration magnitude vs altitude (for circular speed at each h)
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    sat0 = dp.SatelliteDragConfig()
    for name, col in (("low", "#9467bd"), ("nominal", "#2ca02c"), ("high", "#d62728")):
        cfg = atm.get_atmosphere_config(name)
        mags = []
        for h in alts_m:
            r_m = EARTH_RADIUS + h
            v_circ = np.sqrt(3.98589196e14 / r_m)
            ad = dp.drag_acceleration_3d([r_m, 0.0, 0.0], [0.0, v_circ, 0.0], atm_config=cfg, sat_config=sat0)
            mags.append(float(np.linalg.norm(ad)))
        ax.semilogy(alts_m * M_TO_KM, mags, color=col, linewidth=1.5, label=f"{name.title()} Density")
    ax.set_xlabel("Altitude (km)")
    ax.set_ylabel(r"Drag Acceleration $|a_{\mathrm{drag}}|$ ($\mathrm{m/s^2}$)")
    ax.set_title("Drag Acceleration Magnitude vs. Altitude (Prograde Equatorial Circular Speed)")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)
    plots["11_drag_accel_vs_altitude"] = _save(fig, PLOTS_DIR / "11_drag_accel_vs_altitude.png")

    # 12. Drag acceleration magnitude vs time (e=0.1, i=45, nominal)
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax.semilogy(ana_e01["time_s"] * S_TO_DAY, np.maximum(ana_e01["drag_accel_mag_mps2"], 1e-16),
                color="#2ca02c", linewidth=1.0, label="e = 0.1, Nominal Density")
    ax.semilogy(ana_high["time_s"] * S_TO_DAY, np.maximum(ana_high["drag_accel_mag_mps2"], 1e-16),
                color="#d62728", linewidth=1.1, label="e = 0.0, High Density")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel(r"Drag Acceleration $|a_{\mathrm{drag}}|$ ($\mathrm{m/s^2}$)")
    ax.set_title("Drag Acceleration Magnitude Over 50 Orbits")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)
    plots["12_drag_accel_vs_time"] = _save(fig, PLOTS_DIR / "12_drag_accel_vs_time.png")

    # 13. Low-, nominal-, and high-density orbit comparison
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for ana, lbl, col in (
        (ana_low, "Low Density", "#9467bd"),
        (ana_nom, "Nominal Density", "#2ca02c"),
        (ana_high, "High Density", "#d62728"),
    ):
        ax.plot(ana["time_s"] * S_TO_DAY, (ana["a_m"] - ana["a_m"][0]) * M_TO_KM, color=col, linewidth=1.4, label=lbl)
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Semi-Major Axis Change Δa (km)")
    ax.set_title("Low-, Nominal-, and High-Density Orbital Decay (e = 0.0, i = 45°, 50p)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)
    plots["13_density_scenarios_comparison"] = _save(fig, PLOTS_DIR / "13_density_scenarios_comparison.png")

    # 14. Area-to-mass ratio sensitivity (time series)
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for area, col in ((1.0, "#1f77b4"), (2.0, "#2ca02c"), (5.0, "#ff7f0e"), (10.0, "#d62728")):
        _, ana_s = outputs[f"sens_area_m2_{area:g}"]
        ax.plot(ana_s["time_s"] * S_TO_DAY, (ana_s["a_m"] - ana_s["a_m"][0]) * M_TO_KM,
                color=col, linewidth=1.3, label=f"A/m = {area/500.0:.4f} m²/kg (A={area:g} m²)")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Semi-Major Axis Change Δa (km)")
    ax.set_title("Area-to-Mass Ratio Sensitivity (Nominal Density, e = 0.0, i = 45°, 50p)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)
    plots["14_area_to_mass_sensitivity"] = _save(fig, PLOTS_DIR / "14_area_to_mass_sensitivity.png")

    # 15. Drag coefficient sensitivity
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for cd, col in ((1.5, "#1f77b4"), (2.2, "#2ca02c"), (3.0, "#d62728")):
        _, ana_c = outputs[f"sens_cd_{cd:g}"]
        ax.plot(ana_c["time_s"] * S_TO_DAY, (ana_c["a_m"] - ana_c["a_m"][0]) * M_TO_KM,
                color=col, linewidth=1.3, label=f"Cd = {cd:g}")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Semi-Major Axis Change Δa (km)")
    ax.set_title("Drag Coefficient Sensitivity (Nominal Density, e = 0.0, i = 45°, 50p)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)
    plots["15_cd_sensitivity"] = _save(fig, PLOTS_DIR / "15_cd_sensitivity.png")

    # 16. RK4 vs RK45 numerical comparison (e=0.0, i=45, 50p)
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    comp_rows = [
        r for r in main_rows
        if r["status"] == "ok" and r["e"] == 0.0 and r["inc_deg"] == 45.0
        and r["n_periods"] == 50 and r["atm_scenario"] == "nominal" and r["include_drag"]
    ]
    labels = [f"{r['method']}\n({r['config_label']})" for r in comp_rows]
    runtimes = [r["runtime_s"] for r in comp_rows]
    nfevs = [r["nfev"] for r in comp_rows]
    x = np.arange(len(comp_rows))
    ax.bar(x, runtimes, color=["#ff7f0e" if r["method"] == "rk4" else "#1f77b4" for r in comp_rows], alpha=0.85)
    for xi, rt, nf in zip(x, runtimes, nfevs):
        ax.text(xi, rt * 1.02, f"{nf:,}\nevals", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Wall-Clock Runtime (s)")
    ax.set_title("RK4 vs. RK45 Runtime & Evaluation Count (J2 + Nominal Drag, 50p)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    plots["16_rk4_vs_rk45_comparison"] = _save(fig, PLOTS_DIR / "16_rk4_vs_rk45_comparison.png")

    # 17. Orbital decay vs initial altitude
    alt_rows = [r for r in sens_rows if r["swept_param"] == "altitude_km" and r["status"] == "ok"]
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    alts = [r["swept_value"] for r in alt_rows]
    decays = [abs(r["delta_a_m"]) * M_TO_KM for r in alt_rows]
    ax.semilogy(alts, np.maximum(decays, 1e-6), marker="o", color="#d62728", linewidth=1.5)
    ax.set_xlabel("Initial Altitude (km)")
    ax.set_ylabel("Semi-Major Axis Decay |Δa| Over 50 Orbits (km)")
    ax.set_title("Orbital Decay vs. Initial Altitude (Nominal Exponential Atmosphere)")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    plots["17_decay_vs_initial_altitude"] = _save(fig, PLOTS_DIR / "17_decay_vs_initial_altitude.png")

    # 18. Orbital decay vs area-to-mass ratio
    am_rows = sorted(
        [r for r in sens_rows if r["swept_param"] in ("area_m2", "mass_kg") and r["status"] == "ok"],
        key=lambda r: r["area_to_mass"],
    )
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ams = [r["area_to_mass"] for r in am_rows]
    decays_am = [abs(r["delta_a_m"]) * M_TO_KM for r in am_rows]
    ax.plot(ams, decays_am, marker="s", color="#2ca02c", linewidth=1.5)
    ax.set_xlabel("Area-to-Mass Ratio A/m (m²/kg)")
    ax.set_ylabel("Semi-Major Axis Decay |Δa| Over 50 Orbits (km)")
    ax.set_title("Orbital Decay vs. Area-to-Mass Ratio (Nominal Density, 50 Orbits)")
    ax.grid(True, linestyle=":", alpha=0.5)
    plots["18_decay_vs_area_to_mass"] = _save(fig, PLOTS_DIR / "18_decay_vs_area_to_mass.png")

    return plots
