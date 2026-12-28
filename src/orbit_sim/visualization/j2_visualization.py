"""Publication-quality 3-D and J2 precession visualizations (300 DPI).

Generates all 14 required figures under ``results/j2_experiments/plots/``.
Earth spheres are drawn at true physical scale (R_E = 6,371 km).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from orbit_sim.three_dimensional import integrators_3d as i3d
from orbit_sim.perturbations import j2_analysis as j2a
from orbit_sim.experiments import j2_experiments as j2e
from orbit_sim.core.config import EARTH_RADIUS

PLOTS_DIR = j2e.PLOTS_DIR
M_TO_KM = 1.0e-3
S_TO_DAY = 1.0 / 86400.0

METHOD_STYLE = {
    "euler": dict(color="#d62728", label="Explicit Euler", linestyle="-", marker="o"),
    "rk4": dict(color="#ff7f0e", label="Classical RK4", linestyle="-", marker="s"),
    "rk45": dict(color="#1f77b4", label="Adaptive RK45", linestyle="--", marker="^"),
    "velocity_verlet": dict(color="#2ca02c", label="Velocity Verlet (Symplectic)", linestyle="-", marker="D"),
}


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def _draw_earth_3d(ax):
    """Draw Earth sphere at true scale (R_E in km)."""
    r_km = EARTH_RADIUS * M_TO_KM
    u = np.linspace(0.0, 2.0 * np.pi, 32)
    v = np.linspace(0.0, np.pi, 24)
    x = r_km * np.outer(np.cos(u), np.sin(v))
    y = r_km * np.outer(np.sin(u), np.sin(v))
    z = r_km * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(x, y, z, color="#1f77b4", alpha=0.45, linewidth=0.2, edgecolor="#0b3c5d")


def _set_equal_3d(ax, positions_km):
    lim = float(np.max(np.abs(positions_km))) * 1.05
    lim = max(lim, EARTH_RADIUS * M_TO_KM * 1.2)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1))


def _sample_idx(n, max_pts=1500):
    if n <= max_pts:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, max_pts, dtype=int))


def plot_01_3d_trajectory(outputs, path=None):
    """1. 3D satellite trajectory around Earth (e=0.3, i=45 deg, J2, 50 periods)."""
    path = Path(path) if path else PLOTS_DIR / "01_3d_trajectory_earth.png"
    res, _, _ = outputs[(0.3, 45.0, "velocity_verlet", 10.0, True)]
    idx = _sample_idx(len(res.time), 2500)
    pos_km = res.positions[idx] * M_TO_KM

    fig = plt.figure(figsize=(7.5, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    _draw_earth_3d(ax)
    ax.plot(pos_km[:, 0], pos_km[:, 1], pos_km[:, 2], color="#2ca02c", linewidth=0.7, alpha=0.85,
            label="J2 Trajectory (e=0.3, i=45°, 50p)")
    _set_equal_3d(ax, pos_km)
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_zlabel("z (km)")
    ax.set_title("3-D Satellite Trajectory Under J2 Perturbation (True Earth Scale)")
    ax.legend(loc="upper right", fontsize=8)
    return _save(fig, path)


def plot_02_3d_circular_inclined(outputs, path=None):
    """2. 3D circular inclined orbit (e=0.0, i=45 deg, J2)."""
    path = Path(path) if path else PLOTS_DIR / "02_3d_circular_inclined.png"
    res, _, _ = outputs[(0.0, 45.0, "velocity_verlet", 10.0, True)]
    idx = _sample_idx(len(res.time), 2000)
    pos_km = res.positions[idx] * M_TO_KM

    fig = plt.figure(figsize=(7.5, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    _draw_earth_3d(ax)
    ax.plot(pos_km[:, 0], pos_km[:, 1], pos_km[:, 2], color="#1f77b4", linewidth=0.8, alpha=0.85,
            label="Circular Inclined Orbit (e=0, i=45°, 50p)")
    _set_equal_3d(ax, pos_km)
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_zlabel("z (km)")
    ax.set_title("3-D Circular Inclined Orbit (400 km Altitude, True Scale)")
    ax.legend(loc="upper right", fontsize=8)
    return _save(fig, path)


def plot_03_3d_elliptical_inclined(outputs, path=None):
    """3. 3D elliptical inclined orbit (e=0.3, i=63.435 deg, J2)."""
    path = Path(path) if path else PLOTS_DIR / "03_3d_elliptical_inclined.png"
    res, _, _ = outputs[(0.3, 63.435, "velocity_verlet", 10.0, True)]
    idx = _sample_idx(len(res.time), 2500)
    pos_km = res.positions[idx] * M_TO_KM

    fig = plt.figure(figsize=(7.5, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    _draw_earth_3d(ax)
    ax.plot(pos_km[:, 0], pos_km[:, 1], pos_km[:, 2], color="#ff7f0e", linewidth=0.7, alpha=0.85,
            label="Elliptical Orbit (e=0.3, i=63.435°, 50p)")
    _set_equal_3d(ax, pos_km)
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_zlabel("z (km)")
    ax.set_title("3-D Elliptical Orbit at Critical Inclination (True Earth Scale)")
    ax.legend(loc="upper right", fontsize=8)
    return _save(fig, path)


def plot_04_newtonian_vs_j2(outputs, path=None):
    """4. Comparison of Newtonian (J2=0) and J2 trajectories (e=0.1, i=45 deg)."""
    path = Path(path) if path else PLOTS_DIR / "04_newtonian_vs_j2_trajectory.png"
    res_n, _, _ = outputs[(0.1, 45.0, "velocity_verlet", 10.0, False)]
    res_j, _, _ = outputs[(0.1, 45.0, "velocity_verlet", 10.0, True)]
    idx_n = _sample_idx(len(res_n.time), 2000)
    idx_j = _sample_idx(len(res_j.time), 2000)

    fig = plt.figure(figsize=(7.5, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    _draw_earth_3d(ax)
    pn = res_n.positions[idx_n] * M_TO_KM
    pj = res_j.positions[idx_j] * M_TO_KM
    ax.plot(pn[:, 0], pn[:, 1], pn[:, 2], color="#1f77b4", linewidth=1.0, alpha=0.8, label="Newtonian (J2=0)")
    ax.plot(pj[:, 0], pj[:, 1], pj[:, 2], color="#d62728", linewidth=0.7, alpha=0.7, label="Newtonian + J2")
    _set_equal_3d(ax, pj)
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_zlabel("z (km)")
    ax.set_title("Newtonian vs. J2-Perturbed 3-D Trajectory (e=0.1, i=45°, 50p)")
    ax.legend(loc="upper right", fontsize=8)
    return _save(fig, path)


def plot_05_raan_vs_time(outputs, path=None):
    """5. RAAN versus time across inclinations (e=0.1, Velocity Verlet dt=10s)."""
    path = Path(path) if path else PLOTS_DIR / "05_raan_vs_time.png"
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for inc in (30.0, 45.0, 63.435):
        _, prec, _ = outputs[(0.1, inc, "velocity_verlet", 10.0, True)]
        h = prec["history"]
        ax.plot(h["time_s"] * S_TO_DAY, np.degrees(h["raan_unwrapped_rad"]),
                linewidth=1.3, label=f"i = {inc:g}° (num={prec['raan_num_deg_day']:.3f}°/d)")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Unwrapped RAAN Ω (deg)")
    ax.set_title("Secular RAAN Precession Over 50 Orbits (e = 0.1, Velocity Verlet dt = 10 s)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)
    return _save(fig, path)


def plot_06_argp_vs_time(outputs, path=None):
    """6. Argument of perigee versus time across inclinations (e=0.1, Velocity Verlet dt=10s)."""
    path = Path(path) if path else PLOTS_DIR / "06_arg_perigee_vs_time.png"
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for inc in (30.0, 45.0, 63.435, 90.0):
        _, prec, _ = outputs[(0.1, inc, "velocity_verlet", 10.0, True)]
        h = prec["history"]
        ax.plot(h["time_s"] * S_TO_DAY, np.degrees(h["argp_unwrapped_rad"]),
                linewidth=1.3, label=f"i = {inc:g}° (num={prec['argp_num_deg_day']:.3f}°/d)")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Unwrapped Argument of Perigee ω (deg)")
    ax.set_title("Argument of Perigee Precession Over 50 Orbits (e = 0.1)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)
    return _save(fig, path)


def plot_07_raan_num_vs_analyt(outputs, path=None):
    """7. Numerical vs analytical RAAN precession (e=0.1, i=45 deg)."""
    path = Path(path) if path else PLOTS_DIR / "07_raan_numerical_vs_analytical.png"
    _, prec, _ = outputs[(0.1, 45.0, "velocity_verlet", 10.0, True)]
    h = prec["history"]
    t_days = h["time_s"] * S_TO_DAY
    raan_deg = np.degrees(h["raan_unwrapped_rad"])
    raan_analyt = raan_deg[0] + prec["raan_pred_deg_day"] * t_days

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax.plot(t_days, raan_deg, color="#2ca02c", linewidth=1.2, label="Numerical (Osculating + Short-Period)")
    ax.plot(t_days, raan_analyt, color="#1f77b4", linestyle="--", linewidth=1.5,
            label=f"Analytical J2 ({prec['raan_pred_deg_day']:.3f} °/day)")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("RAAN Ω (deg)")
    ax.set_title("Numerical vs. Analytical RAAN Precession (e = 0.1, i = 45°)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)
    return _save(fig, path)


def plot_08_argp_num_vs_analyt(outputs, path=None):
    """8. Numerical vs analytical argument of perigee precession (e=0.3, i=30 deg)."""
    path = Path(path) if path else PLOTS_DIR / "08_arg_perigee_numerical_vs_analytical.png"
    _, prec, _ = outputs[(0.3, 30.0, "velocity_verlet", 10.0, True)]
    h = prec["history"]
    t_days = h["time_s"] * S_TO_DAY
    argp_deg = np.degrees(h["argp_unwrapped_rad"])
    argp_analyt = argp_deg[0] + prec["argp_pred_deg_day"] * t_days

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax.plot(t_days, argp_deg, color="#ff7f0e", linewidth=1.2, label="Numerical (Osculating + Short-Period)")
    ax.plot(t_days, argp_analyt, color="#1f77b4", linestyle="--", linewidth=1.5,
            label=f"Analytical J2 ({prec['argp_pred_deg_day']:.3f} °/day)")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Argument of Perigee ω (deg)")
    ax.set_title("Numerical vs. Analytical Apsidal Precession (e = 0.3, i = 30°)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)
    return _save(fig, path)


def plot_09_total_energy_error(outputs, path=None):
    """9. Total energy error (with J2 potential) vs time (e=0.1, i=45 deg)."""
    path = Path(path) if path else PLOTS_DIR / "09_total_energy_error.png"
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for m, val in (("euler", 10.0), ("rk4", 10.0), ("rk45", 1e-8), ("velocity_verlet", 10.0)):
        res, _, cons = outputs[(0.1, 45.0, m, val, True)]
        idx = _sample_idx(len(res.time), 1500)
        rel_e = np.maximum(np.abs(cons["epsilon"][idx] - cons["epsilon"][0]) / abs(cons["epsilon"][0]), 1e-16)
        st = METHOD_STYLE[m]
        ax.semilogy(res.time[idx] * S_TO_DAY, rel_e, color=st["color"], linestyle=st["linestyle"],
                    linewidth=1.2, label=f"{st['label']} ({res.name})")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel(r"Relative Total Energy Error $|\Delta \varepsilon / \varepsilon_0|$")
    ax.set_title("Total Energy Conservation Under J2 Perturbation (e = 0.1, i = 45°, 50 Orbits)")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)
    return _save(fig, path)


def plot_10_hz_conservation(outputs, path=None):
    """10. h_z conservation vs time (e=0.1, i=45 deg)."""
    path = Path(path) if path else PLOTS_DIR / "10_hz_conservation.png"
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for m, val in (("euler", 10.0), ("rk4", 10.0), ("rk45", 1e-8), ("velocity_verlet", 10.0)):
        res, _, cons = outputs[(0.1, 45.0, m, val, True)]
        idx = _sample_idx(len(res.time), 1500)
        rel_hz = np.maximum(np.abs(cons["h_z"][idx] - cons["h_z"][0]) / abs(cons["h_z"][0]), 1e-16)
        st = METHOD_STYLE[m]
        ax.semilogy(res.time[idx] * S_TO_DAY, rel_hz, color=st["color"], linestyle=st["linestyle"],
                    linewidth=1.2, label=f"{st['label']} ({res.name})")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel(r"Relative $h_z$ Error $|h_z(t) - h_z(0)| / |h_z(0)|$")
    ax.set_title(r"Axial Angular Momentum ($h_z$) Conservation Under J2 (e = 0.1, i = 45°)")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)
    return _save(fig, path)


def _compute_accuracy_vs_ref(scen, n_periods=10):
    """Run high-accuracy RK45 (rtol=1e-12) reference for Plots 11 & 12."""
    duration = n_periods * scen["period_s"]
    ref = i3d.simulate_rk45_3d(scen["state0"], duration, rtol=1e-12, include_j2=True)
    t_eval = np.linspace(0.0, duration, 1001)
    p_ref = ref.dense(t_eval)[:3].T

    records = []
    for m in ("euler", "rk4", "velocity_verlet"):
        for dt in j2e.J2_FIXED_DTS:
            res, cfg, rt = j2e.run_j2_single(m, dt, scen, n_periods=n_periods, include_j2=True)
            interp = CubicHermiteSpline(res.time, res.positions, res.velocities)
            p_num = interp(t_eval)
            rms_err = float(np.sqrt(np.mean(np.sum((p_num - p_ref) ** 2, axis=1))))
            records.append(dict(method=m, label=cfg, runtime_s=rt, rms_pos_err_m=rms_err))
    for rtol in j2e.J2_RK45_RTOLS:
        res, cfg, rt = j2e.run_j2_single("rk45", rtol, scen, n_periods=n_periods, include_j2=True)
        p_num = res.dense(t_eval)[:3].T
        rms_err = float(np.sqrt(np.mean(np.sum((p_num - p_ref) ** 2, axis=1))))
        records.append(dict(method="rk45", label=cfg, runtime_s=rt, rms_pos_err_m=rms_err))
    return records


def plot_11_and_12_accuracy_runtime(path11=None, path12=None):
    """11. Integrator accuracy comparison & 12. Runtime vs trajectory error."""
    path11 = Path(path11) if path11 else PLOTS_DIR / "11_integrator_accuracy_comparison.png"
    path12 = Path(path12) if path12 else PLOTS_DIR / "12_runtime_vs_trajectory_error.png"
    scen = j2e.build_j2_scenario(0.1, 45.0)
    recs = _compute_accuracy_vs_ref(scen, n_periods=10)

    # Plot 11: bar/point comparison of RMS position error
    fig11, ax11 = plt.subplots(figsize=(9.0, 5.0))
    labels = [f"{r['method']}\n({r['label']})" for r in recs]
    errs_km = [max(r["rms_pos_err_m"] * M_TO_KM, 1e-9) for r in recs]
    colors = [METHOD_STYLE[r["method"]]["color"] for r in recs]
    ax11.bar(np.arange(len(recs)), errs_km, color=colors, alpha=0.85)
    ax11.set_yscale("log")
    ax11.set_xticks(np.arange(len(recs)))
    ax11.set_xticklabels(labels, rotation=35, ha="right", fontsize=7.5)
    ax11.set_ylabel("RMS Position Error vs RK45(1e-12) (km)")
    ax11.set_title("3-D J2 Integrator Trajectory Accuracy Comparison (e = 0.1, i = 45°, 10p)")
    ax11.grid(True, which="both", axis="y", linestyle=":", alpha=0.5)
    _save(fig11, path11)

    # Plot 12: runtime vs trajectory error
    fig12, ax12 = plt.subplots(figsize=(8.0, 5.0))
    for m in ("euler", "rk4", "rk45", "velocity_verlet"):
        sub = [r for r in recs if r["method"] == m]
        rt = [r["runtime_s"] for r in sub]
        err = [max(r["rms_pos_err_m"] * M_TO_KM, 1e-9) for r in sub]
        st = METHOD_STYLE[m]
        ax12.loglog(rt, err, color=st["color"], marker=st["marker"], linewidth=1.4, label=st["label"])
    ax12.set_xlabel("Wall-Clock Runtime (s)")
    ax12.set_ylabel("RMS Position Error vs RK45(1e-12) (km)")
    ax12.set_title("Runtime vs. 3-D J2 Trajectory Accuracy (e = 0.1, i = 45°, 10p)")
    ax12.grid(True, which="both", linestyle=":", alpha=0.5)
    ax12.legend(fontsize=8.5)
    _save(fig12, path12)
    return path11, path12


def plot_13_precession_error_vs_dt(rows, path=None):
    """13. Precession error vs time step (e=0.1, i=45 deg, 50 periods)."""
    path = Path(path) if path else PLOTS_DIR / "13_precession_error_vs_dt.png"
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), sharey=True)
    for m in ("euler", "rk4", "velocity_verlet"):
        sub = sorted(
            [r for r in rows if r["status"] == "ok" and r["include_j2"] and r["e"] == 0.1
             and r["inc_deg"] == 45.0 and r["method"] == m],
            key=lambda r: r["config_value"],
        )
        dts = [r["config_value"] for r in sub]
        raan_err = [max(abs(r["raan_abs_err_deg_day"]), 1e-8) for r in sub]
        argp_err = [max(abs(r["argp_abs_err_deg_day"]), 1e-8) for r in sub]
        st = METHOD_STYLE[m]
        axes[0].loglog(dts, raan_err, color=st["color"], marker=st["marker"], linewidth=1.4, label=st["label"])
        axes[1].loglog(dts, argp_err, color=st["color"], marker=st["marker"], linewidth=1.4, label=st["label"])

    axes[0].set_title("RAAN Precession Rate Error vs dt")
    axes[1].set_title("Arg. of Perigee Precession Rate Error vs dt")
    for ax in axes:
        ax.set_xlabel("Time Step dt (s)")
        ax.grid(True, which="both", linestyle=":", alpha=0.5)
        ax.legend(fontsize=8.5)
    axes[0].set_ylabel("Absolute Rate Error (deg/day)")
    fig.suptitle("Secular Precession Error vs. Time Step (e = 0.1, i = 45°, 50 Periods)")
    fig.tight_layout()
    return _save(fig, path)


def plot_14_precession_vs_inclination(rows, path=None):
    """14. Precession rate vs inclination (analytical curve + numerical points, e=0.1)."""
    path = Path(path) if path else PLOTS_DIR / "14_precession_rate_vs_inclination.png"
    scen0 = j2e.build_j2_scenario(0.1, 45.0)
    incs_curve = np.linspace(0.0, 90.0, 181)
    raan_curve = [j2a.analytical_j2_precession_rates(scen0["a_m"], 0.1, np.radians(inc))["raan_dot_deg_day"]
                  for inc in incs_curve]
    argp_curve = [j2a.analytical_j2_precession_rates(scen0["a_m"], 0.1, np.radians(inc))["argp_dot_deg_day"]
                  for inc in incs_curve]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    axes[0].plot(incs_curve, raan_curve, color="#1f77b4", linewidth=1.5, label="Analytical J2")
    axes[1].plot(incs_curve, argp_curve, color="#1f77b4", linewidth=1.5, label="Analytical J2")
    axes[1].axhline(0.0, color="black", linestyle=":", linewidth=0.8)
    axes[1].axvline(63.435, color="#7f7f7f", linestyle="--", linewidth=0.9, label="Critical i = 63.435°")

    for m, lbl in (("velocity_verlet", "dt=10s"), ("rk45", "rtol=1e-08")):
        sub = sorted(
            [r for r in rows if r["status"] == "ok" and r["include_j2"] and r["e"] == 0.1
             and r["method"] == m and r["config_label"] == lbl],
            key=lambda r: r["inc_deg"],
        )
        incs = [r["inc_deg"] for r in sub]
        raans = [r["raan_num_deg_day"] for r in sub]
        argps = [r["argp_num_deg_day"] for r in sub]
        st = METHOD_STYLE[m]
        axes[0].plot(incs, raans, color=st["color"], marker=st["marker"], linestyle="none",
                     markersize=7, label=f"{st['label']} ({lbl})")
        axes[1].plot(incs, argps, color=st["color"], marker=st["marker"], linestyle="none",
                     markersize=7, label=f"{st['label']} ({lbl})")

    axes[0].set_title("RAAN Precession Rate vs. Inclination")
    axes[1].set_title("Arg. of Perigee Precession Rate vs. Inclination")
    axes[0].set_ylabel("Precession Rate (deg/day)")
    axes[1].set_ylabel("Precession Rate (deg/day)")
    for ax in axes:
        ax.set_xlabel("Inclination i (deg)")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=8)
    fig.suptitle("J2 Secular Precession Rates Across Inclinations (e = 0.1, 50 Periods)")
    fig.tight_layout()
    return _save(fig, path)


def generate_all_j2_plots(rows, outputs):
    """Generate all 14 Stage-4 J2 figures."""
    p11, p12 = plot_11_and_12_accuracy_runtime()
    return {
        "01_3d_trajectory_earth": plot_01_3d_trajectory(outputs),
        "02_3d_circular_inclined": plot_02_3d_circular_inclined(outputs),
        "03_3d_elliptical_inclined": plot_03_3d_elliptical_inclined(outputs),
        "04_newtonian_vs_j2_trajectory": plot_04_newtonian_vs_j2(outputs),
        "05_raan_vs_time": plot_05_raan_vs_time(outputs),
        "06_arg_perigee_vs_time": plot_06_argp_vs_time(outputs),
        "07_raan_numerical_vs_analytical": plot_07_raan_num_vs_analyt(outputs),
        "08_arg_perigee_numerical_vs_analytical": plot_08_argp_num_vs_analyt(outputs),
        "09_total_energy_error": plot_09_total_energy_error(outputs),
        "10_hz_conservation": plot_10_hz_conservation(outputs),
        "11_integrator_accuracy_comparison": p11,
        "12_runtime_vs_trajectory_error": p12,
        "13_precession_error_vs_dt": plot_13_precession_error_vs_dt(rows),
        "14_precession_rate_vs_inclination": plot_14_precession_vs_inclination(rows),
    }
