"""Publication-quality figures for the symplectic integration stability study.

Generates all 14 required figures under
``results/symplectic_stability/plots/`` at 300 DPI.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from orbit_sim.core import analysis
from orbit_sim.core import orbits
from orbit_sim.experiments import symplectic_stability as ss
from orbit_sim.core.config import EARTH_RADIUS

PLOTS_DIR = ss.PLOTS_DIR
M_TO_KM = 1.0e-3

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


def _sample_idx(n, max_pts=1500):
    if n <= max_pts:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, max_pts, dtype=int))


def _series(output, max_pts=1500):
    res = output.result
    scen = output.scenario
    idx = _sample_idx(len(res.time), max_pts=max_pts)
    t_p = res.time[idx] / scen.orbital_period
    pos = res.positions[idx]
    vel = res.velocities[idx]
    eps = analysis.specific_energy(pos, vel, mu=scen.mu)
    h = analysis.specific_angular_momentum(pos, vel)
    eps0 = float(analysis.specific_energy(res.positions[:1], res.velocities[:1], mu=scen.mu)[0])
    h0 = float(analysis.specific_angular_momentum(res.positions[:1], res.velocities[:1])[0])
    signed_de = eps - eps0
    rel_e = np.maximum(np.abs(signed_de) / abs(eps0), 1e-16)
    rel_h = np.maximum(np.abs(h - h0) / abs(h0), 1e-16)
    return t_p, pos, vel, signed_de, rel_e, rel_h


def plot_01_circular_comparison(outputs, path=None):
    """1. Circular orbit comparison of all four methods (10 periods, dt=30s / rtol=1e-6)."""
    path = Path(path) if path else PLOTS_DIR / "01_circular_orbit_comparison.png"
    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    earth = Circle((0.0, 0.0), EARTH_RADIUS * M_TO_KM, color="#1a5276", alpha=0.9, zorder=3)
    ax.add_patch(earth)

    configs = [
        ("euler", 30.0),
        ("rk4", 30.0),
        ("rk45", 1e-6),
        ("velocity_verlet", 30.0),
    ]
    for m, val in configs:
        out = outputs[(m, val, 0.0, 10)]
        idx = _sample_idx(len(out.result.time), 2000)
        x = out.result.positions[idx, 0] * M_TO_KM
        y = out.result.positions[idx, 1] * M_TO_KM
        st = METHOD_STYLE[m]
        ax.plot(x, y, color=st["color"], linestyle=st["linestyle"],
                linewidth=1.3, alpha=0.85, label=f"{st['label']} ({out.config_label})")

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_title("Circular Orbit Trajectories (e = 0.0, 10 Periods)")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(True, linestyle=":", alpha=0.6)
    return _save(fig, path)


def plot_02_elliptical_comparison(outputs, path=None):
    """2. Elliptical orbit comparison for all eccentricities (Velocity Verlet vs RK45)."""
    path = Path(path) if path else PLOTS_DIR / "02_elliptical_orbit_comparison.png"
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.5))
    for ax, e in zip(axes.flat, orbits.ECCENTRICITIES):
        earth = Circle((0.0, 0.0), EARTH_RADIUS * M_TO_KM, color="#1a5276", alpha=0.9, zorder=3)
        ax.add_patch(earth)
        for m, val in (("velocity_verlet", 10.0), ("rk4", 10.0), ("rk45", 1e-8)):
            out = outputs[(m, val, e, 10)]
            idx = _sample_idx(len(out.result.time), 1500)
            x = out.result.positions[idx, 0] * M_TO_KM
            y = out.result.positions[idx, 1] * M_TO_KM
            st = METHOD_STYLE[m]
            ax.plot(x, y, color=st["color"], linestyle=st["linestyle"],
                    linewidth=1.2, alpha=0.85, label=f"{st['label']}")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(f"e = {e:g} (10 Periods)")
        ax.set_xlabel("x (km)")
        ax.set_ylabel("y (km)")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper right", fontsize=7.5)
    fig.suptitle("Orbital Trajectories Across Eccentricities (dt = 10 s / rtol = 1e-8)", y=1.01)
    fig.tight_layout()
    return _save(fig, path)


def plot_03_energy_error_10p(outputs, path=None):
    """3. Relative energy error over 10 orbital periods (e = 0.0 and e = 0.5)."""
    path = Path(path) if path else PLOTS_DIR / "03_energy_error_10_periods.png"
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), sharey=True)
    for ax, e in zip(axes, (0.0, 0.5)):
        for m, val in (("euler", 10.0), ("rk4", 10.0), ("rk45", 1e-8), ("velocity_verlet", 10.0)):
            t_p, _, _, _, rel_e, _ = _series(outputs[(m, val, e, 10)])
            st = METHOD_STYLE[m]
            ax.semilogy(t_p, rel_e, color=st["color"], linestyle=st["linestyle"],
                        linewidth=1.3, label=f"{st['label']} ({outputs[(m, val, e, 10)].config_label})")
        ax.set_title(f"e = {e:g} (10 Periods)")
        ax.set_xlabel("Orbital Periods")
        ax.grid(True, which="both", linestyle=":", alpha=0.5)
        ax.legend(fontsize=8)
    axes[0].set_ylabel(r"Relative Energy Error $|\Delta \varepsilon / \varepsilon_0|$")
    fig.suptitle("Short-to-Medium Term Energy Conservation (10 Periods)")
    fig.tight_layout()
    return _save(fig, path)


def plot_04_energy_error_50_100p(outputs, path=None):
    """4. Relative energy error over 50 and 100 orbital periods (e = 0.5)."""
    path = Path(path) if path else PLOTS_DIR / "04_energy_error_50_100_periods.png"
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), sharey=True)
    for ax, n_p in zip(axes, (50, 100)):
        for m, val in (("euler", 10.0), ("rk4", 10.0), ("rk45", 1e-8), ("velocity_verlet", 10.0)):
            t_p, _, _, _, rel_e, _ = _series(outputs[(m, val, 0.5, n_p)])
            st = METHOD_STYLE[m]
            ax.semilogy(t_p, rel_e, color=st["color"], linestyle=st["linestyle"],
                        linewidth=1.2, label=f"{st['label']}")
        ax.set_title(f"e = 0.5 ({n_p} Periods)")
        ax.set_xlabel("Orbital Periods")
        ax.grid(True, which="both", linestyle=":", alpha=0.5)
        ax.legend(fontsize=8)
    axes[0].set_ylabel(r"Relative Energy Error $|\Delta \varepsilon / \varepsilon_0|$")
    fig.suptitle("Long-Term Energy Error Over 50 and 100 Periods (e = 0.5)")
    fig.tight_layout()
    return _save(fig, path)


def plot_05_energy_error_1000p(outputs, path=None):
    """5. Selected 1000-period circular-orbit energy error experiment."""
    path = Path(path) if path else PLOTS_DIR / "05_energy_error_1000_periods.png"
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    configs = [
        ("euler", 30.0),
        ("rk4", 30.0),
        ("rk4", 10.0),
        ("rk45", 1e-6),
        ("rk45", 1e-8),
        ("velocity_verlet", 30.0),
        ("velocity_verlet", 10.0),
    ]
    for m, val in configs:
        out = outputs[(m, val, 0.0, 1000)]
        t_p, _, _, _, rel_e, _ = _series(out, max_pts=2000)
        st = METHOD_STYLE[m]
        ls = "--" if val in (30.0, 1e-6) and m != "euler" else "-"
        ax.semilogy(t_p, rel_e, color=st["color"], linestyle=ls, linewidth=1.2,
                    label=f"{st['label']} ({out.config_label})")
    ax.set_xlabel("Orbital Periods")
    ax.set_ylabel(r"Relative Energy Error $|\Delta \varepsilon / \varepsilon_0|$")
    ax.set_title("1000-Period Circular Orbit Energy Error")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8, loc="best")
    return _save(fig, path)


def plot_06_signed_energy_drift(outputs, path=None):
    """6. Signed energy drift over time (100 periods, e = 0.5, dt = 10 s / rtol = 1e-6)."""
    path = Path(path) if path else PLOTS_DIR / "06_signed_energy_drift.png"
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    # Left: RK4 vs RK45 vs Velocity Verlet (without Euler dominating scale)
    for m, val in (("rk4", 10.0), ("rk45", 1e-6), ("velocity_verlet", 10.0)):
        out = outputs[(m, val, 0.5, 100)]
        t_p, _, _, signed_de, _, _ = _series(out, max_pts=1500)
        st = METHOD_STYLE[m]
        axes[0].plot(t_p, signed_de, color=st["color"], linestyle=st["linestyle"],
                     linewidth=1.1, label=f"{st['label']} ({out.config_label})")
    axes[0].axhline(0.0, color="black", linewidth=0.8, linestyle=":")
    axes[0].set_title("Signed Drift: RK4, RK45, Velocity Verlet (e = 0.5)")
    axes[0].set_xlabel("Orbital Periods")
    axes[0].set_ylabel(r"Signed Energy Drift $\varepsilon(t) - \varepsilon(0)$ (J/kg)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, linestyle=":", alpha=0.5)

    # Right: Velocity Verlet zoomed in at e = 0.2 and e = 0.5 over 100 periods
    for e, col in ((0.0, "#1b7837"), (0.2, "#2ca02c"), (0.5, "#74c476")):
        out = outputs[("velocity_verlet", 10.0, e, 100)]
        t_p, _, _, signed_de, _, _ = _series(out, max_pts=1500)
        axes[1].plot(t_p, signed_de, color=col, linewidth=1.0, label=f"Velocity Verlet e={e:g}")
    axes[1].axhline(0.0, color="black", linewidth=0.8, linestyle=":")
    axes[1].set_title("Velocity Verlet Bounded Oscillations (dt = 10 s)")
    axes[1].set_xlabel("Orbital Periods")
    axes[1].set_ylabel(r"Signed Energy Drift $\varepsilon(t) - \varepsilon(0)$ (J/kg)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    return _save(fig, path)


def plot_07_angular_momentum_error(outputs, path=None):
    """7. Relative angular momentum error over time (100 periods, e = 0.5)."""
    path = Path(path) if path else PLOTS_DIR / "07_angular_momentum_error.png"
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for m, val in (("euler", 10.0), ("rk4", 10.0), ("rk45", 1e-8), ("velocity_verlet", 10.0)):
        out = outputs[(m, val, 0.5, 100)]
        t_p, _, _, _, _, rel_h = _series(out, max_pts=1500)
        st = METHOD_STYLE[m]
        ax.semilogy(t_p, rel_h, color=st["color"], linestyle=st["linestyle"],
                    linewidth=1.2, label=f"{st['label']} ({out.config_label})")
    ax.set_xlabel("Orbital Periods")
    ax.set_ylabel(r"Relative Angular Momentum Error $|h(t)-h(0)|/|h(0)|$")
    ax.set_title("Angular Momentum Conservation Over 100 Periods (e = 0.5)")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)
    return _save(fig, path)


def plot_08_position_error_vs_reference(outputs, path=None):
    """8. Position error against the analytical Keplerian reference (10 periods, e = 0.5)."""
    path = Path(path) if path else PLOTS_DIR / "08_position_error_vs_reference.png"
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for m, val in (("euler", 10.0), ("rk4", 10.0), ("rk45", 1e-8), ("velocity_verlet", 10.0)):
        out = outputs[(m, val, 0.5, 10)]
        t_common = np.linspace(0.0, out.result.time[-1], 1001)
        samp = ss.sample_at_common_times(out, t_common)
        exact = orbits.analytic_keplerian_state(t_common, out.scenario)
        pos_err = np.maximum(np.hypot(samp.positions[:, 0] - exact[:, 0],
                                      samp.positions[:, 1] - exact[:, 1]), 1e-6)
        st = METHOD_STYLE[m]
        ax.semilogy(t_common / out.scenario.orbital_period, pos_err * M_TO_KM,
                    color=st["color"], linestyle=st["linestyle"], linewidth=1.2,
                    label=f"{st['label']} ({out.config_label})")
    ax.set_xlabel("Orbital Periods")
    ax.set_ylabel("Position Error vs Analytical Reference (km)")
    ax.set_title("Position Error Growth Against Keplerian Reference (e = 0.5, 10 Periods)")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)
    return _save(fig, path)


def plot_09_orbital_phase_drift(outputs, path=None):
    """9. Orbital phase drift over 100 periods (e = 0.0 and e = 0.5)."""
    path = Path(path) if path else PLOTS_DIR / "09_orbital_phase_drift.png"
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), sharey=True)
    for ax, e in zip(axes, (0.0, 0.5)):
        for m, val in (("rk4", 30.0), ("rk45", 1e-6), ("velocity_verlet", 30.0)):
            out = outputs[(m, val, e, 100)]
            t_common = np.linspace(0.0, out.result.time[-1], 1001)
            samp = ss.sample_at_common_times(out, t_common)
            exact = orbits.analytic_keplerian_state(t_common, out.scenario)
            phi_n = np.arctan2(samp.positions[:, 1], samp.positions[:, 0])
            phi_e = np.arctan2(exact[:, 1], exact[:, 0])
            dphi = (phi_n - phi_e + np.pi) % (2.0 * np.pi) - np.pi
            st = METHOD_STYLE[m]
            ax.plot(t_common / out.scenario.orbital_period, np.degrees(dphi),
                    color=st["color"], linestyle=st["linestyle"], linewidth=1.2,
                    label=f"{st['label']} ({out.config_label})")
        ax.axhline(0.0, color="black", linewidth=0.7, linestyle=":")
        ax.set_title(f"e = {e:g} (100 Periods)")
        ax.set_xlabel("Orbital Periods")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Wrapped Phase Drift (deg)")
    fig.suptitle("Orbital Phase Drift Over 100 Periods")
    fig.tight_layout()
    return _save(fig, path)


def plot_10_perigee_apogee_comparison(metrics, path=None):
    """10. Perigee and apogee radius errors across eccentricities (100 periods)."""
    path = Path(path) if path else PLOTS_DIR / "10_perigee_apogee_comparison.png"
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    eccs = list(orbits.ECCENTRICITIES)
    x = np.arange(len(eccs))
    width = 0.2

    targets = [
        ("euler", "dt=10s"),
        ("rk4", "dt=10s"),
        ("rk45", "rtol=1e-08"),
        ("velocity_verlet", "dt=10s"),
    ]
    for idx, (m, lbl) in enumerate(targets):
        perigee_errs = []
        apogee_errs = []
        for e in eccs:
            row = next(r for r in metrics if r["method"] == m and r["config_label"] == lbl
                       and r["eccentricity"] == e and r["n_periods"] == 100)
            perigee_errs.append(max(abs(row["perigee_error_m"]) * M_TO_KM, 1e-9))
            apogee_errs.append(max(abs(row["apogee_error_m"]) * M_TO_KM, 1e-9))
        st = METHOD_STYLE[m]
        offset = (idx - 1.5) * width
        axes[0].bar(x + offset, perigee_errs, width, color=st["color"], label=f"{st['label']} ({lbl})")
        axes[1].bar(x + offset, apogee_errs, width, color=st["color"], label=f"{st['label']} ({lbl})")

    for ax, title in zip(axes, ("Perigee Radius Error (100 Periods)", "Apogee Radius Error (100 Periods)")):
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([f"e={e:g}" for e in eccs])
        ax.set_ylabel("Absolute Radius Error (km)")
        ax.set_title(title)
        ax.grid(True, which="both", axis="y", linestyle=":", alpha=0.5)
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    return _save(fig, path)


def plot_11_max_energy_error_vs_dt(metrics, path=None):
    """11. Maximum relative energy error against time step (10 periods, e=0.0 and e=0.5)."""
    path = Path(path) if path else PLOTS_DIR / "11_max_energy_error_vs_dt.png"
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), sharey=True)
    for ax, e in zip(axes, (0.0, 0.5)):
        for m in ("euler", "rk4", "velocity_verlet"):
            rows = sorted(
                [r for r in metrics if r["method"] == m and r["eccentricity"] == e and r["n_periods"] == 10],
                key=lambda r: r["config_value"],
            )
            dts = [r["config_value"] for r in rows]
            errs = [max(r["max_rel_energy_error"], 1e-16) for r in rows]
            st = METHOD_STYLE[m]
            ax.loglog(dts, errs, color=st["color"], marker=st["marker"], linewidth=1.4, label=st["label"])
        ax.set_title(f"e = {e:g} (10 Periods)")
        ax.set_xlabel("Time Step dt (s)")
        ax.grid(True, which="both", linestyle=":", alpha=0.5)
        ax.legend(fontsize=8.5)
    axes[0].set_ylabel("Max Relative Energy Error")
    fig.suptitle("Time-Step Sensitivity of Energy Conservation")
    fig.tight_layout()
    return _save(fig, path)


def plot_12_runtime_vs_accuracy(metrics, path=None):
    """12. Runtime versus numerical position accuracy (10 periods, e=0.0 and e=0.5)."""
    path = Path(path) if path else PLOTS_DIR / "12_runtime_vs_accuracy.png"
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), sharey=True)
    for ax, e in zip(axes, (0.0, 0.5)):
        for m in ss.METHODS:
            rows = sorted(
                [r for r in metrics if r["method"] == m and r["eccentricity"] == e and r["n_periods"] == 10],
                key=lambda r: r["runtime_s"],
            )
            rt = [r["runtime_s"] for r in rows]
            err = [max(r["rms_pos_err_m"] * M_TO_KM, 1e-9) for r in rows]
            st = METHOD_STYLE[m]
            ax.loglog(rt, err, color=st["color"], marker=st["marker"], linewidth=1.3, label=st["label"])
        ax.set_title(f"e = {e:g} (10 Periods)")
        ax.set_xlabel("Median Runtime (s)")
        ax.grid(True, which="both", linestyle=":", alpha=0.5)
        ax.legend(fontsize=8.5)
    axes[0].set_ylabel("RMS Position Error (km)")
    fig.suptitle("Computational Efficiency: Runtime vs Position Accuracy")
    fig.tight_layout()
    return _save(fig, path)


def plot_13_runtime_vs_max_energy_error(metrics, path=None):
    """13. Runtime versus maximum energy error (100 periods, e=0.5)."""
    path = Path(path) if path else PLOTS_DIR / "13_runtime_vs_max_energy_error.png"
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    for m in ss.METHODS:
        rows = sorted(
            [r for r in metrics if r["method"] == m and r["eccentricity"] == 0.5 and r["n_periods"] == 100],
            key=lambda r: r["runtime_s"],
        )
        rt = [r["runtime_s"] for r in rows]
        err = [max(r["max_rel_energy_error"], 1e-16) for r in rows]
        st = METHOD_STYLE[m]
        ax.loglog(rt, err, color=st["color"], marker=st["marker"], linewidth=1.4, label=st["label"])
    ax.set_xlabel("Runtime (s)")
    ax.set_ylabel("Max Relative Energy Error")
    ax.set_title("Runtime vs Energy Conservation (e = 0.5, 100 Periods)")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)
    return _save(fig, path)


def plot_14_circular_vs_elliptical_energy(metrics, path=None):
    """14. Comparison of max energy error across eccentricities (100 periods)."""
    path = Path(path) if path else PLOTS_DIR / "14_circular_vs_elliptical_energy_error.png"
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    eccs = list(orbits.ECCENTRICITIES)
    targets = [
        ("euler", "dt=10s"),
        ("rk4", "dt=10s"),
        ("rk45", "rtol=1e-08"),
        ("velocity_verlet", "dt=10s"),
    ]
    for m, lbl in targets:
        errs = []
        for e in eccs:
            row = next(r for r in metrics if r["method"] == m and r["config_label"] == lbl
                       and r["eccentricity"] == e and r["n_periods"] == 100)
            errs.append(max(row["max_rel_energy_error"], 1e-16))
        st = METHOD_STYLE[m]
        ax.semilogy(eccs, errs, color=st["color"], marker=st["marker"],
                    linewidth=1.5, label=f"{st['label']} ({lbl})")
    ax.set_xlabel("Orbital Eccentricity e")
    ax.set_ylabel("Max Relative Energy Error")
    ax.set_title("Effect of Orbital Eccentricity on Energy Conservation (100 Periods)")
    ax.set_xticks(eccs)
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)
    return _save(fig, path)


def generate_all_plots(metrics, outputs):
    """Generate all 14 figures and return dict of name -> Path."""
    return {
        "01_circular_orbit_comparison": plot_01_circular_comparison(outputs),
        "02_elliptical_orbit_comparison": plot_02_elliptical_comparison(outputs),
        "03_energy_error_10_periods": plot_03_energy_error_10p(outputs),
        "04_energy_error_50_100_periods": plot_04_energy_error_50_100p(outputs),
        "05_energy_error_1000_periods": plot_05_energy_error_1000p(outputs),
        "06_signed_energy_drift": plot_06_signed_energy_drift(outputs),
        "07_angular_momentum_error": plot_07_angular_momentum_error(outputs),
        "08_position_error_vs_reference": plot_08_position_error_vs_reference(outputs),
        "09_orbital_phase_drift": plot_09_orbital_phase_drift(outputs),
        "10_perigee_apogee_comparison": plot_10_perigee_apogee_comparison(metrics),
        "11_max_energy_error_vs_dt": plot_11_max_energy_error_vs_dt(metrics),
        "12_runtime_vs_accuracy": plot_12_runtime_vs_accuracy(metrics),
        "13_runtime_vs_max_energy_error": plot_13_runtime_vs_max_energy_error(metrics),
        "14_circular_vs_elliptical_energy_error": plot_14_circular_vs_elliptical_energy(metrics),
    }


def load_metrics_csv(path=None):
    """Load experiment_metrics.csv into list of dicts with numeric types."""
    import csv
    path = Path(path) if path else ss.CSV_DIR / "experiment_metrics.csv"
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            parsed = {}
            for k, v in row.items():
                if k in ("method", "config_label"):
                    parsed[k] = v
                elif k in ("stays_above_earth", "remains_bound"):
                    parsed[k] = v == "True"
                elif k in ("n_steps", "nfev"):
                    parsed[k] = int(v)
                else:
                    parsed[k] = float(v)
            rows.append(parsed)
    return rows


if __name__ == "__main__":
    metrics = load_metrics_csv()
    scenarios = {s.eccentricity: s for s in orbits.default_scenarios()}
    needed = [
        ("euler", 30.0, 0.0, 10), ("rk4", 30.0, 0.0, 10), ("rk45", 1e-6, 0.0, 10), ("velocity_verlet", 30.0, 0.0, 10),
        ("velocity_verlet", 10.0, 0.0, 10), ("rk4", 10.0, 0.0, 10), ("rk45", 1e-8, 0.0, 10), ("euler", 10.0, 0.0, 10),
        ("velocity_verlet", 10.0, 0.2, 10), ("rk4", 10.0, 0.2, 10), ("rk45", 1e-8, 0.2, 10),
        ("velocity_verlet", 10.0, 0.5, 10), ("rk4", 10.0, 0.5, 10), ("rk45", 1e-8, 0.5, 10), ("euler", 10.0, 0.5, 10),
        ("velocity_verlet", 10.0, 0.7, 10), ("rk4", 10.0, 0.7, 10), ("rk45", 1e-8, 0.7, 10),
        ("euler", 10.0, 0.5, 50), ("rk4", 10.0, 0.5, 50), ("rk45", 1e-8, 0.5, 50), ("velocity_verlet", 10.0, 0.5, 50),
        ("euler", 10.0, 0.5, 100), ("rk4", 10.0, 0.5, 100), ("rk45", 1e-8, 0.5, 100), ("velocity_verlet", 10.0, 0.5, 100),
        ("rk45", 1e-6, 0.5, 100), ("velocity_verlet", 10.0, 0.0, 100), ("velocity_verlet", 10.0, 0.2, 100),
        ("rk4", 30.0, 0.0, 100), ("rk45", 1e-6, 0.0, 100), ("velocity_verlet", 30.0, 0.0, 100),
        ("rk4", 30.0, 0.5, 100), ("velocity_verlet", 30.0, 0.5, 100),
        ("euler", 30.0, 0.0, 1000), ("rk4", 30.0, 0.0, 1000), ("rk4", 10.0, 0.0, 1000),
        ("rk45", 1e-6, 0.0, 1000), ("rk45", 1e-8, 0.0, 1000),
        ("velocity_verlet", 30.0, 0.0, 1000), ("velocity_verlet", 10.0, 0.0, 1000),
    ]
    outputs = {}
    for m, val, e, n_p in needed:
        outputs[(m, val, e, n_p)] = ss.run_single_integration(m, val, scenarios[e], n_p)
    plots = generate_all_plots(metrics, outputs)
    print(f"Generated {len(plots)} plots under {PLOTS_DIR}")
