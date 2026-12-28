"""Stage 6 figures for the NRLMSISE-00 atmospheric-model comparison.

All plots read stored CSV/analysis outputs — no re-simulation.
Figures are 300-DPI PNGs under ``results/nrlmsise00/plots/``.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from orbit_sim.visualization import visualization as viz
from orbit_sim.experiments.nrlmsise_experiments import (CSV_DIR, DENSITY_ALTS_M, PLOTS_DIR,
                                  SPECIES)

M_TO_KM = 1e-3


def _load_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def _col(rows, name, cast=float):
    return np.array([cast(r[name]) for r in rows])


def _save(fig, name):
    path = Path(PLOTS_DIR) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def _f(rows, key):
    return _col(rows, key)


# ---- density comparison figures (Part A) ----

def fig_density_vs_altitude():
    rows = _load_csv(CSV_DIR / "density_comparison.csv")
    alt = _f(rows, "altitude_km")
    fig, ax = viz.new_fig()
    ax.semilogy(alt, _f(rows, "rho_exponential_kg_m3"), "o-",
                label="Exponential (nominal)", color="#d62728")
    ax.semilogy(alt, _f(rows, "rho_nrlmsise00_kg_m3"), "s-",
                label="NRLMSISE-00", color="#1f77b4")
    ax.set_xlabel("Altitude (km)")
    ax.set_ylabel("Mass density  rho  (kg/m$^3$, log scale)")
    ax.set_title("Atmospheric density vs. altitude\n"
                 "(fixed env: 2024-03-20 12:00 UTC, 45N 0E, "
                 "F10.7=140, Ap=10 — illustrative)")
    ax.legend(); ax.grid(True, which="both", ls=":", alpha=0.6)
    return _save(fig, "density_vs_altitude.png")


def fig_density_ratio():
    rows = _load_csv(CSV_DIR / "density_comparison.csv")
    fig, ax = viz.new_fig()
    ax.plot(_f(rows, "altitude_km"), _f(rows, "ratio_msis_over_exp"),
            "o-", color="#1f77b4")
    ax.axhline(1.0, color="k", ls="--", lw=1)
    ax.set_xlabel("Altitude (km)")
    ax.set_ylabel("rho_NRLMSISE-00 / rho_exponential")
    ax.set_title("Density ratio vs. altitude")
    ax.grid(True, ls=":", alpha=0.6)
    return _save(fig, "density_ratio_vs_altitude.png")


def fig_pct_difference():
    rows = _load_csv(CSV_DIR / "density_comparison.csv")
    fig, ax = viz.new_fig()
    ax.plot(_f(rows, "altitude_km"), _f(rows, "pct_difference"), "o-",
            color="#2ca02c")
    ax.axhline(0.0, color="k", ls="--", lw=1)
    ax.set_xlabel("Altitude (km)")
    ax.set_ylabel("Percentage difference (%)")
    ax.set_title("(rho_MSIS - rho_exp) / rho_exp vs. altitude")
    ax.grid(True, ls=":", alpha=0.6)
    return _save(fig, "density_pct_difference.png")


def fig_species_composition():
    rows = _load_csv(CSV_DIR / "species_number_density.csv")
    alt = _f(rows, "altitude_km")
    fig, ax = viz.new_fig()
    colors = plt.colormaps["tab10"]
    for i, s in enumerate(SPECIES):
        ax.semilogy(alt, _f(rows, f"n_{s}_m-3"), "o-", ms=3,
                    color=colors(i), label=s)
    ax.set_xlabel("Altitude (km)")
    ax.set_ylabel("Number density  n  (m$^{-3}$, log scale)")
    ax.set_title("NRLMSISE-00 species number densities vs. altitude")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, which="both", ls=":", alpha=0.6)
    return _save(fig, "species_composition.png")


def fig_drag_vs_altitude():
    rows = _load_csv(CSV_DIR / "drag_vs_altitude.csv")
    fig, ax = viz.new_fig()
    ax.semilogy(_f(rows, "altitude_km"), _f(rows, "drag_accel_exp_mps2"),
                "o-", label="Exponential", color="#d62728")
    ax.semilogy(_f(rows, "altitude_km"), _f(rows, "drag_accel_msis_mps2"),
                "s-", label="NRLMSISE-00", color="#1f77b4")
    ax.set_xlabel("Altitude (km)")
    ax.set_ylabel("Drag acceleration  |a_D|  (m/s$^2$, log scale)")
    ax.set_title("Drag acceleration vs. altitude "
                 "(circular-orbit speed, Cd=2.2, A/m=2/500)")
    ax.legend(); ax.grid(True, which="both", ls=":", alpha=0.6)
    return _save(fig, "drag_accel_vs_altitude.png")


# ---- decay comparison figures (Part B) ----

def _decay_rows():
    return [r for r in _load_csv(CSV_DIR / "orbital_decay_metrics.csv")
            if r["status"] == "ok"]


def _pick(rows, method, config, atm, e="0.0", n="50"):
    for r in rows:
        if (r["method"] == method and r["config"] == config
                and r["atmosphere"].startswith(atm)
                and r["e"] == e and r["n_periods"] == n):
            return r
    return None


def _traj(name):
    return _load_csv(__import__("nrlmsise_experiments").TRAJ_DIR / name)


def fig_altitude_vs_time():
    """Fig 7: altitude vs time for exp vs MSIS (rk45 1e-8, e=0, 50p)."""
    fig, ax = viz.new_fig()
    for key, label, color in (
        ("rk45_1e-8_e0.0_exponential_50p.csv", "Exponential", "#d62728"),
        ("rk45_1e-8_e0.0_nrlmsise00_50p.csv", "NRLMSISE-00", "#1f77b4"),
    ):
        try:
            rows = _traj(key)
        except FileNotFoundError:
            continue
        ax.plot(_f(rows, "time_s") / 3600.0,
                _f(rows, "altitude_m") * 1e-3, label=label, color=color)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Altitude (km)")
    ax.set_title("Orbital altitude decay: exponential vs NRLMSISE-00 "
                 "(RK45 rtol=1e-8, e=0, i=45 deg, 50 periods)")
    ax.legend(); ax.grid(True, ls=":", alpha=0.6)
    return _save(fig, "altitude_vs_time.png")


def fig_drag_accel_vs_time():
    """Fig 6: drag acceleration vs time (from trajectory CSVs)."""
    fig, ax = viz.new_fig()
    for key, label, color in (
        ("rk45_1e-8_e0.0_exponential_50p.csv", "Exponential", "#d62728"),
        ("rk45_1e-8_e0.0_nrlmsise00_50p.csv", "NRLMSISE-00", "#1f77b4"),
    ):
        try:
            rows = _traj(key)
        except FileNotFoundError:
            continue
        ax.semilogy(_f(rows, "time_s") / 3600.0,
                    _f(rows, "drag_accel_mag_mps2"), label=label,
                    color=color)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Drag acceleration  |a_D|  (m/s$^2$, log)")
    ax.set_title("Drag acceleration vs. time")
    ax.legend(); ax.grid(True, which="both", ls=":", alpha=0.6)
    return _save(fig, "drag_accel_vs_time.png")


def fig_density_along_trajectory():
    """Fig 13: atmospheric density sampled along the MSIS trajectory."""
    try:
        rows = _traj("rk45_1e-8_e0.0_nrlmsise00_50p.csv")
    except FileNotFoundError:
        return None
    fig, ax = viz.new_fig()
    ax.semilogy(_f(rows, "time_s") / 3600.0, _f(rows, "rho_kg_m3"),
                color="#1f77b4", lw=0.8)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Mass density  rho  (kg/m$^3$, log)")
    ax.set_title("NRLMSISE-00 density along trajectory "
                 "(time-varying lat/lon/alt)")
    ax.grid(True, which="both", ls=":", alpha=0.6)
    return _save(fig, "density_along_trajectory.png")


def _series_fig(ycol, ylabel, title, fname, logy=False, e="0.0"):
    fig, ax = viz.new_fig()
    for key, label, color in (
        ("rk45_1e-8_e0.0_exponential_50p.csv", "Exponential", "#d62728"),
        ("rk45_1e-8_e0.0_nrlmsise00_50p.csv", "NRLMSISE-00", "#1f77b4"),
    ):
        try:
            rows = _traj(key)
        except FileNotFoundError:
            continue
        y = _f(rows, ycol)
        (ax.semilogy if logy else ax.plot)(
            _f(rows, "time_s") / 3600.0, y, label=label, color=color)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(); ax.grid(True, which="both" if logy else "major",
                         ls=":", alpha=0.6)
    return _save(fig, fname)


def fig_semimajor_axis():
    return _series_fig("a_m", "Semi-major axis  a  (m)",
                       "Semi-major axis vs. time", "semimajor_axis_vs_time.png")


def fig_eccentricity():
    return _series_fig("e", "Eccentricity  e",
                       "Eccentricity vs. time", "eccentricity_vs_time.png")


def fig_energy():
    return _series_fig(
        "epsilon_J_per_kg", "Specific energy  eps  (J/kg)",
        "Mechanical energy vs. time", "energy_vs_time.png")


def fig_drag_work():
    return _series_fig(
        "delta_epsilon_J_per_kg", "Delta specific energy  (J/kg)",
        "Integrated drag work proxy (energy change) vs. time",
        "drag_work_vs_time.png")


def fig_angular_momentum():
    return _series_fig(
        "h_mag_m2_per_s", "Angular momentum  |h|  (m$^2$/s)",
        "Angular momentum vs. time", "angular_momentum_vs_time.png")


def fig_convergence_comparison():
    """Fig 14: RK4 vs RK45 accuracy proxy — final altitude by config."""
    rows = _decay_rows()
    fig, ax = viz.new_fig()
    # x = config index; group by atmosphere.
    configs = []
    for r in rows:
        if r["n_periods"] == "10" and r["e"] == "0.0":
            key = (r["atmosphere"], r["method"], r["config"])
            if key not in configs:
                configs.append(key)
    xs, labels = [], []
    for atm_name, color, marker in (
        ("exponential", "#d62728", "o"), ("nrlmsise00", "#1f77b4", "s")):
        sub = [(r["method"], r["config"], float(r["final_alt_m"]))
               for r in rows
               if r["n_periods"] == "10" and r["e"] == "0.0"
               and r["atmosphere"].startswith(atm_name)]
        sub.sort(key=lambda t: (t[0], t[1]))
        offs = np.linspace(-0.18, 0.18, len(sub)) if sub else []
        for (m, c, alt), off in zip(sub, offs):
            ax.scatter(len(labels), alt * 1e-3, color=color, marker=marker,
                       s=60)
            labels.append(f"{m} {c}")
        # connect per atmosphere
        if len(sub) > 1:
            pass
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Final altitude (km) after 10 periods")
    ax.set_title("RK4 vs RK45 decay results by configuration")
    ax.grid(True, axis="y", ls=":", alpha=0.6)
    # legend proxies
    ax.scatter([], [], color="#d62728", marker="o", label="Exponential")
    ax.scatter([], [], color="#1f77b4", marker="s", label="NRLMSISE-00")
    ax.legend()
    return _save(fig, "rk4_vs_rk45_decay.png")


def generate_all_plots():
    paths = {}
    for name, fn in [
        ("density_vs_altitude", fig_density_vs_altitude),
        ("density_ratio", fig_density_ratio),
        ("pct_difference", fig_pct_difference),
        ("species_composition", fig_species_composition),
        ("drag_vs_altitude", fig_drag_vs_altitude),
        ("drag_accel_vs_time", fig_drag_accel_vs_time),
        ("altitude_vs_time", fig_altitude_vs_time),
        ("semimajor_axis", fig_semimajor_axis),
        ("eccentricity", fig_eccentricity),
        ("energy", fig_energy),
        ("drag_work", fig_drag_work),
        ("angular_momentum", fig_angular_momentum),
        ("density_along_trajectory", fig_density_along_trajectory),
        ("rk4_vs_rk45", fig_convergence_comparison),
    ]:
        try:
            p = fn()
            if p is not None:
                paths[name] = p
        except Exception as exc:  # keep generating remaining figures
            print(f"  plot {name} failed: {exc}")
    return paths


if __name__ == "__main__":
    generate_all_plots()
