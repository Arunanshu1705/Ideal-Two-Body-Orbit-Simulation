"""Stage 7 figures: re-entry / orbital-lifetime visualizations.

Reads ``results/reentry/csv/lifetime_metrics.csv`` and trajectory CSVs —
no re-simulation. 300-DPI PNGs under ``results/reentry/plots/``.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from orbit_sim.experiments import reentry_experiments as rx
from orbit_sim.visualization import visualization as viz

CSV_DIR = rx.CSV_DIR
PLOTS_DIR = rx.PLOTS_DIR
TRAJ_DIR = rx.TRAJ_DIR


def _rows():
    p = CSV_DIR / "lifetime_metrics.csv"
    if not p.exists():
        return []
    with open(p) as f:
        return list(csv.DictReader(f))


def _traj(name="baseline_400km_exp.csv"):
    p = TRAJ_DIR / name
    if not p.exists():
        return None
    with open(p) as f:
        return list(csv.DictReader(f))


def _f(rows, key):
    return np.array([float(r[key]) for r in rows])


def _save(fig, name):
    path = Path(PLOTS_DIR) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def _series(ycol, ylabel, title, fname, logy=False, hline=None):
    rows = _traj()
    if rows is None:
        return None
    fig, ax = viz.new_fig()
    t_h = _f(rows, "time_s") / 3600.0
    y = _f(rows, ycol)
    (ax.semilogy if logy else ax.plot)(t_h, y, color="#1f77b4", lw=0.9)
    if hline is not None:
        ax.axhline(hline, color="r", ls="--", lw=1,
                   label=f"{hline/1e3:.0f} km interface")
        ax.legend()
    ax.set_xlabel("Elapsed time (h)")
    ax.set_ylabel(ylabel)
    ax.set_title(title + "\n(400 km circular, i=45 deg, exponential nominal)")
    ax.grid(True, which="both" if logy else "major", ls=":", alpha=0.6)
    return _save(fig, fname)


def fig_altitude_time():
    return _series("altitude_m", "Altitude (m)",
                   "Altitude vs. time to re-entry interface",
                   "altitude_vs_time.png", hline=1e5)


def fig_semimajor_time():
    return _series("a_m", "Semi-major axis (m)",
                   "Semi-major axis vs. time", "semimajor_axis_vs_time.png")


def fig_eccentricity_time():
    return _series("e", "Eccentricity", "Eccentricity vs. time",
                   "eccentricity_vs_time.png")


def fig_perigee_time():
    return _series("perigee_alt_m", "Perigee altitude (m)",
                   "Perigee altitude vs. time", "perigee_altitude_vs_time.png",
                   hline=1e5)


def fig_apogee_time():
    return _series("apogee_alt_m", "Apogee altitude (m)",
                   "Apogee altitude vs. time", "apogee_altitude_vs_time.png",
                   hline=1e5)


def fig_energy_time():
    return _series("epsilon_J_per_kg", "Specific energy (J/kg)",
                   "Mechanical energy vs. time", "energy_vs_time.png")


def fig_drag_work_time():
    return _series("drag_work_J_per_kg", "Integrated drag work (J/kg)",
                   "Integrated drag work vs. time", "drag_work_vs_time.png")


def fig_h_time():
    return _series("h_mag_m2_per_s", "Angular momentum |h| (m^2/s)",
                   "Angular momentum vs. time", "angular_momentum_vs_time.png")


def fig_3d_trajectory():
    """3-D re-entry trajectory — reconstruct positions is not stored in
    traj CSV; plot altitude vs time instead is already covered, so plot
    the decay in (alt, a) space as a proxy? Better: skip 3D position since
    trajectory CSV lacks positions — instead plot perigee/apogee."""
    rows = _traj()
    if rows is None:
        return None
    fig, ax = viz.new_fig()
    t_h = _f(rows, "time_s") / 24.0
    ax.plot(t_h, _f(rows, "perigee_alt_m") * 1e-3, label="Perigee", color="#d62728")
    ax.plot(t_h, _f(rows, "apogee_alt_m") * 1e-3, label="Apogee", color="#1f77b4")
    ax.axhline(100.0, color="k", ls="--", lw=1, label="100 km interface")
    ax.set_xlabel("Elapsed time (days)")
    ax.set_ylabel("Altitude (km)")
    ax.set_title("Perigee/apogee decay to re-entry interface")
    ax.legend(); ax.grid(True, ls=":", alpha=0.6)
    return _save(fig, "perigee_apogee_decay.png")


def _scatter_lifetime(xkey, xlabel, fname, filter_exp="A_altitude",
                      semilogx=False):
    rows = [r for r in _rows()
            if r.get("experiment") == filter_exp
            and r.get("status") == "reentry"]
    if not rows:
        return None
    x = _f(rows, xkey)
    y = _f(rows, "t_event_days")
    atm = [r["atmosphere"] for r in rows]
    fig, ax = viz.new_fig()
    for name, color, marker in (("exponential", "#d62728", "o"),
                                ("nrlmsise00", "#1f77b4", "s")):
        m = [i for i, a in enumerate(atm) if a.startswith(name)]
        if m:
            (ax.semilogx if semilogx else ax.plot)(
                x[m], y[m], marker + "-", color=color, label=name,
                ms=7 if marker == "o" else 6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Time to 100 km interface (days)")
    ax.set_title(f"Re-entry time vs. {xlabel}")
    ax.legend(); ax.grid(True, which="both" if semilogx else "major",
                         ls=":", alpha=0.6)
    return _save(fig, fname)


def fig_lifetime_vs_altitude():
    return _scatter_lifetime("swept_value", "Initial altitude (km)",
                             "lifetime_vs_altitude.png")


def fig_lifetime_vs_ballistic():
    rows = [r for r in _rows()
            if r.get("experiment") == "B_ballistic"
            and r.get("status") == "reentry"]
    if not rows:
        return None
    fig, ax = viz.new_fig()
    for param, color, marker in (("mass_kg", "#1f77b4", "o"),
                                 ("cd", "#2ca02c", "s"),
                                 ("area_m2", "#d62728", "^")):
        sub = [r for r in rows if r["swept_param"] == param]
        if not sub:
            continue
        beta = [float(r["ballistic_coeff_kg_m2"]) for r in sub]
        t = [float(r["t_event_days"]) for r in sub]
        order = np.argsort(beta)
        ax.plot(np.array(beta)[order], np.array(t)[order],
                marker + "-", color=color, label=param)
    ax.set_xlabel("Ballistic coefficient  beta = m/(Cd A)  (kg/m$^2$)")
    ax.set_ylabel("Time to 100 km interface (days)")
    ax.set_title("Re-entry time vs. ballistic coefficient")
    ax.legend(); ax.grid(True, ls=":", alpha=0.6)
    return _save(fig, "lifetime_vs_ballistic.png")


def fig_lifetime_vs_atmosphere():
    rows = [r for r in _rows()
            if r.get("experiment") == "C_atmosphere"
            and r.get("status") == "reentry"]
    if not rows:
        return None
    fig, ax = viz.new_fig()
    labels = [f"{r['atmosphere']}" for r in rows]
    t = [float(r["t_event_days"]) for r in rows]
    colors = ["#d62728" if "exponential" in l else "#1f77b4" for l in labels]
    x = np.arange(len(rows))
    ax.bar(x, t, color=colors)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right",
                                         fontsize=8)
    ax.set_ylabel("Time to 100 km interface (days)")
    ax.set_title("Re-entry time vs. atmospheric scenario")
    ax.grid(True, axis="y", ls=":", alpha=0.6)
    return _save(fig, "lifetime_vs_atmosphere.png")


def fig_exp_vs_msis():
    """Fig 13: exponential vs NRLMSISE-00 lifetime comparison (Exp A)."""
    return _scatter_lifetime("swept_value", "Initial altitude (km)",
                             "exp_vs_msis_lifetime.png")


def fig_event_convergence():
    """Fig 14: event-time convergence (Experiment F)."""
    rows = [r for r in _rows()
            if r.get("experiment") == "F_convergence"
            and r.get("status") == "reentry"]
    if len(rows) < 2:
        return None
    ref = min(rows, key=lambda r: float(r["swept_value"]) if r["swept_param"] == "rtol" else 1e9)
    # reference: rk45 rtol=1e-10
    ref_t = None
    for r in rows:
        if r["method"].startswith("rk45") and "1e-10" in r["method"]:
            ref_t = float(r["t_event_days"])
    if ref_t is None:
        ref_t = max(float(r["t_event_days"]) for r in rows)
    fig, ax = viz.new_fig()
    for r in rows:
        dt_err = abs(float(r["t_event_days"]) - ref_t)
        ax.scatter(float(r["swept_value"]), dt_err + 1e-9,
                   s=70, label=r["method"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Step size / tolerance")
    ax.set_ylabel("|t_event - t_ref| (days)")
    ax.set_title("Event-time convergence vs. RK45 rtol=1e-10 reference")
    ax.legend(fontsize=7); ax.grid(True, which="both", ls=":", alpha=0.6)
    return _save(fig, "event_time_convergence.png")


def fig_inclination_comparison():
    """Fig 15: prograde vs polar vs retrograde."""
    rows = [r for r in _rows()
            if r.get("experiment") == "E_inclination"
            and r.get("status") == "reentry"]
    if not rows:
        return None
    fig, ax = viz.new_fig()
    for kind, color, marker in (("exponential", "#d62728", "o"),
                                ("nrlmsise00", "#1f77b4", "s")):
        sub = sorted([r for r in rows if r["atmosphere"].startswith(kind)],
                     key=lambda r: float(r["swept_value"]))
        incs = [float(r["swept_value"]) for r in sub]
        ts = [float(r["t_event_days"]) for r in sub]
        if sub:
            ax.plot(incs, ts, marker + "-", color=color,
                    label=f"{kind} (30/90/180 deg)")
    ax.set_xlabel("Inclination (deg)")
    ax.set_ylabel("Time to 100 km interface (days)")
    ax.set_title("Re-entry time vs. inclination "
                 "(co-rotation effect on drag)")
    ax.legend(); ax.grid(True, ls=":", alpha=0.6)
    return _save(fig, "inclination_comparison.png")


def generate_all_plots():
    paths = {}
    for name, fn in [
        ("altitude_vs_time", fig_altitude_time),
        ("semimajor_axis", fig_semimajor_time),
        ("eccentricity", fig_eccentricity_time),
        ("perigee", fig_perigee_time),
        ("apogee", fig_apogee_time),
        ("energy", fig_energy_time),
        ("drag_work", fig_drag_work_time),
        ("angular_momentum", fig_h_time),
        ("perigee_apogee_decay", fig_3d_trajectory),
        ("lifetime_vs_altitude", fig_lifetime_vs_altitude),
        ("lifetime_vs_ballistic", fig_lifetime_vs_ballistic),
        ("lifetime_vs_atmosphere", fig_lifetime_vs_atmosphere),
        ("exp_vs_msis", fig_exp_vs_msis),
        ("event_convergence", fig_event_convergence),
        ("inclination", fig_inclination_comparison),
    ]:
        try:
            p = fn()
            if p is not None:
                paths[name] = p
        except Exception as exc:
            print(f"  plot {name} failed: {exc}")
    return paths


if __name__ == "__main__":
    generate_all_plots()
