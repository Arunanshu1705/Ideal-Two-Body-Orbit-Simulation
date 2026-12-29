"""Stage 8 figures: space-weather series, density scans, decay comparisons.

Reads outputs written by ``space_weather_experiments`` under
``results/space_weather/`` and the processed dataset CSV. All times are
UTC; densities kg/m^3; lifetimes are days to the 100 km interface.
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from orbit_sim.atmospheres import space_weather as sw

ROOT = Path(__file__).resolve().parents[3]
SW_DIR = ROOT / "results" / "space_weather"
DATA_DIR = SW_DIR / "data"
CSV_DIR = SW_DIR / "csv"
PLOTS_DIR = SW_DIR / "plots"
TRAJ_DIR = SW_DIR / "trajectories"

H_REENTRY_KM = 100.0


def _load_series():
    return sw.SpaceWeatherSeries.from_csv(DATA_DIR / "space_weather_daily.csv")


def _load_metrics():
    path = CSV_DIR / "lifetime_metrics.csv"
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _load_density_scan():
    path = CSV_DIR / "density_vs_altitude.csv"
    if not path.exists():
        return {}
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            out.setdefault(row["scenario"], []).append(
                (float(row["alt_km"]), float(row["rho"])))
    for k in out:
        out[k] = np.array(out[k])
    return out


def _load_traj(name):
    path = TRAJ_DIR / f"{name}.csv"
    if not path.exists():
        return None
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    keys = rows[0].keys()
    return {k: np.array([float(r[k]) for r in rows]) for k in keys}


def _save(fig, name):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    p = PLOTS_DIR / name
    fig.tight_layout()
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


# ----------------------------------------------------------------------
# 1-3. Environmental index series
# ----------------------------------------------------------------------

def plot_f107():
    s = _load_series()
    x = [str(d)[:10] for d in s.dates]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(x[::7], s.f107[::7], ".", ms=3, label="daily F10.7")
    ax.plot(x[::7], s.f107a[::7], "-", lw=1.2, label="F10.7a (81-day)")
    ax.set_ylabel("F10.7 [10$^{-22}$ W m$^{-2}$ Hz$^{-1}$]")
    ax.set_xlabel("UTC date")
    ax.set_title("Solar 10.7-cm radio flux — NOAA/NCEI KP_AP")
    ax.legend(); ax.grid(alpha=0.3)
    ax.set_xticks(x[::182]); ax.set_xticklabels(x[::182], rotation=30,
                                                ha="right", fontsize=8)
    return _save(fig, "01_f107_series.png")


def plot_f107a():
    s = _load_series()
    x = np.arange(len(s.dates))
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(x, s.f107a, lw=1.0)
    ax.set_ylabel("F10.7a [solar flux units]")
    ax.set_xlabel("days since 2015-01-01 (UTC)")
    ax.set_title("81-day centred mean F10.7 (solar-cycle proxy)")
    ax.grid(alpha=0.3)
    return _save(fig, "02_f107a_series.png")


def plot_ap():
    s = _load_series()
    x = [str(d)[:10] for d in s.dates]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(x[::3], s.ap[::3], ".", ms=2, label="daily Ap")
    ax.plot(x[::3], s.ap3h.reshape(-1)[::24], "x", ms=2,
            label="3-hourly ap (sampled)", alpha=0.6)
    ax.axhline(50, ls="--", c="r", lw=0.8, label="Ap=50 (storm)")
    ax.set_ylabel("Ap index")
    ax.set_xlabel("UTC date")
    ax.set_title("Geomagnetic activity — daily and 3-hourly Ap")
    ax.legend(); ax.grid(alpha=0.3)
    ax.set_xticks(x[::182]); ax.set_xticklabels(x[::182], rotation=30,
                                                ha="right", fontsize=8)
    return _save(fig, "03_ap_series.png")


# ----------------------------------------------------------------------
# 4-6. Density comparisons
# ----------------------------------------------------------------------

def plot_solar_scenarios():
    scan = _load_density_scan()
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, label in (("constant_low", "low solar (F10.7=90)"),
                        ("constant_nominal", "moderate (F10.7=140)"),
                        ("constant_high", "high solar (F10.7=200)")):
        if name in scan:
            ax.semilogy(scan[name][:, 0], scan[name][:, 1], lw=1.4,
                        label=label)
    ax.axhline(1e-12, ls=":", c="gray", lw=0.8)
    ax.set_xlabel("geodetic altitude [km]")
    ax.set_ylabel("mass density [kg/m$^3$]")
    ax.set_title("NRLMSISE-00 density vs altitude — solar scenarios")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    return _save(fig, "04_density_solar_scenarios.png")


def plot_geomag_scenarios():
    # density_vs_altitude.csv has no dedicated Ap scan; use the two
    # time-slices which bracket quiet vs storm conditions instead.
    scan = _load_density_scan()
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, label in (("series_t0", "2016-09-01 (Ap=28)"),
                        ("series_t180d", "2017-03-01"),
                        ("series_storm", "2017-09-08 storm (Ap=106)")):
        if name in scan:
            ax.semilogy(scan[name][:, 0], scan[name][:, 1], lw=1.4,
                        label=label)
    ax.set_xlabel("geodetic altitude [km]")
    ax.set_ylabel("mass density [kg/m$^3$]")
    ax.set_title("Time-varying NRLMSISE-00 density — quiet vs storm")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    return _save(fig, "05_density_geomag_scenarios.png")


def plot_density_altitude_all():
    scan = _load_density_scan()
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, arr in scan.items():
        ax.semilogy(arr[:, 0], arr[:, 1], lw=1.2, label=name)
    ax.set_xlabel("geodetic altitude [km]")
    ax.set_ylabel("mass density [kg/m$^3$]")
    ax.set_title("NRLMSISE-00 density vs altitude — all scenarios")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
    return _save(fig, "06_density_vs_altitude_all.png")


# ----------------------------------------------------------------------
# 7-12. Decay time series from saved trajectories
# ----------------------------------------------------------------------

def _traj_plots():
    daily = _load_traj("D_tvarying_dailyap")
    hist = _load_traj("D_tvarying_aphistory")
    return daily, hist


def plot_density_vs_time():
    daily, hist = _traj_plots()
    fig, ax = plt.subplots(figsize=(10, 4))
    for d, lab in ((daily, "daily-Ap mode"), (hist, "Ap-history mode")):
        if d is not None:
            ax.semilogy(d["time_s"] / 86400.0, d["rho_kg_m3"], lw=0.6,
                        label=lab)
    ax.set_xlabel("elapsed time [days]")
    ax.set_ylabel("mass density [kg/m$^3$]")
    ax.set_title("Atmospheric density along trajectory (time-varying MSIS)")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    return _save(fig, "07_density_vs_time.png")


def plot_drag_accel_vs_time():
    daily, hist = _traj_plots()
    fig, ax = plt.subplots(figsize=(10, 4))
    for d, lab in ((daily, "daily-Ap mode"), (hist, "Ap-history mode")):
        if d is not None:
            ax.semilogy(d["time_s"] / 86400.0,
                        d["drag_accel_mps2"], lw=0.6, label=lab)
    ax.set_xlabel("elapsed time [days]")
    ax.set_ylabel("drag acceleration [m/s$^2$]")
    ax.set_title("Drag acceleration along trajectory")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    return _save(fig, "08_drag_accel_vs_time.png")


def plot_altitude_vs_time():
    daily, hist = _traj_plots()
    fig, ax = plt.subplots(figsize=(10, 4))
    for d, lab in ((daily, "daily-Ap mode"), (hist, "Ap-history mode")):
        if d is not None:
            ax.plot(d["time_s"] / 86400.0, d["altitude_m"] / 1e3, lw=0.8,
                    label=lab)
    ax.axhline(H_REENTRY_KM, ls="--", c="r", lw=1.0,
               label="100 km interface")
    ax.set_xlabel("elapsed time [days]")
    ax.set_ylabel("geocentric altitude [km]")
    ax.set_title("Altitude decay — time-varying space weather")
    ax.legend(); ax.grid(alpha=0.3)
    return _save(fig, "09_altitude_vs_time.png")


def plot_sma_vs_time():
    daily, hist = _traj_plots()
    fig, ax = plt.subplots(figsize=(10, 4))
    for d, lab in ((daily, "daily-Ap mode"), (hist, "Ap-history mode")):
        if d is not None:
            ax.plot(d["time_s"] / 86400.0, d["a_m"] / 1e3, lw=0.8,
                    label=lab)
    ax.set_xlabel("elapsed time [days]")
    ax.set_ylabel("semi-major axis [km]")
    ax.set_title("Semi-major axis decay (osculating)")
    ax.legend(); ax.grid(alpha=0.3)
    return _save(fig, "10_sma_vs_time.png")


def plot_energy_vs_time():
    daily, hist = _traj_plots()
    fig, ax = plt.subplots(figsize=(10, 4))
    for d, lab in ((daily, "daily-Ap mode"), (hist, "Ap-history mode")):
        if d is not None:
            ax.plot(d["time_s"] / 86400.0,
                    d["epsilon_J_per_kg"] / 1e6, lw=0.8, label=lab)
    ax.set_xlabel("elapsed time [days]")
    ax.set_ylabel("specific energy [MJ/kg]")
    ax.set_title("Mechanical energy (incl. J2 potential) vs time")
    ax.legend(); ax.grid(alpha=0.3)
    return _save(fig, "11_energy_vs_time.png")


def plot_drag_work_vs_time():
    daily, hist = _traj_plots()
    fig, ax = plt.subplots(figsize=(10, 4))
    for d, lab in ((daily, "daily-Ap mode"), (hist, "Ap-history mode")):
        if d is not None:
            ax.plot(d["time_s"] / 86400.0,
                    d["drag_work_J_per_kg"] / 1e3, lw=0.8, label=lab)
    ax.set_xlabel("elapsed time [days]")
    ax.set_ylabel("integrated drag work [kJ/kg]")
    ax.set_title("Cumulative drag work vs time")
    ax.legend(); ax.grid(alpha=0.3)
    return _save(fig, "12_drag_work_vs_time.png")


# ----------------------------------------------------------------------
# 13-15. Comparisons
# ----------------------------------------------------------------------

def plot_const_vs_tvarying():
    rows = _load_metrics()
    pick = [r for r in rows if r.get("tag") in
            ("D_tvarying_dailyap", "D_tvarying_aphistory",
             "D_constant_windowmean")]
    if len(pick) < 2:
        return None
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = [r["tag"].replace("D_", "") for r in pick]
    t = [float(r["t_event_days"]) if r["t_event_days"] not in ("", "nan")
         else np.nan for r in pick]
    colors = ["tab:blue", "tab:orange", "tab:green"]
    ax.bar(labels, t, color=colors[:len(labels)])
    ax.set_ylabel("time to 100 km [days]")
    ax.set_title("Constant vs time-varying space weather (400 km, i=45)")
    ax.tick_params(axis="x", rotation=15)
    for i, v in enumerate(t):
        if np.isfinite(v):
            ax.text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    return _save(fig, "13_const_vs_tvarying.png")


def plot_lifetime_comparison():
    rows = _load_metrics()
    ok = [r for r in rows if r.get("status") == "reentry"
          and r.get("t_event_days") not in ("", "nan")]
    if not ok:
        return None
    fig, ax = plt.subplots(figsize=(12, 5))
    labels = [r["tag"] for r in ok]
    t = [float(r["t_event_days"]) for r in ok]
    groups = {}
    for r in ok:
        exp = r.get("experiment", "?")
        groups.setdefault(exp, []).append((r["tag"], float(r["t_event_days"])))
    colors = {"A_solar": "tab:blue", "B_geomagnetic": "tab:orange",
              "C_combined": "tab:green", "D_timevarying": "tab:red"}
    x = np.arange(len(ok))
    ax.bar(x, t,
           color=[colors.get(r.get("experiment", ""), "gray") for r in ok])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("time to 100 km [days]")
    ax.set_title("Re-entry lifetimes — space-weather experiments")
    ax.grid(alpha=0.3, axis="y")
    return _save(fig, "14_lifetime_comparison.png")


def plot_interpolation_sensitivity():
    """Density at a fixed point: step vs linear interpolation, ~30 days."""
    series_step = sw.SpaceWeatherSeries.from_csv(
        DATA_DIR / "space_weather_daily.csv", interp="step")
    series_lin = sw.SpaceWeatherSeries.from_csv(
        DATA_DIR / "space_weather_daily.csv", interp="linear")
    ep = series_step.start_utc
    # pick epoch mid-series
    import datetime as _dt
    ep = _dt.datetime(2017, 1, 1, tzinfo=_dt.timezone.utc)
    ps = sw.SpaceWeatherAtmosphereProvider(series_step, ep)
    pl = sw.SpaceWeatherAtmosphereProvider(series_lin, ep)
    r = np.array([6378137.0 + 400e3, 0.0, 0.0])
    ts = np.linspace(0, 30 * 86400.0, 200)
    rho_s = np.array([ps.density(t, r) for t in ts])
    rho_l = np.array([pl.density(t, r) for t in ts])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    a1.plot(ts / 86400.0, rho_s, lw=0.8, label="step (daily values)")
    a1.plot(ts / 86400.0, rho_l, lw=0.8, label="linear (daily series)")
    a1.set_ylabel("rho [kg/m$^3$]")
    a1.set_title("Interpolation sensitivity — fixed 400 km point")
    a1.legend(); a1.grid(alpha=0.3)
    a2.plot(ts / 86400.0, (rho_l - rho_s) / rho_s * 100.0, lw=0.8, c="k")
    a2.set_xlabel("elapsed time [days]")
    a2.set_ylabel("relative difference [%]")
    a2.grid(alpha=0.3)
    return _save(fig, "15_interpolation_sensitivity.png")


def generate_all_plots():
    outs = {}
    for name, fn in [
        ("f107", plot_f107), ("f107a", plot_f107a), ("ap", plot_ap),
        ("solar", plot_solar_scenarios),
        ("geomag", plot_geomag_scenarios),
        ("density_all", plot_density_altitude_all),
        ("rho_t", plot_density_vs_time), ("drag_t", plot_drag_accel_vs_time),
        ("alt_t", plot_altitude_vs_time), ("sma_t", plot_sma_vs_time),
        ("energy_t", plot_energy_vs_time), ("work_t", plot_drag_work_vs_time),
        ("const_tv", plot_const_vs_tvarying),
        ("lifetimes", plot_lifetime_comparison),
        ("interp", plot_interpolation_sensitivity),
    ]:
        try:
            p = fn()
            if p:
                outs[name] = str(p)
                print(f"  plot {name}: {p.name}")
        except Exception as exc:
            print(f"  plot {name}: SKIPPED ({exc})")
    return outs


if __name__ == "__main__":
    generate_all_plots()
