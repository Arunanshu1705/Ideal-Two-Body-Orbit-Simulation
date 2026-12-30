"""Stage 8: time-varying space-weather experiment suite.

Outputs under ``results/space_weather/``:
    data/        raw KP_AP files + processed space_weather_daily.csv
    csv/         lifetime_metrics.csv + scenario density scans
    trajectories/ selected decay trajectories (CSV)
    metadata/    run configuration JSON
    plots/       figures via space_weather_visualization

Environmental data: NOAA/NCEI KP_AP (GFZ Kp/Ap + Ottawa F10.7),
2015-01-01..2018-04-30. The dynamic provider uses the MSIS previous-day
F10.7 convention, 81-day centred F10.7a, daily Ap and — in Ap-history
mode — the 7-element ap_a array with switch 9 = -1.

Experiment epoch: 2016-09-01 00:00 UTC (inside valid F10.7a coverage).
Baseline orbit: 400 km circular, i=45 deg, illustrative satellite
(500 kg, Cd=2.2, A=2.0 m^2), RK45 rtol=1e-8, 100 km interface.
"""

import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from orbit_sim.atmospheres import atmosphere as atm
from orbit_sim.atmospheres import space_weather as sw
from orbit_sim.core.config import EARTH_RADIUS
from orbit_sim.integrators import reentry_integrator as ri
from orbit_sim.perturbations import drag_physics as dp
from orbit_sim.perturbations import reentry_analysis as ra
from orbit_sim.three_dimensional import orbits_3d, physics_3d as p3d

ROOT = Path(__file__).resolve().parents[3]
SW_DIR = ROOT / "results" / "space_weather"
DATA_DIR = SW_DIR / "data"
CSV_DIR = SW_DIR / "csv"
PLOTS_DIR = SW_DIR / "plots"
TRAJ_DIR = SW_DIR / "trajectories"
META_DIR = SW_DIR / "metadata"
SERIES_CSV = DATA_DIR / "space_weather_daily.csv"

EPOCH = datetime(2016, 9, 1, 0, 0, 0, tzinfo=timezone.utc)
# Experiment D uses an earlier epoch: F10.7a lookups are only valid for
# days [first+40d, last-40d] = 2015-02-10..2018-03-22, so starting at
# 2015-03-01 gives ~1117 days of coverage — enough for a ~900-day
# lifetime. Starting later (EPOCH) leaves only ~233 days and the run
# honestly reports environment_data_exhausted (verified).
TV_EPOCH = datetime(2015, 3, 1, 0, 0, 0, tzinfo=timezone.utc)
T_MAX_S = 3.0 * 365.25 * 86400.0
H_REENTRY_M = ri.DEFAULT_REENTRY_ALT_M
BASE_SAT = dp.SatelliteDragConfig()
RTOL = 1e-8

# Constant environmental scenarios (documented, solar units).
ENV_LOW = dict(f107=90.0, f107a=95.0, ap=5.0)
ENV_NOMINAL = dict(f107=140.0, f107a=135.0, ap=10.0)
ENV_HIGH = dict(f107=200.0, f107a=190.0, ap=30.0)
ENV_QUIET_AP = dict(f107=140.0, f107a=135.0, ap=3.0)
ENV_STORM_AP = dict(f107=140.0, f107a=135.0, ap=50.0)
ENV_LOW_SOL_HIGH_AP = dict(f107=90.0, f107a=95.0, ap=50.0)
ENV_HIGH_SOL_LOW_AP = dict(f107=200.0, f107a=190.0, ap=5.0)


def load_series(csv_path=SERIES_CSV):
    return sw.SpaceWeatherSeries.from_csv(csv_path)


def circular_state(alt_m=400e3, inc_deg=45.0):
    a = EARTH_RADIUS + float(alt_m)
    return orbits_3d.classical_elements_to_cartesian(
        a, 0.0, np.radians(inc_deg), 0.7, 0.0, 0.0, mu=p3d.MU)


def _window_mean_env(series, epoch=EPOCH, days=400):
    """Mean f107/f107a/ap over [epoch, epoch+days] — constant comparator."""
    t0 = np.datetime64(epoch.date())
    t1 = t0 + np.timedelta64(int(days), "D")
    m = (series.dates >= t0) & (series.dates < t1)
    return {
        "f107": float(np.nanmean(series.f107[m])),
        "f107a": float(np.nanmean(series.f107a[m])),
        "ap": float(np.nanmean(series.ap[m])),
        "window_days": int(m.sum()),
    }


def run_case(tag, state0, *, atmosphere_fn=None, atm_config=None,
             sat_config=None, epoch=EPOCH, t_max=T_MAX_S,
             h_reentry_m=H_REENTRY_M, rtol=RTOL, save_traj=False,
             verbose=False, extra_meta=None):
    """One propagation + analysis; returns (result, analysis, row)."""
    sat_config = sat_config or BASE_SAT
    kwargs = dict(h_reentry_m=h_reentry_m, epoch=epoch,
                  include_j2=True, include_drag=True,
                  atm_config=atm_config, sat_config=sat_config,
                  atmosphere_fn=atmosphere_fn)
    t0 = time.perf_counter()
    res = ri.propagate_rk45_reentry(state0, t_max, rtol=rtol, **kwargs)
    ana = None
    if res.status in ("reentry", "no_event") and res.sol is not None \
            and res.sol.sol is not None:
        try:
            ana = ra.analyze_reentry(
                res, epoch=epoch, sat_config=sat_config,
                atmosphere_fn=atmosphere_fn, atm_config=atm_config,
                h_reentry_m=h_reentry_m)
        except Exception:
            ana = None
    s = ana.summary if ana is not None else {}
    row = {
        "tag": tag, "status": res.status, "message": res.message,
        "epoch_utc": epoch.isoformat(),
        "h_reentry_km": h_reentry_m * 1e-3,
        "t_max_days": t_max / 86400.0,
        "rtol": rtol,
        "mass_kg": sat_config.mass_kg, "cd": sat_config.cd,
        "area_m2": sat_config.area_m2,
        "ballistic_coeff_kg_m2": ri.ballistic_coefficient(sat_config),
        "nfev": res.nfev, "runtime_s": res.runtime_s,
        "t_event_days": (res.t_event / 86400.0
                         if np.isfinite(res.t_event) else float("nan")),
        "revs_completed": s.get("revs_completed", float("nan")),
        "initial_alt_km": s.get("initial_alt_m", float("nan")) * 1e-3,
        "initial_perigee_km": s.get("initial_perigee_alt_m", float("nan")) * 1e-3,
        "initial_a_km": s.get("initial_a_m", float("nan")) * 1e-3,
        "initial_e": s.get("initial_e", float("nan")),
        "initial_i_deg": s.get("initial_i_deg", float("nan")),
        "final_perigee_km": s.get("final_perigee_alt_m", float("nan")) * 1e-3,
        "final_apogee_km": s.get("final_apogee_alt_m", float("nan")) * 1e-3,
        "delta_energy_J_per_kg": s.get("energy_change_J_per_kg", float("nan")),
        "drag_work_J_per_kg": s.get("integrated_drag_work_J_per_kg",
                                  float("nan")),
        "rel_h_change": s.get("rel_h_change", float("nan")),
    }
    if extra_meta:
        row.update(extra_meta)
    if save_traj and ana is not None:
        _save_traj(ana, TRAJ_DIR / f"{tag}.csv")
    if verbose:
        print(f"  {tag}: {res.status} "
              f"t={row['t_event_days']:.2f} d ({res.runtime_s:.0f}s)",
              flush=True)
    return res, ana, row


def _save_traj(ana, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "altitude_m", "a_m", "e", "i_rad",
                    "perigee_alt_m", "apogee_alt_m", "epsilon_J_per_kg",
                    "h_mag_m2_per_s", "drag_accel_mps2", "rho_kg_m3",
                    "drag_power_W_per_kg", "drag_work_J_per_kg"])
        for k in range(len(ana.time_s)):
            w.writerow([f"{ana.time_s[k]:.3f}", f"{ana.altitude_m[k]:.3f}",
                        f"{ana.a_m[k]:.3f}", f"{ana.e[k]:.8f}",
                        f"{ana.i_rad[k]:.8f}", f"{ana.perigee_alt_m[k]:.3f}",
                        f"{ana.apogee_alt_m[k]:.3f}",
                        f"{ana.epsilon_J_per_kg[k]:.10e}",
                        f"{ana.h_mag[k]:.10e}",
                        f"{ana.drag_accel_mag_mps2[k]:.6e}",
                        f"{ana.rho_kg_m3[k]:.6e}",
                        f"{ana.drag_power_W_per_kg[k]:.6e}",
                        f"{ana.drag_work_J_per_kg[k]:.6e}"])


def _msis_const_provider(env, epoch=EPOCH):
    cfg = atm.NRLMSISE00Config(epoch=epoch, method="gtd7d", **env)
    return atm.NRLMSISE00AtmosphereProvider(cfg)


def _save_rows(rows, name="lifetime_metrics.csv"):
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(CSV_DIR / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)


def _meta(extra=None):
    META_DIR.mkdir(parents=True, exist_ok=True)
    series = load_series()
    cfg = {
        "epoch_utc": EPOCH.isoformat(),
        "rtol": RTOL, "h_reentry_m": H_REENTRY_M,
        "t_max_days": T_MAX_S / 86400.0,
        "base_satellite": BASE_SAT.to_dict(),
        "satellite_note": "illustrative parameters, not a real spacecraft",
        "dataset": series.summary(),
        "dataset_csv": str(SERIES_CSV.relative_to(ROOT)),
        "constant_envs": {
            "low": ENV_LOW, "nominal": ENV_NOMINAL, "high": ENV_HIGH,
            "quiet_ap": ENV_QUIET_AP, "storm_ap": ENV_STORM_AP,
            "low_sol_high_ap": ENV_LOW_SOL_HIGH_AP,
            "high_sol_low_ap": ENV_HIGH_SOL_LOW_AP,
        },
        "statuses": ["reentry", "no_event", "domain_failure", "failed",
                     "environment_data_exhausted"],
    }
    if extra:
        cfg.update(extra)
    with open(META_DIR / "space_weather_config.json", "w") as f:
        json.dump(cfg, f, indent=2, default=str)


# ----------------------------------------------------------------------
# Density-vs-altitude scans (cheap point evaluations, no propagation)
# ----------------------------------------------------------------------

def density_scan(series, epoch=EPOCH):
    """rho(h) at fixed sub-point for constant scenarios + series mean."""
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    alts_km = np.linspace(150.0, 500.0, 36)
    # Fixed ECI point on the prime meridian at epoch -> fixed lat/lon-ish;
    # use provider at t=0 with r chosen for each altitude iteratively.
    rows = []
    envs = {
        "constant_low": ENV_LOW, "constant_nominal": ENV_NOMINAL,
        "constant_high": ENV_HIGH,
        "series_t0": None, "series_t180d": None, "series_storm": None,
    }
    # storm day ~2017-09-08 is day 372 after epoch
    storm_t = 372.0 * 86400.0
    for name, env in envs.items():
        for h_km in alts_km:
            alt_m = h_km * 1e3
            # spherical-altitude ECI vector; geodetic conversion inside
            r = np.array([EARTH_RADIUS + alt_m, 0.0, 0.0])
            try:
                if env is not None:
                    prov = _msis_const_provider(env, epoch)
                    rho = prov.density(0.0, r)
                else:
                    prov = sw.SpaceWeatherAtmosphereProvider(series, epoch)
                    t = {"series_t0": 0.0, "series_t180d": 180 * 86400.0,
                         "series_storm": storm_t}[name]
                    rho = prov.density(t, r)
            except Exception as exc:
                rho = float("nan")
            rows.append({"scenario": name, "alt_km": h_km, "rho": rho})
    keys = ["scenario", "alt_km", "rho"]
    with open(CSV_DIR / "density_vs_altitude.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    return rows


# ----------------------------------------------------------------------
# Propagation experiments
# ----------------------------------------------------------------------

def experiment_A_solar(verbose=True, series=None):
    """Constant low/moderate/high solar activity (Ap fixed nominal-ish)."""
    rows = []
    st = circular_state()
    for label, env in (("low", ENV_LOW), ("moderate", ENV_NOMINAL),
                       ("high", ENV_HIGH)):
        prov = _msis_const_provider(env)
        _, _, row = run_case(f"A_solar_{label}", st,
                             atmosphere_fn=prov.density,
                             verbose=verbose,
                             extra_meta={"experiment": "A_solar",
                                         "swept_param": "f107_scenario",
                                         "swept_value": label,
                                         "env": env})
        rows.append(row)
    return rows


def experiment_B_geomagnetic(verbose=True, series=None):
    """Quiet vs disturbed Ap at fixed moderate solar flux."""
    rows = []
    st = circular_state()
    for label, env in (("quiet", ENV_QUIET_AP), ("storm", ENV_STORM_AP)):
        prov = _msis_const_provider(env)
        _, _, row = run_case(f"B_ap_{label}", st,
                             atmosphere_fn=prov.density,
                             verbose=verbose,
                             extra_meta={"experiment": "B_geomagnetic",
                                         "swept_param": "ap",
                                         "swept_value": env["ap"],
                                         "env": env})
        rows.append(row)
    return rows


def experiment_C_combined(verbose=True, series=None):
    """Solar x geomagnetic combinations."""
    rows = []
    st = circular_state()
    for label, env in (("low_sol_high_ap", ENV_LOW_SOL_HIGH_AP),
                       ("high_sol_low_ap", ENV_HIGH_SOL_LOW_AP)):
        prov = _msis_const_provider(env)
        _, _, row = run_case(f"C_{label}", st,
                             atmosphere_fn=prov.density,
                             verbose=verbose,
                             extra_meta={"experiment": "C_combined",
                                         "swept_param": "combined_env",
                                         "swept_value": label,
                                         "env": env})
        rows.append(row)
    return rows


def experiment_D_timevarying(verbose=True, series=None):
    """Time-varying series vs constant inputs; isolates Ap-history mode."""
    rows = []
    if series is None:
        series = load_series()
    st = circular_state()
    mean_env = _window_mean_env(series, epoch=TV_EPOCH, days=400)
    # D1: time-varying indices, daily-Ap mode (no ap history)
    prov_d1 = sw.SpaceWeatherAtmosphereProvider(
        series, TV_EPOCH, use_ap_history=False)
    _, _, row = run_case("D_tvarying_dailyap", st,
                         atmosphere_fn=prov_d1.density, epoch=TV_EPOCH,
                         save_traj=True, verbose=verbose,
                         extra_meta={"experiment": "D_timevarying",
                                     "swept_param": "env_mode",
                                     "swept_value": "time_varying_dailyap"})
    rows.append(row)
    # D2: time-varying indices + Ap history (switch 9 = -1)
    prov_d2 = sw.SpaceWeatherAtmosphereProvider(
        series, TV_EPOCH, use_ap_history=True)
    _, _, row = run_case("D_tvarying_aphistory", st,
                         atmosphere_fn=prov_d2.density, epoch=TV_EPOCH,
                         save_traj=True, verbose=verbose,
                         extra_meta={"experiment": "D_timevarying",
                                     "swept_param": "env_mode",
                                     "swept_value": "time_varying_aphistory"})
    rows.append(row)
    # D3: constant window-mean environment (daily-Ap mode)
    prov_d3 = _msis_const_provider(
        {k: mean_env[k] for k in ("f107", "f107a", "ap")}, epoch=TV_EPOCH)
    _, _, row = run_case("D_constant_windowmean", st,
                         atmosphere_fn=prov_d3.density, epoch=TV_EPOCH,
                         verbose=verbose,
                         extra_meta={"experiment": "D_timevarying",
                                     "swept_param": "env_mode",
                                     "swept_value": "constant_windowmean",
                                     "env": mean_env})
    rows.append(row)
    return rows


def experiment_E_exhaustion(verbose=True, series=None):
    """Truncated dataset must yield environment_data_exhausted, no lifetime."""
    rows = []
    if series is None:
        series = load_series()
    st = circular_state()
    # Keep ~80 days from epoch (plus 10 days of prior history for the
    # previous-day F10.7 and Ap-history lookups) -> run cannot finish.
    i0 = int(np.searchsorted(series.dates, np.datetime64(EPOCH.date())))
    sub = sw.SpaceWeatherSeries(
        dates=series.dates[i0 - 10:i0 + 80],
        f107=series.f107[i0 - 10:i0 + 80],
        f107a=series.f107a[i0 - 10:i0 + 80],
        ap=series.ap[i0 - 10:i0 + 80],
        ap3h=series.ap3h[i0 - 10:i0 + 80],
        source="truncated:" + series.source,
        interp=series.interp, boundary=series.boundary)
    prov = sw.SpaceWeatherAtmosphereProvider(sub, EPOCH)
    _, _, row = run_case("E_data_exhausted", st,
                         atmosphere_fn=prov.density, t_max=T_MAX_S,
                         verbose=verbose,
                         extra_meta={"experiment": "E_exhaustion",
                                     "swept_param": "dataset_coverage_days",
                                     "swept_value": 80})
    rows.append(row)
    return rows


def run_all(verbose=True, csv_path=SERIES_CSV):
    for d in (CSV_DIR, PLOTS_DIR, TRAJ_DIR, META_DIR):
        d.mkdir(parents=True, exist_ok=True)
    series = load_series(csv_path)
    all_rows = []
    density_scan(series)
    for name, fn in [
        ("A_solar", experiment_A_solar),
        ("B_geomagnetic", experiment_B_geomagnetic),
        ("C_combined", experiment_C_combined),
        ("D_timevarying", experiment_D_timevarying),
        ("E_exhaustion", experiment_E_exhaustion),
    ]:
        if verbose:
            print(f"Experiment {name}...", flush=True)
        rows = fn(verbose=verbose, series=series)
        all_rows.extend(rows)
    _save_rows(all_rows)
    _meta({
        "runs": len(all_rows),
        "reentry": sum(1 for r in all_rows if r.get("status") == "reentry"),
        "no_event": sum(1 for r in all_rows if r.get("status") == "no_event"),
        "domain_failure": sum(1 for r in all_rows
                              if r.get("status") == "domain_failure"),
        "environment_data_exhausted": sum(
            1 for r in all_rows
            if r.get("status") == "environment_data_exhausted"),
    })
    return all_rows


def run_cli(csv_path):
    """CLI path: one time-varying propagation from a user CSV.

    Accepts both the Stage 8 processed schema (``date_utc, f107, ...``)
    and the Stage 9 extended schema (``f107_observed, f107_adjusted,
    data_status, ...``); extended files auto-detected by header.
    """
    header = open(csv_path, encoding="utf-8").readline()
    if "f107_observed" in header:
        from orbit_sim.atmospheres import space_weather_sources as src
        series = src.series_from_extended_csv(csv_path)
    else:
        series = sw.SpaceWeatherSeries.from_csv(csv_path)
    # Epoch = first day with full F10.7a coverage.
    valid = np.where(np.isfinite(series.f107a))[0]
    epoch = series._day_to_utc(series.dates[valid[0]])
    prov = sw.SpaceWeatherAtmosphereProvider(series, epoch)
    st = circular_state()
    res, ana, row = run_case(
        "cli_space_weather", st, atmosphere_fn=prov.density,
        epoch=epoch, save_traj=True, verbose=True,
        extra_meta={"cli_csv": str(csv_path)})
    _save_rows([row], "cli_run.csv")
    return row


if __name__ == "__main__":
    run_all()
