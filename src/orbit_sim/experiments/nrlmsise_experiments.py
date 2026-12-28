"""Stage 6: NRLMSISE-00 empirical atmosphere experiments.

Outputs under ``results/nrlmsise00/``:
    csv/density_comparison.csv      exponential vs NRLMSISE-00 vs altitude
    csv/drag_vs_altitude.csv        drag accel vs altitude (circular-speed)
    csv/orbital_decay_metrics.csv   per-run decay/conservation metrics
    trajectories/*.csv              selected trajectory time series
    metadata/*.json                 environment + experiment configuration
    plots/                          14 figures (via nrlmsise_visualization)

ENVIRONMENTAL ASSUMPTIONS (illustrative, NOT climatological):
    epoch      = 2024-03-20 12:00 UTC (equinox, moderate activity)
    f107       = 140.0, f107a = 135.0, ap = 10.0
    fixed loc  = lat 45.0 N, lon 0.0 E  (density-comparison point only)

Two density modes are compared:
    - "exponential": Stage-5 nominal exponential atmosphere (static).
    - "nrlmsise00":  NRLMSISE00AtmosphereProvider in GLOBAL mode —
      geodetic lat/lon/alt and UTC are evaluated at every RHS call from the
      ECI state via GMST + WGS84 (earth_frame). This is a genuine
      time-varying atmosphere along the orbit.
"""

import csv
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from orbit_sim.atmospheres import atmosphere as atm
from orbit_sim.perturbations import drag_analysis as da
from orbit_sim.perturbations import drag_physics as dp
from orbit_sim.three_dimensional import earth_frame as ef
from orbit_sim.integrators import integrators_drag as idrag
from orbit_sim.three_dimensional import physics_3d as p3d
from orbit_sim.core.config import EARTH_RADIUS, INITIAL_ALTITUDE

RESULTS_DIR = Path(__file__).resolve().parents[3] / "results"
MSIS_DIR = RESULTS_DIR / "nrlmsise00"
CSV_DIR = MSIS_DIR / "csv"
PLOTS_DIR = MSIS_DIR / "plots"
TRAJ_DIR = MSIS_DIR / "trajectories"
META_DIR = MSIS_DIR / "metadata"

# --- Documented experimental environment (illustrative) ---
EXPERIMENT_ENV = {
    "epoch": datetime(2024, 3, 20, 12, 0, 0, tzinfo=timezone.utc),
    "f107": 140.0,
    "f107a": 135.0,
    "ap": 10.0,
    "method": "gtd7d",
    "fixed_lat_deg": 45.0,   # density-comparison location only
    "fixed_lon_deg": 0.0,
}

# Altitude grid for the density comparison (m).
DENSITY_ALTS_M = np.array(
    [150e3, 200e3, 250e3, 300e3, 350e3, 400e3, 450e3, 500e3,
     600e3, 700e3, 800e3, 1000e3])

SPECIES = ["he", "o", "n2", "o2", "ar", "h", "n", "o_anomalous"]


def make_msis_config(fixed_location=True):
    """NRLMSISE00Config for the documented experiment environment."""
    return atm.NRLMSISE00Config(
        epoch=EXPERIMENT_ENV["epoch"],
        f107=EXPERIMENT_ENV["f107"],
        f107a=EXPERIMENT_ENV["f107a"],
        ap=EXPERIMENT_ENV["ap"],
        method=EXPERIMENT_ENV["method"],
        fixed_lat_deg=(EXPERIMENT_ENV["fixed_lat_deg"]
                       if fixed_location else None),
        fixed_lon_deg=(EXPERIMENT_ENV["fixed_lon_deg"]
                       if fixed_location else None),
    )


def _save_csv(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _fmt(x):
    if isinstance(x, float):
        return f"{x:.10e}" if x != 0.0 else "0"
    return x


# ---------------------------------------------------------------------------
# Part A: density comparison
# ---------------------------------------------------------------------------

def run_density_comparison():
    """Compare exponential vs NRLMSISE-00 density over the altitude grid."""
    exp_cfg = atm.get_atmosphere_config("nominal")
    msis_cfg = make_msis_config(fixed_location=True)
    epoch = EXPERIMENT_ENV["epoch"]

    rows = []
    species_rows = []
    for alt_m in DENSITY_ALTS_M:
        alt_km = alt_m * 1e-3
        rho_exp = atm.atmospheric_density(alt_m, config=exp_cfg)
        st = atm.nrlmsise00_state(
            epoch, alt_m,
            EXPERIMENT_ENV["fixed_lat_deg"], EXPERIMENT_ENV["fixed_lon_deg"],
            f107=EXPERIMENT_ENV["f107"], f107a=EXPERIMENT_ENV["f107a"],
            ap=EXPERIMENT_ENV["ap"], method=EXPERIMENT_ENV["method"],
        )
        rho_msis = st["rho_kg_m3"]
        ratio = rho_msis / rho_exp
        pct = 100.0 * (rho_msis - rho_exp) / rho_exp
        rows.append([_fmt(alt_km), _fmt(rho_exp), _fmt(rho_msis),
                     _fmt(ratio), _fmt(pct)])
        nd = st["number_density_m3"]
        species_rows.append(
            [f"{alt_km:.0f}", _fmt(st["rho_kg_m3"]),
             _fmt(st["T_at_alt_K"])] +
            [_fmt(nd[s]) for s in SPECIES])

    _save_csv(
        CSV_DIR / "density_comparison.csv",
        ["altitude_km", "rho_exponential_kg_m3", "rho_nrlmsise00_kg_m3",
         "ratio_msis_over_exp", "pct_difference"],
        rows)
    _save_csv(
        CSV_DIR / "species_number_density.csv",
        ["altitude_km", "rho_total_kg_m3", "T_at_alt_K"] +
        [f"n_{s}_m-3" for s in SPECIES],
        species_rows)

    # Drag acceleration vs altitude under a circular-orbit speed
    # assumption (documented illustrative evaluation).
    sat = dp.SatelliteDragConfig(mass_kg=500.0, cd=2.2, area_m2=2.0)
    drag_rows = []
    for alt_m in DENSITY_ALTS_M:
        r = EARTH_RADIUS + alt_m
        v_circ = math.sqrt(p3d.MU / r)
        # Co-rotating atmosphere at the equator for a head-on estimate:
        # |v_rel| ~ v_circ - omega_E * r projected; use full vector eval.
        pos = np.array([r, 0.0, 0.0])
        vel = np.array([0.0, v_circ, 0.0])
        a_exp = dp.drag_acceleration_3d(
            pos, vel, atm_config=exp_cfg, sat_config=sat)
        rho_m = atm.nrlmsise00_state(
            epoch, alt_m,
            EXPERIMENT_ENV["fixed_lat_deg"], EXPERIMENT_ENV["fixed_lon_deg"],
            f107=EXPERIMENT_ENV["f107"], f107a=EXPERIMENT_ENV["f107a"],
            ap=EXPERIMENT_ENV["ap"], method=EXPERIMENT_ENV["method"],
        )["rho_kg_m3"]
        # Same drag law with the MSIS density substituted manually.
        v_rel = dp.relative_velocity_3d(pos, vel)
        a_msis = (-0.5 * rho_m * sat.cd * sat.area_to_mass_m2_kg
                  * float(np.linalg.norm(v_rel))) * v_rel
        drag_rows.append([_fmt(alt_m * 1e-3), _fmt(np.linalg.norm(a_exp)),
                          _fmt(np.linalg.norm(a_msis))])
    _save_csv(
        CSV_DIR / "drag_vs_altitude.csv",
        ["altitude_km", "drag_accel_exp_mps2", "drag_accel_msis_mps2"],
        drag_rows)
    return rows, species_rows, drag_rows


# ---------------------------------------------------------------------------
# Part B: orbital decay comparison
# ---------------------------------------------------------------------------

def _build_scenario(e, inc_deg=45.0, perigee_alt_m=INITIAL_ALTITUDE):
    """Initial elements/state: perigee altitude, e, inclination 45 deg."""
    from orbit_sim.experiments import drag_experiments as de  # reuse validated scenario builder
    return de.build_drag_scenario(e, inc_deg, perigee_alt_m=perigee_alt_m)


def run_decay_case(method, cfg_val, scen, n_periods, atmosphere_kind,
                   include_j2=True, include_drag=True):
    """Run one propagation; return (result, analysis, row)."""
    duration = float(n_periods) * scen["period_s"]
    cfg_label = (f"rtol={float(cfg_val):g}" if method == "rk45"
                 else f"dt={float(cfg_val):g}s")

    exp_cfg = atm.get_atmosphere_config("nominal")
    sat_cfg = dp.SatelliteDragConfig(mass_kg=500.0, cd=2.2, area_m2=2.0)
    provider = None
    atm_fn = None
    if atmosphere_kind == "nrlmsise00":
        provider = atm.NRLMSISE00AtmosphereProvider(make_msis_config(
            fixed_location=False))  # GLOBAL time-varying mode
        atm_fn = provider.density
        atm_cfg_arg = None
        atm_name = "nrlmsise00"
    else:
        atm_cfg_arg = exp_cfg
        atm_name = "exponential:nominal"

    try:
        t0 = time.perf_counter()
        if method == "rk45":
            res = idrag.simulate_rk45_drag(
                scen["state0"], duration, rtol=float(cfg_val),
                include_j2=include_j2, include_drag=include_drag,
                atm_config=atm_cfg_arg, sat_config=sat_cfg,
                atmosphere_fn=atm_fn,
            )
        else:
            res = idrag.simulate_fixed_drag(
                method, scen["state0"], float(cfg_val), duration,
                include_j2=include_j2, include_drag=include_drag,
                atm_config=atm_cfg_arg, sat_config=sat_cfg,
                atmosphere_fn=atm_fn,
            )
        runtime_s = time.perf_counter() - t0

        ana = da.analyze_drag_trajectory(
            res, atm_config=atm_cfg_arg, sat_config=sat_cfg,
            atmosphere_fn=atm_fn,
        )
        s = ana["summary"]
        row = {
            "status": "ok", "error_reason": "",
            "atmosphere": atm_name, "method": method,
            "config": cfg_label, "e": scen["e"], "inc_deg": scen["inc_deg"],
            "perigee_alt_km": scen["perigee_alt_m"] * 1e-3,
            "n_periods": n_periods, "duration_s": duration,
            "include_j2": include_j2, "include_drag": include_drag,
            "mass_kg": sat_cfg.mass_kg, "cd": sat_cfg.cd,
            "area_m2": sat_cfg.area_m2,
            "n_steps": res.n_steps, "nfev": res.nfev,
            "runtime_s": runtime_s,
            "initial_alt_m": s["initial_alt_m"],
            "final_alt_m": s["final_alt_m"],
            "delta_a_m": s["delta_a_m"], "delta_e": s["delta_e"],
            "final_energy_change_J_per_kg": s["final_energy_change_J_per_kg"],
            "integrated_drag_work_J_per_kg": s["integrated_drag_work_J_per_kg"],
            "rel_h_mag_change": s["rel_h_mag_change"],
            "max_drag_accel_mps2": s["max_drag_accel_mps2"],
            "max_rho_kg_m3": (float(np.nanmax(ana["rho_kg_m3"]))
                              if np.any(np.isfinite(ana["rho_kg_m3"]))
                              else float("nan")),
            "mean_rho_kg_m3": (float(np.nanmean(ana["rho_kg_m3"]))
                               if np.any(np.isfinite(ana["rho_kg_m3"]))
                               else float("nan")),
        }
        return res, ana, row
    except Exception as exc:
        row = {
            "status": "failed", "error_reason": str(exc),
            "atmosphere": atm_name, "method": method, "config": cfg_label,
            "e": scen["e"], "inc_deg": scen["inc_deg"],
            "perigee_alt_km": scen["perigee_alt_m"] * 1e-3,
            "n_periods": n_periods, "duration_s": duration,
            "include_j2": include_j2, "include_drag": include_drag,
            "mass_kg": 500.0, "cd": 2.2, "area_m2": 2.0,
            "n_steps": 0, "nfev": 0, "runtime_s": float("nan"),
        }
        return None, None, row


def run_decay_experiments(verbose=True):
    """Main decay matrix + RK45 tolerance sweep."""
    rows = []
    outputs = {}
    specs = []

    # Core matrix: e in {0, 0.1}; atmospheres {exp, msis}; methods
    # {rk4 dt=10s, rk45 rtol=1e-8}; durations {10, 50} periods.
    for e in (0.0, 0.1):
        scen = _build_scenario(e, 45.0)
        for atm_kind in ("exponential", "nrlmsise00"):
            for n_p in (10, 50):
                specs.append(("rk4", 10.0, scen, n_p, atm_kind,
                              f"rk4_e{e}_{atm_kind}_{n_p}p"))
                specs.append(("rk45", 1e-8, scen, n_p, atm_kind,
                              f"rk45_1e-8_e{e}_{atm_kind}_{n_p}p"))

    # RK45 tolerance sweep on e=0, 10 periods, both atmospheres.
    scen0 = _build_scenario(0.0, 45.0)
    for atm_kind in ("exponential", "nrlmsise00"):
        for rt in (1e-6, 1e-10):
            specs.append(("rk45", rt, scen0, 10, atm_kind,
                          f"rk45_{rt:g}_e0_{atm_kind}_10p"))

    # J2-only sanity baseline with MSIS provider present but drag off.
    specs.append(("rk45", 1e-8, scen0, 10, "nrlmsise00",
                  "msis_provider_dragoff_10p"))

    if verbose:
        print(f"Running {len(specs)} Stage-6 decay experiments...")

    for idx, (m, val, scen, n_p, atm_kind, key) in enumerate(specs, 1):
        inc_drag = "dragoff" not in key
        res, ana, row = run_decay_case(
            m, val, scen, n_p, atm_kind,
            include_j2=True, include_drag=inc_drag)
        rows.append(row)
        if res is not None:
            outputs[key] = (res, ana, atm_kind)
            if key in ("rk45_1e-8_e0.0_nrlmsise00_50p",
                       "rk45_1e-8_e0.1_nrlmsise00_50p",
                       "rk4_e0.0_nrlmsise00_50p",
                       "rk45_1e-8_e0.0_exponential_50p",
                       "rk45_1e-8_e0.0_nrlmsise00_10p"):
                _save_traj(ana, TRAJ_DIR / f"{key}.csv")
        if verbose and (idx % 5 == 0 or idx == len(specs)):
            print(f"  [{idx}/{len(specs)}] {key} status={row['status']}")

    _save_csv_rows(CSV_DIR / "orbital_decay_metrics.csv", rows)
    _save_metadata(rows)
    return rows, outputs


def _save_traj(ana, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "time_s", "altitude_m", "a_m", "e", "i_rad", "raan_rad",
            "argp_rad", "perigee_alt_m", "apogee_alt_m",
            "epsilon_J_per_kg", "delta_epsilon_J_per_kg",
            "h_mag_m2_per_s", "h_z_m2_per_s",
            "drag_accel_mag_mps2", "drag_power_W_per_kg", "rho_kg_m3",
        ])
        for k in range(len(ana["time_s"])):
            rho = ana["rho_kg_m3"][k]
            w.writerow([
                f"{ana['time_s'][k]:.6f}", f"{ana['altitude_m'][k]:.4f}",
                f"{ana['a_m'][k]:.4f}", f"{ana['e'][k]:.8f}",
                f"{ana['i_rad'][k]:.8f}", f"{ana['raan_rad'][k]:.8f}",
                f"{ana['argp_rad'][k]:.8f}",
                f"{ana['perigee_alt_m'][k]:.4f}",
                f"{ana['apogee_alt_m'][k]:.4f}",
                f"{ana['epsilon_J_per_kg'][k]:.12e}",
                f"{ana['delta_epsilon_J_per_kg'][k]:.12e}",
                f"{ana['h_mag'][k]:.12e}", f"{ana['h_z'][k]:.12e}",
                f"{ana['drag_accel_mag_mps2'][k]:.12e}",
                f"{ana['drag_power_W_per_kg'][k]:.12e}",
                f"{rho:.10e}" if np.isfinite(rho) else "nan",
            ])


def _save_csv_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = [r for r in rows if r.get("status") == "ok"]
    if not ok:
        return
    keys = list(ok[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _save_metadata(rows):
    META_DIR.mkdir(parents=True, exist_ok=True)
    import scipy
    env = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "nrlmsise00_package": getattr(atm, "NRLMSISE00_PACKAGE_VERSION", "?"),
        "nrlmsise00_model": atm.NRLMSISE00_MODEL_VERSION,
    }
    cfg = {
        "experiment_env": {
            **{k: (v.isoformat() if isinstance(v, datetime) else v)
               for k, v in EXPERIMENT_ENV.items()},
        },
        "msis_config_global": make_msis_config(fixed_location=False).to_dict(),
        "msis_config_fixed": make_msis_config(fixed_location=True).to_dict(),
        "satellite": {"mass_kg": 500.0, "cd": 2.2, "area_m2": 2.0,
                      "note": "illustrative assumptions"},
        "scenarios": "e in {0.0, 0.1}, i=45 deg, perigee 400 km",
        "runs_ok": sum(1 for r in rows if r.get("status") == "ok"),
        "runs_failed": sum(1 for r in rows if r.get("status") != "ok"),
    }
    with open(META_DIR / "environment.json", "w") as f:
        json.dump(env, f, indent=2)
    with open(META_DIR / "nrlmsise_config.json", "w") as f:
        json.dump(cfg, f, indent=2)


def run_all(verbose=True):
    """Full Stage-6 pipeline: density comparison + decay + metadata."""
    for d in (CSV_DIR, PLOTS_DIR, TRAJ_DIR, META_DIR):
        d.mkdir(parents=True, exist_ok=True)
    if verbose:
        print("Stage 6: density comparison")
    dens = run_density_comparison()
    if verbose:
        print("Stage 6: orbital-decay experiments")
    rows, outputs = run_decay_experiments(verbose=verbose)
    _save_metadata(rows)
    return {"density": dens, "decay_rows": rows, "outputs": outputs}


if __name__ == "__main__":
    run_all()
