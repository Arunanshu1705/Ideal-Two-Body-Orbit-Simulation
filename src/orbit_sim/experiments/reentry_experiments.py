"""Stage 7: re-entry / orbital-lifetime experiment suite.

Outputs under ``results/reentry/``:
    csv/lifetime_metrics.csv     one row per propagation
    csv/*.csv                    per-experiment series where useful
    trajectories/*.csv           selected decay trajectories
    metadata/*.json              environment + configuration
    plots/                       figures via reentry_visualization

All runs use the event-based propagators in
``orbit_sim.integrators.reentry_integrator`` — the 100 km crossing is
located by solver event detection (RK45) or Hermite-interpolant root
solving (RK4), never by inspecting saved samples.

Environmental scenario (constant space weather — documented, NOT a
forecast): epoch 2024-03-20 12:00 UTC, F10.7=140, F10.7a=135, Ap=10,
GTD7 method — identical to Stage 6.
"""

import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from orbit_sim.atmospheres import atmosphere as atm
from orbit_sim.core.config import EARTH_RADIUS
from orbit_sim.integrators import reentry_integrator as ri
from orbit_sim.integrators import reentry_integrator
from orbit_sim.perturbations import drag_physics as dp
from orbit_sim.perturbations import reentry_analysis as ra
from orbit_sim.three_dimensional import orbits_3d, physics_3d as p3d

RESULTS_DIR = Path(__file__).resolve().parents[3] / "results"
RE_DIR = RESULTS_DIR / "reentry"
CSV_DIR = RE_DIR / "csv"
PLOTS_DIR = RE_DIR / "plots"
TRAJ_DIR = RE_DIR / "trajectories"
META_DIR = RE_DIR / "metadata"

# Documented constant-space-weather environment.
EPOCH = datetime(2024, 3, 20, 12, 0, 0, tzinfo=timezone.utc)
MSIS_ENV = dict(f107=140.0, f107a=135.0, ap=10.0, method="gtd7d")
MSIS_ENV_HIGH = dict(f107=200.0, f107a=190.0, ap=30.0, method="gtd7d")
MSIS_ENV_LOW = dict(f107=90.0, f107a=95.0, ap=5.0, method="gtd7d")

T_MAX_S = 3.0 * 365.25 * 86400.0   # 3 years cap
H_REENTRY_M = ri.DEFAULT_REENTRY_ALT_M
BASE_SAT = dp.SatelliteDragConfig()   # 500 kg, Cd=2.2, A=2.0 m^2


def _msis_config(**env):
    return atm.NRLMSISE00Config(epoch=EPOCH, **{**MSIS_ENV, **env})


def msis_provider(**env):
    return atm.NRLMSISE00AtmosphereProvider(_msis_config(**env))


def circular_state(alt_m, inc_deg):
    """Circular orbit state at perigee=apogee=alt, argp=nu=0."""
    a = EARTH_RADIUS + float(alt_m)
    return orbits_3d.classical_elements_to_cartesian(
        a, 0.0, np.radians(inc_deg), 0.7, 0.0, 0.0,
        mu=p3d.MU)


def eccentric_state(perigee_alt_m, e, inc_deg):
    rp = EARTH_RADIUS + float(perigee_alt_m)
    a = rp / (1.0 - float(e))
    return orbits_3d.classical_elements_to_cartesian(
        a, float(e), np.radians(inc_deg), 0.7, 0.3, 0.0, mu=p3d.MU)


def run_case(tag, state0, atm_kind="exponential", atm_name="nominal",
             sat_config=None, method="rk45", rtol=1e-8, dt=None,
             h_reentry_m=H_REENTRY_M, t_max=T_MAX_S, include_drag=True,
             save_traj=False, verbose=False):
    """One propagation + analysis; returns (result, analysis, row)."""
    sat_config = sat_config or BASE_SAT
    atm_config = None
    atmosphere_fn = None
    env = {}
    if atm_kind == "exponential":
        atm_config = atm.get_atmosphere_config(atm_name)
        provider_name = f"exponential:{atm_name}"
    elif atm_kind == "nrlmsise00":
        provider = msis_provider()
        atmosphere_fn = provider.density
        provider_name = "nrlmsise00"
        env = dict(MSIS_ENV)
    else:
        raise ValueError(atm_kind)

    kwargs = dict(h_reentry_m=h_reentry_m, epoch=EPOCH,
                  include_j2=True, include_drag=include_drag,
                  atm_config=atm_config, sat_config=sat_config,
                  atmosphere_fn=atmosphere_fn)
    if method == "rk45":
        res = ri.propagate_rk45_reentry(
            state0, t_max, rtol=rtol, **kwargs)
        cfg_label = f"rk45 rtol={rtol:g}"
    else:
        res = ri.propagate_rk4_reentry(state0, dt, t_max, **kwargs)
        cfg_label = f"rk4 dt={dt:g}s"

    ana = None
    if res.status in ("reentry", "no_event") and len(
            res.traj_t) + (len(res.sol.t) if res.sol is not None else 0) > 2:
        try:
            ana = ra.analyze_reentry(
                res, epoch=EPOCH, sat_config=sat_config,
                atmosphere_fn=atmosphere_fn, atm_config=atm_config,
                h_reentry_m=h_reentry_m)
        except Exception:
            ana = None

    s = ana.summary if ana is not None else {}
    row = {
        "tag": tag, "status": res.status, "message": res.message,
        "atmosphere": provider_name, "method": cfg_label,
        "h_reentry_km": h_reentry_m * 1e-3,
        "t_max_days": t_max / 86400.0,
        "mass_kg": sat_config.mass_kg, "cd": sat_config.cd,
        "area_m2": sat_config.area_m2,
        "ballistic_coeff_kg_m2": ri.ballistic_coefficient(sat_config),
        "nfev": res.nfev, "runtime_s": res.runtime_s,
        "t_event_days": (res.t_event / 86400.0
                         if np.isfinite(res.t_event) else float("nan")),
        "revs_completed": s.get("revs_completed", float("nan")),
        "initial_alt_km": s.get("initial_alt_m", float("nan")) * 1e-3,
        "initial_perigee_km": s.get("initial_perigee_alt_m", float("nan")) * 1e-3,
        "initial_apogee_km": s.get("initial_apogee_alt_m", float("nan")) * 1e-3,
        "initial_a_km": s.get("initial_a_m", float("nan")) * 1e-3,
        "initial_e": s.get("initial_e", float("nan")),
        "initial_i_deg": s.get("initial_i_deg", float("nan")),
        "final_perigee_km": s.get("final_perigee_alt_m", float("nan")) * 1e-3,
        "final_apogee_km": s.get("final_apogee_alt_m", float("nan")) * 1e-3,
        "delta_energy_J_per_kg": s.get("energy_change_J_per_kg", float("nan")),
        "drag_work_J_per_kg": s.get("integrated_drag_work_J_per_kg", float("nan")),
        "rel_h_change": s.get("rel_h_change", float("nan")),
    }
    if save_traj and ana is not None:
        _save_traj(ana, TRAJ_DIR / f"{tag}.csv")
    if verbose:
        print(f"  {tag}: {res.status} t={row['t_event_days']:.2f} d "
              f"({res.runtime_s:.1f}s)")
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


def _save_rows(rows):
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(CSV_DIR / "lifetime_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)


def _meta(extra=None):
    META_DIR.mkdir(parents=True, exist_ok=True)
    cfg = {
        "epoch_utc": EPOCH.isoformat(),
        "msis_env": MSIS_ENV, "msis_env_high": MSIS_ENV_HIGH,
        "msis_env_low": MSIS_ENV_LOW,
        "h_reentry_m": H_REENTRY_M,
        "t_max_days": T_MAX_S / 86400.0,
        "base_satellite": BASE_SAT.to_dict(),
        "note": "constant space-weather scenario; illustrative Cd/A",
        "statuses": ["reentry", "no_event", "domain_failure",
                     "failed", "invalid_config"],
    }
    if extra:
        cfg.update(extra)
    with open(META_DIR / "reentry_config.json", "w") as f:
        json.dump(cfg, f, indent=2, default=str)


# ----------------------------------------------------------------------
# Experiments
# ----------------------------------------------------------------------

def experiment_A_altitude(verbose=True):
    """Circular orbits, perigee alt 150-400 km, exp+MSIS nominal."""
    rows = []
    for alt in (150e3, 200e3, 250e3, 300e3, 350e3, 400e3):
        st = circular_state(alt, 45.0)
        for kind in ("exponential", "nrlmsise00"):
            tag = f"A_alt{alt/1e3:.0f}km_{kind}"
            _, _, row = run_case(tag, st, atm_kind=kind, verbose=verbose)
            row["experiment"] = "A_altitude"
            row["swept_param"] = "initial_altitude_km"
            row["swept_value"] = alt * 1e-3
            rows.append(row)
    return rows


def experiment_B_ballistic(verbose=True):
    """Vary mass, Cd, area one-at-a-time (exp nominal, 400 km circ)."""
    rows = []
    st = circular_state(400e3, 45.0)
    sats = [
        ("mass_kg", 250.0, dp.SatelliteDragConfig(mass_kg=250.0)),
        ("mass_kg", 500.0, BASE_SAT),
        ("mass_kg", 1000.0, dp.SatelliteDragConfig(mass_kg=1000.0)),
        ("cd", 1.5, dp.SatelliteDragConfig(cd=1.5)),
        ("cd", 2.2, BASE_SAT),
        ("cd", 3.0, dp.SatelliteDragConfig(cd=3.0)),
        ("area_m2", 1.0, dp.SatelliteDragConfig(area_m2=1.0)),
        ("area_m2", 2.0, BASE_SAT),
        ("area_m2", 5.0, dp.SatelliteDragConfig(area_m2=5.0)),
        ("area_m2", 10.0, dp.SatelliteDragConfig(area_m2=10.0)),
    ]
    for param, val, sat in sats:
        tag = f"B_{param}{val:g}"
        _, _, row = run_case(tag, st, atm_kind="exponential",
                             sat_config=sat, verbose=verbose)
        row["experiment"] = "B_ballistic"
        row["swept_param"] = param
        row["swept_value"] = val
        rows.append(row)
    return rows


def experiment_C_atmosphere(verbose=True):
    """Atmospheric scenario comparison at 400 km circular, i=45."""
    rows = []
    st = circular_state(400e3, 45.0)
    specs = [
        ("exponential", "low", "exponential"),
        ("exponential", "nominal", "exponential"),
        ("exponential", "high", "exponential"),
        ("nrlmsise00", "nominal", "nrlmsise00"),
    ]
    for kind, label, tagkind in specs:
        tag = f"C_{tagkind}_{label}"
        atm_kind = "nrlmsise00" if tagkind == "nrlmsise00" else "exponential"
        _, _, row = run_case(tag, st, atm_kind=atm_kind, atm_name=label,
                             verbose=verbose)
        row["experiment"] = "C_atmosphere"
        row["swept_param"] = "atmosphere"
        row["swept_value"] = f"{atm_kind}:{label}"
        rows.append(row)
    return rows


def experiment_D_eccentricity(verbose=True):
    """e = 0, 0.05, 0.1, 0.2 at 400 km perigee, i=45."""
    rows = []
    for e in (0.0, 0.05, 0.1, 0.2):
        st = eccentric_state(400e3, e, 45.0)
        _, _, row = run_case(f"D_e{e}_exp", st, atm_kind="exponential",
                             verbose=verbose)
        row["experiment"] = "D_eccentricity"
        row["swept_param"] = "eccentricity"
        row["swept_value"] = e
        rows.append(row)
        # MSIS only where the whole orbit stays <= 1000 km apogee.
        el = orbits_3d.cartesian_to_classical_elements(st, mu=p3d.MU)
        apogee_km = el.a * (1 + el.e) - EARTH_RADIUS
        if apogee_km * 1e-3 <= 1000.0:
            _, _, row = run_case(f"D_e{e}_msis", st, atm_kind="nrlmsise00",
                                 verbose=verbose)
            row["experiment"] = "D_eccentricity"
            row["swept_param"] = "eccentricity"
            row["swept_value"] = e
            rows.append(row)
        else:
            rows.append({
                "tag": f"D_e{e}_msis", "status": "domain_failure",
                "message": f"apogee {apogee_km*1e-3:.0f} km exceeds "
                           "NRLMSISE-00 1000 km ceiling",
                "atmosphere": "nrlmsise00", "method": "rk45 rtol=1e-6",
                "experiment": "D_eccentricity", "swept_param": "eccentricity",
                "swept_value": e, "initial_apogee_km": apogee_km * 1e-3,
            })
    return rows


def experiment_E_inclination(verbose=True):
    """Prograde (i=30), polar (i=90), retrograde (i=180), 400 km circ."""
    rows = []
    for inc in (30.0, 90.0, 180.0):
        st = circular_state(400e3, inc)
        for kind in ("exponential", "nrlmsise00"):
            tag = f"E_i{inc:.0f}_{kind}"
            _, _, row = run_case(tag, st, atm_kind=kind, verbose=verbose)
            row["experiment"] = "E_inclination"
            row["swept_param"] = "inclination_deg"
            row["swept_value"] = inc
            rows.append(row)
    return rows


def experiment_F_convergence(verbose=True):
    """Event-time convergence: RK45 rtols + RK4 dts, 400 km circ exp."""
    rows = []
    st = circular_state(400e3, 45.0)
    for rt in (1e-6, 1e-8, 1e-10):
        _, _, row = run_case(f"F_rk45_{rt:g}", st, atm_kind="exponential",
                             method="rk45", rtol=rt, verbose=verbose)
        row["experiment"] = "F_convergence"
        row["swept_param"] = "rtol"
        row["swept_value"] = rt
        rows.append(row)
    for dt in (60.0, 30.0):
        _, _, row = run_case(f"F_rk4_dt{dt:g}", st, atm_kind="exponential",
                             method="rk4", dt=dt, verbose=verbose)
        row["experiment"] = "F_convergence"
        row["swept_param"] = "dt_s"
        row["swept_value"] = dt
        rows.append(row)
    return rows


def run_all(verbose=True):
    for d in (CSV_DIR, PLOTS_DIR, TRAJ_DIR, META_DIR):
        d.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for name, fn in [
        ("A", experiment_A_altitude),
        ("B", experiment_B_ballistic),
        ("C", experiment_C_atmosphere),
        ("D", experiment_D_eccentricity),
        ("E", experiment_E_inclination),
        ("F", experiment_F_convergence),
    ]:
        if verbose:
            print(f"Experiment {name}...")
        rows = fn(verbose=verbose)
        all_rows.extend(rows)
    # Baseline trajectory for the time-series figures.
    if verbose:
        print("Baseline trajectory (400 km circular, exp nominal)...")
    _, _, brow = run_case(
        "baseline_400km_exp", circular_state(400e3, 45.0),
        atm_kind="exponential", method="rk45", rtol=1e-8,
        save_traj=True, verbose=verbose)
    brow["experiment"] = "baseline"
    all_rows.append(brow)
    _save_rows(all_rows)
    _meta({"runs": len(all_rows),
           "reentry": sum(1 for r in all_rows if r.get("status") == "reentry"),
           "no_event": sum(1 for r in all_rows if r.get("status") == "no_event"),
           "domain_failure": sum(1 for r in all_rows
                                 if r.get("status") == "domain_failure")})
    return all_rows


if __name__ == "__main__":
    run_all()
