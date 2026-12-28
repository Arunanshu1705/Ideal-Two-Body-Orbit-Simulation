"""Stage 5 atmospheric drag & J2 coupled orbital-decay experiment suite.

Saves all outputs under ``results/atmospheric_drag/``:
    - csv/drag_experiment_metrics.csv
    - csv/drag_sensitivity_metrics.csv
    - trajectories/*.csv
    - metadata/experiment_config.json
    - metadata/environment.json
"""

import csv
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
from orbit_sim.atmospheres import atmosphere as atm
from orbit_sim.perturbations import drag_analysis as da
from orbit_sim.perturbations import drag_physics as dp
from orbit_sim.integrators import integrators_drag as idrag
from orbit_sim.three_dimensional import orbits_3d as o3d
from orbit_sim.three_dimensional import physics_3d as p3d
from orbit_sim.core.config import EARTH_RADIUS, INITIAL_ALTITUDE

RESULTS_DIR = Path(__file__).resolve().parents[3] / "results"
DRAG_DIR = RESULTS_DIR / "atmospheric_drag"
CSV_DIR = DRAG_DIR / "csv"
TRAJ_DIR = DRAG_DIR / "trajectories"
PLOTS_DIR = DRAG_DIR / "plots"
META_DIR = DRAG_DIR / "metadata"

INIT_RAAN_DEG = 25.0
INIT_ARGP_DEG = 40.0
INIT_NU_DEG = 0.0


def build_drag_scenario(e, inc_deg, perigee_alt_m=INITIAL_ALTITUDE, mu=p3d.MU):
    """Build initial elements and 6-D state for a drag scenario."""
    rp = float(EARTH_RADIUS + perigee_alt_m)
    a = rp / (1.0 - float(e))
    i_rad = math.radians(inc_deg)
    raan_rad = math.radians(INIT_RAAN_DEG)
    argp_rad = math.radians(INIT_ARGP_DEG)
    nu_rad = math.radians(INIT_NU_DEG)
    state0 = o3d.classical_elements_to_cartesian(
        a, e, i_rad, raan_rad, argp_rad, nu_rad, mu=mu
    )
    period = 2.0 * math.pi * math.sqrt((a ** 3) / mu)
    return {
        "e": float(e),
        "inc_deg": float(inc_deg),
        "perigee_alt_m": float(perigee_alt_m),
        "a_m": a,
        "period_s": period,
        "state0": state0,
    }


def run_one_drag_case(
    method,
    cfg_val,
    scen,
    n_periods,
    *,
    include_j2=True,
    include_drag=True,
    atm_config=None,
    sat_config=None,
    atmosphere_fn=None,
):
    """Run and time one Stage-5 simulation; return (res, analysis, row_dict)."""
    if atm_config is None:
        atm_config = atm.get_atmosphere_config("nominal")
    if sat_config is None:
        sat_config = dp.SatelliteDragConfig()

    duration = float(n_periods) * scen["period_s"]
    cfg_label = f"rtol={float(cfg_val):g}" if method == "rk45" else f"dt={float(cfg_val):g}s"

    try:
        t0 = time.perf_counter()
        if method == "rk45":
            res = idrag.simulate_rk45_drag(
                scen["state0"],
                duration,
                rtol=float(cfg_val),
                include_j2=include_j2,
                include_drag=include_drag,
                atm_config=atm_config,
                sat_config=sat_config,
                atmosphere_fn=atmosphere_fn,
            )
        else:
            res = idrag.simulate_fixed_drag(
                method,
                scen["state0"],
                float(cfg_val),
                duration,
                include_j2=include_j2,
                include_drag=include_drag,
                atm_config=atm_config,
                sat_config=sat_config,
                atmosphere_fn=atmosphere_fn,
            )
        runtime_s = time.perf_counter() - t0

        ana = da.analyze_drag_trajectory(
            res, atm_config=atm_config, sat_config=sat_config,
            atmosphere_fn=atmosphere_fn,
        )
        s = ana["summary"]
        row = {
            "status": "ok",
            "error_reason": "",
            "e": scen["e"],
            "inc_deg": scen["inc_deg"],
            "perigee_alt_km": scen["perigee_alt_m"] * 1e-3,
            "n_periods": n_periods,
            "duration_s": duration,
            "include_j2": include_j2,
            "include_drag": include_drag,
            "atm_scenario": atm_config.name if include_drag else "none",
            "mass_kg": sat_config.mass_kg,
            "cd": sat_config.cd,
            "area_m2": sat_config.area_m2,
            "area_to_mass": sat_config.area_to_mass_m2_kg,
            "method": method,
            "config_label": cfg_label,
            "n_steps": res.n_steps,
            "nfev": res.nfev,
            "eval_kind": res.eval_kind,
            "runtime_s": runtime_s,
            **s,
        }
        return res, ana, row

    except Exception as exc:
        row = {
            "status": "failed",
            "error_reason": str(exc),
            "e": scen["e"],
            "inc_deg": scen["inc_deg"],
            "perigee_alt_km": scen["perigee_alt_m"] * 1e-3,
            "n_periods": n_periods,
            "duration_s": duration,
            "include_j2": include_j2,
            "include_drag": include_drag,
            "atm_scenario": atm_config.name if include_drag else "none",
            "mass_kg": sat_config.mass_kg,
            "cd": sat_config.cd,
            "area_m2": sat_config.area_m2,
            "area_to_mass": sat_config.area_to_mass_m2_kg,
            "method": method,
            "config_label": cfg_label,
            "n_steps": 0,
            "nfev": 0,
            "eval_kind": "ode_rhs_evals",
            "runtime_s": float("nan"),
        }
        return None, None, row


def _save_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _save_traj_csv(ana, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "time_s", "altitude_m", "a_m", "e", "i_rad", "raan_rad", "argp_rad",
            "perigee_alt_m", "apogee_alt_m", "epsilon_J_per_kg", "delta_epsilon_J_per_kg",
            "h_mag_m2_per_s", "hz_m2_per_s", "drag_accel_mag_mps2", "drag_power_W_per_kg",
        ])
        for k in range(len(ana["time_s"])):
            w.writerow([
                f"{ana['time_s'][k]:.6f}",
                f"{ana['altitude_m'][k]:.4f}",
                f"{ana['a_m'][k]:.4f}",
                f"{ana['e'][k]:.8f}",
                f"{ana['i_rad'][k]:.8f}",
                f"{ana['raan_rad'][k]:.8f}",
                f"{ana['argp_rad'][k]:.8f}",
                f"{ana['perigee_alt_m'][k]:.4f}",
                f"{ana['apogee_alt_m'][k]:.4f}",
                f"{ana['epsilon_J_per_kg'][k]:.12e}",
                f"{ana['delta_epsilon_J_per_kg'][k]:.12e}",
                f"{ana['h_mag'][k]:.12e}",
                f"{ana['h_z'][k]:.12e}",
                f"{ana['drag_accel_mag_mps2'][k]:.12e}",
                f"{ana['drag_power_W_per_kg'][k]:.12e}",
            ])


def run_all_drag_experiments(verbose=True, atmosphere="exponential"):
    """Run Phase 7 main matrix and Phase 8 sensitivity sweeps."""
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    TRAJ_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)

    atmosphere_fn = None
    if atmosphere == "nrlmsise00":
        from orbit_sim.atmospheres import atmosphere as _atm
        from orbit_sim.experiments.nrlmsise_experiments import make_msis_config
        atmosphere_fn = _atm.NRLMSISE00AtmosphereProvider(
            make_msis_config(fixed_location=False)).density
    elif atmosphere != "exponential":
        raise ValueError(f"Unknown atmosphere {atmosphere!r}")

    main_rows = []
    outputs = {}  # keyed by descriptive tuple for plotting

    # 1. Main matrix: e in {0.0, 0.1}, i in {30, 45, 90}, n_periods in {10, 50}
    # Compare Newtonian only, J2 only, and J2 + drag (low, nominal, high) with RK45(1e-8)
    specs = []
    for e in (0.0, 0.1):
        for inc in (30.0, 45.0, 90.0):
            scen = build_drag_scenario(e, inc)
            for n_p in (10, 50):
                # Newtonian only & J2 only
                specs.append(("rk45", 1e-8, scen, n_p, False, False, atm.get_atmosphere_config("nominal"), dp.SatelliteDragConfig(), f"newt_e{e}_i{inc}_{n_p}p"))
                specs.append(("rk45", 1e-8, scen, n_p, True, False, atm.get_atmosphere_config("nominal"), dp.SatelliteDragConfig(), f"j2_e{e}_i{inc}_{n_p}p"))
                for atm_name in ("low", "nominal", "high"):
                    specs.append(("rk45", 1e-8, scen, n_p, True, True, atm.get_atmosphere_config(atm_name), dp.SatelliteDragConfig(), f"j2drag_{atm_name}_e{e}_i{inc}_{n_p}p"))

    # RK4 (dt=10, 5s) vs RK45 (1e-6, 1e-8, 1e-10) comparison on e=0.0 & e=0.1, i=45 deg, 10 & 50p
    for e in (0.0, 0.1):
        scen = build_drag_scenario(e, 45.0)
        for n_p in (10, 50):
            for dt in (10.0, 5.0):
                specs.append(("rk4", dt, scen, n_p, True, True, atm.get_atmosphere_config("nominal"), dp.SatelliteDragConfig(), f"rk4_dt{dt:g}_e{e}_i45_{n_p}p"))
            for rtol in (1e-6, 1e-10):
                specs.append(("rk45", rtol, scen, n_p, True, True, atm.get_atmosphere_config("nominal"), dp.SatelliteDragConfig(), f"rk45_{rtol:g}_e{e}_i45_{n_p}p"))

    # Longer 200-period decay run (e=0.0, i=45 deg, high density)
    scen_long = build_drag_scenario(0.0, 45.0)
    specs.append(("rk45", 1e-8, scen_long, 200, True, True, atm.get_atmosphere_config("high"), dp.SatelliteDragConfig(), "long_high_200p"))

    if verbose:
        print(f"Running {len(specs)} Stage-5 main drag experiments...")

    for idx, (m, val, scen, n_p, inc_j2, inc_drag, atm_cfg, sat_cfg, key) in enumerate(specs, 1):
        res, ana, row = run_one_drag_case(
            m, val, scen, n_p,
            include_j2=inc_j2, include_drag=inc_drag,
            atm_config=atm_cfg, sat_config=sat_cfg,
            atmosphere_fn=atmosphere_fn,
        )
        main_rows.append(row)
        if res is not None:
            outputs[key] = (res, ana)
            if key in (
                "j2_e0.0_i45.0_50p", "j2drag_nominal_e0.0_i45.0_50p",
                "j2drag_high_e0.0_i45.0_50p", "j2drag_nominal_e0.1_i45.0_50p",
                "long_high_200p",
            ):
                _save_traj_csv(ana, TRAJ_DIR / f"{key}.csv")
        if verbose and (idx % 20 == 0 or idx == len(specs)):
            print(f"  [{idx}/{len(specs)}] {key} status={row['status']}")

    _save_csv(CSV_DIR / "drag_experiment_metrics.csv", main_rows)

    # 2. Phase 8 Sensitivity analysis (one parameter at a time, e=0.0, i=45 deg, 50p, RK45 1e-8)
    sens_rows = []
    base_scen = build_drag_scenario(0.0, 45.0)
    base_atm = atm.get_atmosphere_config("nominal")
    base_sat = dp.SatelliteDragConfig()

    sens_specs = []
    for cd in (1.5, 2.2, 3.0):
        sens_specs.append(("cd", cd, base_scen, base_atm, dp.SatelliteDragConfig(cd=cd)))
    for area in (1.0, 2.0, 5.0, 10.0):
        sens_specs.append(("area_m2", area, base_scen, base_atm, dp.SatelliteDragConfig(area_m2=area)))
    for mass in (250.0, 500.0, 1000.0):
        sens_specs.append(("mass_kg", mass, base_scen, base_atm, dp.SatelliteDragConfig(mass_kg=mass)))
    for alt_km in (300.0, 350.0, 400.0, 500.0, 600.0):
        sens_specs.append(("altitude_km", alt_km, build_drag_scenario(0.0, 45.0, perigee_alt_m=alt_km * 1e3), base_atm, base_sat))
    for e_val in (0.0, 0.1, 0.2):
        sens_specs.append(("eccentricity", e_val, build_drag_scenario(e_val, 45.0), base_atm, base_sat))
    for inc_val in (0.0, 30.0, 45.0, 90.0, 180.0):
        sens_specs.append(("inclination_deg", inc_val, build_drag_scenario(0.0, inc_val), base_atm, base_sat))

    if verbose:
        print(f"Running {len(sens_specs)} Stage-5 sensitivity experiments...")

    for param, pval, sc, ac, scfg in sens_specs:
        res, ana, row = run_one_drag_case(
            "rk45", 1e-8, sc, 50,
            include_j2=True, include_drag=True, atm_config=ac, sat_config=scfg,
            atmosphere_fn=atmosphere_fn,
        )
        row["swept_param"] = param
        row["swept_value"] = pval
        sens_rows.append(row)
        if res is not None:
            outputs[f"sens_{param}_{pval:g}"] = (res, ana)

    _save_csv(CSV_DIR / "drag_sensitivity_metrics.csv", sens_rows)

    with open(META_DIR / "experiment_config.json", "w") as f:
        json.dump(
            {
                "atmospheres": {k: v.to_dict() for k, v in atm.ATMOSPHERE_SCENARIOS.items()},
                "baseline_satellite": dp.SatelliteDragConfig().to_dict(),
                "omega_earth_rad_s": dp.OMEGA_EARTH,
                "main_runs": len(main_rows),
                "sensitivity_runs": len(sens_rows),
            },
            f,
            indent=2,
        )

    import matplotlib
    import scipy
    with open(META_DIR / "environment.json", "w") as f:
        json.dump(
            {
                "python_version": sys.version,
                "platform": platform.platform(),
                "processor": platform.processor(),
                "cpu_count": os.cpu_count(),
                "numpy_version": np.__version__,
                "scipy_version": scipy.__version__,
                "matplotlib_version": matplotlib.__version__,
            },
            f,
            indent=2,
        )

    return main_rows, sens_rows, outputs


if __name__ == "__main__":
    m_rows, s_rows, outs = run_all_drag_experiments(verbose=True)
    from orbit_sim.visualization import drag_visualization as dv
    plots = dv.generate_all_drag_plots(m_rows, s_rows, outs)
    print(f"Generated {len(plots)} Stage-5 drag plots under {PLOTS_DIR}")
