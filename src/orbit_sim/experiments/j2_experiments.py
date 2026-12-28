"""Stage 4 J2 perturbation experiment runner (3-D).

Saves all outputs under ``results/j2_experiments/``:
    - csv/j2_experiment_metrics.csv
    - csv/j2_scenarios.csv
    - csv/trajectories/*.csv (representative sampled trajectories + elements)
    - reports/j2_experiment_config.json
    - reports/environment.json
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
from orbit_sim.three_dimensional import integrators_3d as i3d
from orbit_sim.perturbations import j2_analysis as j2a
from orbit_sim.three_dimensional import orbits_3d as o3d
from orbit_sim.three_dimensional import physics_3d as p3d
from orbit_sim.core.config import EARTH_RADIUS, INITIAL_ALTITUDE

RESULTS_DIR = Path(__file__).resolve().parents[3] / "results"
J2_DIR = RESULTS_DIR / "j2_experiments"
CSV_DIR = J2_DIR / "csv"
TRAJ_DIR = CSV_DIR / "trajectories"
PLOTS_DIR = J2_DIR / "plots"
REPORTS_DIR = J2_DIR / "reports"

J2_ECCENTRICITIES = (0.1, 0.3)
J2_INCLINATIONS_DEG = (30.0, 45.0, 63.435, 90.0)
J2_FIXED_DTS = (30.0, 10.0, 5.0)
J2_RK45_RTOLS = (1e-6, 1e-8, 1e-10)
J2_PERIODS = 50

INIT_RAAN_DEG = 25.0
INIT_ARGP_DEG = 40.0
INIT_NU_DEG = 0.0


def build_j2_scenario(e, inc_deg, perigee_alt=INITIAL_ALTITUDE, mu=p3d.MU):
    """Build initial elements and 6-D Cartesian state for a J2 scenario."""
    rp = float(EARTH_RADIUS + perigee_alt)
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
        "i_rad": i_rad,
        "a_m": a,
        "rp_m": rp,
        "raan0_rad": raan_rad,
        "argp0_rad": argp_rad,
        "nu0_rad": nu_rad,
        "period_s": period,
        "state0": state0,
    }


def run_j2_single(method, config_val, scen, n_periods=J2_PERIODS, include_j2=True):
    """Run one 3-D simulation and time it with time.perf_counter()."""
    duration = float(n_periods) * scen["period_s"]
    state0 = scen["state0"]

    t0 = time.perf_counter()
    if method == "rk45":
        res = i3d.simulate_rk45_3d(
            state0, duration, rtol=float(config_val), include_j2=include_j2
        )
        cfg_label = f"rtol={float(config_val):g}"
    else:
        res = i3d.simulate_fixed_3d(
            method, state0, float(config_val), duration, include_j2=include_j2
        )
        cfg_label = f"dt={float(config_val):g}s"
    runtime_s = time.perf_counter() - t0
    return res, cfg_label, runtime_s


def save_dict_rows_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_sampled_3d_csv(result, prec, cons, path, max_points=1001):
    """Save sampled 3-D trajectory, energy, h_z, and orbital elements."""
    hist = prec["history"]
    n = len(result.time)
    idx = np.unique(np.linspace(0, n - 1, min(n, max_points), dtype=int))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "x_m", "y_m", "z_m", "vx_mps", "vy_mps", "vz_mps",
                         "epsilon_J_per_kg", "hz_m2_per_s", "h_mag_m2_per_s"])
        for k in idx:
            p = result.positions[k]
            v = result.velocities[k]
            writer.writerow([
                f"{result.time[k]:.6f}", f"{p[0]:.6f}", f"{p[1]:.6f}", f"{p[2]:.6f}",
                f"{v[0]:.6f}", f"{v[1]:.6f}", f"{v[2]:.6f}",
                f"{cons['epsilon'][k]:.12e}", f"{cons['h_z'][k]:.12e}", f"{cons['h_mag'][k]:.12e}",
            ])


def run_all_j2_experiments(verbose=True):
    """Execute the full Stage 4 J2 experiment matrix and save CSVs/metadata."""
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    TRAJ_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    scenarios = []
    for e in J2_ECCENTRICITIES:
        for inc_deg in J2_INCLINATIONS_DEG:
            scenarios.append(build_j2_scenario(e, inc_deg))

    # Save scenario table
    scen_rows = [
        {
            "e": s["e"],
            "inc_deg": s["inc_deg"],
            "a_m": s["a_m"],
            "rp_m": s["rp_m"],
            "period_s": s["period_s"],
            "raan0_deg": INIT_RAAN_DEG,
            "argp0_deg": INIT_ARGP_DEG,
            "nu0_deg": INIT_NU_DEG,
            "x0_m": s["state0"][0],
            "y0_m": s["state0"][1],
            "z0_m": s["state0"][2],
            "vx0_mps": s["state0"][3],
            "vy0_mps": s["state0"][4],
            "vz0_mps": s["state0"][5],
        }
        for s in scenarios
    ]
    save_dict_rows_csv(CSV_DIR / "j2_scenarios.csv", scen_rows)

    runs_spec = []
    for s in scenarios:
        for dt in J2_FIXED_DTS:
            for m in ("euler", "rk4", "velocity_verlet"):
                runs_spec.append((s, m, dt, True, J2_PERIODS))
        for rtol in J2_RK45_RTOLS:
            runs_spec.append((s, "rk45", rtol, True, J2_PERIODS))

    # Additional baseline & circular cases for plots/validation
    scen_circ = build_j2_scenario(0.0, 45.0)
    runs_spec.append((scen_circ, "velocity_verlet", 10.0, True, J2_PERIODS))
    scen_45_01 = build_j2_scenario(0.1, 45.0)
    runs_spec.append((scen_45_01, "velocity_verlet", 10.0, False, J2_PERIODS))
    runs_spec.append((scen_45_01, "rk45", 1e-8, False, J2_PERIODS))

    metric_rows = []
    key_outputs = {}

    if verbose:
        print(f"Running {len(runs_spec)} Stage-4 3-D J2 experiments...")

    for idx, (s, method, val, inc_j2, n_p) in enumerate(runs_spec, 1):
        cfg_label = f"rtol={float(val):g}" if method == "rk45" else f"dt={float(val):g}s"
        try:
            res, cfg_label, rt = run_j2_single(method, val, s, n_periods=n_p, include_j2=inc_j2)
            prec = j2a.compare_precession_rates(res, s["a_m"], s["e"], s["i_rad"])
            cons = j2a.analyze_conservation_3d(res)
            hist = prec["history"]

            row = {
                "status": "ok",
                "error_reason": "",
                "e": s["e"],
                "inc_deg": s["inc_deg"],
                "include_j2": inc_j2,
                "n_periods": n_p,
                "duration_s": n_p * s["period_s"],
                "method": method,
                "config_label": cfg_label,
                "config_value": float(val),
                "n_steps": res.n_steps,
                "nfev": res.nfev,
                "eval_kind": res.eval_kind,
                "runtime_s": rt,
                "raan_pred_deg_day": prec["raan_pred_deg_day"],
                "raan_num_deg_day": prec["raan_num_deg_day"],
                "raan_abs_err_deg_day": prec["raan_abs_err_deg_day"],
                "raan_rel_err": prec["raan_rel_err"],
                "argp_pred_deg_day": prec["argp_pred_deg_day"],
                "argp_num_deg_day": prec["argp_num_deg_day"],
                "argp_abs_err_deg_day": prec["argp_abs_err_deg_day"],
                "argp_rel_err": prec["argp_rel_err"],
                "max_rel_energy_error": cons["max_rel_energy_error"],
                "rms_rel_energy_error": cons["rms_rel_energy_error"],
                "final_rel_energy_error": cons["final_rel_energy_error"],
                "max_rel_hz_error": cons["max_rel_hz_error"],
                "rms_rel_hz_error": cons["rms_rel_hz_error"],
                "max_rel_h_mag_variation": cons["max_rel_h_mag_variation"],
                "inc_std_deg": float(np.degrees(np.std(hist["i_rad"]))),
                "e_std": float(np.std(hist["e"])),
                "a_std_m": float(np.std(hist["a_m"])),
            }
            key_outputs[(s["e"], s["inc_deg"], method, val, inc_j2)] = (res, prec, cons)

            if val in (10.0, 1e-8) and s["inc_deg"] in (45.0, 63.435):
                tag = "j2" if inc_j2 else "newt"
                fname = f"{method}_{cfg_label}_e{s['e']:g}_i{s['inc_deg']:g}_{tag}.csv".replace("=", "")
                save_sampled_3d_csv(res, prec, cons, TRAJ_DIR / fname)

        except Exception as exc:
            row = {
                "status": "failed",
                "error_reason": str(exc),
                "e": s["e"],
                "inc_deg": s["inc_deg"],
                "include_j2": inc_j2,
                "n_periods": n_p,
                "duration_s": n_p * s["period_s"],
                "method": method,
                "config_label": cfg_label,
                "config_value": float(val),
                "n_steps": 0,
                "nfev": 0,
                "eval_kind": "",
                "runtime_s": float("nan"),
                "raan_pred_deg_day": float("nan"),
                "raan_num_deg_day": float("nan"),
                "raan_abs_err_deg_day": float("nan"),
                "raan_rel_err": float("nan"),
                "argp_pred_deg_day": float("nan"),
                "argp_num_deg_day": float("nan"),
                "argp_abs_err_deg_day": float("nan"),
                "argp_rel_err": float("nan"),
                "max_rel_energy_error": float("nan"),
                "rms_rel_energy_error": float("nan"),
                "final_rel_energy_error": float("nan"),
                "max_rel_hz_error": float("nan"),
                "rms_rel_hz_error": float("nan"),
                "max_rel_h_mag_variation": float("nan"),
                "inc_std_deg": float("nan"),
                "e_std": float("nan"),
                "a_std_m": float("nan"),
            }
        metric_rows.append(row)
        if verbose and (idx % 16 == 0 or idx == len(runs_spec)):
            print(f"  [{idx}/{len(runs_spec)}] e={s['e']} i={s['inc_deg']} {method} {cfg_label} "
                  f"status={row['status']} maxE={row['max_rel_energy_error']:.2e}")

    save_dict_rows_csv(CSV_DIR / "j2_experiment_metrics.csv", metric_rows)

    with open(REPORTS_DIR / "j2_experiment_config.json", "w") as f:
        json.dump(
            {
                "eccentricities": list(J2_ECCENTRICITIES),
                "inclinations_deg": list(J2_INCLINATIONS_DEG),
                "fixed_dts_s": list(J2_FIXED_DTS),
                "rk45_rtols": list(J2_RK45_RTOLS),
                "n_periods": J2_PERIODS,
                "init_raan_deg": INIT_RAAN_DEG,
                "init_argp_deg": INIT_ARGP_DEG,
                "total_runs": len(runs_spec),
            },
            f,
            indent=2,
        )

    import matplotlib
    import scipy
    with open(REPORTS_DIR / "environment.json", "w") as f:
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

    return metric_rows, key_outputs


if __name__ == "__main__":
    rows, outputs = run_all_j2_experiments(verbose=True)
    from orbit_sim.visualization import j2_visualization as j2v
    plots = j2v.generate_all_j2_plots(rows, outputs)
    print(f"Generated {len(plots)} Stage-4 J2 plots under {PLOTS_DIR}")
