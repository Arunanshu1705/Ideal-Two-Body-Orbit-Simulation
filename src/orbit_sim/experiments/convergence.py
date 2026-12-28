"""Phase 6: numerical accuracy, stability and convergence analysis.

Evaluates Euler and RK4 against the analytic circular-orbit solution:

    x(t) = r0 cos(w t)
    y(t) = r0 sin(w t)
    vx(t) = -r0 w sin(w t)
    vy(t) =  r0 w cos(w t)
    w     = sqrt(mu / r0^3)

Deliverables:
    - time-step sensitivity sweep (dt = 1, 5, 10, 30, 60 s)
    - error metrics per method/time-step (CSV)
    - convergence-order estimation via log-log refinement (CSV)
    - publication figures under results/convergence/
"""

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from orbit_sim.core import analysis
from orbit_sim.core import integrators
from orbit_sim.core import physics
from orbit_sim.visualization import visualization as viz
from orbit_sim.core.config import INITIAL_RADIUS

RESULTS_DIR = Path(__file__).resolve().parents[3] / "results"
CONV_DIR = RESULTS_DIR / "convergence"

# Required sensitivity sweep (seconds).
SWEEP_DTS = [1.0, 5.0, 10.0, 30.0, 60.0]
# Geometric refinement for order estimation (halving steps). The largest
# steps (>= 30 s) are excluded: at those steps Euler is far outside the
# asymptotic regime (its orbit expands ~2x) and biases the fitted slope
# below the theoretical order 1.
CONVERGENCE_DTS = [15.0, 7.5, 3.75, 1.875, 0.9375]

INTEGRATORS = {
    "euler": integrators.euler_step,
    "rk4": integrators.rk4_step,
}
# Derivative evaluations per step — proxy for computational cost.
EVALS_PER_STEP = {"euler": 1, "rk4": 4}


def analytic_circular_state(t, r0=INITIAL_RADIUS, mu=physics.MU):
    """Exact circular-orbit state [x, y, vx, vy] at time t (seconds)."""
    t = np.asarray(t, dtype=float)
    w = math.sqrt(mu / r0 ** 3)
    wt = w * t
    return np.stack([
        r0 * np.cos(wt),
        r0 * np.sin(wt),
        -r0 * w * np.sin(wt),
        r0 * w * np.cos(wt),
    ], axis=-1)


def position_errors(result, r0=INITIAL_RADIUS):
    """Relative position error |p_num(t) - p_exact(t)| / r0 at each step."""
    exact = analytic_circular_state(result.time, r0=r0)
    diff = result.positions - exact[:, :2]
    return np.hypot(diff[:, 0], diff[:, 1]) / r0


def _rel_errors(values):
    """Relative deviation from initial value: |q(t)-q(0)|/|q(0)|."""
    values = np.asarray(values, dtype=float)
    return np.abs(values - values[0]) / abs(values[0])


def sweep_metrics(result):
    """All Phase-6 error metrics for one completed simulation."""
    a = analysis.analyze_trajectory(result)
    pos_err = position_errors(result)
    e_rel = _rel_errors(a["E_total"])
    l_rel = _rel_errors(a["L"])
    return {
        "max_rel_energy_error": float(np.max(e_rel)),
        "final_rel_energy_error": float(e_rel[-1]),
        "max_rel_L_error": float(np.max(l_rel)),
        "final_rel_L_error": float(l_rel[-1]),
        "max_position_error": float(np.max(pos_err)),
        "final_position_error": float(pos_err[-1]),
        "n_steps": len(result.time) - 1,
    }


def run_sweep(dts=SWEEP_DTS, periods=2.0, r0=INITIAL_RADIUS, verbose=False):
    """Run every integrator at every time step; return list of row dicts."""
    from orbit_sim import main  # local import: no cycle

    state0 = main.initial_state()
    duration = periods * physics.orbital_period(r0)
    rows = []
    for name, fn in INTEGRATORS.items():
        for dt in dts:
            res = main.simulate(fn, state0, dt, duration, name=name)
            m = sweep_metrics(res)
            row = {"method": name, "dt_s": dt,
                   "n_steps": m["n_steps"], **{
                       k: m[k] for k in (
                           "max_rel_energy_error", "final_rel_energy_error",
                           "max_rel_L_error", "final_rel_L_error",
                           "max_position_error", "final_position_error")}}
            rows.append(row)
            if verbose:
                print(f"  {name:5s} dt={dt:5.1f}s  "
                      f"maxE={row['max_rel_energy_error']:.3e}  "
                      f"maxpos={row['max_position_error']:.3e}")
    return rows


def convergence_orders(dts=CONVERGENCE_DTS, periods=1.0,
                       error_metric="final_position_error"):
    """Estimate observed convergence order for each integrator.

    Fits log(error) = p*log(dt) + c by least squares over the refinement
    sequence and returns the slope p (expected ~1 for Euler, ~4 for RK4).
    """
    from orbit_sim import main
    state0 = main.initial_state()
    duration = periods * physics.orbital_period(INITIAL_RADIUS)
    out = {}
    for name, fn in INTEGRATORS.items():
        errors = []
        for dt in dts:
            res = main.simulate(fn, state0, dt, duration, name=name)
            errors.append(sweep_metrics(res)[error_metric])
        errors = np.asarray(errors)
        # Guard against a zero error (would make log undefined).
        errors = np.maximum(errors, 1e-300)
        slope, _intercept = np.polyfit(np.log(dts), np.log(errors), 1)
        out[name] = {
            "observed_order": float(slope),
            "errors": errors.tolist(),
            "dts": list(dts),
            "metric": error_metric,
        }
    return out


def save_sweep_csv(rows, path=None):
    path = Path(path) if path else CONV_DIR / "timestep_sweep.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["method", "dt_s", "n_steps", "max_rel_energy_error",
              "final_rel_energy_error", "max_rel_L_error",
              "final_rel_L_error", "max_position_error",
              "final_position_error"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([r["method"], r["dt_s"], r["n_steps"]] +
                       [f"{r[k]:.10e}" for k in header[3:]])
    return path


def save_orders_csv(orders, path=None):
    path = Path(path) if path else CONV_DIR / "convergence_orders.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "observed_order", "metric", "dts_s",
                    "errors"])
        for name, o in orders.items():
            w.writerow([name, f"{o['observed_order']:.6f}", o["metric"],
                        ";".join(str(d) for d in o["dts"]),
                        ";".join(f"{e:.6e}" for e in o["errors"])])
    return path


# ------------------------- figures -------------------------

def _error_vs_dt(rows, key, path, ylabel, title):
    fig, ax = viz.new_fig()
    for name, kw in (("euler", viz.EULER_KW), ("rk4", viz.RK4_KW)):
        pts = sorted((r["dt_s"], r[key]) for r in rows if r["method"] == name)
        ax.loglog([p[0] for p in pts], [p[1] for p in pts],
                  marker="o", markersize=5, **kw)
    ax.set_xlabel("Time step  dt (s)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    return viz.save_figure(fig, path)


def plot_timestep_energy_error(rows, path=None):
    return _error_vs_dt(
        rows, "max_rel_energy_error",
        path or CONV_DIR / "timestep_energy_error.png",
        "Max relative energy error",
        "Energy error vs. time step")


def plot_timestep_L_error(rows, path=None):
    return _error_vs_dt(
        rows, "max_rel_L_error",
        path or CONV_DIR / "timestep_angular_momentum_error.png",
        "Max relative angular-momentum error",
        "Angular-momentum error vs. time step")


def plot_position_error_vs_dt(rows, path=None):
    return _error_vs_dt(
        rows, "max_position_error",
        path or CONV_DIR / "timestep_position_error.png",
        "Max relative position error  $|\\Delta r|/r_0$",
        "Position error vs. time step")


def plot_trajectory_vs_analytical(euler_result, rk4_result, path=None,
                                  max_points=2000):
    """Numerical vs analytical circular trajectory (subsampled for clarity)."""
    path = Path(path) if path else CONV_DIR / "trajectory_vs_analytical.png"
    fig, ax = viz.new_fig()
    exact = analytic_circular_state(
        np.linspace(0, euler_result.time[-1], max_points))
    ax.plot(exact[:, 0] * viz.M_TO_KM, exact[:, 1] * viz.M_TO_KM,
            color="black", linestyle="--", linewidth=1.6,
            label="Analytical", zorder=5)
    for res, kw in ((euler_result, viz.EULER_KW), (rk4_result, viz.RK4_KW)):
        step = max(1, len(res.time) // 800)
        x = res.positions[::step, 0] * viz.M_TO_KM
        y = res.positions[::step, 1] * viz.M_TO_KM
        ax.plot(x, y, **kw)
    ax.add_patch(plt.Circle((0, 0), INITIAL_RADIUS * viz.M_TO_KM,
                            color="#1a5276", alpha=0.95, zorder=3))
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_title("Numerical vs. analytical circular orbit")
    ax.legend(loc="upper right")
    ax.grid(True, linestyle=":", alpha=0.6)
    return viz.save_figure(fig, path)


def plot_error_growth(euler_result, rk4_result, dt, path=None):
    """Euler vs RK4: relative position error growth over the run."""
    path = Path(path) if path else CONV_DIR / "euler_vs_rk4_error_growth.png"
    fig, ax = viz.new_fig()
    for res, kw in ((euler_result, viz.EULER_KW), (rk4_result, viz.RK4_KW)):
        t_h = res.time * viz.S_TO_H
        ax.semilogy(t_h, position_errors(res), **kw)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Relative position error  $|\\Delta r|/r_0$")
    ax.set_title(f"Position-error growth  (dt = {dt:g} s)")
    ax.legend()
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    return viz.save_figure(fig, path)


def plot_accuracy_vs_cost(rows, path=None):
    """Max position error vs. total derivative evaluations (work done)."""
    path = Path(path) if path else CONV_DIR / "accuracy_vs_cost.png"
    fig, ax = viz.new_fig()
    for name, kw in (("euler", viz.EULER_KW), ("rk4", viz.RK4_KW)):
        pts = [(r["n_steps"] * EVALS_PER_STEP[name],
                r["max_position_error"]) for r in rows
               if r["method"] == name]
        pts.sort()
        ax.loglog([p[0] for p in pts], [p[1] for p in pts],
                  marker="o", markersize=5, **kw)
    ax.set_xlabel("Total derivative evaluations (computational cost proxy)")
    ax.set_ylabel("Max relative position error  $|\\Delta r|/r_0$")
    ax.set_title("Accuracy vs. computational cost")
    ax.legend()
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    return viz.save_figure(fig, path)


def run_all(periods=2.0, verbose=True):
    """Execute the full Phase-6 study: sweep, orders, figures, CSVs."""
    from orbit_sim import main
    if verbose:
        print("Phase 6: time-step sensitivity sweep")
    rows = run_sweep(periods=periods, verbose=verbose)
    sweep_csv = save_sweep_csv(rows)

    if verbose:
        print("Phase 6: convergence-order study (1 period)")
    orders = convergence_orders(periods=1.0)
    orders_csv = save_orders_csv(orders)

    # Figures.
    figs = {
        "timestep_energy_error": plot_timestep_energy_error(rows),
        "timestep_L_error": plot_timestep_L_error(rows),
        "timestep_position_error": plot_position_error_vs_dt(rows),
        "accuracy_vs_cost": plot_accuracy_vs_cost(rows),
    }

    # Trajectory comparison + error growth at the nominal dt = 10 s.
    state0 = main.initial_state()
    duration = periods * physics.orbital_period(INITIAL_RADIUS)
    e10 = main.simulate(integrators.euler_step, state0, 10.0, duration,
                        name="euler")
    k10 = main.simulate(integrators.rk4_step, state0, 10.0, duration,
                        name="rk4")
    figs["trajectory_vs_analytical"] = plot_trajectory_vs_analytical(
        e10, k10)
    figs["euler_vs_rk4_error_growth"] = plot_error_growth(e10, k10, 10.0)

    if verbose:
        for name, o in orders.items():
            print(f"  {name}: observed order = {o['observed_order']:.3f} "
                  f"(expected {'~1' if name == 'euler' else '~4'})")
        for k, p in figs.items():
            print(f"  plot {k}: {p}")
        print(f"  csv  sweep: {sweep_csv}")
        print(f"  csv  orders: {orders_csv}")
    return {"sweep": rows, "orders": orders, "figures": figs,
            "sweep_csv": sweep_csv, "orders_csv": orders_csv}
