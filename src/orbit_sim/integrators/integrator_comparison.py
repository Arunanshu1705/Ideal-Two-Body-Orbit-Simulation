"""Research-stage comparison of three orbital integrators.

Methods compared:

1. ``euler``  - first-order explicit Euler, fixed step.
2. ``rk4``    - classical fourth-order Runge-Kutta, fixed step.
3. ``rk45``   - adaptive Dormand-Prince RK5(4) via
   ``scipy.integrate.solve_ivp(method="RK45")``.

The RK45 propagates the fifth-order solution; the embedded fourth-order
solution provides the local error estimate that drives step-size control
(Dormand & Prince, 1980). All methods share the same physical model
(``physics.MU``), initial state, and time interval.

Accuracy is measured against the analytic circular-orbit solution
(``convergence.analytic_circular_state``). Runtime is measured with
``time.perf_counter`` over repeated integration calls only — plotting,
CSV writing, and post-processing are excluded.

Experiment settings live in ``config.py`` (COMPARISON_* constants).
"""

import csv
import json
import math
import platform
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from orbit_sim.core import analysis
from orbit_sim.experiments import convergence
from orbit_sim.core import integrators
from orbit_sim import main
from orbit_sim.core import physics
from orbit_sim.visualization import visualization as viz
from orbit_sim.core.config import (
    COMPARISON_ERROR_THRESHOLDS,
    COMPARISON_FIXED_STEP_DTS,
    COMPARISON_N_REPEATS,
    COMPARISON_PERIODS,
    COMPARISON_RK45_RTOLS,
    INITIAL_RADIUS,
)

RESULTS_DIR = Path(__file__).resolve().parents[3] / "results"
IC_DIR = RESULTS_DIR / "integrator_comparison"
CSV_DIR = IC_DIR / "csv"
PLOTS_DIR = IC_DIR / "plots"
REPORTS_DIR = IC_DIR / "reports"

METHOD_STYLES = {
    "euler": dict(color="#d62728", label="Euler"),
    "rk4": dict(color="#ff7f0e", label="RK4"),
    "rk45": dict(color="#1f77b4", label="RK45 (DP5(4))"),
}


# ---------------------------------------------------------------------------
# RK45 adaptive integrator
# ---------------------------------------------------------------------------

@dataclass
class RK45Run:
    """Result of one adaptive RK45 integration."""

    result: "main.SimulationResult"   # states at accepted internal steps
    dense: object                     # scipy OdeSolution for interpolation
    nfev: int                         # total derivative evaluations
    n_accepted: int                   # accepted steps = len(sol.t) - 1
    n_rejected: object                # None -> unavailable from solve_ivp
    rtol: float
    atol: np.ndarray
    t_span: tuple


def rk45_atol(rtol, r0=INITIAL_RADIUS):
    """Component-wise absolute tolerances for the RK45 state vector.

    The state mixes positions (~r0 metres) and velocities (~v0 m/s), so a
    scalar atol cannot serve both. We set atol_i = rtol * s_i where s_i is
    the characteristic magnitude of component i. This keeps atol strictly
    below the rtol-weighted error for every component, so rtol remains the
    controlling tolerance while atol regularizes near-zero components.
    """
    v0 = physics.circular_orbital_velocity(r0)
    scales = np.array([r0, r0, v0, v0])
    return rtol * scales


def run_rk45(state0, duration, rtol, atol=None, max_step=np.inf,
             first_step=None):
    """Integrate with scipy's Dormand-Prince RK45.

    Parameters mirror ``scipy.integrate.solve_ivp``. ``min_step`` is not
    supported by solve_ivp and is therefore not exposed.

    Returns an ``RK45Run``. Raises ``RuntimeError`` if the solver fails.
    """
    if atol is None:
        atol = rk45_atol(rtol)

    def fun(_t, y):
        return integrators.derivatives(y)

    sol = solve_ivp(
        fun,
        (0.0, float(duration)),
        np.asarray(state0, dtype=float),
        method="RK45",
        dense_output=True,
        rtol=float(rtol),
        atol=atol,
        max_step=float(max_step),
        first_step=first_step,
    )
    if not sol.success:
        raise RuntimeError(f"RK45 failed: {sol.message}")

    n = sol.y.shape[1]
    result = main.SimulationResult(
        name=f"rk45(rtol={rtol:g})",
        time=sol.t.copy(),
        positions=sol.y[:2].T.copy(),
        velocities=sol.y[2:].T.copy(),
    )
    return RK45Run(
        result=result,
        dense=sol.sol,
        nfev=int(sol.nfev),
        n_accepted=n - 1,
        n_rejected=None,  # solve_ivp does not expose rejected-step count
        rtol=float(rtol),
        atol=np.asarray(atol, dtype=float),
        t_span=(0.0, float(duration)),
    )


def rk45_sample(run, times):
    """Sample an RK45Run's dense output at arbitrary times -> SimulationResult."""
    times = np.asarray(times, dtype=float)
    y = run.dense(times)  # shape (4, n_times)
    return main.SimulationResult(
        name=run.result.name,
        time=times.copy(),
        positions=y[:2].T.copy(),
        velocities=y[2:].T.copy(),
    )


# ---------------------------------------------------------------------------
# Unified execution interface
# ---------------------------------------------------------------------------

def run_fixed(method, dt, state0, duration):
    """Run Euler or RK4 via main.simulate; returns (SimulationResult, stats)."""
    fn = {"euler": integrators.euler_step,
          "rk4": integrators.rk4_step}[method]
    res = main.simulate(fn, state0, float(dt), duration, name=method)
    stats = {
        "n_steps": len(res.time) - 1,
        "nfev": (len(res.time) - 1) * {"euler": 1, "rk4": 4}[method],
        "n_accepted": len(res.time) - 1,
        "n_rejected": None,
    }
    return res, stats


def run_method(method, config_value, state0, duration):
    """Dispatch on method name; config_value is dt (s) or rtol."""
    if method in ("euler", "rk4"):
        return run_fixed(method, config_value, state0, duration)
    if method == "rk45":
        run = run_rk45(state0, duration, rtol=config_value)
        stats = {
            "n_steps": run.n_accepted,
            "nfev": run.nfev,
            "n_accepted": run.n_accepted,
            "n_rejected": run.n_rejected,
        }
        return run.result, stats, run
    raise ValueError(f"unknown method {method!r}")


def all_configs():
    """Experiment configuration list: (method, config_value, label)."""
    cfgs = []
    for dt in COMPARISON_FIXED_STEP_DTS:
        for m in ("euler", "rk4"):
            cfgs.append((m, dt, f"dt={dt:g}s"))
    for rt in COMPARISON_RK45_RTOLS:
        cfgs.append(("rk45", rt, f"rtol={rt:g}"))
    return cfgs


# ---------------------------------------------------------------------------
# Accuracy metrics vs analytic circular orbit
# ---------------------------------------------------------------------------

def _rel(err, denom):
    """Relative error with divide-by-zero protection."""
    err = np.asarray(err, dtype=float)
    denom = np.asarray(denom, dtype=float)
    out = np.full_like(err, np.nan, dtype=float)
    mask = np.abs(denom) > 1e-300
    out[mask] = np.abs(err[mask]) / np.abs(denom[mask])
    return out


def accuracy_metrics(result, r0=INITIAL_RADIUS):
    """Error metrics of a SimulationResult vs the analytic circular orbit.

    Position errors are absolute (m) and relative to r0; velocity errors
    are absolute (m/s) and relative to the circular speed v0 = |v_exact|.
    Phase error is the wrapped angle between numerical and exact radius
    vectors. Metrics are computed on the result's own (accepted) time grid.
    """
    exact = convergence.analytic_circular_state(result.time, r0=r0)
    p_exact, v_exact = exact[:, :2], exact[:, 2:]
    dp = result.positions - p_exact
    dv = result.velocities - v_exact

    pos_abs = np.hypot(dp[:, 0], dp[:, 1])
    vel_abs = np.hypot(dv[:, 0], dv[:, 1])
    v0 = physics.circular_orbital_velocity(r0)

    pos_rel = pos_abs / r0
    vel_rel = _rel(vel_abs, np.full_like(vel_abs, v0))

    # Wrapped phase error: angle(r_num) - angle(r_exact) in [-pi, pi].
    phi_num = np.arctan2(result.positions[:, 1], result.positions[:, 0])
    phi_ex = np.arctan2(p_exact[:, 1], p_exact[:, 0])
    dphi = (phi_num - phi_ex + np.pi) % (2.0 * np.pi) - np.pi

    def rms(x):
        return float(np.sqrt(np.mean(np.asarray(x) ** 2)))

    return {
        "n_points": len(result.time),
        "t_final_s": float(result.time[-1]),
        "max_abs_pos_err_m": float(np.max(pos_abs)),
        "rms_pos_err_m": rms(pos_abs),
        "max_rel_pos_err": float(np.max(pos_rel)),
        "final_pos_err_m": float(pos_abs[-1]),
        "max_abs_vel_err_m_s": float(np.max(vel_abs)),
        "rms_vel_err_m_s": rms(vel_abs),
        "max_rel_vel_err": float(np.max(vel_rel)),
        "final_vel_err_m_s": float(vel_abs[-1]),
        "final_phase_err_rad": float(dphi[-1]),
        "max_abs_phase_err_rad": float(np.max(np.abs(dphi))),
        # Per-step series for plotting.
        "pos_err_series": pos_abs,
        "vel_err_series": vel_abs,
        "rel_pos_err_series": pos_rel,
        "time_h": result.time / 3600.0,
    }


# ---------------------------------------------------------------------------
# Conservation metrics (reuses analysis.py definitions)
# ---------------------------------------------------------------------------

def conservation_metrics(result):
    """Energy and angular-momentum conservation metrics for one result."""
    eps = analysis.specific_energy(result.positions, result.velocities)
    h = analysis.specific_angular_momentum(result.positions,
                                           result.velocities)
    e0, h0 = eps[0], h[0]

    rel_e = np.abs(eps - e0) / abs(e0)
    rel_h = np.abs(h - h0) / abs(h0)
    signed_drift = eps - e0

    def rms(x):
        return float(np.sqrt(np.mean(np.asarray(x) ** 2)))

    return {
        "max_rel_energy_error": float(np.max(rel_e)),
        "rms_rel_energy_error": rms(rel_e),
        "final_rel_energy_error": float(rel_e[-1]),
        "max_abs_signed_energy_drift_J_kg": float(np.max(np.abs(signed_drift))),
        "max_rel_L_error": float(np.max(rel_h)),
        "rms_rel_L_error": rms(rel_h),
        "final_rel_L_error": float(rel_h[-1]),
        # Series for plotting.
        "rel_e_series": rel_e,
        "drift_series": signed_drift,
        "rel_h_series": rel_h,
    }


# ---------------------------------------------------------------------------
# Runtime benchmarking
# ---------------------------------------------------------------------------

def benchmark_integrate(callable_, n_repeats=COMPARISON_N_REPEATS):
    """Time an integration callable.

    One untimed warm-up call, then ``n_repeats`` timed calls with
    ``time.perf_counter``. Returns median/mean/std of wall-clock seconds.
    The callable must produce the full trajectory (same work as the
    accuracy run); plotting/CSV are never inside the timed region.
    """
    callable_()  # warm-up (result discarded)
    times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        callable_()
        times.append(time.perf_counter() - t0)
    return {
        "n_runs": n_repeats + 1,  # including warm-up
        "timed_runs": n_repeats,
        "mean_s": float(statistics.fmean(times)),
        "median_s": float(statistics.median(times)),
        "std_s": float(statistics.stdev(times)) if n_repeats > 1 else 0.0,
    }


def method_callable(method, config_value, state0, duration):
    """Return a zero-arg callable performing one full integration."""
    if method in ("euler", "rk4"):
        fn = {"euler": integrators.euler_step,
              "rk4": integrators.rk4_step}[method]
        return lambda: main.simulate(fn, state0, float(config_value),
                                     duration, name=method)
    if method == "rk45":
        def _rk45():
            run_rk45(state0, duration, rtol=config_value)
        return _rk45
    raise ValueError(method)


# ---------------------------------------------------------------------------
# CSV writers
# ---------------------------------------------------------------------------

def _write_csv(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _fmt(x):
    return f"{x:.10e}" if isinstance(x, float) else x


def save_accuracy_csv(rows, path=None):
    path = Path(path) if path else CSV_DIR / "integrator_accuracy.csv"
    header = ["method", "config", "n_points", "t_final_s",
              "max_abs_pos_err_m", "rms_pos_err_m", "max_rel_pos_err",
              "final_pos_err_m", "max_abs_vel_err_m_s", "rms_vel_err_m_s",
              "max_rel_vel_err", "final_vel_err_m_s",
              "final_phase_err_rad", "max_abs_phase_err_rad"]
    _write_csv(path, header,
               [[r["method"], r["config"], r["accuracy"]["n_points"],
                 _fmt(r["accuracy"]["t_final_s"])] +
                [_fmt(r["accuracy"][k]) for k in header[4:]]
                for r in rows])
    return path


def save_runtime_csv(rows, path=None):
    path = Path(path) if path else CSV_DIR / "integrator_runtime.csv"
    header = ["method", "config", "n_runs", "timed_runs", "mean_s",
              "median_s", "std_s", "n_steps", "nfev",
              "n_accepted", "n_rejected"]
    _write_csv(path, header,
               [[r["method"], r["config"], r["runtime"]["n_runs"],
                 r["runtime"]["timed_runs"], _fmt(r["runtime"]["mean_s"]),
                 _fmt(r["runtime"]["median_s"]), _fmt(r["runtime"]["std_s"]),
                 r["stats"]["n_steps"], r["stats"]["nfev"],
                 r["stats"]["n_accepted"],
                 "unavailable" if r["stats"]["n_rejected"] is None
                 else r["stats"]["n_rejected"]]
                for r in rows])
    return path


def save_conservation_csv(rows, path=None):
    path = Path(path) if path else CSV_DIR / "integrator_conservation.csv"
    header = ["method", "config", "max_rel_energy_error",
              "rms_rel_energy_error", "final_rel_energy_error",
              "max_abs_signed_energy_drift_J_kg",
              "max_rel_L_error", "rms_rel_L_error", "final_rel_L_error"]
    _write_csv(path, header,
               [[r["method"], r["config"]] +
                [_fmt(r["conservation"][k]) for k in header[2:]]
                for r in rows])
    return path


def save_step_statistics_csv(rows, path=None):
    """Step counts, function evaluations, and mean step size."""
    path = Path(path) if path else CSV_DIR / "integrator_step_statistics.csv"
    header = ["method", "config", "n_points", "n_accepted_steps",
              "nfev", "rejected_steps", "mean_step_s"]
    out = []
    for r in rows:
        st = r["stats"]
        mean_step = (r["accuracy"]["t_final_s"] / st["n_accepted"]
                     if st["n_accepted"] else float("nan"))
        out.append([r["method"], r["config"], r["accuracy"]["n_points"],
                    st["n_accepted"], st["nfev"],
                    "unavailable" if st["n_rejected"] is None
                    else st["n_rejected"],
                    _fmt(mean_step)])
    _write_csv(path, header, out)
    return path


def save_accuracy_runtime_csv(rows, path=None):
    """Join accuracy and runtime for the threshold experiment."""
    path = (Path(path) if path
            else CSV_DIR / "integrator_accuracy_runtime.csv")
    header = ["method", "config", "median_runtime_s", "mean_runtime_s",
              "max_rel_pos_err", "max_abs_pos_err_m", "nfev"]
    _write_csv(path, header,
               [[r["method"], r["config"], _fmt(r["runtime"]["median_s"]),
                 _fmt(r["runtime"]["mean_s"]),
                 _fmt(r["accuracy"]["max_rel_pos_err"]),
                 _fmt(r["accuracy"]["max_abs_pos_err_m"]), r["stats"]["nfev"]]
                for r in rows])
    return path


def save_thresholds_csv(rows, thresholds=None, path=None):
    """Minimum runtime meeting each position-error threshold."""
    path = Path(path) if path else CSV_DIR / "integrator_thresholds.csv"
    thresholds = (COMPARISON_ERROR_THRESHOLDS if thresholds is None
                  else thresholds)
    header = ["threshold_rel_pos_err", "method", "config",
              "median_runtime_s", "max_rel_pos_err", "status"]
    out_rows = []
    for thr in thresholds:
        for method in ("euler", "rk4", "rk45"):
            candidates = [r for r in rows
                          if r["method"] == method
                          and r["accuracy"]["max_rel_pos_err"] <= thr]
            if candidates:
                best = min(candidates,
                           key=lambda r: r["runtime"]["median_s"])
                out_rows.append([_fmt(thr), method, best["config"],
                                 _fmt(best["runtime"]["median_s"]),
                                 _fmt(best["accuracy"]["max_rel_pos_err"]),
                                 "met"])
            else:
                out_rows.append([_fmt(thr), method, "", "", "", "unable"])
    _write_csv(path, header, out_rows)
    return path


def save_rk45_step_history(rk45_runs, path=None):
    """Accepted-step sizes for each RK45 tolerance."""
    path = Path(path) if path else CSV_DIR / "rk45_step_history.csv"
    header = ["rtol", "step_index", "t_s", "dt_s"]
    rows = []
    for run in rk45_runs:
        ts = run.result.time
        dts = np.diff(ts)
        for i, (t, dt) in enumerate(zip(ts[1:], dts)):
            rows.append([f"{run.rtol:.0e}", i + 1, f"{t:.6f}",
                         f"{dt:.6e}"])
    _write_csv(path, header, rows)
    return path


def save_metadata(rows, out_dir=None):
    """Experiment configuration + environment metadata (JSON)."""
    out_dir = Path(out_dir) if out_dir else REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    env = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": __import__("scipy").__version__,
        "matplotlib": __import__("matplotlib").__version__,
    }
    cfg = {
        "periods": COMPARISON_PERIODS,
        "duration_s": COMPARISON_PERIODS
        * physics.orbital_period(INITIAL_RADIUS),
        "fixed_step_dts_s": COMPARISON_FIXED_STEP_DTS,
        "rk45_rtol": COMPARISON_RK45_RTOLS,
        "rk45_atol_rule": "atol_i = rtol * [r0, r0, v0, v0]",
        "n_repeats": COMPARISON_N_REPEATS,
        "error_thresholds": COMPARISON_ERROR_THRESHOLDS,
        "initial_state": main.initial_state().tolist(),
        "mu": physics.MU,
    }
    for name, obj in (("environment.json", env),
                      ("experiment_config.json", cfg)):
        with open(out_dir / name, "w") as f:
            json.dump(obj, f, indent=2)
    return out_dir / "environment.json", out_dir / "experiment_config.json"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _config_sort_key(r):
    return (r["method"], r["config"])


def plot_trajectory_comparison(traj_runs, path=None):
    """Fig 1: analytic orbit + Euler/RK4/RK45 trajectories (km)."""
    path = Path(path) if path else PLOTS_DIR / "trajectory_comparison.png"
    fig, ax = viz.new_fig()
    t_max = max(res.time[-1] for res in traj_runs.values())
    exact = convergence.analytic_circular_state(
        np.linspace(0, t_max, 2000))
    ax.plot(exact[:, 0] * viz.M_TO_KM, exact[:, 1] * viz.M_TO_KM,
            color="black", linestyle="--", linewidth=1.8,
            label="Analytical", zorder=6)
    ax.add_patch(plt_circle())
    for key, res in traj_runs.items():
        method = key.split("|")[0]
        st = METHOD_STYLES[method]
        step = max(1, len(res.time) // 1000)
        ax.plot(res.positions[::step, 0] * viz.M_TO_KM,
                res.positions[::step, 1] * viz.M_TO_KM,
                color=st["color"], label=st["label"], linewidth=1.1)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_title("Orbital trajectory: Euler vs RK4 vs adaptive RK45")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.6)
    return viz.save_figure(fig, path)


def plt_circle():
    from matplotlib.patches import Circle
    return Circle((0, 0), INITIAL_RADIUS * viz.M_TO_KM,
                  color="#1a5276", alpha=0.95, zorder=3)


def _error_vs_time_plot(rows, series_key, ylabel, title, path):
    fig, ax = viz.new_fig()
    for method in ("euler", "rk4", "rk45"):
        for r in rows:
            if r["method"] != method:
                continue
            st = METHOD_STYLES[method]
            conf = f" ({r['config']})" if method == "rk45" else ""
            ax.semilogy(r["accuracy"]["time_h"],
                        r["accuracy"][series_key],
                        color=st["color"], linewidth=0.9,
                        alpha=0.85,
                        label=f"{st['label']}{conf}")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    return viz.save_figure(fig, path)


def plot_position_error(rows, path=None):
    return _error_vs_time_plot(
        rows, "pos_err_series", "Position error  $|\\Delta r|$  (m)",
        "Absolute position error vs. time",
        path or PLOTS_DIR / "position_error_vs_time.png")


def plot_velocity_error(rows, path=None):
    return _error_vs_time_plot(
        rows, "vel_err_series", "Velocity error  $|\\Delta v|$  (m/s)",
        "Absolute velocity error vs. time",
        path or PLOTS_DIR / "velocity_error_vs_time.png")


def plot_relative_energy_error(rows, path=None):
    fig, ax = viz.new_fig()
    for r in rows:
        if r["method"] not in METHOD_STYLES:
            continue
        st = METHOD_STYLES[r["method"]]
        conf = f" ({r['config']})" if r["method"] == "rk45" else ""
        ax.semilogy(r["accuracy"]["time_h"], r["conservation"]["rel_e_series"],
                    color=st["color"], linewidth=0.9, alpha=0.85,
                    label=f"{st['label']}{conf}")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Relative energy error  $|\\epsilon(t)-\\epsilon(0)|/|\\epsilon(0)|$")
    ax.set_title("Relative specific-energy error vs. time")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    return viz.save_figure(fig, path or PLOTS_DIR /
                           "relative_energy_error_vs_time.png")


def plot_signed_energy_drift(rows, path=None):
    fig, ax = viz.new_fig()
    for r in rows:
        st = METHOD_STYLES[r["method"]]
        conf = f" ({r['config']})" if r["method"] == "rk45" else ""
        ax.plot(r["accuracy"]["time_h"],
                r["conservation"]["drift_series"],
                color=st["color"], linewidth=0.9, alpha=0.85,
                label=f"{st['label']}{conf}")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Signed energy drift  $\\epsilon(t)-\\epsilon(0)$  (J/kg)")
    ax.set_title("Signed specific-energy drift vs. time")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, linestyle=":", alpha=0.6)
    return viz.save_figure(fig, path or PLOTS_DIR /
                           "signed_energy_drift.png")


def plot_relative_L_error(rows, path=None):
    fig, ax = viz.new_fig()
    for r in rows:
        st = METHOD_STYLES[r["method"]]
        conf = f" ({r['config']})" if r["method"] == "rk45" else ""
        ax.semilogy(r["accuracy"]["time_h"],
                    r["conservation"]["rel_h_series"],
                    color=st["color"], linewidth=0.9, alpha=0.85,
                    label=f"{st['label']}{conf}")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Relative angular-momentum error  "
                  "$|h(t)-h(0)|/|h(0)|$")
    ax.set_title("Relative specific-angular-momentum error vs. time")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    return viz.save_figure(fig, path or PLOTS_DIR /
                           "relative_angular_momentum_error.png")


def plot_runtime_comparison(rows, path=None):
    """Fig 7: median runtime per configuration (log y)."""
    fig, ax = viz.new_fig()
    x, labels = [], []
    for r in rows:
        x.append(r["runtime"]["median_s"])
        labels.append(f"{r['method']}\n{r['config']}")
    colors = [METHOD_STYLES[r["method"]]["color"] for r in rows]
    ypos = np.arange(len(rows))
    ax.barh(ypos, x, color=colors, alpha=0.85)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Median runtime (s, log scale)")
    ax.set_title("Integration runtime by method and configuration")
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)
    return viz.save_figure(fig, path or PLOTS_DIR / "runtime_comparison.png")


def plot_accuracy_vs_runtime(rows, path=None):
    """Fig 8: max relative position error vs median runtime (log-log)."""
    fig, ax = viz.new_fig()
    for method in ("euler", "rk4", "rk45"):
        pts = [(r["runtime"]["median_s"],
                r["accuracy"]["max_rel_pos_err"]) for r in rows
               if r["method"] == method]
        pts.sort()
        st = METHOD_STYLES[method]
        ax.loglog([p[0] for p in pts], [p[1] for p in pts],
                  marker="o", markersize=5, color=st["color"],
                  label=st["label"])
    ax.set_xlabel("Median runtime (s)")
    ax.set_ylabel("Max relative position error")
    ax.set_title("Accuracy vs. runtime")
    ax.legend()
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    return viz.save_figure(fig, path or PLOTS_DIR /
                           "accuracy_vs_runtime.png")


def plot_nfev_vs_error(rows, path=None):
    """Fig 9: function evaluations vs max relative position error."""
    fig, ax = viz.new_fig()
    for method in ("euler", "rk4", "rk45"):
        pts = [(r["stats"]["nfev"],
                r["accuracy"]["max_rel_pos_err"]) for r in rows
               if r["method"] == method]
        pts.sort()
        st = METHOD_STYLES[method]
        ax.loglog([p[0] for p in pts], [p[1] for p in pts],
                  marker="o", markersize=5, color=st["color"],
                  label=st["label"])
    ax.set_xlabel("Function (derivative) evaluations")
    ax.set_ylabel("Max relative position error")
    ax.set_title("Computational cost vs. accuracy")
    ax.legend()
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    return viz.save_figure(fig, path or PLOTS_DIR /
                           "function_evaluations_vs_error.png")


def plot_rk45_step_history(rk45_runs, path=None):
    """Fig 10: accepted step size vs time for each RK45 tolerance."""
    path = Path(path) if path else PLOTS_DIR / "rk45_step_history.png"
    fig, ax = viz.new_fig()
    cmap = plt_colormap()
    for i, run in enumerate(rk45_runs):
        ts = run.result.time
        dts = np.diff(ts)
        ax.plot(ts[1:] / 3600.0, dts, linewidth=0.8,
                color=cmap(i / max(1, len(rk45_runs) - 1)),
                label=f"rtol={run.rtol:g}")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Accepted step size  $\\Delta t$  (s)")
    ax.set_title("RK45 adaptive step-size history")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    return viz.save_figure(fig, path)


def plt_colormap():
    import matplotlib
    return matplotlib.colormaps["viridis"]


def plot_error_vs_step(rows, path=None):
    """Fig 11: max relative energy error vs step size / tolerance."""
    path = Path(path) if path else PLOTS_DIR / \
        "max_energy_error_vs_step.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    for method, ax in (("euler", ax1), ("rk4", ax1)):
        pts = sorted((r["config_value"],
                      r["conservation"]["max_rel_energy_error"])
                     for r in rows if r["method"] == method)
        st = METHOD_STYLES[method]
        ax.loglog([p[0] for p in pts], [p[1] for p in pts],
                  marker="o", color=st["color"], label=st["label"])
    ax1.set_xlabel("Fixed step  dt (s)")
    ax1.set_ylabel("Max relative energy error")
    ax1.set_title("Fixed-step methods")
    ax1.legend()
    ax1.grid(True, which="both", linestyle=":", alpha=0.6)

    pts = sorted((r["config_value"],
                  r["conservation"]["max_rel_energy_error"])
                 for r in rows if r["method"] == "rk45")
    st = METHOD_STYLES["rk45"]
    ax2.loglog([p[0] for p in pts], [p[1] for p in pts],
               marker="o", color=st["color"], label=st["label"])
    ax2.set_xlabel("Relative tolerance  rtol")
    ax2.set_ylabel("Max relative energy error")
    ax2.set_title("Adaptive RK45")
    ax2.legend()
    ax2.grid(True, which="both", linestyle=":", alpha=0.6)

    fig.suptitle("Maximum energy error vs. step size / tolerance")
    fig.tight_layout()
    return viz.save_figure(fig, path)


# ---------------------------------------------------------------------------
# End-to-end experiment
# ---------------------------------------------------------------------------

def run_experiment(periods=COMPARISON_PERIODS, n_repeats=COMPARISON_N_REPEATS,
                   configs=None, do_plots=True, verbose=True):
    """Run the full integrator-comparison experiment.

    For every configuration: one untimed run produces the trajectory and
    all accuracy/conservation metrics; ``benchmark_integrate`` then times
    ``n_repeats`` fresh integrations (warm-up included). Returns a dict of
    result rows plus file paths.
    """
    for d in (CSV_DIR, PLOTS_DIR, REPORTS_DIR):
        Path(d).mkdir(parents=True, exist_ok=True)

    state0 = main.initial_state()
    duration = periods * physics.orbital_period(INITIAL_RADIUS)
    configs = configs or all_configs()

    rows = []
    rk45_runs = []
    # Representative configs for the trajectory figure: prefer the nominal
    # settings (dt=10 s, rtol=1e-8), else whichever config exists.
    nominal = {"euler": 10.0, "rk4": 10.0, "rk45": 1e-8}

    for method, cval, label in configs:
        if verbose:
            print(f"  {method:5s} {label}")
        # Untimed accuracy/conservation run (also acts as warm-up).
        if method == "rk45":
            run = run_rk45(state0, duration, rtol=cval)
            res, stats, rkrun = run.result, {
                "n_steps": run.n_accepted, "nfev": run.nfev,
                "n_accepted": run.n_accepted, "n_rejected": None}, run
            rk45_runs.append(run)
        else:
            res, stats = run_fixed(method, cval, state0, duration)
            rkrun = None

        metrics = accuracy_metrics(res)
        conservation = conservation_metrics(res)
        rt = benchmark_integrate(
            method_callable(method, cval, state0, duration),
            n_repeats=n_repeats)

        rows.append({
            "method": method,
            "config": label,
            "config_value": cval,
            "result": res,
            "accuracy": metrics,
            "conservation": conservation,
            "stats": stats,
            "runtime": rt,
        })
    # Pick one representative trajectory per method for the overlay plot.
    traj_for_plot = {}
    for method in ("euler", "rk4", "rk45"):
        cands = [r for r in rows if r["method"] == method]
        if not cands:
            continue
        target = nominal[method]
        best = min(cands,
                   key=lambda r: abs(math.log10(r["config_value"] / target)))
        traj_for_plot[f"{method}|{best['config']}"] = best["result"]

    # CSV outputs.
    paths = {
        "accuracy": save_accuracy_csv(rows),
        "runtime": save_runtime_csv(rows),
        "conservation": save_conservation_csv(rows),
        "step_stats": save_step_statistics_csv(rows),
        "accuracy_runtime": save_accuracy_runtime_csv(rows),
        "rk45_steps": save_rk45_step_history(rk45_runs),
    }
    # Threshold experiment: minimum runtime meeting each error threshold.
    thr_path = save_thresholds_csv(rows)
    paths["thresholds"] = thr_path
    paths["metadata"] = save_metadata(rows, out_dir=REPORTS_DIR)

    # Figures.
    figs = {}
    if do_plots:
        figs["trajectory_comparison"] = plot_trajectory_comparison(
            traj_for_plot)
        figs["position_error"] = plot_position_error(rows)
        figs["velocity_error"] = plot_velocity_error(rows)
        figs["relative_energy_error"] = plot_relative_energy_error(rows)
        figs["signed_energy_drift"] = plot_signed_energy_drift(rows)
        figs["relative_L_error"] = plot_relative_L_error(rows)
        figs["runtime_comparison"] = plot_runtime_comparison(rows)
        figs["accuracy_vs_runtime"] = plot_accuracy_vs_runtime(rows)
        figs["nfev_vs_error"] = plot_nfev_vs_error(rows)
        figs["rk45_step_history"] = plot_rk45_step_history(rk45_runs)
        figs["error_vs_step"] = plot_error_vs_step(rows)

    if verbose:
        print(f"  csv/plots written under {IC_DIR}")

    return {"rows": rows, "rk45_runs": rk45_runs,
            "csv_paths": paths, "figures": figs}
