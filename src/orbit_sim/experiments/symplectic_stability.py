"""Long-term orbital stability and symplectic integration experiment suite.

Compares four numerical integrators on circular and elliptical two-body orbits:
    1. euler           - Explicit (forward) Euler, fixed step (order 1)
    2. rk4             - Classical Runge-Kutta, fixed step (order 4)
    3. rk45            - Adaptive Dormand-Prince RK5(4) via solve_ivp
    4. velocity_verlet - Symplectic Velocity Verlet, fixed step (order 2)

Reuses physical constants from ``config``, gravitational physics from
``physics``, integrators from ``integrators``, conservation analysis from
``analysis``, and orbital scenarios / Kepler solver from ``orbits``.
"""

import csv
import json
import math
import os
import platform
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicHermiteSpline, CubicSpline
from orbit_sim.core import analysis
from orbit_sim.core import integrators
from orbit_sim import main
from orbit_sim.core import orbits
from orbit_sim.core import physics
from orbit_sim.core.config import EARTH_RADIUS

RESULTS_DIR = Path(__file__).resolve().parents[3] / "results"
SYMP_DIR = RESULTS_DIR / "symplectic_stability"
CSV_DIR = SYMP_DIR / "csv"
TRAJ_DIR = CSV_DIR / "trajectories"
PLOTS_DIR = SYMP_DIR / "plots"
REPORTS_DIR = SYMP_DIR / "reports"

# Experimental matrix settings
MAIN_FIXED_DTS = (60.0, 30.0, 10.0)
FINE_FIXED_DTS = (5.0, 1.0)
RK45_RTOLS = (1e-6, 1e-8, 1e-10)
MAIN_PERIODS = (10, 50, 100)
LONG_CIRCULAR_PERIODS = 1000
MAX_EVAL_SAMPLES = 2001

METHODS = ("euler", "rk4", "rk45", "velocity_verlet")


@dataclass
class IntegrationOutput:
    """Raw output of one integration run (before post-processing)."""

    method: str
    config_label: str
    config_value: float
    scenario: orbits.OrbitalScenario
    n_periods: float
    result: main.SimulationResult
    n_steps: int
    nfev: int
    dense: object = None  # scipy OdeSolution for RK45


def rk45_atol_for_scenario(rtol, scenario):
    """Component-wise absolute tolerances scaled to the orbital scenario.

    For circular orbits (e = 0), semi_major_axis == rp == r0 and
    initial_velocity == v0, reproducing integrator_comparison.rk45_atol.
    """
    scales = np.array(
        [
            scenario.semi_major_axis,
            scenario.semi_major_axis,
            scenario.initial_velocity,
            scenario.initial_velocity,
        ],
        dtype=float,
    )
    return float(rtol) * scales


def simulate_velocity_verlet(state0, dt, duration, mu=physics.MU,
                             name="velocity_verlet"):
    """Run Velocity Verlet with single acceleration evaluation per step."""
    dt = float(dt)
    duration = float(duration)
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be a positive finite number")
    if not np.isfinite(duration) or duration <= 0.0:
        raise ValueError("duration must be a positive finite number")

    main.validate_initial_conditions(state0)
    n_steps = int(round(duration / dt))
    if n_steps < 1:
        raise ValueError("duration is smaller than one time step")

    times = np.empty(n_steps + 1, dtype=float)
    positions = np.empty((n_steps + 1, 2), dtype=float)
    velocities = np.empty((n_steps + 1, 2), dtype=float)

    state = np.asarray(state0, dtype=float).copy()
    times[0] = 0.0
    positions[0] = state[:2]
    velocities[0] = state[2:]
    accel = None

    for i in range(1, n_steps + 1):
        state, accel = integrators.velocity_verlet_step_with_accel(
            state, dt, accel=accel, mu=mu
        )
        if not np.all(np.isfinite(state)):
            raise FloatingPointError(
                f"{name}: non-finite state at step {i} (t={i * dt:.1f} s)"
            )
        times[i] = i * dt
        positions[i] = state[:2]
        velocities[i] = state[2:]

    res = main.SimulationResult(
        name=name, time=times, positions=positions, velocities=velocities
    )
    # 1 initial acceleration evaluation + 1 acceleration evaluation per step.
    # Note: Velocity Verlet counts 2-D gravitational acceleration evaluations,
    # whereas Euler/RK4/RK45 count full 4-D ODE RHS derivative evaluations.
    nfev = n_steps + 1
    return res, n_steps, nfev


def run_single_integration(method, config_value, scenario, n_periods):
    """Execute one integration run without timing or post-processing."""
    state0 = scenario.initial_state()
    duration = float(n_periods) * scenario.orbital_period

    if method == "velocity_verlet":
        dt = float(config_value)
        res, n_steps, nfev = simulate_velocity_verlet(
            state0, dt, duration, mu=scenario.mu, name=f"velocity_verlet(dt={dt:g}s)"
        )
        return IntegrationOutput(
            method=method,
            config_label=f"dt={dt:g}s",
            config_value=dt,
            scenario=scenario,
            n_periods=n_periods,
            result=res,
            n_steps=n_steps,
            nfev=nfev,
        )

    if method in ("euler", "rk4"):
        dt = float(config_value)
        step_fn = {"euler": integrators.euler_step, "rk4": integrators.rk4_step}[method]
        res = main.simulate(step_fn, state0, dt, duration, name=f"{method}(dt={dt:g}s)")
        n_steps = len(res.time) - 1
        evals_per_step = 1 if method == "euler" else 4
        return IntegrationOutput(
            method=method,
            config_label=f"dt={dt:g}s",
            config_value=dt,
            scenario=scenario,
            n_periods=n_periods,
            result=res,
            n_steps=n_steps,
            nfev=n_steps * evals_per_step,
        )

    if method == "rk45":
        rtol = float(config_value)
        atol = rk45_atol_for_scenario(rtol, scenario)
        mu = scenario.mu

        def fun(_t, y):
            return integrators.derivatives(y, mu=mu)

        sol = solve_ivp(
            fun,
            (0.0, duration),
            state0,
            method="RK45",
            dense_output=True,
            rtol=rtol,
            atol=atol,
        )
        if not sol.success:
            raise RuntimeError(f"RK45 failed: {sol.message}")
        res = main.SimulationResult(
            name=f"rk45(rtol={rtol:g})",
            time=sol.t.copy(),
            positions=sol.y[:2].T.copy(),
            velocities=sol.y[2:].T.copy(),
        )
        return IntegrationOutput(
            method=method,
            config_label=f"rtol={rtol:g}",
            config_value=rtol,
            scenario=scenario,
            n_periods=n_periods,
            result=res,
            n_steps=len(sol.t) - 1,
            nfev=int(sol.nfev),
            dense=sol.sol,
        )

    raise ValueError(f"Unknown integrator method: {method!r}")


def benchmark_integration(method, config_value, scenario, n_periods, n_repeats=3):
    """Measure integration wall-clock runtime using time.perf_counter().

    Performs one warm-up run followed by ``n_repeats`` timed runs, excluding
    all plotting, CSV I/O, and post-processing.
    """
    # Warm-up
    out = run_single_integration(method, config_value, scenario, n_periods)
    timings = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        out = run_single_integration(method, config_value, scenario, n_periods)
        t1 = time.perf_counter()
        timings.append(t1 - t0)

    summary = {
        "n_repeats": int(n_repeats),
        "median_s": float(statistics.median(timings)),
        "mean_s": float(statistics.mean(timings)),
        "std_s": float(statistics.stdev(timings)) if len(timings) > 1 else 0.0,
        "min_s": float(min(timings)),
        "max_s": float(max(timings)),
    }
    return out, summary


def sample_at_common_times(output, t_common):
    """Evaluate an IntegrationOutput at common timestamps ``t_common``.

    Uses RK45 dense output when available; for fixed-step methods uses
    C1 CubicHermiteSpline for positions (exact derivatives dr/dt = v) and
    CubicSpline for velocities when timestamps do not coincide with step nodes.
    """
    t_common = np.asarray(t_common, dtype=float)
    if output.dense is not None:
        y = output.dense(t_common)
        return main.SimulationResult(
            name=output.result.name,
            time=t_common.copy(),
            positions=y[:2].T.copy(),
            velocities=y[2:].T.copy(),
        )

    res = output.result
    if (
        len(t_common) == len(res.time)
        and np.allclose(t_common, res.time, rtol=0.0, atol=1e-12)
    ):
        return res

    pos_interp = CubicHermiteSpline(res.time, res.positions, res.velocities)
    vel_interp = CubicSpline(res.time, res.velocities)
    return main.SimulationResult(
        name=res.name,
        time=t_common.copy(),
        positions=pos_interp(t_common),
        velocities=vel_interp(t_common),
    )


def estimate_numerical_period(result):
    """Estimate mean orbital period from upward +x-axis crossings (y: <0 -> >=0, x > 0)."""
    y = result.positions[:, 1]
    x = result.positions[:, 0]
    t = result.time
    crossings = []
    for i in range(len(t) - 1):
        if y[i] < 0.0 <= y[i + 1] and (x[i] > 0.0 or x[i + 1] > 0.0):
            frac = -y[i] / (y[i + 1] - y[i])
            crossings.append(t[i] + frac * (t[i + 1] - t[i]))
    if len(crossings) < 2:
        # Include t=0 if initial state is at perigee (x>0, y=0) and at least 1 return occurred
        if len(crossings) == 1 and abs(y[0]) < 1e-9 and x[0] > 0.0:
            return float(crossings[0] - t[0])
        return float("nan")
    diffs = np.diff(crossings)
    return float(np.mean(diffs))


def compute_all_metrics(output, runtime_s=None, n_eval_samples=MAX_EVAL_SAMPLES):
    """Compute energy, angular momentum, orbital stability, and accuracy metrics."""
    res = output.result
    scen = output.scenario

    # Energy & angular momentum on full native grid for exact extrema
    eps = analysis.specific_energy(res.positions, res.velocities, mu=scen.mu)
    h = analysis.specific_angular_momentum(res.positions, res.velocities)

    eps0 = eps[0]
    h0 = h[0]
    signed_drift = eps - eps0
    rel_e_err = np.abs(signed_drift) / abs(eps0)
    rel_h_err = np.abs(h - h0) / abs(h0)

    radii = np.hypot(res.positions[:, 0], res.positions[:, 1])
    min_r = float(np.min(radii))
    max_r = float(np.max(radii))
    stays_above_earth = bool(min_r > EARTH_RADIUS)
    remains_bound = bool(np.all(eps < 0.0))

    num_period = estimate_numerical_period(res)
    period_err = (
        float(num_period - scen.orbital_period)
        if np.isfinite(num_period)
        else float("nan")
    )

    # Common-timestamp analytical reference comparison
    t_final = float(res.time[-1])
    n_grid = min(len(res.time), n_eval_samples) if output.dense is None else n_eval_samples
    n_grid = max(n_grid, 101)
    t_common = np.linspace(0.0, t_final, n_grid)

    sampled = sample_at_common_times(output, t_common)
    exact = orbits.analytic_keplerian_state(t_common, scen)
    p_exact, v_exact = exact[:, :2], exact[:, 2:]

    dp = sampled.positions - p_exact
    dv = sampled.velocities - v_exact
    pos_abs = np.hypot(dp[:, 0], dp[:, 1])
    vel_abs = np.hypot(dv[:, 0], dv[:, 1])
    r_exact = np.hypot(p_exact[:, 0], p_exact[:, 1])
    r_samp = np.hypot(sampled.positions[:, 0], sampled.positions[:, 1])
    radial_dev = np.abs(r_samp - r_exact)

    phi_num = np.arctan2(sampled.positions[:, 1], sampled.positions[:, 0])
    phi_ex = np.arctan2(p_exact[:, 1], p_exact[:, 0])
    dphi = (phi_num - phi_ex + np.pi) % (2.0 * np.pi) - np.pi

    def _rms(arr):
        return float(np.sqrt(np.mean(np.asarray(arr, dtype=float) ** 2)))

    metrics = {
        "method": output.method,
        "config_label": output.config_label,
        "config_value": float(output.config_value),
        "eccentricity": float(scen.eccentricity),
        "n_periods": float(output.n_periods),
        "t_final_s": t_final,
        "n_steps": int(output.n_steps),
        "nfev": int(output.nfev),
        "runtime_s": float(runtime_s) if runtime_s is not None else float("nan"),
        "runtime_per_period_s": (
            float(runtime_s / output.n_periods)
            if runtime_s is not None and output.n_periods > 0
            else float("nan")
        ),
        # Energy conservation
        "max_rel_energy_error": float(np.max(rel_e_err)),
        "rms_rel_energy_error": _rms(rel_e_err),
        "mean_rel_energy_error": float(np.mean(rel_e_err)),
        "final_rel_energy_error": float(rel_e_err[-1]),
        "max_abs_signed_energy_drift": float(np.max(np.abs(signed_drift))),
        "final_signed_energy_drift": float(signed_drift[-1]),
        # Angular momentum conservation
        "max_rel_h_error": float(np.max(rel_h_err)),
        "rms_rel_h_error": _rms(rel_h_err),
        "final_rel_h_error": float(rel_h_err[-1]),
        # Orbital stability
        "numerical_period_s": num_period,
        "period_error_s": period_err,
        "rel_period_error": (
            float(abs(period_err) / scen.orbital_period)
            if np.isfinite(period_err)
            else float("nan")
        ),
        "min_radius_m": min_r,
        "max_radius_m": max_r,
        "perigee_error_m": float(min_r - scen.perigee_radius),
        "apogee_error_m": float(max_r - scen.apogee_radius),
        "max_radial_deviation_m": float(np.max(radial_dev)),
        "stays_above_earth": stays_above_earth,
        "remains_bound": remains_bound,
        # Accuracy vs analytical Keplerian reference
        "max_abs_pos_err_m": float(np.max(pos_abs)),
        "rms_pos_err_m": _rms(pos_abs),
        "final_pos_err_m": float(pos_abs[-1]),
        "max_rel_pos_err": float(np.max(pos_abs / scen.semi_major_axis)),
        "max_abs_vel_err_mps": float(np.max(vel_abs)),
        "rms_vel_err_mps": _rms(vel_abs),
        "final_vel_err_mps": float(vel_abs[-1]),
        "max_rel_vel_err": float(np.max(vel_abs / scen.initial_velocity)),
        "max_phase_err_rad": float(np.max(np.abs(dphi))),
        "final_phase_err_rad": float(dphi[-1]),
    }
    return metrics


def build_experiment_matrix():
    """Return list of (method, config_value, eccentricity, n_periods, n_repeats)."""
    matrix = []

    # 1. Main long-term matrix: all 4 eccentricities x {10, 50, 100} periods
    for e in orbits.ECCENTRICITIES:
        for n_p in MAIN_PERIODS:
            repeats = 5 if n_p == 10 else (3 if n_p == 50 else 1)
            for dt in MAIN_FIXED_DTS:
                for m in ("euler", "rk4", "velocity_verlet"):
                    matrix.append((m, dt, e, n_p, repeats))
            for rtol in RK45_RTOLS:
                matrix.append(("rk45", rtol, e, n_p, repeats))

    # 2. Fine fixed-step sweep at N=10 periods for e in {0.0, 0.5}
    for e in (0.0, 0.5):
        for dt in FINE_FIXED_DTS:
            for m in ("euler", "rk4", "velocity_verlet"):
                matrix.append((m, dt, e, 10, 3))

    # 3. 1000-period circular-orbit experiment
    for m, val in (
        ("velocity_verlet", 30.0),
        ("velocity_verlet", 10.0),
        ("rk4", 30.0),
        ("rk4", 10.0),
        ("rk45", 1e-6),
        ("rk45", 1e-8),
        ("euler", 30.0),
    ):
        matrix.append((m, val, 0.0, LONG_CIRCULAR_PERIODS, 1))

    return matrix


def save_dict_rows_csv(path, rows):
    """Write a list of uniform dicts to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_downsampled_timeseries(output, path, max_points=2001):
    """Save sampled trajectory + conservation series to CSV."""
    res = output.result
    scen = output.scenario
    n = len(res.time)
    if n > max_points:
        idx = np.unique(np.linspace(0, n - 1, max_points, dtype=int))
    else:
        idx = np.arange(n)

    t = res.time[idx]
    pos = res.positions[idx]
    vel = res.velocities[idx]
    eps = analysis.specific_energy(pos, vel, mu=scen.mu)
    h = analysis.specific_angular_momentum(pos, vel)
    eps0 = float(analysis.specific_energy(res.positions[:1], res.velocities[:1], mu=scen.mu)[0])
    h0 = float(analysis.specific_angular_momentum(res.positions[:1], res.velocities[:1])[0])

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "time_s", "periods", "x_m", "y_m", "vx_mps", "vy_mps",
            "epsilon_J_per_kg", "signed_energy_drift", "rel_energy_error",
            "h_m2_per_s", "rel_h_error",
        ])
        for ti, p, v, ep, hi in zip(t, pos, vel, eps, h):
            writer.writerow([
                f"{ti:.6f}",
                f"{ti / scen.orbital_period:.6f}",
                f"{p[0]:.6f}",
                f"{p[1]:.6f}",
                f"{v[0]:.6f}",
                f"{v[1]:.6f}",
                f"{ep:.12e}",
                f"{ep - eps0:.12e}",
                f"{abs(ep - eps0) / abs(eps0):.12e}",
                f"{hi:.12e}",
                f"{abs(hi - h0) / abs(h0):.12e}",
            ])


def collect_environment_metadata():
    """Record software and hardware environment information."""
    import matplotlib
    import scipy

    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "matplotlib_version": matplotlib.__version__,
    }


def run_all_experiments(verbose=True):
    """Execute the full symplectic stability experiment suite and save outputs."""
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    TRAJ_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    scenarios = {s.eccentricity: s for s in orbits.default_scenarios()}
    scenario_rows = [
        {
            "name": s.name,
            "eccentricity": s.eccentricity,
            "perigee_radius_m": s.perigee_radius,
            "apogee_radius_m": s.apogee_radius,
            "semi_major_axis_m": s.semi_major_axis,
            "orbital_period_s": s.orbital_period,
            "initial_velocity_mps": s.initial_velocity,
            "specific_energy_J_per_kg": s.specific_energy,
            "specific_h_m2_per_s": s.specific_angular_momentum,
        }
        for s in scenarios.values()
    ]
    save_dict_rows_csv(CSV_DIR / "scenarios.csv", scenario_rows)

    matrix = build_experiment_matrix()
    metric_rows = []
    benchmark_rows = []
    outputs_by_key = {}

    if verbose:
        print(f"Running {len(matrix)} symplectic stability experiments...")

    for idx, (method, val, e, n_p, repeats) in enumerate(matrix, 1):
        scen = scenarios[e]
        out, bench = benchmark_integration(method, val, scen, n_p, n_repeats=repeats)
        m = compute_all_metrics(out, runtime_s=bench["median_s"])
        metric_rows.append(m)
        benchmark_rows.append({
            "method": method,
            "config_label": out.config_label,
            "eccentricity": e,
            "n_periods": n_p,
            "n_steps": out.n_steps,
            "nfev": out.nfev,
            **bench,
        })
        outputs_by_key[(method, val, e, n_p)] = out

        # Save sampled trajectory CSVs for key representative runs
        if (
            (n_p == 10 and val in (10.0, 1e-8))
            or (n_p == 100 and val in (10.0, 1e-8))
            or (n_p == LONG_CIRCULAR_PERIODS)
        ):
            fname = f"{method}_{out.config_label}_e{e:g}_{n_p}p.csv".replace("=", "")
            save_downsampled_timeseries(out, TRAJ_DIR / fname)

        if verbose and (idx % 20 == 0 or idx == len(matrix)):
            print(f"  [{idx}/{len(matrix)}] {method} {out.config_label} e={e} N={n_p} "
                  f"maxE={m['max_rel_energy_error']:.2e} t={bench['median_s']:.3f}s")

    save_dict_rows_csv(CSV_DIR / "experiment_metrics.csv", metric_rows)
    save_dict_rows_csv(CSV_DIR / "runtime_benchmarks.csv", benchmark_rows)

    with open(REPORTS_DIR / "environment.json", "w") as f:
        json.dump(collect_environment_metadata(), f, indent=2)

    with open(REPORTS_DIR / "experiment_config.json", "w") as f:
        json.dump(
            {
                "eccentricities": list(orbits.ECCENTRICITIES),
                "main_fixed_dts_s": list(MAIN_FIXED_DTS),
                "fine_fixed_dts_s": list(FINE_FIXED_DTS),
                "rk45_rtols": list(RK45_RTOLS),
                "main_periods": list(MAIN_PERIODS),
                "long_circular_periods": LONG_CIRCULAR_PERIODS,
                "total_runs": len(matrix),
            },
            f,
            indent=2,
        )

    return metric_rows, benchmark_rows, outputs_by_key


if __name__ == "__main__":
    metrics, benchmarks, outputs = run_all_experiments(verbose=True)
    from orbit_sim.visualization import symplectic_plots
    plots = symplectic_plots.generate_all_plots(metrics, outputs)
    print(f"Generated {len(plots)} plots under {PLOTS_DIR}")
