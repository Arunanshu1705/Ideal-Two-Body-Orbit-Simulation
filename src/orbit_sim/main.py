"""Entry point and simulation driver for the Ideal Two-Body Orbit Simulation.

Simulates a satellite in a circular low-Earth orbit using both the explicit
Euler and classical RK4 integrators over two orbital periods, exports the
trajectories to CSV under ``results/``, and runs built-in validation checks.

All quantities are SI units: meters, seconds, kilograms.
"""

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from orbit_sim.core import physics
from orbit_sim.core.config import (
    EARTH_RADIUS,
    INITIAL_ALTITUDE,
    INITIAL_RADIUS,
)
from orbit_sim.core import analysis
from orbit_sim.core import integrators
from orbit_sim.visualization import visualization
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
TIME_STEP = 10.0  # s
ORBITS = 2.0


@dataclass
class SimulationResult:
    """Structured output of one integrator run."""

    name: str
    time: np.ndarray          # shape (n_steps + 1,), seconds
    positions: np.ndarray     # shape (n_steps + 1, 2), meters
    velocities: np.ndarray    # shape (n_steps + 1, 2), m/s


def initial_state():
    """Return the circular-orbit initial state [x, y, vx, vy].

    Position (r0, 0) with r0 = R_earth + altitude and velocity
    (0, sqrt(mu/r0)) so the orbit is circular.
    """
    r0 = INITIAL_RADIUS
    v0 = physics.circular_orbital_velocity(r0)
    return np.array([r0, 0.0, 0.0, v0], dtype=float)


def validate_initial_conditions(state):
    """Raise ValueError if the initial state is physically impossible."""
    state = np.asarray(state, dtype=float)
    if state.shape != (4,) or not np.all(np.isfinite(state)):
        raise ValueError("initial state must be a finite 4-vector [x, y, vx, vy]")
    r = float(np.hypot(state[0], state[1]))
    if r <= EARTH_RADIUS:
        raise ValueError(
            f"initial radius {r:.3f} m does not exceed Earth radius "
            f"{EARTH_RADIUS:.3f} m; satellite would start underground"
        )


def simulate(step_fn, state0, dt, duration, name="simulation"):
    """Run a fixed-step integration and return a SimulationResult.

    Parameters
    ----------
    step_fn : callable(state, dt) -> state
        Integrator step function (e.g. integrators.euler_step).
    state0 : array_like, shape (4,)
        Initial state [x, y, vx, vy].
    dt : float
        Time step in seconds (must be positive and finite).
    duration : float
        Total simulated time in seconds (must be positive).
    name : str
        Label stored in the result.

    Returns
    -------
    SimulationResult
    """
    dt = float(dt)
    duration = float(duration)
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be a positive finite number")
    if not np.isfinite(duration) or duration <= 0.0:
        raise ValueError("duration must be a positive finite number")

    validate_initial_conditions(state0)

    n_steps = int(round(duration / dt))
    # Snap duration to an integer number of steps to avoid a partial step.
    duration = n_steps * dt
    if n_steps < 1:
        raise ValueError("duration is smaller than one time step")

    times = np.empty(n_steps + 1)
    positions = np.empty((n_steps + 1, 2))
    velocities = np.empty((n_steps + 1, 2))

    state = np.asarray(state0, dtype=float).copy()
    times[0] = 0.0
    positions[0] = state[:2]
    velocities[0] = state[2:]

    for i in range(1, n_steps + 1):
        state = np.asarray(step_fn(state, dt), dtype=float)
        if not np.all(np.isfinite(state)):
            raise FloatingPointError(
                f"{name}: non-finite state at step {i} (t={i * dt:.1f} s)"
            )
        times[i] = i * dt
        positions[i] = state[:2]
        velocities[i] = state[2:]

    return SimulationResult(name=name, time=times,
                            positions=positions, velocities=velocities)


def save_trajectory_csv(result, path):
    """Write trajectory data to CSV (SI units, columns: time,x,y,vx,vy)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "x", "y", "vx", "vy"])
        for t, p, v in zip(result.time, result.positions, result.velocities):
            writer.writerow([f"{t:.6f}", f"{p[0]:.6f}", f"{p[1]:.6f}",
                             f"{v[0]:.6f}", f"{v[1]:.6f}"])


def radii(positions):
    """Geocentric distance for each position row."""
    return np.hypot(positions[:, 0], positions[:, 1])


def run_validation(euler_result, rk4_result, duration):
    """Run the Phase 3 validation checks; return a dict of results."""
    checks = {}

    # 1. Both simulations start at identical initial conditions.
    same_start = (
        np.array_equal(euler_result.positions[0], rk4_result.positions[0])
        and np.array_equal(euler_result.velocities[0], rk4_result.velocities[0])
    )
    checks["identical_initial_conditions"] = bool(same_start)

    # 2. All numerical values are finite.
    finite = all(
        np.all(np.isfinite(res.time))
        and np.all(np.isfinite(res.positions))
        and np.all(np.isfinite(res.velocities))
        for res in (euler_result, rk4_result)
    )
    checks["all_values_finite"] = bool(finite)

    # 3. Satellite stays outside Earth's surface.
    min_r_e = float(np.min(radii(euler_result.positions)))
    min_r_k = float(np.min(radii(rk4_result.positions)))
    checks["min_radius_euler_m"] = min_r_e
    checks["min_radius_rk4_m"] = min_r_k
    checks["stays_above_surface"] = bool(
        min_r_e > EARTH_RADIUS and min_r_k > EARTH_RADIUS
    )

    # 4. Duration covers two orbital periods.
    period = physics.orbital_period(INITIAL_RADIUS)
    checks["orbital_period_s"] = period
    checks["duration_s"] = duration
    checks["covers_two_periods"] = bool(duration >= 2.0 * period)

    # 5. RK4 trajectory stays close to the expected circular orbit.
    r_k = radii(rk4_result.positions)
    radial_error = float(np.max(np.abs(r_k - INITIAL_RADIUS)))
    checks["rk4_max_radial_error_m"] = radial_error
    checks["rk4_circular"] = bool(radial_error < 1.0)  # < 1 m over 2 orbits

    # Same grid of timestamps for both runs.
    checks["same_time_grid"] = bool(
        euler_result.time.shape == rk4_result.time.shape
        and np.array_equal(euler_result.time, rk4_result.time)
    )
    return checks


def main():
    print("Ideal Two-Body Orbit Simulation")
    print(f"  mu        = {physics.MU:.6e} m^3/s^2")
    print(f"  r0        = {INITIAL_RADIUS:.3f} m "
          f"(altitude {INITIAL_ALTITUDE / 1e3:.0f} km)")
    print(f"  period    = {physics.orbital_period(INITIAL_RADIUS) / 60:.2f} min")
    print(f"  dt        = {TIME_STEP} s, duration = {ORBITS:.0f} periods")

    state0 = initial_state()
    validate_initial_conditions(state0)

    duration = ORBITS * physics.orbital_period(INITIAL_RADIUS)

    euler = simulate(integrators.euler_step, state0, TIME_STEP, duration,
                     name="euler")
    rk4 = simulate(integrators.rk4_step, state0, TIME_STEP, duration,
                   name="rk4")

    save_trajectory_csv(euler, RESULTS_DIR / "euler_traj.csv")
    save_trajectory_csv(rk4, RESULTS_DIR / "rk4_traj.csv")

    checks = run_validation(euler, rk4, duration)
    print("\nValidation:")
    for key, value in checks.items():
        print(f"  {key}: {value}")

    # Phase 4: conservation-law analysis.
    comparison = analysis.compare(euler, rk4)
    analysis.save_energy_csv(euler, rk4)
    analysis.save_angular_momentum_csv(euler, rk4)
    analysis.save_summary_csv(comparison)
    print("\nConservation summary (max abs relative error):")
    for name in ("euler", "rk4"):
        a = comparison[name]
        print(f"  {name}: energy {a['energy']['max_abs_relative_error']:.3e}, "
              f"angular momentum "
              f"{a['angular_momentum']['max_abs_relative_error']:.3e}")

    # Phase 5: scientific visualization (reuses stored trajectories).
    figures = visualization.plot_all(euler, rk4)
    for name, path in figures.items():
        print(f"  plot {name}: {path}")

    print(f"\nWrote {len(euler.time)} samples per trajectory to {RESULTS_DIR}")

    failed = [k for k, v in checks.items()
              if isinstance(v, bool) and not v]
    if failed:
        raise SystemExit(f"Validation failed: {', '.join(failed)}")


if __name__ == "__main__":
    if "--j2" in sys.argv:
        from orbit_sim.experiments import j2_experiments
        from orbit_sim.visualization import j2_visualization
        rows, outputs = j2_experiments.run_all_j2_experiments(verbose=True)
        j2_visualization.generate_all_j2_plots(rows, outputs)
    elif "--reentry" in sys.argv:
        if "--space-weather-csv" in sys.argv:
            from orbit_sim.experiments import space_weather_experiments
            idx = sys.argv.index("--space-weather-csv")
            csv_path = (sys.argv[idx + 1] if idx + 1 < len(sys.argv)
                        else "results/space_weather/data/space_weather_daily.csv")
            row = space_weather_experiments.run_cli(csv_path)
            print(f"space-weather run: {row['status']} "
                  f"t_event={row['t_event_days']:.2f} d")
        else:
            from orbit_sim.experiments import reentry_experiments
            from orbit_sim.visualization import reentry_visualization
            rows = reentry_experiments.run_all(verbose=True)
            reentry_visualization.generate_all_plots()
    elif "--transferability" in sys.argv:
        from orbit_sim.experiments import calibration_transferability
        from orbit_sim.visualization import \
            calibration_transferability_visualization
        calibration_transferability.run_all()
        calibration_transferability_visualization.main()
    elif "--attribution" in sys.argv:
        from orbit_sim.experiments import \
            thermosphere_residual_attribution
        from orbit_sim.visualization import \
            thermosphere_residual_visualization
        thermosphere_residual_attribution.run_all()
        thermosphere_residual_visualization.main()
    elif "--calibration" in sys.argv:
        from orbit_sim.experiments import calibration_experiments
        from orbit_sim.visualization import calibration_visualization
        calibration_experiments.run_all(
            skip_orbital="--skip-orbital" in sys.argv)
        calibration_visualization.main()
    elif "--drag" in sys.argv:
        from orbit_sim.experiments import drag_experiments
        from orbit_sim.visualization import drag_visualization
        atmosphere = "exponential"
        if "--atmosphere" in sys.argv:
            idx = sys.argv.index("--atmosphere")
            if idx + 1 < len(sys.argv):
                atmosphere = sys.argv[idx + 1]
        m_rows, s_rows, outs = drag_experiments.run_all_drag_experiments(
            verbose=True, atmosphere=atmosphere
        )
        drag_visualization.generate_all_drag_plots(m_rows, s_rows, outs)
    else:
        main()
        if "--convergence" in sys.argv:
            from orbit_sim.experiments import convergence
            convergence.run_all()
        if "--comparison" in sys.argv:
            from orbit_sim.integrators import integrator_comparison
            integrator_comparison.run_experiment()
