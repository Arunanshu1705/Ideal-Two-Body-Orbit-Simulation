"""Tests for visualization.py — figures generated from stored results."""

import csv
from pathlib import Path

import numpy as np
import pytest
from orbit_sim.core import integrators
from orbit_sim import main
from orbit_sim.core import physics
from orbit_sim.visualization import visualization
from orbit_sim.core.config import INITIAL_RADIUS

PLOT_DIR = main.RESULTS_DIR / "test_plots"


@pytest.fixture(scope="module")
def results():
    state0 = main.initial_state()
    duration = main.ORBITS * physics.orbital_period(INITIAL_RADIUS)
    euler = main.simulate(integrators.euler_step, state0, main.TIME_STEP,
                          duration, name="euler")
    rk4 = main.simulate(integrators.rk4_step, state0, main.TIME_STEP,
                        duration, name="rk4")
    return euler, rk4


@pytest.fixture(scope="module")
def figures(results):
    euler, rk4 = results
    try:
        yield visualization.plot_all(euler, rk4, out_dir=PLOT_DIR)
    finally:
        import shutil
        shutil.rmtree(PLOT_DIR, ignore_errors=True)


def test_all_five_figures_generated(figures):
    assert set(figures) == {
        "trajectory", "energy", "relative_energy_error",
        "angular_momentum", "relative_angular_momentum_error",
    }
    for path in figures.values():
        assert Path(path).exists()
        assert Path(path).stat().st_size > 10_000  # real PNG, not empty


def test_figure_names_and_format(figures):
    for name, path in figures.items():
        assert Path(path).suffix == ".png"
        assert Path(path).name == f"{name}.png"


def test_plots_work_from_csv_data(results, tmp_path=None):
    """Plotting functions must work with data reloaded from CSV, proving
    they consume stored results rather than requiring live objects."""
    out = main.RESULTS_DIR / "reload_check"
    try:
        # Write trajectories to CSV, reload into SimulationResult-like data.
        class Loaded:
            pass

        loaded = {}
        for name, res in zip(("euler", "rk4"), results):
            p = out / f"{name}.csv"
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["time", "x", "y", "vx", "vy"])
                for t, pos, vel in zip(res.time, res.positions,
                                       res.velocities):
                    w.writerow([t, pos[0], pos[1], vel[0], vel[1]])
            data = np.loadtxt(p, delimiter=",", skiprows=1)
            obj = Loaded()
            obj.time = data[:, 0]
            obj.positions = data[:, 1:3]
            obj.velocities = data[:, 3:5]
            loaded[name] = obj
        paths = visualization.plot_all(loaded["euler"], loaded["rk4"],
                                       out_dir=out / "plots")
        assert all(Path(p).exists() for p in paths.values())
    finally:
        import shutil
        shutil.rmtree(out, ignore_errors=True)


def test_short_arc_plots(results):
    """Plotting must also work on a short (partial-orbit) result."""
    euler, rk4 = results
    short_e = main.SimulationResult(
        name="e", time=euler.time[:20], positions=euler.positions[:20],
        velocities=euler.velocities[:20])
    short_k = main.SimulationResult(
        name="k", time=rk4.time[:20], positions=rk4.positions[:20],
        velocities=rk4.velocities[:20])
    paths = visualization.plot_all(short_e, short_k, out_dir=PLOT_DIR / "short")
    assert all(Path(p).exists() for p in paths.values())
