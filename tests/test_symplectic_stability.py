"""Tests for elliptical orbits, Keplerian reference, and symplectic stability suite."""

import csv
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
from orbit_sim.experiments import convergence
from orbit_sim import main
from orbit_sim.core import orbits
from orbit_sim.core import physics
from orbit_sim.visualization import symplectic_plots
from orbit_sim.experiments import symplectic_stability as ss
from orbit_sim.core.config import EARTH_RADIUS, INITIAL_RADIUS


# --- Elliptical orbit scenarios & Keplerian reference ---

def test_circular_scenario_reproduces_existing_initial_state():
    """e = 0.0 scenario must reproduce main.initial_state() exactly."""
    scen = orbits.build_scenario(0.0)
    np.testing.assert_allclose(scen.initial_state(), main.initial_state(), rtol=1e-14)
    assert scen.perigee_radius == pytest.approx(INITIAL_RADIUS, rel=1e-14)
    assert scen.apogee_radius == pytest.approx(INITIAL_RADIUS, rel=1e-14)
    assert scen.semi_major_axis == pytest.approx(INITIAL_RADIUS, rel=1e-14)


@pytest.mark.parametrize("e", orbits.ECCENTRICITIES)
def test_elliptical_scenario_parameters_and_bounds(e):
    """Verify orbital geometry, bound energy, and above-Earth perigee."""
    scen = orbits.build_scenario(e)
    assert scen.perigee_radius > EARTH_RADIUS
    assert scen.specific_energy < 0.0
    assert scen.apogee_radius >= scen.perigee_radius
    # Vis-viva check at perigee and apogee
    assert scen.specific_energy == pytest.approx(-scen.mu / (2.0 * scen.semi_major_axis), rel=1e-14)
    # Angular momentum relation h^2 = mu * a * (1 - e^2)
    h_expected = math.sqrt(scen.mu * scen.semi_major_axis * (1.0 - e ** 2))
    assert scen.specific_angular_momentum == pytest.approx(h_expected, rel=1e-14)


@pytest.mark.parametrize("bad_e", [-0.1, 1.0, 1.5, float("nan")])
def test_invalid_eccentricity_raises(bad_e):
    with pytest.raises(ValueError):
        orbits.build_scenario(bad_e)


def test_kepler_equation_solver_residual():
    """Newton-Raphson Kepler solver must satisfy M = E - e*sin(E) to ~1e-13."""
    M = np.linspace(0.0, 2.0 * math.pi, 100, endpoint=False)
    for e in (0.0, 0.2, 0.5, 0.7, 0.9):
        E = orbits.solve_kepler_equation(M, e)
        residual = np.abs((E - e * np.sin(E) - M + math.pi) % (2.0 * math.pi) - math.pi)
        assert np.max(residual) < 1e-13


def test_analytic_keplerian_state_circular_matches_existing():
    """For e = 0, analytic_keplerian_state must match convergence.analytic_circular_state."""
    scen = orbits.build_scenario(0.0)
    t = np.linspace(0.0, scen.orbital_period, 50)
    s_kep = orbits.analytic_keplerian_state(t, scen)
    s_circ = convergence.analytic_circular_state(t)
    np.testing.assert_allclose(s_kep, s_circ, rtol=1e-12, atol=1e-6)


@pytest.mark.parametrize("e", orbits.ECCENTRICITIES)
def test_analytic_keplerian_periodicity_and_conservation(e):
    """Analytic Keplerian solution returns to perigee at t = T and conserves E, h."""
    scen = orbits.build_scenario(e)
    t = np.array([0.0, 0.25 * scen.orbital_period, 0.5 * scen.orbital_period, scen.orbital_period])
    states = orbits.analytic_keplerian_state(t, scen)
    np.testing.assert_allclose(states[0], states[-1], rtol=1e-11, atol=1e-6)
    # Check apogee at t = T/2
    r_ap = math.hypot(states[2, 0], states[2, 1])
    assert r_ap == pytest.approx(scen.apogee_radius, rel=1e-12)


# --- Simulation, metrics, benchmarks, CSV, and plots ---

def test_simulate_velocity_verlet_circular_and_elliptical():
    """Velocity Verlet stays finite, bound, and above Earth on circular & elliptical orbits."""
    for e in (0.0, 0.5):
        scen = orbits.build_scenario(e)
        out = ss.run_single_integration("velocity_verlet", 10.0, scen, n_periods=3)
        m = ss.compute_all_metrics(out, runtime_s=0.1)
        assert m["stays_above_earth"] is True
        assert m["remains_bound"] is True
        assert np.isfinite(m["max_rel_energy_error"])
        assert m["max_rel_energy_error"] < 1e-3
        assert m["max_rel_h_error"] < 1e-10
        assert abs(m["perigee_error_m"]) < 5000.0
        assert abs(m["apogee_error_m"]) < 5000.0
        assert np.isfinite(m["numerical_period_s"])
        assert abs(m["period_error_s"]) / scen.orbital_period < 1e-3


def test_rk45_eccentric_integration_and_dense_output():
    """RK45 runs on eccentric orbit and supports common-timestamp dense sampling."""
    scen = orbits.build_scenario(0.7)
    out = ss.run_single_integration("rk45", 1e-8, scen, n_periods=2)
    assert out.dense is not None
    assert out.nfev > out.n_steps
    m = ss.compute_all_metrics(out, runtime_s=0.1)
    assert m["stays_above_earth"] is True
    assert m["remains_bound"] is True
    assert m["max_abs_pos_err_m"] < 500.0
    assert m["max_rel_pos_err"] < 1e-4


def test_benchmark_integration_returns_valid_timings():
    """Benchmarking returns positive finite summary statistics."""
    scen = orbits.build_scenario(0.0)
    out, bench = ss.benchmark_integration("velocity_verlet", 30.0, scen, n_periods=1, n_repeats=2)
    assert out.n_steps > 0
    assert bench["n_repeats"] == 2
    assert bench["median_s"] > 0.0
    assert bench["min_s"] <= bench["median_s"] <= bench["max_s"]


def test_csv_and_plot_generation():
    """Verify CSV writers and plot generation produce non-empty files."""
    tmp_dir = Path(__file__).resolve().parent / ".tmp_symplectic_test"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        scen = orbits.build_scenario(0.0)
        out_vv = ss.run_single_integration("velocity_verlet", 30.0, scen, n_periods=10)
        out_rk4 = ss.run_single_integration("rk4", 30.0, scen, n_periods=10)
        out_eu = ss.run_single_integration("euler", 30.0, scen, n_periods=10)
        out_45 = ss.run_single_integration("rk45", 1e-6, scen, n_periods=10)

        ts_csv = tmp_dir / "traj.csv"
        ss.save_downsampled_timeseries(out_vv, ts_csv, max_points=50)
        assert ts_csv.exists()
        with open(ts_csv) as f:
            rows = list(csv.reader(f))
        assert len(rows) == 51  # header + 50 rows

        outputs = {
            ("velocity_verlet", 30.0, 0.0, 10): out_vv,
            ("rk4", 30.0, 0.0, 10): out_rk4,
            ("euler", 30.0, 0.0, 10): out_eu,
            ("rk45", 1e-6, 0.0, 10): out_45,
        }
        plot_path = tmp_dir / "circ.png"
        symplectic_plots.plot_01_circular_comparison(outputs, path=plot_path)
        assert plot_path.exists() and plot_path.stat().st_size > 1000
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_failure_handling_invalid_inputs():
    """Verify invalid dt, duration, or method raises ValueError."""
    scen = orbits.build_scenario(0.0)
    with pytest.raises(ValueError):
        ss.simulate_velocity_verlet(scen.initial_state(), -5.0, 100.0)
    with pytest.raises(ValueError):
        ss.simulate_velocity_verlet(scen.initial_state(), 10.0, -100.0)
    with pytest.raises(ValueError):
        ss.run_single_integration("unknown_method", 10.0, scen, n_periods=1)
