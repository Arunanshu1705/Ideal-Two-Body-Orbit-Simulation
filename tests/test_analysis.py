"""Tests for conservation-law analysis in analysis.py."""

import math

import numpy as np
import pytest
from orbit_sim.core import analysis
from orbit_sim.core import integrators
from orbit_sim import main
from orbit_sim.core import physics
from orbit_sim.core.config import EARTH_MASS, INITIAL_RADIUS, SATELLITE_MASS

V0 = physics.circular_orbital_velocity(INITIAL_RADIUS)


def state_to_pos_vel(state):
    return state[:2].reshape(1, 2), state[2:].reshape(1, 2)


def circular_result(n=1, dt=10.0, step_fn=None):
    """Tiny helper: run `simulate` for a short arc and return the result."""
    return main.simulate(step_fn or integrators.rk4_step,
                         main.initial_state(), dt, n * dt,
                         name="test")


# --- Formula correctness ---

def test_specific_energy_circular_orbit():
    """For a circular orbit, epsilon = -mu/(2r) exactly."""
    pos = np.array([[INITIAL_RADIUS, 0.0]])
    vel = np.array([[0.0, V0]])
    eps = analysis.specific_energy(pos, vel)[0]
    expected = -physics.MU / (2.0 * INITIAL_RADIUS)
    assert eps == pytest.approx(expected, rel=1e-14)
    # Also equals 0.5*v^2 - mu/r directly.
    direct = 0.5 * V0 ** 2 - physics.MU / INITIAL_RADIUS
    assert eps == pytest.approx(direct, rel=1e-14)


def test_specific_energy_units_and_sign():
    """Bound circular orbit must have negative specific energy (J/kg)."""
    res = circular_result(n=10)
    eps = analysis.specific_energy(res.positions, res.velocities)
    assert np.all(eps < 0.0)
    assert np.all(np.isfinite(eps))


def test_total_energy_equals_mu_red_times_epsilon():
    res = circular_result(n=10)
    e_tot = analysis.total_energy(res.positions, res.velocities)
    eps = analysis.specific_energy(res.positions, res.velocities)
    np.testing.assert_allclose(e_tot, analysis.MU_RED * eps, rtol=1e-12)


def test_total_energy_direct_formula():
    """E = 1/2 mu_red v^2 - G M m / r."""
    pos = np.array([[INITIAL_RADIUS, 0.0]])
    vel = np.array([[0.0, V0]])
    e = analysis.total_energy(pos, vel)[0]
    direct = (0.5 * analysis.MU_RED * V0 ** 2
              - physics.G * EARTH_MASS * SATELLITE_MASS / INITIAL_RADIUS)
    assert e == pytest.approx(direct, rel=1e-14)


def test_reduced_mass_value():
    expected = EARTH_MASS * SATELLITE_MASS / (EARTH_MASS + SATELLITE_MASS)
    assert analysis.MU_RED == pytest.approx(expected, rel=1e-15)
    # And mu_red ~ m (satellite mass) since M >> m.
    assert analysis.MU_RED == pytest.approx(SATELLITE_MASS, rel=1e-20)


# --- Angular momentum ---

def test_specific_angular_momentum_circular():
    """h = x*vy - y*vx = r*v for circular equatorial orbit."""
    pos = np.array([[INITIAL_RADIUS, 0.0]])
    vel = np.array([[0.0, V0]])
    h = analysis.specific_angular_momentum(pos, vel)[0]
    assert h == pytest.approx(INITIAL_RADIUS * V0, rel=1e-14)


def test_angular_momentum_is_mu_red_times_h():
    res = circular_result(n=10)
    ell = analysis.angular_momentum(res.positions, res.velocities)
    h = analysis.specific_angular_momentum(res.positions, res.velocities)
    np.testing.assert_allclose(ell, analysis.MU_RED * h, rtol=1e-12)


# --- Conservation on analytic circular orbit ---

def test_energy_conserved_for_exact_circular_state():
    """A perfectly circular analytic trajectory has exactly constant E."""
    pos = np.array([[INITIAL_RADIUS * math.cos(0.1),
                     INITIAL_RADIUS * math.sin(0.1)]])
    om = math.sqrt(physics.MU / INITIAL_RADIUS ** 3)
    vel = np.array([[-INITIAL_RADIUS * om * math.sin(0.1),
                     INITIAL_RADIUS * om * math.cos(0.1)]])
    eps = analysis.specific_energy(pos, vel)[0]
    assert eps == pytest.approx(-physics.MU / (2 * INITIAL_RADIUS), rel=1e-12)


def test_rk4_conserves_energy_and_momentum():
    """RK4 over two periods: conservation errors should be tiny."""
    state0 = main.initial_state()
    duration = 2.0 * physics.orbital_period(INITIAL_RADIUS)
    res = main.simulate(integrators.rk4_step, state0, 10.0, duration,
                        name="rk4")
    a = analysis.analyze_trajectory(res)
    assert a["energy"]["max_abs_relative_error"] < 1e-8
    assert a["angular_momentum"]["max_abs_relative_error"] < 1e-10


def test_euler_conserves_less_than_rk4():
    """Euler's energy/angular-momentum drift must exceed RK4's."""
    state0 = main.initial_state()
    duration = 2.0 * physics.orbital_period(INITIAL_RADIUS)
    e = main.simulate(integrators.euler_step, state0, 10.0, duration,
                      name="euler")
    k = main.simulate(integrators.rk4_step, state0, 10.0, duration,
                      name="rk4")
    ea = analysis.analyze_trajectory(e)
    ka = analysis.analyze_trajectory(k)
    assert (ea["energy"]["max_abs_relative_error"]
            > ka["energy"]["max_abs_relative_error"])
    assert (ea["angular_momentum"]["max_abs_relative_error"]
            > ka["angular_momentum"]["max_abs_relative_error"])


# --- Metrics structure ---

def test_conservation_metrics_structure():
    q = np.array([1.0, 1.0, 1.0, 1.05])
    m = analysis.conservation_metrics(q, 1.0)
    assert m["initial"] == 1.0
    assert m["final"] == 1.05
    assert m["final_relative_error"] == pytest.approx(0.05)
    assert m["max_abs_relative_error"] == pytest.approx(0.05)


def test_compare_returns_both_analyses():
    state0 = main.initial_state()
    duration = physics.orbital_period(INITIAL_RADIUS)
    e = main.simulate(integrators.euler_step, state0, 10.0, duration)
    k = main.simulate(integrators.rk4_step, state0, 10.0, duration)
    comp = analysis.compare(e, k)
    assert set(comp) >= {"euler", "rk4", "energy_formulations"}
    assert "epsilon" in comp["euler"] and "L" in comp["rk4"]


# --- CSV outputs ---

def test_analysis_csv_headers(tmp_path=None):
    # Use project results dir (system temp not writable in this env).
    state0 = main.initial_state()
    duration = physics.orbital_period(INITIAL_RADIUS)
    e = main.simulate(integrators.euler_step, state0, 10.0, duration)
    k = main.simulate(integrators.rk4_step, state0, 10.0, duration)
    base = main.RESULTS_DIR
    paths = [
        analysis.save_energy_csv(e, k, base / "test_energy.csv"),
        analysis.save_angular_momentum_csv(e, k,
                                           base / "test_angmom.csv"),
        analysis.save_summary_csv(analysis.compare(e, k),
                                  base / "test_summary.csv"),
    ]
    try:
        headers = [p.read_text().splitlines()[0] for p in paths]
        assert headers[0] == ("time_s,euler_eps_J_per_kg,rk4_eps_J_per_kg,"
                              "euler_E_J,rk4_E_J")
        assert headers[1] == ("time_s,euler_h_m2_per_s,rk4_h_m2_per_s,"
                              "euler_L_kg_m2_per_s,rk4_L_kg_m2_per_s")
        assert headers[2].startswith("integrator,E0_J,Ef_J")
        # Summary has exactly two data rows (euler, rk4).
        summary_lines = paths[2].read_text().strip().splitlines()
        assert len(summary_lines) == 3
        assert summary_lines[1].startswith("euler,")
        assert summary_lines[2].startswith("rk4,")
    finally:
        for p in paths:
            p.unlink(missing_ok=True)
