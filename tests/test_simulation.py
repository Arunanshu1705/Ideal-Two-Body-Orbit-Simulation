"""Tests for the Phase 3 simulation driver in main.py."""

import numpy as np
import pytest
from orbit_sim.core import integrators
from orbit_sim import main
from orbit_sim.core import physics
from orbit_sim.core.config import EARTH_RADIUS, INITIAL_RADIUS


@pytest.fixture(scope="module")
def results():
    """Run both simulations once for the whole module (fast: ~1100 steps)."""
    state0 = main.initial_state()
    duration = main.ORBITS * physics.orbital_period(INITIAL_RADIUS)
    euler = main.simulate(integrators.euler_step, state0, main.TIME_STEP,
                          duration, name="euler")
    rk4 = main.simulate(integrators.rk4_step, state0, main.TIME_STEP,
                        duration, name="rk4")
    return euler, rk4, duration


def test_initial_state_is_circular():
    state = main.initial_state()
    assert state[0] == pytest.approx(INITIAL_RADIUS)
    assert state[1] == 0.0
    assert state[2] == 0.0
    # Circular speed condition: v = sqrt(mu/r).
    assert state[3] == pytest.approx(
        physics.circular_orbital_velocity(INITIAL_RADIUS), rel=1e-15)


def test_initial_conditions_start_above_surface(results):
    euler, rk4, _ = results
    r0 = np.hypot(euler.positions[0, 0], euler.positions[0, 1])
    assert r0 > EARTH_RADIUS
    assert INITIAL_RADIUS == EARTH_RADIUS + 400e3


@pytest.mark.parametrize("bad_state", [
    np.array([EARTH_RADIUS * 0.5, 0.0, 0.0, 7000.0]),   # underground
    np.array([0.0, 0.0, 0.0, 7000.0]),                  # at origin
    np.array([INITIAL_RADIUS, 0.0, np.nan, 0.0]),       # non-finite
    np.array([INITIAL_RADIUS, 0.0]),                    # wrong shape
])
def test_invalid_initial_conditions_rejected(bad_state):
    with pytest.raises(ValueError):
        main.validate_initial_conditions(bad_state)


@pytest.mark.parametrize("bad_dt", [0.0, -1.0, np.nan, np.inf])
def test_invalid_dt_rejected(bad_dt):
    with pytest.raises(ValueError):
        main.simulate(integrators.rk4_step, main.initial_state(),
                      bad_dt, 100.0)


def test_identical_initial_conditions(results):
    euler, rk4, _ = results
    np.testing.assert_array_equal(euler.positions[0], rk4.positions[0])
    np.testing.assert_array_equal(euler.velocities[0], rk4.velocities[0])
    np.testing.assert_array_equal(euler.time, rk4.time)


def test_all_values_finite(results):
    euler, rk4, _ = results
    for res in (euler, rk4):
        assert np.all(np.isfinite(res.time))
        assert np.all(np.isfinite(res.positions))
        assert np.all(np.isfinite(res.velocities))


def test_satellite_stays_above_surface(results):
    euler, rk4, _ = results
    for res in (euler, rk4):
        r = np.hypot(res.positions[:, 0], res.positions[:, 1])
        assert np.min(r) > EARTH_RADIUS


def test_duration_covers_two_periods(results):
    _, _, duration = results
    period = physics.orbital_period(INITIAL_RADIUS)
    assert duration >= 2.0 * period
    # simulate() snaps the duration to a whole number of time steps.
    euler, rk4, _ = results
    n_steps = int(round(duration / main.TIME_STEP))
    assert euler.time[-1] == pytest.approx(n_steps * main.TIME_STEP)
    assert euler.time[-1] >= 2.0 * period


def test_rk4_close_to_circular_orbit(results):
    _, rk4, _ = results
    r = np.hypot(rk4.positions[:, 0], rk4.positions[:, 1])
    assert np.max(np.abs(r - INITIAL_RADIUS)) < 1.0  # < 1 m over 2 orbits


def test_euler_drifts_more_than_rk4(results):
    """RK4 should be dramatically more accurate than Euler on this problem."""
    euler, rk4, _ = results
    r_e = np.hypot(euler.positions[:, 0], euler.positions[:, 1])
    r_k = np.hypot(rk4.positions[:, 0], rk4.positions[:, 1])
    err_e = np.max(np.abs(r_e - INITIAL_RADIUS))
    err_k = np.max(np.abs(r_k - INITIAL_RADIUS))
    assert err_k < err_e
    assert err_k < 1.0


def test_csv_export(results):
    # Write inside the project (system temp dir is not writable here).
    csv_path = main.RESULTS_DIR / "test_traj.csv"
    try:
        euler, _, _ = results
        main.save_trajectory_csv(euler, csv_path)
        lines = csv_path.read_text().strip().splitlines()
        assert lines[0] == "time,x,y,vx,vy"
        assert len(lines) == len(euler.time) + 1
        # Spot-check first data row against the initial state.
        parts = lines[1].split(",")
        assert float(parts[1]) == pytest.approx(euler.positions[0, 0])
        assert float(parts[2]) == pytest.approx(euler.positions[0, 1])
        assert float(parts[3]) == pytest.approx(euler.velocities[0, 0])
        assert float(parts[4]) == pytest.approx(euler.velocities[0, 1])
    finally:
        csv_path.unlink(missing_ok=True)
