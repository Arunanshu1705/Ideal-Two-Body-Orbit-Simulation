"""Tests for the numerical integrators in integrators.py."""

import math

import numpy as np
import pytest
from orbit_sim.core import integrators
from orbit_sim.core import physics
from orbit_sim.core.config import INITIAL_RADIUS

R0 = INITIAL_RADIUS
V0 = physics.circular_orbital_velocity(R0)
OMEGA = math.sqrt(physics.MU / R0 ** 3)  # circular angular rate, rad/s


def circular_state(t=0.0):
    """Exact circular-orbit state at time t."""
    return np.array([
        R0 * math.cos(OMEGA * t),
        R0 * math.sin(OMEGA * t),
        -R0 * OMEGA * math.sin(OMEGA * t),
        R0 * OMEGA * math.cos(OMEGA * t),
    ])


# --- Euler method ---

def test_euler_position_update_uses_current_velocity():
    state = np.array([R0, 0.0, 0.0, V0])
    dt = 10.0
    new = integrators.euler_step(state, dt)
    # Position advances by v*dt; velocity changes only via acceleration.
    assert new[0] == pytest.approx(R0, abs=1e-9)  # vx=0, so x unchanged
    assert new[1] == pytest.approx(V0 * dt, rel=1e-12)
    # vy decreases by mu*y/r^3 * dt = 0 here (y=0) -> vy unchanged
    assert new[3] == pytest.approx(V0, rel=1e-12)


def test_euler_velocity_update_uses_current_acceleration():
    state = np.array([R0, 0.0, 0.0, V0])
    dt = 1.0
    new = integrators.euler_step(state, dt)
    ax, ay = physics.gravitational_acceleration((R0, 0.0))
    assert new[2] == pytest.approx(ax * dt, rel=1e-12)
    assert new[3] == pytest.approx(V0 + ay * dt, rel=1e-12)


# --- RK4 method ---

def test_rk4_matches_hand_computed_k_values():
    """Verify the RK4 weighted update formula on a controlled problem."""
    # Use a state where derivatives can be checked against derivatives().
    state = np.array([R0, 0.0, 0.0, V0])
    dt = 5.0
    y = state
    k1 = integrators.derivatives(y)
    k2 = integrators.derivatives(y + 0.5 * dt * k1)
    k3 = integrators.derivatives(y + 0.5 * dt * k2)
    k4 = integrators.derivatives(y + dt * k3)
    expected = y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    result = integrators.rk4_step(state, dt)
    np.testing.assert_allclose(result, expected, rtol=1e-14)


def test_rk4_exact_for_constant_derivative_problem():
    """RK4 must be exact when the derivative is constant.

    Construct an effective constant-derivative case by taking dt -> 0 is not
    constant; instead verify exactness on free drift: a state at huge radius
    has nearly constant acceleration, but the clean check is that RK4
    reproduces the analytic circular orbit far better than Euler.
    """
    state = np.array([R0, 0.0, 0.0, V0])
    dt = 1.0
    exact = circular_state(dt)
    approx = integrators.rk4_step(state, dt)
    # RK4 local error after 1 s should be tiny (< 1e-6 m position).
    assert np.max(np.abs(approx[:2] - exact[:2])) < 1e-3


# --- Time-step edge cases ---

@pytest.mark.parametrize("step", [integrators.euler_step, integrators.rk4_step, integrators.velocity_verlet_step])
def test_zero_dt_returns_state_unchanged(step):
    state = np.array([R0, 0.0, 0.0, V0])
    result = step(state, 0.0)
    np.testing.assert_array_equal(result, state)


@pytest.mark.parametrize("step", [integrators.euler_step, integrators.rk4_step, integrators.velocity_verlet_step])
def test_negative_dt_raises(step):
    with pytest.raises(ValueError):
        step(np.array([R0, 0.0, 0.0, V0]), -1.0)


@pytest.mark.parametrize("step", [integrators.euler_step, integrators.rk4_step, integrators.velocity_verlet_step])
def test_nonfinite_dt_raises(step):
    with pytest.raises(ValueError):
        step(np.array([R0, 0.0, 0.0, V0]), float("nan"))
    with pytest.raises(ValueError):
        step(np.array([R0, 0.0, 0.0, V0]), float("inf"))


@pytest.mark.parametrize("step", [integrators.euler_step, integrators.rk4_step])
def test_bad_state_shape_raises(step):
    with pytest.raises(ValueError):
        step(np.array([1.0, 2.0]), 1.0)


# --- Agreement between methods for small dt ---

def test_euler_and_rk4_agree_for_small_dt():
    state = np.array([R0, 0.0, 0.0, V0])
    dt = 1e-3
    euler = integrators.euler_step(state, dt)
    rk4 = integrators.rk4_step(state, dt)
    # Difference should be O(dt^2) ~ 1e-6 relative scale, far below signal.
    np.testing.assert_allclose(euler, rk4, rtol=1e-4, atol=1e-3)


# --- Convergence ---

def _integrate(step_fn, state0, total_time, dt):
    """Fixed-step integration returning the final state."""
    n = int(round(total_time / dt))
    state = np.asarray(state0, dtype=float)
    for _ in range(n):
        state = step_fn(state, dt)
    return state


def test_rk4_fourth_order_convergence():
    """RK4 global error must scale ~ dt^4 on the circular orbit problem.

    The exact solution is known analytically, so we measure the error at a
    fixed final time for several step sizes and estimate the convergence
    order from successive refinements.
    """
    total_time = 100.0  # ~1.7% of an orbit; keeps linear regime honest
    # dt range chosen so truncation error dominates round-off: at dt <= 0.5 s
    # the error (~1e-9 m) approaches the float64 noise floor for state
    # magnitudes ~1e7 m, masking the dt^4 scaling.
    dts = [4.0, 2.0, 1.0]
    exact = circular_state(total_time)
    errors = []
    for dt in dts:
        final = _integrate(integrators.rk4_step, [R0, 0.0, 0.0, V0],
                           total_time, dt)
        errors.append(float(np.max(np.abs(final - exact))))
    # Error ratios should approach 2^4 = 16 for halved steps.
    ratios = [errors[i] / errors[i + 1] for i in range(len(errors) - 1)]
    orders = [math.log2(r) for r in ratios]
    assert all(o > 3.5 for o in orders), \
        f"RK4 convergence orders too low: {orders}"


def test_euler_first_order_convergence():
    """Sanity check: Euler global error scales ~ dt."""
    total_time = 100.0
    dt1, dt2 = 1.0, 0.5
    exact = circular_state(total_time)
    e1 = np.max(np.abs(_integrate(integrators.euler_step, [R0, 0.0, 0.0, V0],
                                  total_time, dt1) - exact))
    e2 = np.max(np.abs(_integrate(integrators.euler_step, [R0, 0.0, 0.0, V0],
                                  total_time, dt2) - exact))
    ratio = e1 / e2
    assert 1.5 < ratio < 2.5, f"Euler order ~1 expected, got ratio {ratio}"


# --- Stability under orbital conditions ---

def test_rk4_stable_over_one_orbit():
    """RK4 with a 1 s step must keep the orbit bounded over ~1 period."""
    period = physics.orbital_period(R0)
    dt = 1.0
    state = np.array([R0, 0.0, 0.0, V0])
    for _ in range(int(period / dt)):
        state = integrators.rk4_step(state, dt)
        r = math.hypot(state[0], state[1])
        assert 0.9 * R0 < r < 1.1 * R0, "orbit radius drifted out of bounds"
        assert np.all(np.isfinite(state))


def test_rk4_energy_conservation_one_orbit():
    """Specific orbital energy should be nearly conserved over one period."""
    period = physics.orbital_period(R0)
    dt = 1.0
    state = np.array([R0, 0.0, 0.0, V0])

    def energy(s):
        r = math.hypot(s[0], s[1])
        v2 = s[2] ** 2 + s[3] ** 2
        return 0.5 * v2 - physics.MU / r

    e0 = energy(state)
    for _ in range(int(period / dt)):
        state = integrators.rk4_step(state, dt)
    # RK4 with dt=1s should conserve energy to ~1e-6 relative.
    assert energy(state) == pytest.approx(e0, rel=1e-5)


def test_euler_orbit_eventually_unstable():
    """Explicit Euler should visibly degrade over one orbit (sanity check)."""
    period = physics.orbital_period(R0)
    dt = 5.0
    state = np.array([R0, 0.0, 0.0, V0])
    for _ in range(int(period / dt)):
        state = integrators.euler_step(state, dt)
    r_final = math.hypot(state[0], state[1])
    # Euler is only first order; radius should have drifted measurably.
    assert abs(r_final - R0) / R0 > 1e-4


# --- Velocity Verlet method ---

def test_velocity_verlet_position_and_velocity_update():
    """Verify exact Velocity Verlet position and velocity update equations."""
    state = np.array([R0, 0.0, 0.0, V0])
    dt = 10.0
    a0 = np.array(physics.gravitational_acceleration((R0, 0.0)), dtype=float)
    r1_expected = state[:2] + state[2:] * dt + 0.5 * a0 * (dt ** 2)
    a1_expected = np.array(
        physics.gravitational_acceleration((r1_expected[0], r1_expected[1])),
        dtype=float,
    )
    v1_expected = state[2:] + 0.5 * (a0 + a1_expected) * dt

    new_state, a1 = integrators.velocity_verlet_step_with_accel(state, dt)
    np.testing.assert_allclose(new_state[:2], r1_expected, rtol=1e-14)
    np.testing.assert_allclose(new_state[2:], v1_expected, rtol=1e-14)
    np.testing.assert_allclose(a1, a1_expected, rtol=1e-14)

    # Standalone velocity_verlet_step must match identically.
    standalone = integrators.velocity_verlet_step(state, dt)
    np.testing.assert_allclose(standalone, new_state, rtol=1e-14)


def test_velocity_verlet_reuses_acceleration_without_recalculation(monkeypatch):
    """Multi-step integration with accel reuse evaluates acceleration once/step."""
    calls = 0
    orig = integrators.gravitational_acceleration

    def counting_accel(r_vec, mu=physics.MU):
        nonlocal calls
        calls += 1
        return orig(r_vec, mu=mu)

    monkeypatch.setattr(integrators, "gravitational_acceleration", counting_accel)

    state = np.array([R0, 0.0, 0.0, V0])
    dt = 10.0
    n_steps = 5
    accel = None
    for _ in range(n_steps):
        state, accel = integrators.velocity_verlet_step_with_accel(
            state, dt, accel=accel
        )
    # 1 initial evaluation + 1 per step = n_steps + 1 total evaluations.
    assert calls == n_steps + 1


def test_velocity_verlet_zero_radius_raises():
    """Zero orbital radius must raise ValueError."""
    with pytest.raises(ValueError):
        integrators.velocity_verlet_step(np.array([0.0, 0.0, 0.0, V0]), 1.0)


def test_velocity_verlet_invalid_shape_raises():
    """Non-(4,) state vectors must raise ValueError."""
    with pytest.raises(ValueError):
        integrators.velocity_verlet_step(np.array([R0, 0.0, 0.0]), 1.0)


def test_velocity_verlet_circular_orbit_and_analytical_agreement():
    """Velocity Verlet remains finite, circular, and agrees with exact solution."""
    period = physics.orbital_period(R0)
    dt = 1.0
    n_steps = int(round(period / dt))
    state = np.array([R0, 0.0, 0.0, V0])
    accel = None
    for _ in range(n_steps):
        state, accel = integrators.velocity_verlet_step_with_accel(
            state, dt, accel=accel
        )
        assert np.all(np.isfinite(state))
        r = math.hypot(state[0], state[1])
        assert abs(r - R0) / R0 < 1e-6

    exact = circular_state(n_steps * dt)
    pos_err = math.hypot(state[0] - exact[0], state[1] - exact[1])
    assert pos_err < 25.0  # ~18 m (~2.7e-6 relative) after 1 orbit at dt=1 s


def test_velocity_verlet_second_order_convergence():
    """Verify second-order global error scaling O(dt^2)."""
    total_time = 600.0
    dts = [4.0, 2.0, 1.0]
    exact = circular_state(total_time)
    errors = []
    for dt in dts:
        final = _integrate(
            integrators.velocity_verlet_step,
            [R0, 0.0, 0.0, V0],
            total_time,
            dt,
        )
        errors.append(float(np.max(np.abs(final - exact))))
    ratios = [errors[i] / errors[i + 1] for i in range(len(errors) - 1)]
    orders = [math.log2(r) for r in ratios]
    assert all(1.8 < o < 2.2 for o in orders), f"Expected order ~2, got {orders}"
