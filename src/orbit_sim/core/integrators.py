"""Numerical integrators for the two-body orbit simulation.

State vector convention:

    y = [x, y, vx, vy]   (NumPy array, SI units)

Equations of motion (relative two-body, central mass at origin):

    dx/dt  = vx
    dy/dt  = vy
    dvx/dt = -mu * x / r^3
    dvy/dt = -mu * y / r^3
    r      = sqrt(x^2 + y^2)

Three integrators are provided:

- ``euler_step``           : first-order explicit (forward) Euler method.
- ``rk4_step``             : classical fourth-order Runge-Kutta method.
- ``velocity_verlet_step`` : second-order symplectic Velocity Verlet method.

All reuse ``physics.gravitational_acceleration`` so the force law is not
duplicated.
"""

import numpy as np

from orbit_sim.core.physics import MU, gravitational_acceleration


def derivatives(state, mu=MU):
    """Compute dy/dt for state y = [x, y, vx, vy].

    Returns a NumPy array [vx, vy, ax, ay].
    """
    state = np.asarray(state, dtype=float)
    if state.shape != (4,):
        raise ValueError(f"state must have shape (4,), got {state.shape}")
    r_vec = (state[0], state[1])
    ax, ay = gravitational_acceleration(r_vec, mu=mu)
    return np.array([state[2], state[3], ax, ay])


def euler_step(state, dt, mu=MU):
    """Advance the state by one first-order explicit Euler step.

    y_{n+1} = y_n + dt * f(y_n)

    Parameters
    ----------
    state : array_like, shape (4,)
        Current state [x, y, vx, vy].
    dt : float
        Time step in seconds. Must be finite and non-negative; dt = 0
        returns the state unchanged.
    mu : float, optional
        Gravitational parameter (m^3 s^-2). Defaults to physics.MU.

    Returns
    -------
    np.ndarray, shape (4,)
        New state after the step.
    """
    dt = float(dt)
    if not np.isfinite(dt):
        raise ValueError("dt must be finite")
    if dt < 0.0:
        raise ValueError("dt must be non-negative")
    if dt == 0.0:
        return np.asarray(state, dtype=float).copy()
    return np.asarray(state, dtype=float) + dt * derivatives(state, mu=mu)


def rk4_step(state, dt, mu=MU):
    """Advance the state by one classical fourth-order Runge-Kutta step.

        k1 = f(y_n)
        k2 = f(y_n + dt/2 * k1)
        k3 = f(y_n + dt/2 * k2)
        k4 = f(y_n + dt   * k3)
        y_{n+1} = y_n + dt/6 * (k1 + 2 k2 + 2 k3 + k4)

    Parameters
    ----------
    state : array_like, shape (4,)
        Current state [x, y, vx, vy].
    dt : float
        Time step in seconds. Must be finite and non-negative; dt = 0
        returns the state unchanged.
    mu : float, optional
        Gravitational parameter (m^3 s^-2). Defaults to physics.MU.

    Returns
    -------
    np.ndarray, shape (4,)
        New state after the step.
    """
    dt = float(dt)
    if not np.isfinite(dt):
        raise ValueError("dt must be finite")
    if dt < 0.0:
        raise ValueError("dt must be non-negative")
    y = np.asarray(state, dtype=float)
    if dt == 0.0:
        return y.copy()
    k1 = derivatives(y, mu=mu)
    k2 = derivatives(y + 0.5 * dt * k1, mu=mu)
    k3 = derivatives(y + 0.5 * dt * k2, mu=mu)
    k4 = derivatives(y + dt * k3, mu=mu)
    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _validate_state_and_dt(state, dt):
    """Validate 4-vector state [x, y, vx, vy] and non-negative finite dt."""
    dt = float(dt)
    if not np.isfinite(dt):
        raise ValueError("dt must be finite")
    if dt < 0.0:
        raise ValueError("dt must be non-negative")
    y = np.asarray(state, dtype=float)
    if y.shape != (4,):
        raise ValueError(f"state must have shape (4,), got {y.shape}")
    if not np.all(np.isfinite(y)):
        raise ValueError("state must contain only finite values")
    return y, dt


def velocity_verlet_step_with_accel(state, dt, accel=None, mu=MU):
    """Advance the state by one Velocity Verlet step, returning (state_next, a_next).

    Velocity Verlet is a second-order, time-reversible, symplectic integrator
    for separable Hamiltonian systems H(r, v) = T(v) + V(r):

        r(n+1) = r(n) + v(n) * dt + 0.5 * a(n) * dt^2
        a(n+1) = -mu * r(n+1) / |r(n+1)|^3
        v(n+1) = v(n) + 0.5 * (a(n) + a(n+1)) * dt

    Accepting ``accel`` = a(n) from the previous step avoids recalculating the
    gravitational acceleration at the start of every step, reducing force
    evaluations to one per step after initialization.

    Parameters
    ----------
    state : array_like, shape (4,)
        Current state [x, y, vx, vy] in SI units.
    dt : float
        Time step in seconds. Must be finite and non-negative.
    accel : array_like, shape (2,), optional
        Precomputed acceleration [ax, ay] at ``state``. Computed if None.
    mu : float, optional
        Gravitational parameter (m^3 s^-2). Defaults to physics.MU.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (new_state, a_next) where new_state has shape (4,) and a_next has
        shape (2,).
    """
    y, dt = _validate_state_and_dt(state, dt)
    r_curr = y[:2]
    v_curr = y[2:]

    if r_curr[0] == 0.0 and r_curr[1] == 0.0:
        raise ValueError("orbital radius is zero; acceleration is undefined")

    if accel is None:
        a_curr = np.asarray(
            gravitational_acceleration((r_curr[0], r_curr[1]), mu=mu),
            dtype=float,
        )
    else:
        a_curr = np.asarray(accel, dtype=float)
        if a_curr.shape != (2,) or not np.all(np.isfinite(a_curr)):
            raise ValueError("accel must be a finite 2-vector [ax, ay]")

    if dt == 0.0:
        return y.copy(), a_curr

    r_next = r_curr + v_curr * dt + 0.5 * a_curr * (dt ** 2)
    a_next = np.asarray(
        gravitational_acceleration((r_next[0], r_next[1]), mu=mu),
        dtype=float,
    )
    v_next = v_curr + 0.5 * (a_curr + a_next) * dt

    new_state = np.empty(4, dtype=float)
    new_state[:2] = r_next
    new_state[2:] = v_next
    return new_state, a_next


def velocity_verlet_step(state, dt, mu=MU):
    """Advance the state by one second-order symplectic Velocity Verlet step.

    Mathematical formulation (separable two-body Hamiltonian):

        r(n+1) = r(n) + v(n) * dt + 0.5 * a(n) * dt^2
        a(n+1) = -mu * r(n+1) / |r(n+1)|^3
        v(n+1) = v(n) + 0.5 * (a(n) + a(n+1)) * dt

    Parameters
    ----------
    state : array_like, shape (4,)
        Current state [x, y, vx, vy] in SI units.
    dt : float
        Time step in seconds. Must be finite and non-negative; dt = 0
        returns the state unchanged.
    mu : float, optional
        Gravitational parameter (m^3 s^-2). Defaults to physics.MU.

    Returns
    -------
    np.ndarray, shape (4,)
        New state after the step.
    """
    new_state, _ = velocity_verlet_step_with_accel(state, dt, accel=None, mu=mu)
    return new_state
