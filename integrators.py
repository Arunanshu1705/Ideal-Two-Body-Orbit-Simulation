"""Numerical integrators for the two-body orbit simulation.

State vector convention:

    y = [x, y, vx, vy]   (NumPy array, SI units)

Equations of motion (relative two-body, central mass at origin):

    dx/dt  = vx
    dy/dt  = vy
    dvx/dt = -mu * x / r^3
    dvy/dt = -mu * y / r^3
    r      = sqrt(x^2 + y^2)

Two integrators are provided:

- ``euler_step`` : first-order explicit (forward) Euler method.
- ``rk4_step``   : classical fourth-order Runge-Kutta method.

Both reuse ``physics.gravitational_acceleration`` so the force law is not
duplicated.
"""

import numpy as np

from physics import MU, gravitational_acceleration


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
