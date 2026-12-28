"""Three-dimensional numerical integrators for Newtonian + J2 orbit propagation.

State vector convention:
    y = [x, y, z, vx, vy, vz]   (NumPy array, shape (6,), SI units)

Integrators provided:
    - ``euler_step_3d``            : order 1, non-symplectic, fixed step, 1 ODE eval/step
    - ``rk4_step_3d``              : order 4, non-symplectic, fixed step, 4 ODE evals/step
    - ``velocity_verlet_step_3d``  : order 2, symplectic (kick-drift-kick), fixed step,
                                     1 acceleration eval/step when reusing accel
    - ``simulate_rk45_3d``         : Dormand-Prince RK5(4), non-symplectic, adaptive step
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from orbit_sim.three_dimensional import physics_3d as p3d
from orbit_sim.core.config import EARTH_RADIUS


@dataclass
class SimulationResult3D:
    """Structured output of one 3-D orbit integration run."""

    name: str
    method: str
    time: np.ndarray          # shape (n_points,), s
    positions: np.ndarray     # shape (n_points, 3), m
    velocities: np.ndarray    # shape (n_points, 3), m/s
    n_steps: int
    nfev: int
    eval_kind: str            # "accel_evals" or "ode_rhs_evals"
    include_j2: bool
    dense: object = None      # scipy OdeSolution for RK45


def _validate_dt(dt):
    dt = float(dt)
    if not np.isfinite(dt):
        raise ValueError("dt must be finite")
    if dt < 0.0:
        raise ValueError("dt must be non-negative")
    return dt


def derivatives_3d(state, mu=p3d.MU, r_e=EARTH_RADIUS, j2=p3d.J2_EARTH,
                   include_j2=True):
    """Compute dy/dt = [vx, vy, vz, ax, ay, az] for 6-D state."""
    y = p3d.validate_state_3d(state)
    acc = p3d.total_acceleration_3d(
        y[:3], mu=mu, r_e=r_e, j2=j2, include_j2=include_j2
    )
    return np.concatenate([y[3:], acc])


def euler_step_3d(state, dt, mu=p3d.MU, r_e=EARTH_RADIUS, j2=p3d.J2_EARTH,
                  include_j2=True):
    """First-order explicit Euler step (non-symplectic, fixed dt, 1 ODE eval)."""
    dt = _validate_dt(dt)
    y = p3d.validate_state_3d(state)
    if dt == 0.0:
        return y.copy()
    return y + dt * derivatives_3d(
        y, mu=mu, r_e=r_e, j2=j2, include_j2=include_j2
    )


def rk4_step_3d(state, dt, mu=p3d.MU, r_e=EARTH_RADIUS, j2=p3d.J2_EARTH,
                include_j2=True):
    """Classical fourth-order Runge-Kutta step (non-symplectic, fixed dt, 4 ODE evals)."""
    dt = _validate_dt(dt)
    y = p3d.validate_state_3d(state)
    if dt == 0.0:
        return y.copy()
    kw = dict(mu=mu, r_e=r_e, j2=j2, include_j2=include_j2)
    k1 = derivatives_3d(y, **kw)
    k2 = derivatives_3d(y + 0.5 * dt * k1, **kw)
    k3 = derivatives_3d(y + 0.5 * dt * k2, **kw)
    k4 = derivatives_3d(y + dt * k3, **kw)
    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def velocity_verlet_step_3d_with_accel(
    state, dt, accel=None, mu=p3d.MU, r_e=EARTH_RADIUS, j2=p3d.J2_EARTH,
    include_j2=True
):
    """Second-order symplectic kick-drift-kick Velocity Verlet step in 3-D.

    Equations:
        v_half = v_n + (dt / 2) * a(r_n)
        r_next = r_n + dt * v_half
        a_next = a(r_next)
        v_next = v_half + (dt / 2) * a_next

    Returns (new_state, a_next) so multi-step loops evaluate acceleration
    only once per step after initialization.
    """
    dt = _validate_dt(dt)
    y = p3d.validate_state_3d(state)
    r_curr = y[:3]
    v_curr = y[3:]

    if accel is None:
        a_curr = p3d.total_acceleration_3d(
            r_curr, mu=mu, r_e=r_e, j2=j2, include_j2=include_j2
        )
    else:
        a_curr = np.asarray(accel, dtype=float)
        if a_curr.shape != (3,) or not np.all(np.isfinite(a_curr)):
            raise ValueError("accel must be a finite 3-vector [ax, ay, az]")

    if dt == 0.0:
        return y.copy(), a_curr

    v_half = v_curr + 0.5 * dt * a_curr
    r_next = r_curr + dt * v_half
    a_next = p3d.total_acceleration_3d(
        r_next, mu=mu, r_e=r_e, j2=j2, include_j2=include_j2
    )
    v_next = v_half + 0.5 * dt * a_next
    return np.concatenate([r_next, v_next]), a_next


def velocity_verlet_step_3d(state, dt, mu=p3d.MU, r_e=EARTH_RADIUS,
                            j2=p3d.J2_EARTH, include_j2=True):
    """Standalone 3-D kick-drift-kick Velocity Verlet step (returns state only)."""
    new_state, _ = velocity_verlet_step_3d_with_accel(
        state, dt, accel=None, mu=mu, r_e=r_e, j2=j2, include_j2=include_j2
    )
    return new_state


def simulate_fixed_3d(
    method, state0, dt, duration, mu=p3d.MU, r_e=EARTH_RADIUS,
    j2=p3d.J2_EARTH, include_j2=True, name=None
):
    """Run a fixed-step 3-D integration for euler, rk4, or velocity_verlet."""
    dt = float(dt)
    duration = float(duration)
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be a positive finite number")
    if not np.isfinite(duration) or duration <= 0.0:
        raise ValueError("duration must be a positive finite number")

    state = p3d.validate_state_3d(state0).copy()
    if float(np.linalg.norm(state[:3])) <= r_e:
        raise ValueError("initial radius must exceed Earth radius")

    n_steps = int(round(duration / dt))
    if n_steps < 1:
        raise ValueError("duration is smaller than one time step")

    times = np.empty(n_steps + 1, dtype=float)
    positions = np.empty((n_steps + 1, 3), dtype=float)
    velocities = np.empty((n_steps + 1, 3), dtype=float)

    times[0] = 0.0
    positions[0] = state[:3]
    velocities[0] = state[3:]

    kw = dict(mu=mu, r_e=r_e, j2=j2, include_j2=include_j2)
    if method == "velocity_verlet":
        accel = None
        for i in range(1, n_steps + 1):
            state, accel = velocity_verlet_step_3d_with_accel(
                state, dt, accel=accel, **kw
            )
            if not np.all(np.isfinite(state)):
                raise FloatingPointError(f"velocity_verlet: non-finite state at step {i}")
            times[i] = i * dt
            positions[i] = state[:3]
            velocities[i] = state[3:]
        nfev = n_steps + 1
        eval_kind = "accel_evals"
    elif method in ("euler", "rk4"):
        step_fn = euler_step_3d if method == "euler" else rk4_step_3d
        evals_per_step = 1 if method == "euler" else 4
        for i in range(1, n_steps + 1):
            state = step_fn(state, dt, **kw)
            if not np.all(np.isfinite(state)):
                raise FloatingPointError(f"{method}: non-finite state at step {i}")
            times[i] = i * dt
            positions[i] = state[:3]
            velocities[i] = state[3:]
        nfev = n_steps * evals_per_step
        eval_kind = "ode_rhs_evals"
    else:
        raise ValueError(f"Unknown fixed-step 3-D method: {method!r}")

    return SimulationResult3D(
        name=name or f"{method}(dt={dt:g}s)",
        method=method,
        time=times,
        positions=positions,
        velocities=velocities,
        n_steps=n_steps,
        nfev=nfev,
        eval_kind=eval_kind,
        include_j2=include_j2,
    )


def simulate_rk45_3d(
    state0, duration, rtol=1e-8, atol=None, mu=p3d.MU, r_e=EARTH_RADIUS,
    j2=p3d.J2_EARTH, include_j2=True, name=None
):
    """Run adaptive Dormand-Prince RK45 (non-symplectic) in 3-D via solve_ivp."""
    state = p3d.validate_state_3d(state0).copy()
    duration = float(duration)
    if not np.isfinite(duration) or duration <= 0.0:
        raise ValueError("duration must be a positive finite number")
    if float(np.linalg.norm(state[:3])) <= r_e:
        raise ValueError("initial radius must exceed Earth radius")

    rtol = float(rtol)
    if atol is None:
        r_scale = float(np.linalg.norm(state[:3]))
        v_scale = float(np.linalg.norm(state[3:]))
        atol = rtol * np.array(
            [r_scale, r_scale, r_scale, v_scale, v_scale, v_scale], dtype=float
        )

    def fun(_t, y):
        return derivatives_3d(y, mu=mu, r_e=r_e, j2=j2, include_j2=include_j2)

    sol = solve_ivp(
        fun,
        (0.0, duration),
        state,
        method="RK45",
        dense_output=True,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"RK45 3-D failed: {sol.message}")

    return SimulationResult3D(
        name=name or f"rk45(rtol={rtol:g})",
        method="rk45",
        time=sol.t.copy(),
        positions=sol.y[:3].T.copy(),
        velocities=sol.y[3:].T.copy(),
        n_steps=len(sol.t) - 1,
        nfev=int(sol.nfev),
        eval_kind="ode_rhs_evals",
        include_j2=include_j2,
        dense=sol.sol,
    )
