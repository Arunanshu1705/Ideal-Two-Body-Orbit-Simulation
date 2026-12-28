"""Three-dimensional numerical integrators for gravity + J2 + atmospheric drag.

Supports velocity-dependent aerodynamic drag with:
    - ``euler_step_drag``   : explicit Euler (order 1, fixed step, 1 ODE eval/step)
    - ``rk4_step_drag``     : classical RK4 (order 4, fixed step, 4 ODE evals/step)
    - ``simulate_rk45_drag``: adaptive Dormand-Prince RK45 via scipy.integrate.solve_ivp

Note on Velocity Verlet:
    Standard Velocity Verlet assumes acceleration depends only on position
    a(r) for a separable conservative Hamiltonian. Because aerodynamic drag
    depends on velocity relative to the atmosphere and dissipates mechanical
    energy, ordinary Velocity Verlet is neither valid as a position-only
    scheme nor symplectic for this system. Use ``integrators_3d`` Velocity
    Verlet for conservative J2-only baselines, and RK4 / RK45 for drag.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from orbit_sim.perturbations import drag_physics as dp
from orbit_sim.three_dimensional import physics_3d as p3d
from orbit_sim.core.config import EARTH_RADIUS


@dataclass
class SimulationResultDrag:
    """Structured output of one 3-D J2 + drag integration run."""

    name: str
    method: str
    time: np.ndarray          # shape (n_points,), s
    positions: np.ndarray     # shape (n_points, 3), m
    velocities: np.ndarray    # shape (n_points, 3), m/s
    n_steps: int
    nfev: int
    eval_kind: str            # "ode_rhs_evals"
    include_j2: bool
    include_drag: bool
    dense: object = None


def _validate_dt(dt):
    dt = float(dt)
    if not np.isfinite(dt) or dt < 0.0:
        raise ValueError("dt must be finite and non-negative")
    return dt


def derivatives_drag(
    state,
    *,
    mu=p3d.MU,
    r_e=EARTH_RADIUS,
    j2=p3d.J2_EARTH,
    include_j2=True,
    include_drag=True,
    atm_config=None,
    sat_config=None,
    omega_e=dp.OMEGA_EARTH,
    atmosphere_fn=None,
    t=0.0,
):
    """Compute dy/dt = [vx, vy, vz, ax, ay, az] for 6-D state with drag.

    ``t`` is the simulation time in seconds (used only when a time-dependent
    ``atmosphere_fn`` provider is supplied).
    """
    y = p3d.validate_state_3d(state)
    acc = dp.total_acceleration_3d_with_drag(
        y[:3],
        y[3:],
        mu=mu,
        r_e=r_e,
        j2=j2,
        include_j2=include_j2,
        include_drag=include_drag,
        atm_config=atm_config,
        sat_config=sat_config,
        omega_e=omega_e,
        atmosphere_fn=atmosphere_fn,
        t=t,
    )
    return np.concatenate([y[3:], acc])


def euler_step_drag(state, dt, t=0.0, **kw):
    """First-order explicit Euler step for gravity + J2 + drag."""
    dt = _validate_dt(dt)
    y = p3d.validate_state_3d(state)
    if dt == 0.0:
        return y.copy()
    return y + dt * derivatives_drag(y, t=t, **kw)


def rk4_step_drag(state, dt, t=0.0, **kw):
    """Classical fourth-order Runge-Kutta step for gravity + J2 + drag.

    Stage times t, t+dt/2, t+dt/2, t+dt are passed to the RHS so that
    time-dependent atmosphere providers see the correct evaluation time.
    """
    dt = _validate_dt(dt)
    y = p3d.validate_state_3d(state)
    if dt == 0.0:
        return y.copy()
    k1 = derivatives_drag(y, t=t, **kw)
    k2 = derivatives_drag(y + 0.5 * dt * k1, t=t + 0.5 * dt, **kw)
    k3 = derivatives_drag(y + 0.5 * dt * k2, t=t + 0.5 * dt, **kw)
    k4 = derivatives_drag(y + dt * k3, t=t + dt, **kw)
    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def simulate_fixed_drag(
    method,
    state0,
    dt,
    duration,
    *,
    mu=p3d.MU,
    r_e=EARTH_RADIUS,
    j2=p3d.J2_EARTH,
    include_j2=True,
    include_drag=True,
    atm_config=None,
    sat_config=None,
    omega_e=dp.OMEGA_EARTH,
    atmosphere_fn=None,
    name=None,
):
    """Run fixed-step integration ('euler' or 'rk4') for gravity + J2 + drag."""
    if method not in ("euler", "rk4"):
        raise ValueError(
            f"method must be 'euler' or 'rk4' for drag (got {method!r}); "
            "ordinary Velocity Verlet is excluded for velocity-dependent drag"
        )
    dt = float(dt)
    duration = float(duration)
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be positive and finite")
    if not np.isfinite(duration) or duration <= 0.0:
        raise ValueError("duration must be positive and finite")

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

    step_fn = euler_step_drag if method == "euler" else rk4_step_drag
    evals_per_step = 1 if method == "euler" else 4
    kw = dict(
        mu=mu,
        r_e=r_e,
        j2=j2,
        include_j2=include_j2,
        include_drag=include_drag,
        atm_config=atm_config,
        sat_config=sat_config,
        omega_e=omega_e,
        atmosphere_fn=atmosphere_fn,
    )

    for i in range(1, n_steps + 1):
        t_i = times[i - 1]
        state = step_fn(state, dt, t=t_i, **kw)
        if not np.all(np.isfinite(state)):
            raise FloatingPointError(f"{method}: non-finite state at step {i}")
        times[i] = i * dt
        positions[i] = state[:3]
        velocities[i] = state[3:]

    return SimulationResultDrag(
        name=name or f"{method}(dt={dt:g}s)",
        method=method,
        time=times,
        positions=positions,
        velocities=velocities,
        n_steps=n_steps,
        nfev=n_steps * evals_per_step,
        eval_kind="ode_rhs_evals",
        include_j2=include_j2,
        include_drag=include_drag,
    )


def simulate_rk45_drag(
    state0,
    duration,
    rtol=1e-8,
    atol=None,
    *,
    mu=p3d.MU,
    r_e=EARTH_RADIUS,
    j2=p3d.J2_EARTH,
    include_j2=True,
    include_drag=True,
    atm_config=None,
    sat_config=None,
    omega_e=dp.OMEGA_EARTH,
    atmosphere_fn=None,
    name=None,
):
    """Run adaptive Dormand-Prince RK45 for gravity + J2 + drag."""
    state = p3d.validate_state_3d(state0).copy()
    duration = float(duration)
    if not np.isfinite(duration) or duration <= 0.0:
        raise ValueError("duration must be positive and finite")
    if float(np.linalg.norm(state[:3])) <= r_e:
        raise ValueError("initial radius must exceed Earth radius")

    rtol = float(rtol)
    if atol is None:
        r_scale = float(np.linalg.norm(state[:3]))
        v_scale = float(np.linalg.norm(state[3:]))
        atol = rtol * np.array(
            [r_scale, r_scale, r_scale, v_scale, v_scale, v_scale], dtype=float
        )

    def fun(t, y):
        return derivatives_drag(
            y,
            mu=mu,
            r_e=r_e,
            j2=j2,
            include_j2=include_j2,
            include_drag=include_drag,
            atm_config=atm_config,
            sat_config=sat_config,
            omega_e=omega_e,
            atmosphere_fn=atmosphere_fn,
            t=t,
        )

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
        raise RuntimeError(f"RK45 drag failed: {sol.message}")

    return SimulationResultDrag(
        name=name or f"rk45(rtol={rtol:g})",
        method="rk45",
        time=sol.t.copy(),
        positions=sol.y[:3].T.copy(),
        velocities=sol.y[3:].T.copy(),
        n_steps=len(sol.t) - 1,
        nfev=int(sol.nfev),
        eval_kind="ode_rhs_evals",
        include_j2=include_j2,
        include_drag=include_drag,
        dense=sol.sol,
    )
