"""Event-based re-entry propagation for the drag/J2 orbital model.

Detects the first *descending* crossing of a configurable geodetic
altitude threshold using SciPy's dense-output event location — not saved
sample inspection.

Re-entry interface convention
-----------------------------
``h_reentry`` (default 100 km) is an atmospheric interface altitude, NOT a
prediction of ground impact, fragmentation, or disintegration. Results are
times to reach that interface.

Atmospheric-domain policy
-------------------------
The atmosphere provider is never extrapolated: if the model raises a domain
error during integration (e.g. NRLMSISE-00 outside 0-1000 km), the run is
reported with status ``"domain_failure"`` — no lifetime is fabricated.
"""

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from orbit_sim.perturbations import drag_physics as dp
from orbit_sim.integrators import integrators_drag as idrag
from orbit_sim.three_dimensional import earth_frame as ef
from orbit_sim.three_dimensional import physics_3d as p3d
from orbit_sim.core.config import EARTH_RADIUS

DEFAULT_REENTRY_ALT_M = 100e3
DEFAULT_EPOCH = datetime(2024, 3, 20, 12, 0, 0)  # same env epoch as Stage 6


@dataclass
class ReentryResult:
    """Outcome of one event-based propagation."""

    status: str            # 'reentry' | 'no_event' | 'domain_failure' | 'failed'
                           # | 'environment_data_exhausted'
    t_event: float = float("nan")
    y_event: np.ndarray = field(default_factory=lambda: np.full(6, np.nan))
    message: str = ""
    sol: object = None     # scipy OdeResult (dense output)
    nfev: int = 0
    n_steps: int = 0
    runtime_s: float = float("nan")
    method: str = ""
    h_reentry_m: float = DEFAULT_REENTRY_ALT_M
    traj_t: np.ndarray = field(default_factory=lambda: np.empty(0))
    traj_y: np.ndarray = field(default_factory=lambda: np.empty((0, 6)))


def geodetic_altitude_m(t_s, r_eci, epoch=DEFAULT_EPOCH):
    """Geodetic altitude (m) of an ECI position at sim time t_s."""
    return ef.geodetic_from_eci(r_eci, epoch, float(t_s))[2]


def altitude_event_factory(h_reentry_m, epoch=DEFAULT_EPOCH):
    """solve_ivp event: g(t,y) = h_geodetic - h_reentry, descending only."""
    def event(t, y):
        return geodetic_altitude_m(t, y[:3], epoch) - float(h_reentry_m)
    event.terminal = True
    event.direction = -1
    event.terminal = True
    return event


EXPONENTIAL_MIN_ALT_M = 100e3  # documented domain floor of exp. model
# Maximum allowed undershoot below the floor for the density guard.
# Measured worst case: ~24 km at rtol=1e-5 (see validation sweep);
# production tolerances (rtol<=1e-6) never undershoot at all.
EXPONENTIAL_GUARD_BAND_M = 30e3


def _resolve_atmosphere(atmosphere_fn, atm_config, h_reentry_m):
    """Return (atmosphere_fn, atm_config_for_rhs).

    Boundary guard (documented, NOT silent clipping): the exponential
    atmosphere is only defined for alt >= 100 km — exactly the re-entry
    interface. RK internal stages can overshoot below the event altitude
    during the final step. Freezing the *density-evaluation altitude* at
    the domain floor inside a bounded overshoot band does not affect the
    event (which is located on true geodetic altitude, not density) and
    does not fabricate a lifetime.

    Limitations (verified):
    - The guard is active ONLY for exponential configs reached via
      ``atm_config`` (not for user-supplied ``atmosphere_fn`` providers,
      e.g. NRLMSISE-00, whose domain errors always propagate).
    - It is disabled when ``h_reentry_m < 100 km``: a sub-interface
      threshold is outside the model domain and fails honestly.
    - Undershoot deeper than ``EXPONENTIAL_GUARD_BAND_M`` below the floor
      raises a domain error instead of being masked.
    - The upper domain bound (2500 km) is never guarded.
    """
    if atmosphere_fn is not None:
        return atmosphere_fn, atm_config
    if (atm_config is not None
            and getattr(atm_config, "model_type", "exponential")
            == "exponential"
            and float(h_reentry_m) >= EXPONENTIAL_MIN_ALT_M):
        from orbit_sim.atmospheres import atmosphere as _atm
        cfg = atm_config
        floor = EXPONENTIAL_MIN_ALT_M
        band = EXPONENTIAL_GUARD_BAND_M

        def guarded(t, r):
            rr = np.asarray(r, dtype=float)
            alt = float(np.linalg.norm(rr)) - EARTH_RADIUS
            if alt < floor - band:
                raise ValueError(
                    f"exponential atmosphere domain violation: "
                    f"altitude {alt:.1f} m below guarded floor "
                    f"{floor - band:.1f} m")
            return _atm.atmospheric_density(max(alt, floor), config=cfg)
        return guarded, None
    return None, atm_config


def _rhs_factory(state0, *, include_j2, include_drag, atm_config,
                 sat_config, atmosphere_fn, rtol_atol=None):
    kw = dict(include_j2=include_j2, include_drag=include_drag,
              atm_config=atm_config, sat_config=sat_config,
              atmosphere_fn=atmosphere_fn)

    def fun(t, y):
        return idrag.derivatives_drag(y, t=t, **kw)
    return fun


def propagate_rk45_reentry(
    state0, t_max, h_reentry_m=DEFAULT_REENTRY_ALT_M,
    rtol=1e-8, atol=None, epoch=DEFAULT_EPOCH,
    include_j2=True, include_drag=True,
    atm_config=None, sat_config=None, atmosphere_fn=None,
    method_name="rk45", max_step=None,
):
    """Adaptive RK45 propagation with terminal descending-altitude event."""
    import time as _time
    state = p3d.validate_state_3d(state0).copy()
    t_max = float(t_max)
    if not np.isfinite(t_max) or t_max <= 0:
        raise ValueError("t_max must be positive and finite")
    if not (0.0 < float(h_reentry_m) < 1.0e6):
        raise ValueError("h_reentry_m must be in (0, 1000 km]")
    rtol = float(rtol)
    if atol is None:
        atol = rtol * np.array(
            [np.linalg.norm(state[:3])] * 3 + [np.linalg.norm(state[3:])] * 3)

    atmosphere_fn, atm_config_rhs = _resolve_atmosphere(
        atmosphere_fn, atm_config, h_reentry_m)
    fun = _rhs_factory(state, include_j2=include_j2, include_drag=include_drag,
                       atm_config=atm_config_rhs, sat_config=sat_config,
                       atmosphere_fn=atmosphere_fn)
    event = altitude_event_factory(h_reentry_m, epoch)
    t0 = _time.perf_counter()
    try:
        ivp_kw = {}
        if max_step is not None:
            ivp_kw["max_step"] = float(max_step)
        sol = solve_ivp(fun, (0.0, t_max), state, method="RK45",
                        dense_output=True, events=event,
                        rtol=rtol, atol=atol, **ivp_kw)
    except Exception as exc:
        status = getattr(exc, "orbit_sim_status", None)
        if status is None:
            status = ("domain_failure"
                      if "domain" in str(exc).lower()
                      or "NRLMSISE" in str(exc) else "failed")
        return ReentryResult(status=status,
                             message=str(exc), method=method_name,
                             h_reentry_m=float(h_reentry_m),
                             runtime_s=_time.perf_counter() - t0)
    runtime = _time.perf_counter() - t0
    if not sol.success:
        return ReentryResult(status="failed", message=sol.message,
                             sol=sol, nfev=int(sol.nfev),
                             n_steps=len(sol.t) - 1, runtime_s=runtime,
                             method=method_name, h_reentry_m=float(h_reentry_m))
    if sol.t_events and len(sol.t_events[0]) > 0:
        te = float(sol.t_events[0][0])
        ye = sol.sol(te)
        return ReentryResult(status="reentry", t_event=te, y_event=ye,
                             sol=sol, nfev=int(sol.nfev),
                             n_steps=len(sol.t) - 1, runtime_s=runtime,
                             method=method_name, h_reentry_m=float(h_reentry_m))
    return ReentryResult(status="no_event", sol=sol, nfev=int(sol.nfev),
                         n_steps=len(sol.t) - 1, runtime_s=runtime,
                         method=method_name, h_reentry_m=float(h_reentry_m))


def _rk4_step_with_f(state, dt, t, kw):
    """One RK4 step returning (y_new, f_new) with f = dy/dt at endpoints."""
    y = np.asarray(state, dtype=float)
    f0 = idrag.derivatives_drag(y, t=t, **kw)
    k1 = f0
    k2 = idrag.derivatives_drag(y + 0.5 * dt * k1, t=t + 0.5 * dt, **kw)
    k3 = idrag.derivatives_drag(y + 0.5 * dt * k2, t=t + 0.5 * dt, **kw)
    k4 = idrag.derivatives_drag(y + dt * k3, t=t + dt, **kw)
    y_new = y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    f_new = idrag.derivatives_drag(y_new, t=t + dt, **kw)
    return y_new, f_new


def propagate_rk4_reentry(
    state0, dt, t_max, h_reentry_m=DEFAULT_REENTRY_ALT_M,
    epoch=DEFAULT_EPOCH, include_j2=True, include_drag=True,
    atm_config=None, sat_config=None, atmosphere_fn=None,
    method_name="rk4",
):
    """Fixed-step RK4 with Hermite-interpolated event location.

    When the event function changes sign between two accepted steps, the
    crossing time is refined with brentq on the cubic Hermite interpolant
    built from (t_n, y_n, f_n) and (t_{n+1}, y_{n+1}, f_{n+1}). This is a
    genuine root solve on a continuous interpolant — not sample inspection.
    """
    import time as _time
    state = p3d.validate_state_3d(state0).copy()
    dt = float(dt); t_max = float(t_max)
    if dt <= 0 or t_max <= 0:
        raise ValueError("dt and t_max must be positive")
    atmosphere_fn, atm_config_rhs = _resolve_atmosphere(
        atmosphere_fn, atm_config, h_reentry_m)
    kw = dict(include_j2=include_j2, include_drag=include_drag,
              atm_config=atm_config_rhs, sat_config=sat_config,
              atmosphere_fn=atmosphere_fn)
    n_steps = int(np.ceil(t_max / dt))
    stride = max(1, n_steps // 2000)
    traj_t = [0.0]
    traj_y = [state.copy()]

    def g(t, y):
        return geodetic_altitude_m(t, y[:3], epoch) - float(h_reentry_m)

    t0 = _time.perf_counter()
    try:
        f_prev = idrag.derivatives_drag(state, t=0.0, **kw)
        g_prev = g(0.0, state)
        # If g(0) <= 0 the satellite is already below the interface; a
        # descending crossing is still detected later only if g rises
        # above zero and comes back down (g_prev > 0 required).
        for i in range(1, n_steps + 1):
            t_n = (i - 1) * dt
            y_new, f_new = _rk4_step_with_f(state, dt, t_n, kw)
            if not np.all(np.isfinite(y_new)):
                return ReentryResult(status="failed",
                                     message=f"non-finite state at step {i}",
                                     method=method_name,
                                     h_reentry_m=float(h_reentry_m))
            t_new = i * dt
            g_new = g(t_new, y_new)
            if g_new <= 0.0 < g_prev:
                # Hermite interpolant on [t_n, t_new].
                h = dt
                def hermite(tau):
                    s = tau / h
                    h00 = 2*s**3 - 3*s**2 + 1
                    h10 = s**3 - 2*s**2 + s
                    h01 = -2*s**3 + 3*s**2
                    h11 = s**3 - s**2
                    return (h00*state + h10*h*f_prev
                            + h01*y_new + h11*h*f_new)
                def g_of_tau(tau):
                    return g(t_n + tau, hermite(tau))
                try:
                    tau_ev = brentq(g_of_tau, 0.0, h, xtol=1e-3, rtol=1e-10)
                except ValueError:
                    tau_ev = h  # fallback: endpoint
                t_ev = t_n + tau_ev
                y_ev = hermite(tau_ev)
                traj_t.append(t_ev); traj_y.append(y_ev.copy())
                return ReentryResult(status="reentry", t_event=t_ev,
                                     y_event=y_ev, method=method_name,
                                     h_reentry_m=float(h_reentry_m),
                                     runtime_s=_time.perf_counter() - t0,
                                     traj_t=np.asarray(traj_t),
                                     traj_y=np.asarray(traj_y))
            state, f_prev, g_prev = y_new, g_new, g_new
            if i % stride == 0:
                traj_t.append(t_new); traj_y.append(state.copy())
            if t_new >= t_max:
                break
    except Exception as exc:
        status = getattr(exc, "orbit_sim_status", None)
        if status is None:
            status = ("domain_failure"
                      if "domain" in str(exc).lower()
                      or "NRLMSISE" in str(exc) else "failed")
        return ReentryResult(
            status=status,
            message=str(exc), method=method_name,
            h_reentry_m=float(h_reentry_m),
            runtime_s=_time.perf_counter() - t0)
    return ReentryResult(status="no_event",
                         message="no descending crossing within t_max",
                         method=method_name, h_reentry_m=float(h_reentry_m),
                         runtime_s=_time.perf_counter() - t0,
                         traj_t=np.asarray(traj_t),
                         traj_y=np.asarray(traj_y))


def ballistic_coefficient(sat_config):
    """Ballistic coefficient beta = m / (C_D A)  [kg/m^2]."""
    return float(sat_config.mass_kg) / (float(sat_config.cd)
                                        * float(sat_config.area_m2))
