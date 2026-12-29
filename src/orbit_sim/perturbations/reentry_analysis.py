"""Orbital-lifetime analysis for event-based re-entry propagations.

Builds time series (osculating elements, energy, drag work proxy, density,
drag acceleration) from a ReentryResult and summarizes the decay.

Conventions
-----------
- Osculating elements come from ``cartesian_to_classical_elements`` and are
  instantaneous Keplerian elements under the full perturbing acceleration —
  they are NOT secular elements. Secular decay is seen in their trends.
- Integrated drag work is the time integral of drag power per unit mass,
  a_D . v_rel  (negative), evaluated on the sampled trajectory.
- Revolutions completed counts unwraps of argument of latitude
  (arg_perigee + true_anomaly) through 2*pi.
"""

from dataclasses import dataclass

import numpy as np

from orbit_sim.core.config import EARTH_RADIUS
from orbit_sim.integrators import reentry_integrator as ri
from orbit_sim.perturbations import drag_physics as dp
from orbit_sim.three_dimensional import orbits_3d, physics_3d as p3d


@dataclass
class ReentryAnalysis:
    time_s: np.ndarray
    altitude_m: np.ndarray      # geocentric (spherical) altitude
    a_m: np.ndarray
    e: np.ndarray
    i_rad: np.ndarray
    perigee_alt_m: np.ndarray
    apogee_alt_m: np.ndarray
    epsilon_J_per_kg: np.ndarray
    h_mag: np.ndarray
    drag_accel_mag_mps2: np.ndarray
    rho_kg_m3: np.ndarray
    drag_power_W_per_kg: np.ndarray
    drag_work_J_per_kg: np.ndarray   # cumulative integral of drag power
    revs_completed: float
    summary: dict


def _sample_states(result, n_max=2001):
    """Return (t, Y) arrays covering [0, t_end] where t_end = event or t_max."""
    if result.sol is not None and result.sol.sol is not None:
        t_end = result.t_event if np.isfinite(result.t_event) else \
            float(result.sol.t[-1])
        ts = np.linspace(0.0, t_end, min(n_max, max(50, int(t_end / 500.0) + 1)))
        Y = result.sol.sol(ts)
        return ts, Y.T if Y.shape[0] == 6 else Y
    # RK4 path: use recorded trajectory.
    if len(result.traj_t) > 1:
        return result.traj_t, result.traj_y
    raise ValueError("result carries no trajectory or dense output")


def analyze_reentry(result, *, epoch=ri.DEFAULT_EPOCH, mu=p3d.MU,
                    sat_config=None, atmosphere_fn=None, atm_config=None,
                    h_reentry_m=ri.DEFAULT_REENTRY_ALT_M):
    """Analyze a ReentryResult; returns ReentryAnalysis."""
    t, Y = _sample_states(result)
    n = len(t)
    pos = Y[:, :3]
    vel = Y[:, 3:]
    alt = np.linalg.norm(pos, axis=1) - EARTH_RADIUS

    a = np.full(n, np.nan); e = np.full(n, np.nan)
    inc = np.full(n, np.nan); rp = np.full(n, np.nan); ra = np.full(n, np.nan)
    eps = np.full(n, np.nan); hmag = np.full(n, np.nan)

    for k in range(n):
        el = orbits_3d.cartesian_to_classical_elements(
            np.concatenate([pos[k], vel[k]]), mu=mu)
        a[k] = el.a; e[k] = el.e; inc[k] = el.i
        rp[k] = el.a * (1.0 - el.e) - EARTH_RADIUS
        ra[k] = el.a * (1.0 + el.e) - EARTH_RADIUS
        eps[k] = p3d.specific_energy_3d(pos[k], vel[k], mu=mu)
        hmag[k] = np.linalg.norm(p3d.angular_momentum_3d(pos[k], vel[k]))

    # Count revolutions via unwrapped argument of latitude.
    u_arr = np.array([
        orbits_3d.cartesian_to_classical_elements(
            np.concatenate([pos[k], vel[k]]), mu=mu).arg_perigee
        + orbits_3d.cartesian_to_classical_elements(
            np.concatenate([pos[k], vel[k]]), mu=mu).true_anomaly
        for k in range(n)])
    revs = float((np.unwrap(u_arr)[-1] - np.unwrap(u_arr)[0]) / (2 * np.pi))

    # Drag power and cumulative work.
    drag_acc = np.full(n, np.nan)
    power = np.zeros(n)
    rho = np.full(n, np.nan)
    if include_drag_possible(sat_config, atmosphere_fn, atm_config):
        for k in range(n):
            tk = float(t[k])
            r_k, v_k = pos[k], vel[k]
            try:
                if atmosphere_fn is not None:
                    rho[k] = atmosphere_fn(tk, r_k)
                elif atm_config is not None:
                    from orbit_sim.atmospheres import atmosphere as _atm
                    rho[k] = _atm.atmospheric_density(
                        alt[k], config=atm_config)
                a_d = dp.drag_acceleration_3d(
                    r_k, v_k, atm_config=atm_config, sat_config=sat_config,
                    atmosphere_fn=atmosphere_fn, t=tk)
                drag_acc[k] = np.linalg.norm(a_d)
                v_rel = dp.relative_velocity_3d(r_k, v_k)
                power[k] = float(np.dot(a_d, v_rel))
            except Exception:
                pass
    work = np.concatenate([[0.0], np.cumsum(
        0.5 * (power[1:] + power[:-1]) * np.diff(t))]) if n > 1 else np.zeros(n)

    el0 = orbits_3d.cartesian_to_classical_elements(Y[0], mu=mu)
    el1 = orbits_3d.cartesian_to_classical_elements(Y[-1], mu=mu)
    period0 = 2 * np.pi * np.sqrt(el0.a ** 3 / mu)

    summary = {
        "status": result.status,
        "message": result.message,
        "t_event_s": result.t_event if np.isfinite(result.t_event) else float("nan"),
        "t_end_s": float(t[-1]),
        "initial_alt_m": float(alt[0]),
        "initial_perigee_alt_m": float(rp[0]),
        "initial_apogee_alt_m": float(ra[0]),
        "initial_a_m": float(a[0]),
        "initial_e": float(e[0]),
        "initial_i_deg": float(np.degrees(inc[0])),
        "initial_period_s": float(period0),
        "final_a_m": float(a[-1]),
        "final_e": float(e[-1]),
        "final_i_deg": float(np.degrees(inc[-1])),
        "final_perigee_alt_m": float(rp[-1]),
        "final_apogee_alt_m": float(ra[-1]),
        "total_time_s": float(t[-1]),
        "energy_change_J_per_kg": float(eps[-1] - eps[0]),
        "h_change_m2_per_s": float(hmag[-1] - hmag[0]),
        "rel_h_change": float((hmag[-1] - hmag[0]) / hmag[0])
        if hmag[0] != 0 else float("nan"),
        "max_alt_m": float(np.nanmax(alt)),
        "min_alt_m": float(np.nanmin(alt)),
        "revs_completed": revs,
        "integrated_drag_work_J_per_kg": float(work[-1]),
        "nfev": result.nfev,
        "runtime_s": result.runtime_s,
        "method": result.method,
        "h_reentry_m": float(h_reentry_m),
        "ballistic_coefficient_kg_m2": (
            ri.ballistic_coefficient(sat_config) if sat_config else float("nan")),
    }
    return ReentryAnalysis(
        time_s=t, altitude_m=alt, a_m=a, e=e, i_rad=inc,
        perigee_alt_m=rp, apogee_alt_m=ra, epsilon_J_per_kg=eps,
        h_mag=hmag, drag_accel_mag_mps2=drag_acc, rho_kg_m3=rho,
        drag_power_W_per_kg=power, drag_work_J_per_kg=work,
        revs_completed=revs, summary=summary)


def include_drag_possible(sat_config, atmosphere_fn, atm_config):
    return (sat_config is not None or atmosphere_fn is not None
            or atm_config is not None)
