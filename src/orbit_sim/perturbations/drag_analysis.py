"""Energy, angular momentum, and osculating orbital decay diagnostics for Stage 5.

Note:
    Extracted orbital elements (a, e, i, RAAN, arg_perigee, perigee/apogee
    altitudes, period) are *instantaneous osculating* Keplerian elements at each
    sampled timestamp, not orbit-averaged or mean elements.
"""

import math

import numpy as np
from orbit_sim.atmospheres import atmosphere as atm_mod
from orbit_sim.perturbations import drag_physics as dp
from orbit_sim.three_dimensional import orbits_3d as o3d
from orbit_sim.three_dimensional import physics_3d as p3d
from orbit_sim.core.config import EARTH_RADIUS


def analyze_drag_trajectory(
    result,
    *,
    atm_config=None,
    sat_config=None,
    mu=p3d.MU,
    r_e=EARTH_RADIUS,
    j2=p3d.J2_EARTH,
    omega_e=dp.OMEGA_EARTH,
    atmosphere_fn=None,
    max_samples=1501,
):
    """Compute energy, power-work balance, angular momentum, and osculating elements."""
    n_pts = len(result.time)
    if n_pts > max_samples:
        idx = np.unique(np.linspace(0, n_pts - 1, max_samples, dtype=int))
    else:
        idx = np.arange(n_pts)

    t = result.time[idx]
    pos = result.positions[idx]
    vel = result.velocities[idx]
    m = len(t)

    # Specific mechanical energy (Newtonian + J2 if enabled)
    eps = p3d.specific_energy_3d(
        pos, vel, mu=mu, r_e=r_e, j2=j2, include_j2=result.include_j2
    )
    delta_eps = eps - eps[0]
    rel_delta_eps = delta_eps / abs(eps[0])

    # Angular momentum vector h = r x v
    h_vec = p3d.angular_momentum_3d(pos, vel)
    h_z = h_vec[:, 2]
    h_mag = np.linalg.norm(h_vec, axis=1)

    # Instantaneous altitude & drag acceleration/power v_sat . a_drag
    alt_m = np.linalg.norm(pos, axis=1) - r_e
    a_drag_arr = np.zeros((m, 3), dtype=float)
    drag_power = np.zeros(m, dtype=float)
    rho_series = np.full(m, np.nan)
    if result.include_drag:
        for k in range(m):
            if atmosphere_fn is not None:
                rho_series[k] = float(atmosphere_fn(float(t[k]), pos[k]))
            elif atm_config is not None:
                rho_series[k] = atm_mod.atmospheric_density(
                    float(alt_m[k]), config=atm_config)
            ad = dp.drag_acceleration_3d(
                pos[k], vel[k],
                atm_config=atm_config, sat_config=sat_config,
                r_e=r_e, omega_e=omega_e,
                atmosphere_fn=atmosphere_fn, t=float(t[k]),
            )
            a_drag_arr[k] = ad
            drag_power[k] = float(np.dot(vel[k], ad))
    drag_mag = np.linalg.norm(a_drag_arr, axis=1)

    # Integrated drag work vs actual mechanical energy change
    integrated_drag_work = float(np.trapezoid(drag_power, t)) if hasattr(np, "trapezoid") else float(np.trapz(drag_power, t))

    # Instantaneous osculating classical orbital elements
    a_arr = np.empty(m, dtype=float)
    e_arr = np.empty(m, dtype=float)
    i_arr = np.empty(m, dtype=float)
    raan_arr = np.empty(m, dtype=float)
    argp_arr = np.empty(m, dtype=float)
    period_arr = np.empty(m, dtype=float)

    for k in range(m):
        el = o3d.cartesian_to_classical_elements(
            np.concatenate([pos[k], vel[k]]), mu=mu
        )
        a_arr[k] = el.a
        e_arr[k] = el.e
        i_arr[k] = el.i
        raan_arr[k] = el.raan
        argp_arr[k] = el.arg_perigee
        period_arr[k] = 2.0 * math.pi * math.sqrt((el.a ** 3) / mu)

    perigee_alt_m = a_arr * (1.0 - e_arr) - r_e
    apogee_alt_m = a_arr * (1.0 + e_arr) - r_e

    return {
        "time_s": t,
        "altitude_m": alt_m,
        "epsilon_J_per_kg": eps,
        "delta_epsilon_J_per_kg": delta_eps,
        "rel_energy_change": rel_delta_eps,
        "drag_power_W_per_kg": drag_power,
        "integrated_drag_work_J_per_kg": integrated_drag_work,
        "final_energy_change_J_per_kg": float(delta_eps[-1]),
        "drag_accel_mps2": a_drag_arr,
        "drag_accel_mag_mps2": drag_mag,
        "rho_kg_m3": rho_series,
        "h_vec": h_vec,
        "h_z": h_z,
        "h_mag": h_mag,
        "a_m": a_arr,
        "e": e_arr,
        "i_rad": i_arr,
        "raan_rad": raan_arr,
        "argp_rad": argp_arr,
        "perigee_alt_m": perigee_alt_m,
        "apogee_alt_m": apogee_alt_m,
        "period_s": period_arr,
        "summary": {
            "initial_alt_m": float(alt_m[0]),
            "final_alt_m": float(alt_m[-1]),
            "delta_a_m": float(a_arr[-1] - a_arr[0]),
            "delta_e": float(e_arr[-1] - e_arr[0]),
            "delta_i_deg": float(math.degrees(i_arr[-1] - i_arr[0])),
            "delta_perigee_alt_m": float(perigee_alt_m[-1] - perigee_alt_m[0]),
            "delta_apogee_alt_m": float(apogee_alt_m[-1] - apogee_alt_m[0]),
            "final_energy_change_J_per_kg": float(delta_eps[-1]),
            "integrated_drag_work_J_per_kg": integrated_drag_work,
            "rel_h_mag_change": float((h_mag[-1] - h_mag[0]) / h_mag[0]),
            "abs_hz_change": float(h_z[-1] - h_z[0]),
            "rel_hz_change": (
                float((h_z[-1] - h_z[0]) / h_z[0])
                if abs(h_z[0]) > 1e-12
                else float("nan")
            ),
            "max_drag_accel_mps2": float(np.max(drag_mag)),
        },
    }
