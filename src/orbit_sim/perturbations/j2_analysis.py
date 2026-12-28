"""Analytical J2 secular precession predictions and 3-D conservation analysis."""

import math

import numpy as np
from orbit_sim.three_dimensional import orbits_3d as o3d
from orbit_sim.three_dimensional import physics_3d as p3d
from orbit_sim.core.config import EARTH_RADIUS

RAD_S_TO_DEG_DAY = (180.0 / math.pi) * 86400.0


def analytical_j2_precession_rates(
    a, e, i, mu=p3d.MU, r_e=EARTH_RADIUS, j2=p3d.J2_EARTH
):
    """First-order secular J2 precession rates for RAAN (Omega) and arg of perigee (omega).

    Equations:
        n         = sqrt(mu / a^3)
        p         = a * (1 - e^2)
        Omega_dot = -(3/2) * n * J2 * (R_E / p)^2 * cos(i)
        omega_dot =  (3/4) * n * J2 * (R_E / p)^2 * (5 * cos^2(i) - 1)

    Returns a dict with rates in both rad/s and deg/day.
    """
    a = float(a)
    e = float(e)
    i = float(i)
    n = math.sqrt(mu / (a ** 3))
    p = a * (1.0 - e ** 2)
    factor = 1.5 * n * float(j2) * ((r_e / p) ** 2)

    cos_i = math.cos(i)
    raan_dot_rad_s = -factor * cos_i
    argp_dot_rad_s = 0.5 * factor * (5.0 * (cos_i ** 2) - 1.0)

    return {
        "mean_motion_rad_s": n,
        "semilatus_rectum_m": p,
        "raan_dot_rad_s": raan_dot_rad_s,
        "raan_dot_deg_day": raan_dot_rad_s * RAD_S_TO_DEG_DAY,
        "argp_dot_rad_s": argp_dot_rad_s,
        "argp_dot_deg_day": argp_dot_rad_s * RAD_S_TO_DEG_DAY,
    }


def extract_element_history(result, max_samples=2001, mu=p3d.MU):
    """Extract osculating orbital element time series from a SimulationResult3D.

    Downsamples uniformly to at most ``max_samples`` points for efficiency while
    preserving >= ~20-40 samples per orbit for accurate unwrapping.
    """
    n_pts = len(result.time)
    if n_pts > max_samples:
        idx = np.unique(np.linspace(0, n_pts - 1, max_samples, dtype=int))
    else:
        idx = np.arange(n_pts)

    t = result.time[idx]
    pos = result.positions[idx]
    vel = result.velocities[idx]

    m = len(t)
    a_arr = np.empty(m, dtype=float)
    e_arr = np.empty(m, dtype=float)
    i_arr = np.empty(m, dtype=float)
    raan_arr = np.empty(m, dtype=float)
    argp_arr = np.empty(m, dtype=float)

    for k in range(m):
        state = np.concatenate([pos[k], vel[k]])
        el = o3d.cartesian_to_classical_elements(state, mu=mu)
        a_arr[k] = el.a
        e_arr[k] = el.e
        i_arr[k] = el.i
        raan_arr[k] = el.raan
        argp_arr[k] = el.arg_perigee

    raan_unwrapped = (
        np.unwrap(raan_arr) if np.all(np.isfinite(raan_arr)) else raan_arr.copy()
    )
    argp_unwrapped = (
        np.unwrap(argp_arr) if np.all(np.isfinite(argp_arr)) else argp_arr.copy()
    )

    return {
        "time_s": t,
        "a_m": a_arr,
        "e": e_arr,
        "i_rad": i_arr,
        "raan_rad": raan_arr,
        "raan_unwrapped_rad": raan_unwrapped,
        "argp_rad": argp_arr,
        "argp_unwrapped_rad": argp_unwrapped,
    }


def fit_secular_rate(times_s, unwrapped_angles_rad):
    """Fit a linear secular trend (slope in rad/s) to unwrapped angles.

    Linear regression separates the secular drift from zero-mean short-period
    J2 oscillations. Limitation: over short arcs or non-integer orbit counts,
    incomplete oscillation cycles can introduce minor residual slope bias.
    """
    t = np.asarray(times_s, dtype=float)
    y = np.asarray(unwrapped_angles_rad, dtype=float)
    if not np.all(np.isfinite(y)):
        return float("nan"), float("nan")
    slope_rad_s, intercept_rad = np.polyfit(t, y, 1)
    return float(slope_rad_s), float(intercept_rad)


def compare_precession_rates(
    result, a0, e0, i0, mu=p3d.MU, r_e=EARTH_RADIUS, j2=p3d.J2_EARTH,
    max_samples=2001
):
    """Compare numerical RAAN & arg-of-perigee secular rates against analytical J2."""
    hist = extract_element_history(result, max_samples=max_samples, mu=mu)
    pred = analytical_j2_precession_rates(
        a0, e0, i0, mu=mu, r_e=r_e, j2=j2 if result.include_j2 else 0.0
    )

    raan_num_rad_s, _ = fit_secular_rate(hist["time_s"], hist["raan_unwrapped_rad"])
    argp_num_rad_s, _ = fit_secular_rate(hist["time_s"], hist["argp_unwrapped_rad"])

    raan_num_deg_day = raan_num_rad_s * RAD_S_TO_DEG_DAY
    argp_num_deg_day = argp_num_rad_s * RAD_S_TO_DEG_DAY

    raan_abs_err = raan_num_deg_day - pred["raan_dot_deg_day"]
    argp_abs_err = argp_num_deg_day - pred["argp_dot_deg_day"]

    # Guard relative error near zero analytical rate (e.g. polar RAAN or critical inc)
    raan_rel_err = (
        abs(raan_abs_err) / abs(pred["raan_dot_deg_day"])
        if abs(pred["raan_dot_deg_day"]) > 1e-6 and np.isfinite(raan_num_deg_day)
        else float("nan")
    )
    argp_rel_err = (
        abs(argp_abs_err) / abs(pred["argp_dot_deg_day"])
        if abs(pred["argp_dot_deg_day"]) > 1e-6 and np.isfinite(argp_num_deg_day)
        else float("nan")
    )

    return {
        "history": hist,
        "raan_pred_rad_s": pred["raan_dot_rad_s"],
        "raan_pred_deg_day": pred["raan_dot_deg_day"],
        "raan_num_rad_s": raan_num_rad_s,
        "raan_num_deg_day": raan_num_deg_day,
        "raan_abs_err_deg_day": raan_abs_err,
        "raan_rel_err": raan_rel_err,
        "argp_pred_rad_s": pred["argp_dot_rad_s"],
        "argp_pred_deg_day": pred["argp_dot_deg_day"],
        "argp_num_rad_s": argp_num_rad_s,
        "argp_num_deg_day": argp_num_deg_day,
        "argp_abs_err_deg_day": argp_abs_err,
        "argp_rel_err": argp_rel_err,
    }


def analyze_conservation_3d(
    result, mu=p3d.MU, r_e=EARTH_RADIUS, j2=p3d.J2_EARTH
):
    """Evaluate total mechanical energy (with J2 potential) and h_z conservation."""
    eps = p3d.specific_energy_3d(
        result.positions,
        result.velocities,
        mu=mu,
        r_e=r_e,
        j2=j2,
        include_j2=result.include_j2,
    )
    h_vec = p3d.angular_momentum_3d(result.positions, result.velocities)
    h_z = h_vec[:, 2]
    h_mag = np.linalg.norm(h_vec, axis=1)

    rel_e = np.abs(eps - eps[0]) / abs(eps[0])
    abs_hz = np.abs(h_z - h_z[0])
    rel_hz = (
        abs_hz / abs(h_z[0])
        if abs(h_z[0]) > 1e-12
        else abs_hz
    )
    rel_hmag = np.abs(h_mag - h_mag[0]) / abs(h_mag[0])

    def _rms(arr):
        return float(np.sqrt(np.mean(np.asarray(arr, dtype=float) ** 2)))

    return {
        "epsilon": eps,
        "h_vec": h_vec,
        "h_z": h_z,
        "h_mag": h_mag,
        "max_rel_energy_error": float(np.max(rel_e)),
        "rms_rel_energy_error": _rms(rel_e),
        "final_rel_energy_error": float(rel_e[-1]),
        "max_abs_hz_error": float(np.max(abs_hz)),
        "rms_abs_hz_error": _rms(abs_hz),
        "max_rel_hz_error": float(np.max(rel_hz)),
        "rms_rel_hz_error": _rms(rel_hz),
        "final_rel_hz_error": float(rel_hz[-1]),
        "max_rel_h_mag_variation": float(np.max(rel_hmag)),
    }
