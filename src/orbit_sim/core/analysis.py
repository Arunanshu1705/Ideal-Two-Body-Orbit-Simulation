"""Conservation-law analysis for the two-body orbit simulation.

Two energy formulations are used and kept distinct:

1. Specific relative orbital energy (per unit reduced mass):

       epsilon = 1/2 * (vx^2 + vy^2) - mu / r          [J/kg]

   This is the energy per unit mass of the relative coordinate r(t).

2. Total two-body mechanical energy:

       E = 1/2 * mu_red * v^2 - G*M*m / r             [J]

   where mu_red = M*m/(M+m) is the reduced mass. This is the total energy
   of the Earth-satellite system. Since mu = G*(M+m) and
   mu_red = M*m/(M+m), the two formulations are related by
   E = mu_red * epsilon exactly.

Angular momentum:

    h = x*vy - y*vx        specific angular momentum of the relative
                           coordinate            [m^2/s]
    L = mu_red * h         total orbital angular momentum [kg m^2/s]
"""

import csv
from pathlib import Path

import numpy as np

from orbit_sim.core.config import EARTH_MASS, SATELLITE_MASS
from orbit_sim.core.physics import MU

RESULTS_DIR = Path(__file__).resolve().parents[3] / "results"

MU_RED = EARTH_MASS * SATELLITE_MASS / (EARTH_MASS + SATELLITE_MASS)  # kg


def specific_energy(positions, velocities, mu=MU):
    """Specific relative orbital energy epsilon(t) in J/kg.

    positions, velocities: arrays of shape (n, 2).
    """
    positions = np.asarray(positions, dtype=float)
    velocities = np.asarray(velocities, dtype=float)
    r = np.hypot(positions[:, 0], positions[:, 1])
    v2 = velocities[:, 0] ** 2 + velocities[:, 1] ** 2
    return 0.5 * v2 - mu / r


def total_energy(positions, velocities):
    """Total two-body mechanical energy E(t) in Joules.

    E = 1/2 * mu_red * v^2 - G*M*m/r, equivalently mu_red * epsilon.
    """
    return MU_RED * specific_energy(positions, velocities)


def specific_angular_momentum(positions, velocities):
    """Specific angular momentum h = x*vy - y*vx in m^2/s."""
    positions = np.asarray(positions, dtype=float)
    velocities = np.asarray(velocities, dtype=float)
    return positions[:, 0] * velocities[:, 1] - positions[:, 1] * velocities[:, 0]


def angular_momentum(positions, velocities):
    """Total orbital angular momentum L = mu_red * h in kg m^2/s."""
    return MU_RED * specific_angular_momentum(positions, velocities)


def conservation_metrics(quantity, initial):
    """Summarize conservation of a quantity sampled over a trajectory.

    Returns dict with initial, final, final relative error, and maximum
    absolute relative error: |q(t)-q(0)| / |q(0)|.
    """
    quantity = np.asarray(quantity, dtype=float)
    initial = float(initial)
    rel = np.abs(quantity - initial) / abs(initial)
    return {
        "initial": initial,
        "final": float(quantity[-1]),
        "final_relative_error": float(rel[-1]),
        "max_abs_relative_error": float(np.max(rel)),
    }


def analyze_trajectory(result):
    """Compute all conservation diagnostics for one SimulationResult."""
    eps = specific_energy(result.positions, result.velocities)
    e_tot = total_energy(result.positions, result.velocities)
    h = specific_angular_momentum(result.positions, result.velocities)
    ell = angular_momentum(result.positions, result.velocities)
    return {
        "epsilon": eps,
        "E_total": e_tot,
        "h": h,
        "L": ell,
        "energy": conservation_metrics(e_tot, e_tot[0]),
        "angular_momentum": conservation_metrics(ell, ell[0]),
    }


def compare(euler_result, rk4_result):
    """Analyze both trajectories and return a comparison summary dict."""
    e = analyze_trajectory(euler_result)
    k = analyze_trajectory(rk4_result)
    return {
        "euler": e,
        "rk4": k,
        "energy_formulations": {
            "specific": "epsilon = 0.5*v^2 - mu/r   [J/kg]",
            "total": "E = 0.5*mu_red*v^2 - G*M*m/r = mu_red*epsilon   [J]",
        },
    }


def _write_csv(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def save_energy_csv(euler_result, rk4_result, path=None):
    """Energy analysis CSV: time plus both formulations for each integrator.

    Columns (SI units):
        time_s      simulation time
        euler_eps   specific energy epsilon  [J/kg]
        rk4_eps     specific energy epsilon  [J/kg]
        euler_E     total two-body energy E  [J]
        rk4_E       total two-body energy E  [J]
    """
    path = Path(path) if path else RESULTS_DIR / "energy_analysis.csv"
    e = analyze_trajectory(euler_result)
    k = analyze_trajectory(rk4_result)
    assert np.array_equal(euler_result.time, rk4_result.time)
    rows = [
        [f"{t:.6f}", f"{a:.10e}", f"{b:.10e}", f"{c:.10e}", f"{d:.10e}"]
        for t, a, b, c, d in zip(
            euler_result.time,
            e["epsilon"], k["epsilon"],
            e["E_total"], k["E_total"],
        )
    ]
    _write_csv(path,
               ["time_s", "euler_eps_J_per_kg", "rk4_eps_J_per_kg",
                "euler_E_J", "rk4_E_J"],
               rows)
    return path


def save_angular_momentum_csv(euler_result, rk4_result, path=None):
    """Angular momentum analysis CSV.

    Columns (SI units):
        time_s      simulation time
        euler_h     specific angular momentum h = x*vy - y*vx  [m^2/s]
        rk4_h       specific angular momentum h               [m^2/s]
        euler_L     total angular momentum L = mu_red*h       [kg m^2/s]
        rk4_L       total angular momentum L                   [kg m^2/s]
    """
    path = Path(path) if path else RESULTS_DIR / "angular_momentum_analysis.csv"
    e = analyze_trajectory(euler_result)
    k = analyze_trajectory(rk4_result)
    assert np.array_equal(euler_result.time, rk4_result.time)
    rows = [
        [f"{t:.6f}", f"{a:.10e}", f"{b:.10e}", f"{c:.10e}", f"{d:.10e}"]
        for t, a, b, c, d in zip(
            euler_result.time,
            e["h"], k["h"],
            e["L"], k["L"],
        )
    ]
    _write_csv(path,
               ["time_s", "euler_h_m2_per_s", "rk4_h_m2_per_s",
                "euler_L_kg_m2_per_s", "rk4_L_kg_m2_per_s"],
               rows)
    return path


def save_summary_csv(comparison, path=None):
    """Numerical comparison summary CSV: one row per integrator.

    Columns:
        integrator
        E0_J, Ef_J                          total energy initial/final
        energy_rel_error_final              |E(T)-E(0)|/|E(0)|
        energy_max_abs_rel_error            max_t |E(t)-E(0)|/|E(0)|
        L0_kg_m2_per_s, Lf_kg_m2_per_s       angular momentum initial/final
        L_rel_error_final                   |L(T)-L(0)|/|L(0)|
        L_max_abs_rel_error                 max_t |L(t)-L(0)|/|L(0)|
    """
    path = Path(path) if path else RESULTS_DIR / "conservation_summary.csv"
    rows = []
    for name in ("euler", "rk4"):
        a = comparison[name]
        em, lm = a["energy"], a["angular_momentum"]
        rows.append([
            name,
            f"{em['initial']:.10e}", f"{em['final']:.10e}",
            f"{em['final_relative_error']:.10e}",
            f"{em['max_abs_relative_error']:.10e}",
            f"{lm['initial']:.10e}", f"{lm['final']:.10e}",
            f"{lm['final_relative_error']:.10e}",
            f"{lm['max_abs_relative_error']:.10e}",
        ])
    _write_csv(path,
               ["integrator", "E0_J", "Ef_J",
                "energy_rel_error_final", "energy_max_abs_rel_error",
                "L0_kg_m2_per_s", "Lf_kg_m2_per_s",
                "L_rel_error_final", "L_max_abs_rel_error"],
               rows)
    return path
