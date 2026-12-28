"""Elliptical and circular orbital scenarios and analytical Keplerian solver.

All quantities are in SI units: meters (m), seconds (s), kilograms (kg).
Reuses physical constants from ``config`` and gravitational functions from
``physics``.
"""

import math
from dataclasses import dataclass

import numpy as np
from orbit_sim.core import physics
from orbit_sim.core.config import EARTH_RADIUS, INITIAL_ALTITUDE, INITIAL_RADIUS

ECCENTRICITIES = (0.0, 0.2, 0.5, 0.7)


@dataclass(frozen=True)
class OrbitalScenario:
    """Physical and orbital parameters for a bound two-body orbit."""

    name: str
    eccentricity: float
    perigee_radius: float       # r_p (m)
    apogee_radius: float        # r_a (m)
    semi_major_axis: float      # a (m)
    orbital_period: float       # T (s)
    initial_velocity: float     # v_p at perigee (m/s)
    specific_energy: float      # epsilon (J/kg)
    specific_angular_momentum: float  # h (m^2/s)
    mu: float = physics.MU

    def initial_state(self):
        """Return initial state [x, y, vx, vy] at perigee."""
        return np.array(
            [self.perigee_radius, 0.0, 0.0, self.initial_velocity],
            dtype=float,
        )


def build_scenario(eccentricity, perigee_altitude=INITIAL_ALTITUDE, mu=physics.MU):
    """Construct and validate a bound Keplerian orbit scenario.

    Parameters
    ----------
    eccentricity : float
        Orbital eccentricity e in [0, 1).
    perigee_altitude : float, optional
        Altitude above Earth's surface at perigee (m). Defaults to 400 km.
    mu : float, optional
        Gravitational parameter (m^3 s^-2). Defaults to physics.MU.
    """
    e = float(eccentricity)
    if not np.isfinite(e) or e < 0.0 or e >= 1.0:
        raise ValueError(f"eccentricity must be in [0, 1), got {eccentricity}")

    rp = float(EARTH_RADIUS + perigee_altitude)
    if rp <= EARTH_RADIUS:
        raise ValueError(
            f"perigee radius {rp:.3f} m must exceed Earth radius {EARTH_RADIUS:.3f} m"
        )

    a = rp / (1.0 - e)
    ra = a * (1.0 + e)
    vp = math.sqrt(mu * (1.0 + e) / rp)
    period = physics.orbital_period(a, mu=mu)
    eps = 0.5 * (vp ** 2) - mu / rp
    h = rp * vp

    if eps >= 0.0:
        raise ValueError(f"orbit is not bound: specific energy {eps} >= 0")

    label = "circular" if e == 0.0 else f"e={e:g}"
    return OrbitalScenario(
        name=label,
        eccentricity=e,
        perigee_radius=rp,
        apogee_radius=ra,
        semi_major_axis=a,
        orbital_period=period,
        initial_velocity=vp,
        specific_energy=eps,
        specific_angular_momentum=h,
        mu=mu,
    )


def default_scenarios():
    """Return the four standard scenarios: e in {0.0, 0.2, 0.5, 0.7}."""
    return [build_scenario(e) for e in ECCENTRICITIES]


def solve_kepler_equation(mean_anomaly, eccentricity, tol=1e-14, max_iter=50):
    """Solve Kepler's equation M = E - e * sin(E) for eccentric anomaly E.

    Uses Newton-Raphson iteration vectorized over NumPy arrays.
    """
    e = float(eccentricity)
    if e < 0.0 or e >= 1.0:
        raise ValueError(f"eccentricity must be in [0, 1), got {eccentricity}")

    M = np.mod(np.asarray(mean_anomaly, dtype=float), 2.0 * math.pi)
    if e == 0.0:
        return M

    # Initial guess: M + e*sin(M) for low/moderate e, pi for high e near pi
    E = np.where(e > 0.8, math.pi, M + e * np.sin(M))

    for _ in range(max_iter):
        f = E - e * np.sin(E) - M
        if np.all(np.abs(f) <= tol):
            break
        fp = 1.0 - e * np.cos(E)
        E = E - f / fp
    else:
        residual = np.max(np.abs(E - e * np.sin(E) - M))
        if residual > 1e-11:
            raise RuntimeError(
                f"Kepler solver did not converge (max residual {residual:.3e})"
            )

    return E


def analytic_keplerian_state(t, scenario):
    """Exact analytical Keplerian state [x, y, vx, vy] at time(s) t.

    Parameters
    ----------
    t : float or array_like
        Time(s) in seconds since perigee passage (t = 0).
    scenario : OrbitalScenario
        Orbital scenario defining a, e, and mu.

    Returns
    -------
    np.ndarray
        Shape (4,) if t is scalar, or (len(t), 4) if t is 1-D.
    """
    t_arr = np.asarray(t, dtype=float)
    scalar = t_arr.ndim == 0
    t_1d = np.atleast_1d(t_arr)

    a = scenario.semi_major_axis
    e = scenario.eccentricity
    mu = scenario.mu
    n = math.sqrt(mu / (a ** 3))

    M = n * t_1d
    E = solve_kepler_equation(M, e)

    cos_E = np.cos(E)
    sin_E = np.sin(E)
    sqrt_1_e2 = math.sqrt(1.0 - e ** 2)

    r = a * (1.0 - e * cos_E)
    x = a * (cos_E - e)
    y = a * sqrt_1_e2 * sin_E

    v_scale = math.sqrt(mu * a) / r
    vx = -v_scale * sin_E
    vy = v_scale * sqrt_1_e2 * cos_E

    states = np.stack([x, y, vx, vy], axis=-1)
    return states[0] if scalar else states
