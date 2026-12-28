"""Newtonian two-body physics for the Ideal Two-Body Orbit Simulation.

The relative motion of the satellite about Earth is modeled as a point mass
moving under the inverse-square gravitational attraction of Earth. The
relative motion obeys the same equation as a body of negligible mass orbiting
a central mass, with the gravitational parameter:

    mu = G * (M_earth + m_satellite)

Because the satellite mass (500 kg) is negligible compared to Earth's mass
(5.972e24 kg), the ratio m/M ~ 8.4e-23, so mu ~ GM to better than one part
in 1e22. Using the exact two-body mu avoids any systematic error while
remaining indistinguishable from the restricted (mu = GM) approximation.
"""

import math

from orbit_sim.core.config import G, EARTH_MASS, SATELLITE_MASS

MU = G * (EARTH_MASS + SATELLITE_MASS)  # m^3 s^-2


def distance(r_vec):
    """Euclidean distance from the origin: r = ||r_vec|| (m)."""
    return math.sqrt(sum(c * c for c in r_vec))


def gravitational_acceleration(r_vec, mu=MU):
    """Gravitational acceleration vector on the satellite (m/s^2).

    a = -mu * r_vec / r^3
    """
    r = distance(r_vec)
    if r == 0.0:
        raise ValueError("distance is zero; acceleration is undefined")
    factor = -mu / (r ** 3)
    return tuple(factor * c for c in r_vec)


def circular_orbital_velocity(radius, mu=MU):
    """Speed for a circular orbit at the given radius: v = sqrt(mu / r) (m/s)."""
    if radius <= 0.0:
        raise ValueError("radius must be positive")
    return math.sqrt(mu / radius)


def orbital_period(radius, mu=MU):
    """Keplerian orbital period: T = 2*pi*sqrt(r^3 / mu) (s)."""
    if radius <= 0.0:
        raise ValueError("radius must be positive")
    return 2.0 * math.pi * math.sqrt(radius ** 3 / mu)
