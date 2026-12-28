"""Three-dimensional Newtonian + J2 gravitational physics (SI units).

Extends the ideal two-body model to 3-D Cartesian coordinates [x, y, z] and
velocities [vx, vy, vz] with Earth's second zonal harmonic perturbation (J2).

Conventions:
    - mu = G * (M_earth + m_satellite), reused from ``physics.MU``.
      (The satellite-mass correction m/M ~ 8.4e-23 is negligible for practical
      Earth-satellite propagation, but is preserved for consistency.)
    - R_E = config.EARTH_RADIUS (6.371e6 m).
    - J2  = 1.08263e-3 (Earth's second zonal harmonic coefficient).
"""

import numpy as np

from orbit_sim.core.config import EARTH_RADIUS
from orbit_sim.core.physics import MU

J2_EARTH = 1.08263e-3  # dimensionless


def _validate_r_vec(r_vec):
    """Validate a 3-D position vector and return (array(3,), r_norm)."""
    r_arr = np.asarray(r_vec, dtype=float)
    if r_arr.shape != (3,):
        raise ValueError(f"r_vec must have shape (3,), got {r_arr.shape}")
    if not np.all(np.isfinite(r_arr)):
        raise ValueError("r_vec must contain only finite values")
    r = float(np.linalg.norm(r_arr))
    if r == 0.0:
        raise ValueError("orbital radius is zero; acceleration is undefined")
    return r_arr, r


def validate_state_3d(state):
    """Validate a 6-D Cartesian state [x, y, z, vx, vy, vz]."""
    y = np.asarray(state, dtype=float)
    if y.shape != (6,):
        raise ValueError(f"state must have shape (6,), got {y.shape}")
    if not np.all(np.isfinite(y)):
        raise ValueError("state must contain only finite values")
    if float(np.linalg.norm(y[:3])) == 0.0:
        raise ValueError("orbital radius is zero; state is singular")
    return y


def newtonian_acceleration_3d(r_vec, mu=MU):
    """Newtonian inverse-square gravitational acceleration in 3-D (m/s^2).

    a_gravity = -mu * r_vec / r^3
    """
    r_arr, r = _validate_r_vec(r_vec)
    return (-mu / (r ** 3)) * r_arr


def j2_acceleration_3d(r_vec, mu=MU, r_e=EARTH_RADIUS, j2=J2_EARTH):
    """Earth's J2 oblateness perturbation acceleration in 3-D (m/s^2).

    With q = (R_E / r)^2 and s = z^2 / r^2:
        a_J2,x = (3/2) * (mu * J2 * q / r^3) * (5*s - 1) * x
        a_J2,y = (3/2) * (mu * J2 * q / r^3) * (5*s - 1) * y
        a_J2,z = (3/2) * (mu * J2 * q / r^3) * (5*s - 3) * z
    """
    r_arr, r = _validate_r_vec(r_vec)
    j2 = float(j2)
    if j2 == 0.0:
        return np.zeros(3, dtype=float)
    x, y, z = r_arr[0], r_arr[1], r_arr[2]
    q = (r_e / r) ** 2
    s = (z / r) ** 2
    prefactor = 1.5 * mu * j2 * q / (r ** 3)
    f_xy = prefactor * (5.0 * s - 1.0)
    f_z = prefactor * (5.0 * s - 3.0)
    return np.array([f_xy * x, f_xy * y, f_z * z], dtype=float)


def total_acceleration_3d(r_vec, mu=MU, r_e=EARTH_RADIUS, j2=J2_EARTH,
                          include_j2=True):
    """Combined 3-D gravitational acceleration (Newtonian + optional J2)."""
    a_grav = newtonian_acceleration_3d(r_vec, mu=mu)
    if not include_j2 or j2 == 0.0:
        return a_grav
    return a_grav + j2_acceleration_3d(r_vec, mu=mu, r_e=r_e, j2=j2)


def specific_potential_3d(positions, mu=MU, r_e=EARTH_RADIUS, j2=J2_EARTH,
                          include_j2=True):
    """Specific gravitational potential U(r, z) in J/kg.

    U(r, z) = -mu / r * [1 - J2 * (R_E / r)^2 * P2(z / r)]
    where P2(u) = 0.5 * (3 * u^2 - 1).

    Accepts shape (3,) or (N, 3).
    """
    pos = np.asarray(positions, dtype=float)
    single = pos.ndim == 1
    pos_2d = np.atleast_2d(pos)
    if pos_2d.shape[1] != 3 or not np.all(np.isfinite(pos_2d)):
        raise ValueError("positions must have shape (3,) or (N, 3) with finite values")
    r = np.linalg.norm(pos_2d, axis=1)
    if np.any(r == 0.0):
        raise ValueError("orbital radius is zero; potential is undefined")

    if not include_j2 or j2 == 0.0:
        u = -mu / r
    else:
        z_over_r = pos_2d[:, 2] / r
        p2 = 0.5 * (3.0 * z_over_r ** 2 - 1.0)
        u = (-mu / r) * (1.0 - float(j2) * ((r_e / r) ** 2) * p2)
    return float(u[0]) if single else u


def specific_energy_3d(positions, velocities, mu=MU, r_e=EARTH_RADIUS,
                       j2=J2_EARTH, include_j2=True):
    """Total specific mechanical energy epsilon = 0.5*|v|^2 + U(r, z) (J/kg)."""
    pos = np.asarray(positions, dtype=float)
    vel = np.asarray(velocities, dtype=float)
    single = pos.ndim == 1
    vel_2d = np.atleast_2d(vel)
    if vel_2d.shape[1] != 3 or not np.all(np.isfinite(vel_2d)):
        raise ValueError("velocities must have shape (3,) or (N, 3) with finite values")
    ke = 0.5 * np.sum(vel_2d ** 2, axis=1)
    u = specific_potential_3d(
        np.atleast_2d(pos), mu=mu, r_e=r_e, j2=j2, include_j2=include_j2
    )
    eps = ke + u
    return float(eps[0]) if single else eps


def angular_momentum_3d(positions, velocities):
    """Specific angular momentum vector h = r x v (m^2/s).

    Accepts shape (3,) or (N, 3).
    """
    pos = np.asarray(positions, dtype=float)
    vel = np.asarray(velocities, dtype=float)
    return np.cross(pos, vel)
