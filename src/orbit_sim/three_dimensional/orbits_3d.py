"""Three-dimensional orbital elements <-> Cartesian state conversions (SI units).

All angles are in radians internally:
    - i     : inclination in [0, pi]
    - raan  : Right Ascension of the Ascending Node (Omega) in [0, 2*pi)
    - arg_perigee : argument of perigee (omega) in [0, 2*pi)
    - true_anomaly: true anomaly (nu) in [0, 2*pi)

Singularity convention in ``cartesian_to_classical_elements``:
    - For equatorial or near-equatorial orbits (|n| / |h| <= inc_tol), the
      line of nodes is undefined; ``raan`` is reported as ``NaN`` and
      ``is_equatorial`` is ``True``.
    - For circular or near-circular orbits (e <= ecc_tol), the eccentricity
      vector is undefined; ``arg_perigee`` and ``true_anomaly`` are reported
      as ``NaN`` and ``is_circular`` is ``True``.
"""

import math
from dataclasses import dataclass

import numpy as np

from orbit_sim.core.physics import MU


@dataclass(frozen=True)
class OrbitalElements3D:
    """Osculating classical orbital elements in SI units (angles in radians)."""

    a: float
    e: float
    i: float
    raan: float
    arg_perigee: float
    true_anomaly: float
    is_circular: bool
    is_equatorial: bool


def _rot3(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _rot1(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def classical_elements_to_cartesian(
    a, e, i, raan, arg_perigee, true_anomaly, mu=MU
):
    """Convert classical orbital elements to 6-D Cartesian state [x, y, z, vx, vy, vz].

    Parameters
    ----------
    a : float
        Semi-major axis (m), must be positive.
    e : float
        Eccentricity in [0, 1).
    i : float
        Inclination (rad) in [0, pi].
    raan : float
        Right Ascension of the Ascending Node Omega (rad).
    arg_perigee : float
        Argument of perigee omega (rad).
    true_anomaly : float
        True anomaly nu (rad).
    mu : float, optional
        Gravitational parameter (m^3 s^-2). Defaults to physics.MU.
    """
    a = float(a)
    e = float(e)
    i = float(i)
    raan = float(raan)
    arg_perigee = float(arg_perigee)
    true_anomaly = float(true_anomaly)

    if not np.isfinite(a) or a <= 0.0:
        raise ValueError(f"semi-major axis a must be positive, got {a}")
    if not np.isfinite(e) or e < 0.0 or e >= 1.0:
        raise ValueError(f"eccentricity e must be in [0, 1), got {e}")
    if not np.isfinite(i) or i < 0.0 or i > math.pi:
        raise ValueError(f"inclination i must be in [0, pi], got {i}")
    if not all(np.isfinite(v) for v in (raan, arg_perigee, true_anomaly)):
        raise ValueError("orbital angles must be finite")

    p = a * (1.0 - e ** 2)
    r = p / (1.0 + e * math.cos(true_anomaly))
    h = math.sqrt(mu * p)

    r_pf = np.array(
        [r * math.cos(true_anomaly), r * math.sin(true_anomaly), 0.0],
        dtype=float,
    )
    v_pf = (mu / h) * np.array(
        [-math.sin(true_anomaly), e + math.cos(true_anomaly), 0.0],
        dtype=float,
    )

    rot = _rot3(raan) @ _rot1(i) @ _rot3(arg_perigee)
    r_eci = rot @ r_pf
    v_eci = rot @ v_pf
    return np.concatenate([r_eci, v_eci])


def cartesian_to_classical_elements(
    state, mu=MU, ecc_tol=1e-10, inc_tol=1e-10
):
    """Convert 6-D Cartesian state [x, y, z, vx, vy, vz] to osculating elements.

    Returns an ``OrbitalElements3D`` dataclass. Singular angles are set to
    ``float("nan")`` rather than arbitrary values.
    """
    y = np.asarray(state, dtype=float)
    if y.shape != (6,) or not np.all(np.isfinite(y)):
        raise ValueError("state must be a finite 6-vector [x, y, z, vx, vy, vz]")

    r_vec = y[:3]
    v_vec = y[3:]
    r = float(np.linalg.norm(r_vec))
    v2 = float(np.dot(v_vec, v_vec))
    if r == 0.0:
        raise ValueError("orbital radius is zero; elements are undefined")

    h_vec = np.cross(r_vec, v_vec)
    h = float(np.linalg.norm(h_vec))
    if h == 0.0:
        raise ValueError("angular momentum is zero; rectilinear orbit is singular")

    # Specific Keplerian energy & semi-major axis
    eps = 0.5 * v2 - mu / r
    if eps >= 0.0:
        raise ValueError(f"orbit is not bound (epsilon={eps:.3e} >= 0)")
    a = -mu / (2.0 * eps)

    # Eccentricity vector
    rdotv = float(np.dot(r_vec, v_vec))
    e_vec = ((v2 - mu / r) * r_vec - rdotv * v_vec) / mu
    e = float(np.linalg.norm(e_vec))
    e = max(0.0, e)

    # Inclination in [0, pi]
    cos_i = float(np.clip(h_vec[2] / h, -1.0, 1.0))
    inc = math.acos(cos_i)

    # Node vector n = k x h = [-h_y, h_x, 0]
    n_vec = np.array([-h_vec[1], h_vec[0], 0.0], dtype=float)
    n = float(np.linalg.norm(n_vec))

    is_equatorial = (n / h) <= inc_tol
    is_circular = e <= ecc_tol

    if is_equatorial:
        raan = float("nan")
    else:
        raan = math.atan2(n_vec[1], n_vec[0]) % (2.0 * math.pi)

    if is_circular or is_equatorial:
        arg_perigee = float("nan")
    else:
        cos_w = float(np.clip(np.dot(n_vec, e_vec) / (n * e), -1.0, 1.0))
        arg_perigee = math.acos(cos_w)
        if e_vec[2] < 0.0:
            arg_perigee = 2.0 * math.pi - arg_perigee
        arg_perigee %= 2.0 * math.pi

    if is_circular:
        true_anomaly = float("nan")
    else:
        cos_nu = float(np.clip(np.dot(e_vec, r_vec) / (e * r), -1.0, 1.0))
        true_anomaly = math.acos(cos_nu)
        if rdotv < 0.0:
            true_anomaly = 2.0 * math.pi - true_anomaly
        true_anomaly %= 2.0 * math.pi

    return OrbitalElements3D(
        a=a,
        e=e,
        i=inc,
        raan=raan,
        arg_perigee=arg_perigee,
        true_anomaly=true_anomaly,
        is_circular=is_circular,
        is_equatorial=is_equatorial,
    )
