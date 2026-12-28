"""Earth-fixed reference-frame utilities for the NRLMSISE-00 stage.

Provides the coordinate chain needed to evaluate an empirical atmosphere at
the satellite's actual sub-point:

    ECI (inertial)  --GMST-->  ECEF (Earth-fixed)  -->  geodetic lat/lon/alt

Conventions and approximations (documented, not hidden):

- The dynamical model uses a *spherical* Earth of radius
  ``config.EARTH_RADIUS`` = 6.371e6 m. Geodetic coordinates for the
  atmosphere are computed on the WGS84 ellipsoid (a = 6378137 m,
  f = 1/298.257223563); the difference between spherical radius and
  ellipsoidal altitude is at most ~21 km and is accepted because
  NRLMSISE-00 is defined on geodetic coordinates.
- GMST uses the IAU 1982 expression in UTC. UT1-UTC (<= ~0.9 s) is
  neglected; the resulting longitude error is < 0.004 deg.
- No polar motion or nutation is applied.
"""

import math
from datetime import datetime, timedelta, timezone

import numpy as np

# WGS84 ellipsoid parameters.
WGS84_A = 6378137.0                    # semi-major axis, m
WGS84_F = 1.0 / 298.257223563          # flattening
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)   # first eccentricity squared

J2000 = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


def _as_utc(dt):
    """Return a timezone-aware UTC datetime; reject naive input ambiguity."""
    if not isinstance(dt, datetime):
        raise TypeError(f"expected datetime.datetime, got {type(dt).__name__}")
    if dt.tzinfo is None:
        # Naive datetimes are interpreted as UTC (documented convention).
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def gmst_rad(dt):
    """Greenwich Mean Sidereal Time in radians (IAU 1982, UTC input).

    GMST = 18.697374558 h + 24.06570982441908 h * D, where D is the number
    of UT1 days since J2000.0. UTC is used in place of UT1 (error < 1 s).
    """
    dt = _as_utc(dt)
    # Days since J2000.0 (JD 2451545.0 = 2000-01-01 12:00 UTC).
    delta_s = (dt - J2000).total_seconds()
    D = delta_s / 86400.0
    gmst_hours = 18.697374558 + 24.06570982441908 * D
    return math.radians((gmst_hours % 24.0) * 15.0)


def eci_to_ecef(r_eci, theta):
    """Rotate an ECI position vector into ECEF by GMST angle theta (rad).

    ECEF = R3(theta) * ECI with R3 the passive rotation about +z.
    """
    r = np.asarray(r_eci, dtype=float)
    if r.shape != (3,) or not np.all(np.isfinite(r)):
        raise ValueError("r_eci must be a finite 3-vector")
    c, s = math.cos(theta), math.sin(theta)
    return np.array([c * r[0] + s * r[1],
                     -s * r[0] + c * r[1],
                     r[2]], dtype=float)


def ecef_to_geodetic(r_ecef):
    """Convert ECEF position (m) to geodetic (lat_deg, lon_deg, alt_m).

    Uses the WGS84 ellipsoid with Bowring's closed-form initial guess
    followed by fixed-point iteration on the prime-vertical radius.
    Longitude in [-180, 180] deg east; latitude in [-90, 90] deg north;
    altitude in metres above the ellipsoid.
    """
    x, y, z = (float(v) for v in np.asarray(r_ecef, dtype=float))
    lon = math.degrees(math.atan2(y, x))
    p = math.hypot(x, y)

    # Polar case (on/near the rotation axis): geodetic latitude is +-90 deg
    # and longitude is undefined (reported as the ECEF atan2 value, 0 deg).
    if p < 1e-6:
        lat = math.copysign(math.pi / 2.0, z if z != 0.0 else 1.0)
        alt = abs(z) - WGS84_A * (1.0 - WGS84_F)
        return math.degrees(lat), lon, alt

    # Bowring initial guess.
    theta = math.atan2(z * WGS84_A, p * WGS84_A * (1.0 - WGS84_F))
    ep2 = (WGS84_A ** 2 - (WGS84_A * (1.0 - WGS84_F)) ** 2) / \
        (WGS84_A * (1.0 - WGS84_F)) ** 2
    lat = math.atan2(
        z + ep2 * WGS84_A * (1.0 - WGS84_F) * math.sin(theta) ** 3,
        p - WGS84_E2 * WGS84_A * math.cos(theta) ** 3,
    )
    # Iterate N = a / sqrt(1 - e2 sin^2(lat)) to convergence.
    for _ in range(10):
        sin_lat = math.sin(lat)
        n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat ** 2)
        alt = p / math.cos(lat) - n
        new_lat = math.atan2(z, p * (1.0 - WGS84_E2 * n / (n + alt)))
        if abs(new_lat - lat) < 1e-14:
            lat = new_lat
            break
        lat = new_lat
    sin_lat = math.sin(lat)
    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat ** 2)
    alt = p / math.cos(lat) - n
    return math.degrees(lat), lon, alt


def geodetic_from_eci(r_eci, epoch_dt, t_s):
    """Geodetic sub-satellite point for an ECI position at time t_s.

    epoch_dt is the UTC datetime corresponding to t_s = 0.
    Returns (lat_deg, lon_deg, alt_m).
    """
    epoch_dt = _as_utc(epoch_dt)
    utc = epoch_dt + timedelta(seconds=float(t_s))
    theta = gmst_rad(utc)
    r_ecef = eci_to_ecef(r_eci, theta)
    return ecef_to_geodetic(r_ecef)
