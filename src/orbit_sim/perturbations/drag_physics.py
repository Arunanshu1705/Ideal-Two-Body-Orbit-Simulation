"""Three-dimensional atmospheric co-rotation and aerodynamic drag physics (SI).

Assumptions:
    - Rigid atmospheric co-rotation with Earth's sidereal angular velocity
      omega_E = 7.2921159e-5 rad/s about the +z axis (no neutral winds).
    - Ballistic drag model: a_drag = -0.5 * rho * Cd * (A/m) * |v_rel| * v_rel.
    - Reuses Newtonian and J2 accelerations from ``physics_3d`` without
      modifying ``physics_3d.total_acceleration_3d``.
"""

from dataclasses import dataclass, asdict

import numpy as np
from orbit_sim.atmospheres import atmosphere as atm
from orbit_sim.three_dimensional import physics_3d as p3d
from orbit_sim.core.config import EARTH_RADIUS, SATELLITE_MASS

OMEGA_EARTH = 7.2921159e-5  # rad/s (sidereal Earth rotation rate)


@dataclass(frozen=True)
class SatelliteDragConfig:
    """Configurable satellite aerodynamic and mass properties (SI units).

    Defaults:
        - mass_kg = 500.0 kg (matches config.SATELLITE_MASS)
        - cd = 2.2 (illustrative LEO drag coefficient)
        - area_m2 = 2.0 m^2 (illustrative cross-sectional area)
    """

    mass_kg: float = SATELLITE_MASS
    cd: float = 2.2
    area_m2: float = 2.0
    description: str = "Illustrative 500 kg LEO satellite (Cd=2.2, A=2.0 m^2)."

    def __post_init__(self):
        for name in ("mass_kg", "cd", "area_m2"):
            val = float(getattr(self, name))
            if not np.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val}")
        if self.mass_kg <= 0.0:
            raise ValueError(f"mass_kg must be positive, got {self.mass_kg}")
        if self.cd < 0.0:
            raise ValueError(f"cd must be non-negative, got {self.cd}")
        if self.area_m2 < 0.0:
            raise ValueError(f"area_m2 must be non-negative, got {self.area_m2}")

    @property
    def area_to_mass_m2_kg(self):
        """Area-to-mass ratio A/m in m^2/kg."""
        return float(self.area_m2) / float(self.mass_kg)

    def to_dict(self):
        d = asdict(self)
        d["area_to_mass_m2_kg"] = self.area_to_mass_m2_kg
        return d


def _validate_vec3(vec, name):
    arr = np.asarray(vec, dtype=float)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def atmospheric_velocity_3d(r_vec, omega_e=OMEGA_EARTH):
    """Rigidly co-rotating atmospheric velocity v_atm = omega_E x r (m/s).

    Assumes v_atm = [-omega_E * y, omega_E * x, 0] with no atmospheric winds.
    """
    r = _validate_vec3(r_vec, "r_vec")
    omega_e = float(omega_e)
    if not np.isfinite(omega_e):
        raise ValueError("omega_e must be finite")
    return np.array([-omega_e * r[1], omega_e * r[0], 0.0], dtype=float)


def relative_velocity_3d(r_vec, v_vec, omega_e=OMEGA_EARTH):
    """Satellite velocity relative to the co-rotating atmosphere (m/s)."""
    v = _validate_vec3(v_vec, "v_vec")
    v_atm = atmospheric_velocity_3d(r_vec, omega_e=omega_e)
    return v - v_atm


def drag_acceleration_3d(
    r_vec,
    v_vec,
    atm_config=None,
    sat_config=None,
    r_e=EARTH_RADIUS,
    omega_e=OMEGA_EARTH,
    atmosphere_fn=None,
    t=0.0,
):
    """Aerodynamic drag acceleration a_drag = -0.5 * rho * Cd * (A/m) * |v_rel| * v_rel (m/s^2).

    Density source:
        - ``atmosphere_fn(t, r_vec) -> rho [kg/m^3]`` if provided
          (e.g. NRLMSISE00AtmosphereProvider.density; t in seconds since
          the provider's epoch, r_vec the ECI position).
        - otherwise ``atm_config`` via ``atmosphere.atmospheric_density``
          evaluated at geometric altitude |r| - r_e (Stage-5 behaviour).
    """
    r = _validate_vec3(r_vec, "r_vec")
    r_norm = float(np.linalg.norm(r))
    if r_norm == 0.0:
        raise ValueError("orbital radius is zero; drag is undefined")

    if sat_config is None:
        sat_config = SatelliteDragConfig()
    if atm_config is None and atmosphere_fn is None:
        atm_config = atm.get_atmosphere_config("nominal")

    v_rel = relative_velocity_3d(r, v_vec, omega_e=omega_e)
    v_rel_mag = float(np.linalg.norm(v_rel))
    if v_rel_mag == 0.0 or sat_config.cd == 0.0 or sat_config.area_m2 == 0.0:
        return np.zeros(3, dtype=float)

    if atmosphere_fn is not None:
        rho = float(atmosphere_fn(float(t), r))
    else:
        altitude_m = r_norm - float(r_e)
        rho = atm.atmospheric_density(altitude_m, config=atm_config)
    factor = -0.5 * rho * sat_config.cd * sat_config.area_to_mass_m2_kg * v_rel_mag
    return factor * v_rel


def total_acceleration_3d_with_drag(
    r_vec,
    v_vec,
    mu=p3d.MU,
    r_e=EARTH_RADIUS,
    j2=p3d.J2_EARTH,
    include_j2=True,
    include_drag=True,
    atm_config=None,
    sat_config=None,
    omega_e=OMEGA_EARTH,
    atmosphere_fn=None,
    t=0.0,
):
    """Combined 3-D acceleration: a_gravity + (a_J2) + (a_drag)."""
    acc = p3d.newtonian_acceleration_3d(r_vec, mu=mu)
    if include_j2 and j2 != 0.0:
        acc = acc + p3d.j2_acceleration_3d(r_vec, mu=mu, r_e=r_e, j2=j2)
    if include_drag:
        acc = acc + drag_acceleration_3d(
            r_vec,
            v_vec,
            atm_config=atm_config,
            sat_config=sat_config,
            r_e=r_e,
            omega_e=omega_e,
            atmosphere_fn=atmosphere_fn,
            t=t,
        )
    return acc
