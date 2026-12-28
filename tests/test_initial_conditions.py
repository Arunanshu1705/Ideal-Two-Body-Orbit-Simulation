"""Tests for initial conditions derived from config.py."""

import math
from orbit_sim.core import physics
from orbit_sim.core.config import EARTH_RADIUS, INITIAL_ALTITUDE, INITIAL_RADIUS, SATELLITE_MASS


def test_initial_radius_above_surface():
    """The satellite must start outside Earth's surface."""
    assert INITIAL_RADIUS == EARTH_RADIUS + INITIAL_ALTITUDE
    assert INITIAL_RADIUS > EARTH_RADIUS
    assert INITIAL_ALTITUDE > 0.0


def test_initial_conditions_consistent():
    """Config values and physics functions must agree."""
    assert INITIAL_RADIUS == EARTH_RADIUS + INITIAL_ALTITUDE
    v = physics.circular_orbital_velocity(INITIAL_RADIUS)
    assert 7000.0 < v < 8500.0  # ~7.67 km/s
    period = physics.orbital_period(INITIAL_RADIUS)
    assert 5400.0 < period < 5700.0  # ~92.4 min


def test_two_dimensional_state_vector_shape():
    """A 2D position + velocity state vector has 4 components."""
    r0 = (INITIAL_RADIUS, 0.0)
    v0 = (0.0, physics.circular_orbital_velocity(INITIAL_RADIUS))
    state = r0 + v0
    assert len(state) == 4
    assert all(isinstance(x, float) for x in state)
    assert math.isfinite(sum(x * x for x in state))


def test_satellite_mass_is_point_mass_approximation():
    """Satellite mass must be far below Earth mass (point-mass regime)."""
    from orbit_sim.core.config import EARTH_MASS

    assert SATELLITE_MASS / EARTH_MASS < 1e-10
