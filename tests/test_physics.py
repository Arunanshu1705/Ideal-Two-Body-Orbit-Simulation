"""Unit tests for the mathematical functions in physics.py."""

import math

import pytest
from orbit_sim.core import physics
from orbit_sim.core.config import EARTH_MASS, EARTH_RADIUS, G, INITIAL_ALTITUDE, SATELLITE_MASS


def test_mu_is_two_body():
    """MU must equal G*(M + m), the relative two-body gravitational parameter."""
    expected = G * (EARTH_MASS + SATELLITE_MASS)
    assert physics.MU == pytest.approx(expected, rel=1e-15)


def test_mu_approximates_GM():
    """Satellite mass is negligible, so mu ~ GM to ~1e-22 relative error."""
    gm = G * EARTH_MASS
    assert physics.MU == pytest.approx(gm, rel=1e-20)


def test_distance():
    assert physics.distance((3.0, 4.0)) == pytest.approx(5.0)
    assert physics.distance((0.0, 0.0, 0.0)) == 0.0


def test_gravitational_acceleration_points_toward_origin():
    # Satellite at +x: acceleration must point in -x direction.
    a = physics.gravitational_acceleration((EARTH_RADIUS, 0.0))
    assert a[0] < 0.0
    assert a[1] == 0.0


def test_gravitational_acceleration_magnitude():
    r = EARTH_RADIUS + INITIAL_ALTITUDE
    r_vec = (r, 0.0)
    a = physics.gravitational_acceleration(r_vec)
    expected = physics.MU / r ** 2
    assert abs(a[0]) == pytest.approx(expected, rel=1e-12)


def test_gravitational_acceleration_inverse_square():
    r1 = physics.gravitational_acceleration((EARTH_RADIUS, 0.0))[0]
    r2 = physics.gravitational_acceleration((2.0 * EARTH_RADIUS, 0.0))[0]
    assert abs(r1 / r2) == pytest.approx(4.0, rel=1e-12)


def test_gravitational_acceleration_zero_distance_raises():
    with pytest.raises(ValueError):
        physics.gravitational_acceleration((0.0, 0.0))


def test_circular_orbital_velocity():
    r = EARTH_RADIUS + INITIAL_ALTITUDE
    v = physics.circular_orbital_velocity(r)
    # Expected ~7.67 km/s for a 400 km circular orbit.
    assert v == pytest.approx(7670.0, rel=5e-3)


def test_circular_orbital_velocity_matches_force_balance():
    r = EARTH_RADIUS + INITIAL_ALTITUDE
    v = physics.circular_orbital_velocity(r)
    a = physics.gravitational_acceleration((r, 0.0))
    # Centripetal requirement: v^2 / r == |a|
    assert v ** 2 / r == pytest.approx(abs(a[0]), rel=1e-12)


def test_circular_orbital_velocity_invalid_radius():
    with pytest.raises(ValueError):
        physics.circular_orbital_velocity(0.0)
    with pytest.raises(ValueError):
        physics.circular_orbital_velocity(-1.0)


def test_orbital_period():
    r = EARTH_RADIUS + INITIAL_ALTITUDE
    period = physics.orbital_period(r)
    # Expected ~92.4 minutes = ~5544 s.
    assert period == pytest.approx(92.4 * 60.0, rel=5e-3)
    assert period == pytest.approx(5544.0, abs=5.0)


def test_orbital_period_circular_consistency():
    """For a circular orbit, T = circumference / v."""
    r = EARTH_RADIUS + INITIAL_ALTITUDE
    period = physics.orbital_period(r)
    v = physics.circular_orbital_velocity(r)
    expected = 2.0 * math.pi * r / v
    assert period == pytest.approx(expected, rel=1e-12)


def test_orbital_period_invalid_radius():
    with pytest.raises(ValueError):
        physics.orbital_period(0.0)
    with pytest.raises(ValueError):
        physics.orbital_period(-1.0)
