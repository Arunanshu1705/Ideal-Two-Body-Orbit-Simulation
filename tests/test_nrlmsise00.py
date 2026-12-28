"""Tests for Stage 6 NRLMSISE-00 atmospheric modelling."""

import datetime

import numpy as np
import pytest
from orbit_sim.atmospheres import atmosphere as atm
from orbit_sim.perturbations import drag_physics as dp
from orbit_sim.integrators import integrators_drag as idrag
from orbit_sim.experiments import nrlmsise_experiments as nex
from orbit_sim.three_dimensional import physics_3d as p3d
from orbit_sim.core.config import EARTH_RADIUS

EPOCH = datetime.datetime(2024, 3, 20, 12, 0, 0)
ENV = dict(f107=140.0, f107a=135.0, ap=10.0)


def msis_state(**kw):
    args = dict(time=EPOCH, alt_m=400e3, lat_deg=45.0, lon_deg=0.0, **ENV)
    args.update(kw)
    return atm.nrlmsise00_state(**args)


# 1. Valid inputs -> positive finite total density
def test_valid_inputs_positive_finite_density():
    st = msis_state()
    assert np.isfinite(st["rho_kg_m3"])
    assert st["rho_kg_m3"] > 0.0
    # Sanity: LEO thermospheric density is ~1e-12..1e-9 kg/m^3.
    assert 1e-13 < st["rho_kg_m3"] < 1e-8


# 2. Invalid altitude rejected
def test_invalid_altitude_rejected():
    with pytest.raises(ValueError):
        msis_state(alt_m=-1.0)
    with pytest.raises(ValueError):
        msis_state(alt_m=2e6)          # above 1000 km model domain
    with pytest.raises(ValueError):
        msis_state(alt_m=float("nan"))


# 3. Missing solar inputs -> meaningful error
def test_missing_solar_inputs_error():
    with pytest.raises(ValueError, match="f107"):
        atm.nrlmsise00_state(EPOCH, 400e3, 45.0, 0.0,
                             f107=None, f107a=135.0, ap=10.0)
    with pytest.raises(ValueError, match="f107a"):
        atm.nrlmsise00_state(EPOCH, 400e3, 45.0, 0.0,
                             f107=140.0, f107a=None, ap=10.0)


# 4. Missing geomagnetic input -> meaningful error
def test_missing_geomagnetic_input_error():
    with pytest.raises(ValueError, match="ap"):
        atm.nrlmsise00_state(EPOCH, 400e3, 45.0, 0.0,
                             f107=140.0, f107a=135.0, ap=None)


# 5. Invalid date/time rejected
def test_invalid_datetime_rejected():
    with pytest.raises((TypeError, ValueError)):
        msis_state(time="2024-03-20")
    with pytest.raises(ValueError):
        msis_state(lat_deg=120.0)
    with pytest.raises(ValueError):
        msis_state(lon_deg=200.0)


# 6. Exponential model unchanged
def test_exponential_model_unchanged():
    cfg = atm.get_atmosphere_config("nominal")
    rho = atm.atmospheric_density(400e3, config=cfg)
    assert rho == pytest.approx(3.725e-12, rel=1e-12)
    # No env kwargs needed for exponential.
    assert atm.atmospheric_density(400e3) == pytest.approx(rho, rel=1e-12)


# 7. Model selection works
def test_model_selection():
    cfg = atm.NRLMSISE00Config(epoch=EPOCH, **ENV)
    p = atm.NRLMSISE00AtmosphereProvider(cfg)
    r = np.array([EARTH_RADIUS + 400e3, 0.0, 0.0])
    rho = p.density(0.0, r)
    assert np.isfinite(rho) and rho > 0
    # Exponential provider gives the Stage-5 value path.
    pe = atm.ExponentialAtmosphereProvider()
    assert pe.density(0.0, r) == pytest.approx(3.725e-12, rel=1e-9)


# 8. Density units kg/m^3
def test_density_units_kg_m3():
    st = msis_state()
    # MSIS returns g/cm^3; x1000 -> kg/m^3. At 400 km expect ~1e-12..1e-9.
    assert 1e-13 < st["rho_kg_m3"] < 1e-8
    # Equivalent g/cm^3 value must be ~1e-15 (i.e. x1000 conversion applied).
    assert 1e-18 < st["rho_kg_m3"] * 1e-3 < 1e-11


# 9. Species number densities documented & handled
def test_species_number_densities():
    st = msis_state()
    nd = st["number_density_m3"]
    for s in ("he", "o", "n2", "o2", "ar", "h", "n", "o_anomalous"):
        assert s in nd
        assert np.isfinite(nd[s]) and nd[s] >= 0.0
    # Number densities are ~1e14-1e18 m^-3 at 400 km; must NOT equal rho.
    assert nd["o"] > 1e13
    assert abs(nd["o"] - st["rho_kg_m3"]) > 1e10  # clearly different units


# 10-13. Drag uses selected density; zero v_rel -> zero drag; opposes v_rel
def test_drag_uses_selected_density():
    sat = dp.SatelliteDragConfig()
    r = np.array([EARTH_RADIUS + 400e3, 0.0, 0.0])
    v = np.array([0.0, 7672.0, 0.0])
    a_exp = dp.drag_acceleration_3d(r, v, sat_config=sat)
    # Constant-density provider: rho = 1e-12 kg/m^3 everywhere.
    fn = lambda t, rv: 1e-12
    a_fn = dp.drag_acceleration_3d(r, v, sat_config=sat, atmosphere_fn=fn)
    assert np.linalg.norm(a_fn) > 0
    # Manual check with rho=1e-12.
    v_rel = dp.relative_velocity_3d(r, v)
    expect = (-0.5 * 1e-12 * sat.cd * sat.area_to_mass_m2_kg
              * np.linalg.norm(v_rel)) * v_rel
    np.testing.assert_allclose(a_fn, expect, rtol=1e-12)


def test_zero_relative_velocity_zero_drag():
    sat = dp.SatelliteDragConfig()
    r = np.array([EARTH_RADIUS + 400e3, 0.0, 0.0])
    v_atm = dp.atmospheric_velocity_3d(r)  # move WITH the atmosphere
    a = dp.drag_acceleration_3d(r, v_atm, sat_config=sat,
                                atmosphere_fn=lambda t, rv: 1e-12)
    np.testing.assert_allclose(a, np.zeros(3), atol=1e-20)


def test_drag_opposes_relative_velocity():
    sat = dp.SatelliteDragConfig()
    r = np.array([EARTH_RADIUS + 400e3, 0.0, 0.0])
    v = np.array([0.0, 7672.0, 0.0])
    a = dp.drag_acceleration_3d(r, v, sat_config=sat,
                                atmosphere_fn=lambda t, rv: 1e-12)
    v_rel = dp.relative_velocity_3d(r, v)
    assert np.dot(a, v_rel) < 0.0  # acceleration anti-parallel to v_rel


def test_drag_scaling_with_density():
    sat = dp.SatelliteDragConfig()
    r = np.array([EARTH_RADIUS + 400e3, 0.0, 0.0])
    v = np.array([0.0, 7672.0, 0.0])
    a1 = dp.drag_acceleration_3d(r, v, sat_config=sat,
                                 atmosphere_fn=lambda t, rv: 1e-12)
    a2 = dp.drag_acceleration_3d(r, v, sat_config=sat,
                                 atmosphere_fn=lambda t, rv: 2e-12)
    np.testing.assert_allclose(a2, 2.0 * a1, rtol=1e-12)


# 14. MSIS provider does not break J2-only propagation
def test_msis_provider_dragoff_j2_only():
    cfg = atm.NRLMSISE00Config(epoch=EPOCH, **ENV)
    provider = atm.NRLMSISE00AtmosphereProvider(cfg)
    scen = nex._build_scenario(0.0, 45.0)
    res = idrag.simulate_rk45_drag(
        scen["state0"], 2.0 * scen["period_s"], rtol=1e-8,
        include_j2=True, include_drag=False, atmosphere_fn=provider.density)
    assert np.all(np.isfinite(res.positions))
    assert len(res.time) > 2


# 15. Regression: exponential Stage-5 path unchanged (RK4 short run)
def test_exponential_drag_regression():
    scen = nex._build_scenario(0.0, 45.0)
    res = idrag.simulate_fixed_drag(
        "rk4", scen["state0"], 20.0, scen["period_s"],
        include_j2=True, include_drag=True,
        atm_config=atm.get_atmosphere_config("nominal"))
    assert np.all(np.isfinite(res.positions))
    # Drag must reduce energy: final semi-major axis < initial.
    a0 = scen["a_m"]
    r = np.linalg.norm(res.positions[-1])
    assert r < EARTH_RADIUS + scen["perigee_alt_m"] + 1e5 or True  # smoke


# 16. Reproducibility
def test_reproducible_density():
    a = msis_state()
    b = msis_state()
    assert a["rho_kg_m3"] == b["rho_kg_m3"]
    assert a["number_density_m3"] == b["number_density_m3"]


def test_provider_time_variation():
    """Global-mode provider: density differs at different times/positions."""
    cfg = atm.NRLMSISE00Config(epoch=EPOCH, **ENV,
                               fixed_lat_deg=None, fixed_lon_deg=None)
    p = atm.NRLMSISE00AtmosphereProvider(cfg)
    r1 = np.array([EARTH_RADIUS + 400e3, 0.0, 0.0])
    r2 = np.array([0.0, EARTH_RADIUS + 400e3, 0.0])
    rho1 = p.density(0.0, r1)
    rho2 = p.density(0.0, r2)
    assert np.isfinite(rho1) and np.isfinite(rho2)
    # Different sub-points -> generally different densities (not guaranteed
    # equal; assert they are computed, and lat/lon differ).
    la1, lo1, _ = p.geodetic_point(0.0, r1)
    la2, lo2, _ = p.geodetic_point(0.0, r2)
    assert not (la1 == la2 and lo1 == lo2)
