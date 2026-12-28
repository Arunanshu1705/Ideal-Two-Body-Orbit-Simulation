"""Tests for Stage 5 atmospheric model, co-rotation, drag physics, and integrators."""

import math

import numpy as np
import pytest
from orbit_sim.atmospheres import atmosphere as atm
from orbit_sim.perturbations import drag_analysis as da
from orbit_sim.perturbations import drag_physics as dp
from orbit_sim.three_dimensional import integrators_3d as i3d
from orbit_sim.integrators import integrators_drag as idrag
from orbit_sim.three_dimensional import orbits_3d as o3d
from orbit_sim.three_dimensional import physics_3d as p3d
from orbit_sim.core.config import EARTH_RADIUS, INITIAL_ALTITUDE


# --- Phase 1: Atmospheric Model ---

def test_exponential_density_decreases_with_altitude_and_is_positive():
    """Density must be positive, finite, and strictly decreasing with altitude."""
    cfg = atm.get_atmosphere_config("nominal")
    alts = [200e3, 300e3, 400e3, 500e3, 800e3]
    rhos = [atm.atmospheric_density(h, cfg) for h in alts]
    assert all(np.isfinite(r) and r > 0.0 for r in rhos)
    assert all(rhos[k] > rhos[k + 1] for k in range(len(rhos) - 1))


def test_out_of_domain_altitude_raises():
    cfg = atm.get_atmosphere_config("nominal")
    with pytest.raises(ValueError):
        atm.atmospheric_density(50e3, cfg)
    with pytest.raises(ValueError):
        atm.atmospheric_density(5000e3, cfg)


# --- Phase 2 & 3: Co-Rotation & Drag Physics ---

def test_atmospheric_velocity_and_zero_relative_velocity():
    """Co-rotating particle must have zero relative velocity and zero drag."""
    r = np.array([EARTH_RADIUS + 400e3, 1.0e6, 0.0])
    v_atm = dp.atmospheric_velocity_3d(r)
    expected = np.array([-dp.OMEGA_EARTH * r[1], dp.OMEGA_EARTH * r[0], 0.0])
    np.testing.assert_allclose(v_atm, expected, rtol=1e-15)

    v_rel = dp.relative_velocity_3d(r, v_atm)
    np.testing.assert_allclose(v_rel, np.zeros(3), atol=1e-15)

    a_drag = dp.drag_acceleration_3d(r, v_atm)
    np.testing.assert_array_equal(a_drag, np.zeros(3))


def test_drag_direction_and_linear_scaling_with_area_mass_density():
    """Drag opposes v_rel and scales linearly with A, 1/m, and rho."""
    r = np.array([EARTH_RADIUS + 400e3, 0.0, 0.0])
    v = np.array([0.0, 7670.0, 0.0])
    v_rel = dp.relative_velocity_3d(r, v)

    sat1 = dp.SatelliteDragConfig(mass_kg=500.0, cd=2.2, area_m2=2.0)
    sat_2cd = dp.SatelliteDragConfig(mass_kg=500.0, cd=4.4, area_m2=2.0)
    sat_2a = dp.SatelliteDragConfig(mass_kg=500.0, cd=2.2, area_m2=4.0)
    sat_2m = dp.SatelliteDragConfig(mass_kg=1000.0, cd=2.2, area_m2=2.0)

    atm1 = atm.AtmosphereConfig("t1", 400e3, 3.0e-12, 58e3)
    atm2 = atm.AtmosphereConfig("t2", 400e3, 6.0e-12, 58e3)

    a1 = dp.drag_acceleration_3d(r, v, atm_config=atm1, sat_config=sat1)
    assert np.all(np.isfinite(a1)) and np.linalg.norm(a1) > 0.0
    # Opposite v_rel
    cos_ang = np.dot(a1, v_rel) / (np.linalg.norm(a1) * np.linalg.norm(v_rel))
    assert cos_ang == pytest.approx(-1.0, rel=1e-14)

    # Scaling laws
    a_2cd = dp.drag_acceleration_3d(r, v, atm_config=atm1, sat_config=sat_2cd)
    a_2area = dp.drag_acceleration_3d(r, v, atm_config=atm1, sat_config=sat_2a)
    a_2mass = dp.drag_acceleration_3d(r, v, atm_config=atm1, sat_config=sat_2m)
    a_2rho = dp.drag_acceleration_3d(r, v, atm_config=atm2, sat_config=sat1)
    np.testing.assert_allclose(a_2cd, 2.0 * a1, rtol=1e-14)
    np.testing.assert_allclose(a_2area, 2.0 * a1, rtol=1e-14)
    np.testing.assert_allclose(a_2mass, 0.5 * a1, rtol=1e-14)
    np.testing.assert_allclose(a_2rho, 2.0 * a1, rtol=1e-14)


def test_invalid_satellite_mass_rejected():
    with pytest.raises(ValueError):
        dp.SatelliteDragConfig(mass_kg=0.0)
    with pytest.raises(ValueError):
        dp.SatelliteDragConfig(mass_kg=-100.0)


# --- Phase 4: Combined Acceleration ---

def test_combined_acceleration_and_toggles():
    """Combined acceleration matches Newtonian + J2 + drag and toggles cleanly."""
    r = np.array([4.5e6, 3.2e6, 4.1e6])
    v = np.array([-4000.0, 5000.0, 3000.0])

    a_all = dp.total_acceleration_3d_with_drag(r, v, include_j2=True, include_drag=True)
    a_sum = (
        p3d.newtonian_acceleration_3d(r)
        + p3d.j2_acceleration_3d(r)
        + dp.drag_acceleration_3d(r, v)
    )
    np.testing.assert_allclose(a_all, a_sum, rtol=1e-14)

    # Disable drag -> J2-only baseline
    a_j2_only = dp.total_acceleration_3d_with_drag(r, v, include_j2=True, include_drag=False)
    np.testing.assert_allclose(a_j2_only, p3d.total_acceleration_3d(r, include_j2=True), rtol=1e-14)

    # Disable J2 -> Newtonian + drag
    a_newt_drag = dp.total_acceleration_3d_with_drag(r, v, include_j2=False, include_drag=True)
    np.testing.assert_allclose(
        a_newt_drag, p3d.newtonian_acceleration_3d(r) + dp.drag_acceleration_3d(r, v), rtol=1e-14
    )


# --- Phase 5-9: Integration, Energy Power Balance, Decay & Convergence ---

def test_drag_energy_loss_and_power_work_identity():
    """Prograde LEO drag reduces energy and matches integral(v . a_drag dt)."""
    a = EARTH_RADIUS + INITIAL_ALTITUDE
    state0 = o3d.classical_elements_to_cartesian(a, 0.0, math.radians(45.0), 0.4, 0.7, 0.0)
    res = idrag.simulate_rk45_drag(
        state0, 10000.0, rtol=1e-9, include_j2=True, include_drag=True,
        atm_config=atm.get_atmosphere_config("high"),
    )
    ana = da.analyze_drag_trajectory(res, atm_config=atm.get_atmosphere_config("high"))
    dE = ana["final_energy_change_J_per_kg"]
    work = ana["integrated_drag_work_J_per_kg"]
    assert dE < 0.0
    assert work < 0.0
    assert dE == pytest.approx(work, rel=5e-3)
    assert np.all(np.isfinite(ana["a_m"])) and np.all(np.isfinite(ana["e"]))


def test_decay_increases_with_density_and_area_to_mass():
    """Higher density and higher A/m must produce greater semi-major axis decay."""
    a = EARTH_RADIUS + INITIAL_ALTITUDE
    state0 = o3d.classical_elements_to_cartesian(a, 0.0, math.radians(45.0), 0.4, 0.7, 0.0)
    dur = 20000.0

    res_low = idrag.simulate_rk45_drag(state0, dur, rtol=1e-8, atm_config=atm.get_atmosphere_config("low"))
    res_high = idrag.simulate_rk45_drag(state0, dur, rtol=1e-8, atm_config=atm.get_atmosphere_config("high"))
    da_low = da.analyze_drag_trajectory(res_low, atm_config=atm.get_atmosphere_config("low"))["summary"]["delta_a_m"]
    da_high = da.analyze_drag_trajectory(res_high, atm_config=atm.get_atmosphere_config("high"))["summary"]["delta_a_m"]
    assert da_high < da_low < 0.0

    sat_small = dp.SatelliteDragConfig(area_m2=1.0)
    sat_large = dp.SatelliteDragConfig(area_m2=6.0)
    res_s = idrag.simulate_rk45_drag(state0, dur, rtol=1e-8, sat_config=sat_small)
    res_l = idrag.simulate_rk45_drag(state0, dur, rtol=1e-8, sat_config=sat_large)
    da_s = da.analyze_drag_trajectory(res_s, sat_config=sat_small)["summary"]["delta_a_m"]
    da_l = da.analyze_drag_trajectory(res_l, sat_config=sat_large)["summary"]["delta_a_m"]
    assert da_l < da_s < 0.0


def test_rk4_and_rk45_convergence_with_drag():
    """RK4 improves with smaller dt (order ~4) and RK45 improves with tighter rtol."""
    a = (EARTH_RADIUS + INITIAL_ALTITUDE) / (1.0 - 0.05)
    state0 = o3d.classical_elements_to_cartesian(a, 0.05, math.radians(45.0), 0.4, 0.7, 0.0)
    dur = 300.0
    ref = idrag.simulate_rk45_drag(state0, dur, rtol=1e-13, atol=1e-13)
    p_ref = ref.positions[-1]

    errs_rk4 = []
    for dt in (10.0, 5.0, 2.5):
        res = idrag.simulate_fixed_drag("rk4", state0, dt, dur)
        errs_rk4.append(float(np.linalg.norm(res.positions[-1] - p_ref)))
    orders = [math.log2(errs_rk4[k] / errs_rk4[k + 1]) for k in range(2)]
    assert all(3.7 < o < 4.3 for o in orders), f"RK4 drag orders: {orders}"

    err_loose = float(np.linalg.norm(idrag.simulate_rk45_drag(state0, dur, rtol=1e-6).positions[-1] - p_ref))
    err_tight = float(np.linalg.norm(idrag.simulate_rk45_drag(state0, dur, rtol=1e-10).positions[-1] - p_ref))
    assert err_tight < err_loose
