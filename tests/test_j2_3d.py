"""Tests for Stage 4 3-D physics, orbital elements, integrators, and J2 analysis."""

import math

import numpy as np
import pytest
from orbit_sim.three_dimensional import integrators_3d as i3d
from orbit_sim.perturbations import j2_analysis as j2a
from orbit_sim.core import orbits
from orbit_sim.three_dimensional import orbits_3d as o3d
from orbit_sim.core import physics
from orbit_sim.three_dimensional import physics_3d as p3d
from orbit_sim.core.config import EARTH_RADIUS, INITIAL_RADIUS


# --- Phase 1: 3D Physics & J2 Potential ---

def test_newtonian_3d_matches_2d_in_equatorial_plane():
    """When z = 0 and J2 = 0, 3D Newtonian acceleration matches 2D physics."""
    r2d = (INITIAL_RADIUS * 0.8, INITIAL_RADIUS * 0.6)
    a2d = physics.gravitational_acceleration(r2d)
    a3d = p3d.total_acceleration_3d((r2d[0], r2d[1], 0.0), include_j2=False)
    np.testing.assert_allclose(a3d[:2], a2d, rtol=1e-14)
    assert a3d[2] == 0.0


def test_j2_acceleration_zero_when_disabled():
    """J2 acceleration must be zero when j2=0 or include_j2=False."""
    r_vec = np.array([5.0e6, 3.0e6, 4.0e6])
    np.testing.assert_array_equal(p3d.j2_acceleration_3d(r_vec, j2=0.0), np.zeros(3))
    np.testing.assert_allclose(
        p3d.total_acceleration_3d(r_vec, include_j2=False),
        p3d.newtonian_acceleration_3d(r_vec),
        rtol=1e-15,
    )


def test_acceleration_finite_and_rejects_zero_radius():
    """Valid nonzero positions produce finite acceleration; zero radius raises."""
    acc = p3d.total_acceleration_3d([6.8e6, 1.2e6, 2.5e6])
    assert acc.shape == (3,) and np.all(np.isfinite(acc))
    with pytest.raises(ValueError):
        p3d.total_acceleration_3d([0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        p3d.newtonian_acceleration_3d([0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        p3d.j2_acceleration_3d([1.0e6, float("nan"), 0.0])


def test_j2_potential_gradient_matches_acceleration_finite_difference():
    """Verify a_total = -grad U(r, z) using central finite differences."""
    r_vec = np.array([4.5e6, -3.2e6, 4.1e6], dtype=float)
    acc = p3d.total_acceleration_3d(r_vec, include_j2=True)
    eps = 1.0  # 1 m step on ~6.8e6 m position
    grad = np.zeros(3, dtype=float)
    for k in range(3):
        dr = np.zeros(3, dtype=float)
        dr[k] = eps
        u_plus = p3d.specific_potential_3d(r_vec + dr, include_j2=True)
        u_minus = p3d.specific_potential_3d(r_vec - dr, include_j2=True)
        grad[k] = (u_plus - u_minus) / (2.0 * eps)
    np.testing.assert_allclose(acc, -grad, rtol=1e-8)


# --- Phase 2: 3D Orbital Elements ---

def test_classical_elements_round_trip_nonsingular():
    """Classical elements -> Cartesian -> classical elements round-trip accurately."""
    a = 8.0e6
    e = 0.25
    inc = math.radians(42.0)
    raan = math.radians(125.0)
    argp = math.radians(210.0)
    nu = math.radians(55.0)

    state = o3d.classical_elements_to_cartesian(a, e, inc, raan, argp, nu)
    el = o3d.cartesian_to_classical_elements(state)
    assert not el.is_circular
    assert not el.is_equatorial
    assert el.a == pytest.approx(a, rel=1e-12)
    assert el.e == pytest.approx(e, rel=1e-12)
    assert el.i == pytest.approx(inc, rel=1e-12)
    assert el.raan == pytest.approx(raan, rel=1e-12)
    assert el.arg_perigee == pytest.approx(argp, rel=1e-12)
    assert el.true_anomaly == pytest.approx(nu, rel=1e-12)


def test_classical_elements_singular_cases_marked_nan():
    """Circular and equatorial orbits must not report singular angles as valid."""
    # Circular inclined
    st_circ = o3d.classical_elements_to_cartesian(7.0e6, 0.0, math.radians(45.0), 0.5, 0.0, 1.0)
    el_circ = o3d.cartesian_to_classical_elements(st_circ)
    assert el_circ.is_circular
    assert math.isnan(el_circ.arg_perigee)
    assert math.isnan(el_circ.true_anomaly)

    # Equatorial elliptical
    st_eq = o3d.classical_elements_to_cartesian(7.5e6, 0.2, 0.0, 0.5, 0.3, 1.0)
    el_eq = o3d.cartesian_to_classical_elements(st_eq)
    assert el_eq.is_equatorial
    assert math.isnan(el_eq.raan)
    assert math.isnan(el_eq.arg_perigee)


def test_initial_orbital_energy_calculation():
    """Check initial specific mechanical energy (Newtonian and J2)."""
    a = 7.5e6
    state = o3d.classical_elements_to_cartesian(a, 0.2, math.radians(30.0), 0.4, 0.7, 0.0)
    e_newt = p3d.specific_energy_3d(state[:3], state[3:], include_j2=False)
    assert e_newt == pytest.approx(-p3d.MU / (2.0 * a), rel=1e-13)
    e_j2 = p3d.specific_energy_3d(state[:3], state[3:], include_j2=True)
    assert e_j2 != e_newt


# --- Phase 3 & 7: Convergence, Conservation, and J2 Baseline ---

def test_j2_disabled_3d_reproduces_2d_newtonian_baseline():
    """3D simulation with J2=0 in equatorial plane matches 2D Keplerian orbit."""
    scen2d = orbits.build_scenario(0.2)
    s0_2d = scen2d.initial_state()
    s0_3d = np.array([s0_2d[0], s0_2d[1], 0.0, s0_2d[2], s0_2d[3], 0.0])

    res3d = i3d.simulate_fixed_3d("velocity_verlet", s0_3d, 5.0, scen2d.orbital_period, include_j2=False)
    assert np.all(res3d.positions[:, 2] == 0.0)
    exact2d = orbits.analytic_keplerian_state(res3d.time, scen2d)
    pos_err = np.max(np.linalg.norm(res3d.positions[:, :2] - exact2d[:, :2], axis=1))
    assert pos_err < 1000.0


def test_velocity_verlet_3d_second_order_and_rk4_fourth_order_convergence():
    """Verify Velocity Verlet O(dt^2) and RK4 O(dt^4) convergence in 3-D with J2."""
    state0 = o3d.classical_elements_to_cartesian(7.5e6, 0.15, math.radians(45.0), 0.3, 0.5, 0.0)
    total_time = 300.0
    ref = i3d.simulate_rk45_3d(state0, total_time, rtol=1e-13, atol=1e-13, include_j2=True)
    exact_final = np.concatenate([ref.positions[-1], ref.velocities[-1]])

    # Velocity Verlet order ~ 2
    vv_errs = []
    for dt in (4.0, 2.0, 1.0):
        res = i3d.simulate_fixed_3d("velocity_verlet", state0, dt, total_time, include_j2=True)
        final = np.concatenate([res.positions[-1], res.velocities[-1]])
        vv_errs.append(float(np.linalg.norm(final[:3] - exact_final[:3])))
    vv_orders = [math.log2(vv_errs[k] / vv_errs[k + 1]) for k in range(2)]
    assert all(1.8 < o < 2.2 for o in vv_orders), f"VV orders: {vv_orders}"

    # RK4 order ~ 4
    rk4_errs = []
    for dt in (10.0, 5.0, 2.5):
        res = i3d.simulate_fixed_3d("rk4", state0, dt, total_time, include_j2=True)
        final = np.concatenate([res.positions[-1], res.velocities[-1]])
        rk4_errs.append(float(np.linalg.norm(final[:3] - exact_final[:3])))
    rk4_orders = [math.log2(rk4_errs[k] / rk4_errs[k + 1]) for k in range(2)]
    assert all(3.7 < o < 4.3 for o in rk4_orders), f"RK4 orders: {rk4_orders}"


def test_energy_convergence_improves_with_smaller_dt_and_rk45_tolerance():
    """Smaller dt and tighter RK45 rtol must improve total energy conservation."""
    state0 = o3d.classical_elements_to_cartesian(8.5e6, 0.2, math.radians(45.0), 0.3, 0.5, 0.0)
    duration = 2.0 * 6500.0

    e_coarse = j2a.analyze_conservation_3d(
        i3d.simulate_fixed_3d("velocity_verlet", state0, 30.0, duration, include_j2=True)
    )["max_rel_energy_error"]
    e_fine = j2a.analyze_conservation_3d(
        i3d.simulate_fixed_3d("velocity_verlet", state0, 10.0, duration, include_j2=True)
    )["max_rel_energy_error"]
    assert e_fine < e_coarse

    r_loose = j2a.analyze_conservation_3d(
        i3d.simulate_rk45_3d(state0, duration, rtol=1e-6, include_j2=True)
    )["max_rel_energy_error"]
    r_tight = j2a.analyze_conservation_3d(
        i3d.simulate_rk45_3d(state0, duration, rtol=1e-9, include_j2=True)
    )["max_rel_energy_error"]
    assert r_tight < r_loose


def test_hz_conservation_under_j2():
    """z-component of angular momentum h_z must be conserved under axisymmetric J2."""
    state0 = o3d.classical_elements_to_cartesian(8.5e6, 0.2, math.radians(45.0), 0.4, 0.7, 0.0)
    res = i3d.simulate_fixed_3d("velocity_verlet", state0, 10.0, 20000.0, include_j2=True)
    cons = j2a.analyze_conservation_3d(res)
    assert cons["max_rel_hz_error"] < 1e-12
    assert cons["max_rel_h_mag_variation"] > cons["max_rel_hz_error"]


# --- Phase 4: Analytical vs Numerical J2 Precession ---

def test_raan_and_argp_precession_agree_with_analytical_j2():
    """Measured secular RAAN and arg-of-perigee rates match analytical J2 predictions."""
    a = (EARTH_RADIUS + 400e3) / (1.0 - 0.1)
    e = 0.1
    inc = math.radians(45.0)
    state0 = o3d.classical_elements_to_cartesian(a, e, inc, math.radians(25.0), math.radians(40.0), 0.0)
    period = 2.0 * math.pi * math.sqrt((a ** 3) / p3d.MU)

    res = i3d.simulate_fixed_3d("velocity_verlet", state0, 10.0, 30.0 * period, include_j2=True)
    comp = j2a.compare_precession_rates(res, a, e, inc)

    # Same sign and within ~5% of first-order secular prediction
    assert comp["raan_num_deg_day"] * comp["raan_pred_deg_day"] > 0.0
    assert comp["argp_num_deg_day"] * comp["argp_pred_deg_day"] > 0.0
    assert comp["raan_rel_err"] < 0.05
    assert comp["argp_rel_err"] < 0.05


def test_critical_inclination_near_zero_argp_precession():
    """At i = 63.4349488 deg (arccos(1/sqrt(5))), first-order argp rate is ~0."""
    a = (EARTH_RADIUS + 400e3) / (1.0 - 0.2)
    rates = j2a.analytical_j2_precession_rates(a, 0.2, math.radians(63.4349488))
    assert abs(rates["argp_dot_deg_day"]) < 1e-6
