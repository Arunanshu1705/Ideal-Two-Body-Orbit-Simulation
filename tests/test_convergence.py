"""Tests for Phase 6 convergence/accuracy analysis in convergence.py."""

import numpy as np
import pytest
from orbit_sim.experiments import convergence
from orbit_sim.core import integrators
from orbit_sim import main
from orbit_sim.core import physics
from orbit_sim.core.config import INITIAL_RADIUS


# --- Analytic solution ---

def test_analytic_state_at_t0():
    s = convergence.analytic_circular_state(0.0)
    np.testing.assert_allclose(s, [INITIAL_RADIUS, 0.0, 0.0,
                                   physics.circular_orbital_velocity(
                                       INITIAL_RADIUS)], rtol=1e-14)


def test_analytic_state_quarter_period():
    """After T/4 the satellite should be at (0, r0) moving in -x."""
    T = physics.orbital_period(INITIAL_RADIUS)
    s = convergence.analytic_circular_state(T / 4.0)
    assert s[0] == pytest.approx(0.0, abs=1e-6 * INITIAL_RADIUS)
    assert s[1] == pytest.approx(INITIAL_RADIUS, rel=1e-12)
    v = physics.circular_orbital_velocity(INITIAL_RADIUS)
    assert s[2] == pytest.approx(-v, rel=1e-12)
    assert s[3] == pytest.approx(0.0, abs=1e-9)


def test_analytic_state_vectorized():
    ts = np.array([0.0, 100.0, 1000.0])
    states = convergence.analytic_circular_state(ts)
    assert states.shape == (3, 4)
    # Radius must be constant on the analytic solution.
    r = np.hypot(states[:, 0], states[:, 1])
    np.testing.assert_allclose(r, INITIAL_RADIUS, rtol=1e-14)


# --- Error metrics ---

def test_position_errors_zero_for_analytic_result():
    """A 'simulation' built from the analytic solution has zero error."""
    ts = np.linspace(0, 100.0, 50)
    states = convergence.analytic_circular_state(ts)
    res = main.SimulationResult(
        name="exact", time=ts, positions=states[:, :2],
        velocities=states[:, 2:])
    err = convergence.position_errors(res)
    np.testing.assert_allclose(err, 0.0, atol=1e-15)


def test_sweep_metrics_keys():
    state0 = main.initial_state()
    res = main.simulate(integrators.rk4_step, state0, 10.0, 500.0)
    m = convergence.sweep_metrics(res)
    for key in ("max_rel_energy_error", "final_rel_energy_error",
                "max_rel_L_error", "final_rel_L_error",
                "max_position_error", "final_position_error", "n_steps"):
        assert key in m
        assert np.isfinite(m[key])


# --- Sweep ---

def test_run_sweep_covers_all_combinations():
    rows = convergence.run_sweep(dts=[10.0, 30.0], periods=0.05)
    # 0.05 period is tiny but keeps the test fast; still 2 methods x 2 dts.
    assert len(rows) == 4
    methods = {r["method"] for r in rows}
    dts = {r["dt_s"] for r in rows}
    assert methods == {"euler", "rk4"}
    assert dts == {10.0, 30.0}


# --- Convergence orders ---

def test_euler_first_order_convergence():
    orders = convergence.convergence_orders(
        dts=[30.0, 15.0, 7.5], periods=0.2)
    p = orders["euler"]["observed_order"]
    assert 0.6 < p < 1.6, f"Euler order {p:.3f} not ~1"


def test_rk4_fourth_order_convergence():
    orders = convergence.convergence_orders(
        dts=[30.0, 15.0, 7.5], periods=0.2)
    p = orders["rk4"]["observed_order"]
    assert 3.0 < p < 5.0, f"RK4 order {p:.3f} not ~4"


def test_rk4_more_accurate_than_euler_at_same_dt():
    rows = convergence.run_sweep(dts=[10.0], periods=0.2)
    e = next(r for r in rows if r["method"] == "euler")
    k = next(r for r in rows if r["method"] == "rk4")
    assert k["max_position_error"] < e["max_position_error"]
    assert k["max_rel_energy_error"] < e["max_rel_energy_error"]


# --- CSV output ---

def test_csv_outputs(tmp_path=None):
    out = main.RESULTS_DIR / "test_conv"
    try:
        rows = convergence.run_sweep(dts=[10.0], periods=0.05)
        p1 = convergence.save_sweep_csv(rows, out / "sweep.csv")
        orders = convergence.convergence_orders(
            dts=[30.0, 15.0], periods=0.05)
        p2 = convergence.save_orders_csv(orders, out / "orders.csv")
        header1 = p1.read_text().splitlines()[0]
        assert header1.startswith("method,dt_s,n_steps")
        header2 = p2.read_text().splitlines()[0]
        assert "observed_order" in header2
        # orders.csv has one row per integrator.
        assert len(p2.read_text().strip().splitlines()) == 3
    finally:
        import shutil
        shutil.rmtree(out, ignore_errors=True)
