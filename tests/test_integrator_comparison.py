"""Tests for the integrator-comparison research stage."""

import numpy as np
import pytest
from orbit_sim.integrators import integrator_comparison as ic
from orbit_sim.core import integrators
from orbit_sim import main
from orbit_sim.core import physics
from orbit_sim.experiments import convergence
from orbit_sim.core.config import INITIAL_RADIUS

DURATION = 0.2 * physics.orbital_period(INITIAL_RADIUS)  # short: fast tests
STATE0 = main.initial_state()


# --- RK45 wrapper ---

def test_rk45_basic_run():
    run = ic.run_rk45(STATE0, DURATION, rtol=1e-8)
    res = run.result
    assert res.time[0] == 0.0
    assert res.time[-1] == pytest.approx(DURATION, rel=1e-12)
    assert np.all(np.isfinite(res.positions))
    assert np.all(np.isfinite(res.velocities))
    assert run.nfev > 0
    assert run.n_accepted == len(res.time) - 1
    assert run.n_rejected is None  # unavailable from solve_ivp


def test_rk45_dense_output_matches_accepted_steps():
    """Dense-output sampling must reproduce accepted-step states."""
    run = ic.run_rk45(STATE0, DURATION, rtol=1e-8)
    ts = run.result.time[:: max(1, len(run.result.time) // 10)]
    sampled = ic.rk45_sample(run, ts)
    np.testing.assert_allclose(sampled.positions, run.result.positions[
        :: max(1, len(run.result.time) // 10)], atol=1e-6)


def test_rk45_tolerance_controls_accuracy():
    """Tighter rtol should (generally) reduce position error."""
    errs = []
    for rt in (1e-6, 1e-9):
        run = ic.run_rk45(STATE0, DURATION, rtol=rt)
        errs.append(ic.accuracy_metrics(run.result)["max_abs_pos_err_m"])
    assert errs[1] < errs[0], f"rtol tightening did not help: {errs}"
    # Tighter tolerance should need more function evaluations.
    n1 = ic.run_rk45(STATE0, DURATION, rtol=1e-6).nfev
    n2 = ic.run_rk45(STATE0, DURATION, rtol=1e-9).nfev
    assert n2 > n1


def test_rk45_atol_is_rtol_scaled_and_componentwise():
    atol = ic.rk45_atol(1e-8)
    assert atol.shape == (4,)
    v0 = physics.circular_orbital_velocity(INITIAL_RADIUS)
    np.testing.assert_allclose(atol, 1e-8 * np.array(
        [INITIAL_RADIUS, INITIAL_RADIUS, v0, v0]), rtol=1e-14)


def test_rk45_failure_raises(monkeypatch):
    """A failed adaptive solve must surface as RuntimeError."""
    class FakeSol:
        success = False
        message = "step size underflow"
        y = np.zeros((4, 1))
        t = np.array([0.0])
        nfev = 0
        sol = None

    monkeypatch.setattr(ic, "solve_ivp", lambda *a, **k: FakeSol())
    with pytest.raises(RuntimeError, match="RK45 failed"):
        ic.run_rk45(STATE0, DURATION, rtol=1e-8)


# --- Unified interface ---

def test_run_method_dispatch():
    for method, cv in (("euler", 10.0), ("rk4", 10.0), ("rk45", 1e-8)):
        if method == "rk45":
            res, stats, run = ic.run_method(method, cv, STATE0, DURATION)
            assert run.nfev == stats["nfev"]
        else:
            res, stats = ic.run_method(method, cv, STATE0, DURATION)
        # Fixed-step simulate() snaps duration to whole steps; RK45 lands
        # exactly on tf. Allow one step of slack.
        slack = cv if method in ("euler", "rk4") else 0.0
        assert abs(res.time[-1] - DURATION) <= slack + 1e-6 * DURATION
        assert np.all(np.isfinite(res.positions))


def test_all_configs_cover_required_sweeps():
    cfgs = ic.all_configs()
    fixed = {(m, c) for m, c, _ in cfgs if m in ("euler", "rk4")}
    rtol = {c for m, c, _ in cfgs if m == "rk45"}
    assert {c for _, c in fixed} == {60., 30., 10., 5., 1.}
    assert rtol == {1e-6, 1e-8, 1e-10}
    assert len(fixed) == 10 and len(rtol) == 3


# --- Accuracy metrics ---

def test_accuracy_metrics_finite_and_positive():
    res, _ = ic.run_fixed("rk4", 5.0, STATE0, DURATION)
    m = ic.accuracy_metrics(res)
    for k in ("max_abs_pos_err_m", "rms_pos_err_m", "max_rel_pos_err",
              "final_pos_err_m", "max_abs_vel_err_m_s",
              "max_rel_vel_err", "final_phase_err_rad"):
        assert np.isfinite(m[k])
    assert m["max_abs_pos_err_m"] > 0
    # simulate() snaps duration to a whole number of 5 s steps.
    assert m["t_final_s"] == pytest.approx(DURATION, rel=5e-3)


def test_rk4_more_accurate_than_euler_same_dt():
    e, _ = ic.run_fixed("euler", 10.0, STATE0, DURATION)
    k, _ = ic.run_fixed("rk4", 10.0, STATE0, DURATION)
    me = ic.accuracy_metrics(e)["max_abs_pos_err_m"]
    mk = ic.accuracy_metrics(k)["max_abs_pos_err_m"]
    assert mk < me


def test_fixed_step_refinement_improves_accuracy():
    """Smaller dt should reduce RK4 error over the tested range."""
    errs = []
    for dt in (30.0, 10.0, 3.0):
        res, _ = ic.run_fixed("rk4", dt, STATE0, DURATION)
        errs.append(ic.accuracy_metrics(res)["max_abs_pos_err_m"])
    assert errs[0] > errs[1] > errs[2]


def test_phase_error_small_for_rk45():
    run = ic.run_rk45(STATE0, DURATION, rtol=1e-9)
    m = ic.accuracy_metrics(run.result)
    assert abs(m["final_phase_err_rad"]) < 1e-6


# --- Conservation metrics ---

def test_conservation_metrics_structure():
    res, _ = ic.run_fixed("rk4", 10.0, STATE0, DURATION)
    c = ic.conservation_metrics(res)
    for k in ("max_rel_energy_error", "rms_rel_energy_error",
              "final_rel_energy_error",
              "max_abs_signed_energy_drift_J_kg",
              "max_rel_L_error", "rms_rel_L_error",
              "final_rel_L_error"):
        assert np.isfinite(c[k])
    assert c["max_rel_energy_error"] >= c["final_rel_energy_error"] - 1e-30


def test_rk45_and_rk4_both_small_energy_error():
    """Neither RK4 nor RK45 is symplectic; both should show small but
    nonzero energy error at tight settings — do not assume RK45 'wins'."""
    res45 = ic.run_rk45(STATE0, DURATION, rtol=1e-9).result
    res4, _ = ic.run_fixed("rk4", 5.0, STATE0, DURATION)
    e45 = ic.conservation_metrics(res45)["max_rel_energy_error"]
    e4 = ic.conservation_metrics(res4)["max_rel_energy_error"]
    assert 0.0 < e45 < 1e-4
    assert 0.0 < e4 < 1e-4


# --- Benchmarking ---

def test_benchmark_produces_positive_stats():
    fn = ic.method_callable("rk4", 30.0, STATE0, DURATION)
    stats = ic.benchmark_integrate(fn, n_repeats=3)
    assert stats["median_s"] > 0
    assert stats["mean_s"] > 0
    assert stats["std_s"] >= 0
    assert stats["timed_runs"] == 3


def test_method_callable_covers_all_methods():
    for m, cv in (("euler", 30.0), ("rk4", 30.0), ("rk45", 1e-6)):
        fn = ic.method_callable(m, cv, STATE0, DURATION)
        assert callable(fn)


# --- CSV output structure ---

def test_csv_outputs(tmp_path=None):
    """Small end-to-end run with reduced configs; verify CSV structure."""
    out = main.RESULTS_DIR / "ic_test"
    try:
        from orbit_sim.integrators import integrator_comparison as icm
        old = (icm.CSV_DIR, icm.PLOTS_DIR, icm.REPORTS_DIR)
        icm.CSV_DIR = out / "csv"
        icm.PLOTS_DIR = out / "plots"
        icm.REPORTS_DIR = out / "reports"
        try:
            configs = [("euler", 30.0, "dt=30s"),
                       ("rk4", 30.0, "dt=30s"),
                       ("rk45", 1e-7, "rtol=1e-7")]
            exp = icm.run_experiment(periods=0.1, n_repeats=2,
                                     configs=configs, do_plots=True,
                                     verbose=False)
        finally:
            icm.CSV_DIR, icm.PLOTS_DIR, icm.REPORTS_DIR = old

        csvs = list((out / "csv").glob("*.csv"))
        names = {p.name for p in csvs}
        assert {"integrator_accuracy.csv", "integrator_runtime.csv",
                "integrator_conservation.csv",
                "integrator_step_statistics.csv",
                "integrator_accuracy_runtime.csv",
                "rk45_step_history.csv",
                "integrator_thresholds.csv"} <= names
        # Every CSV parses and has finite numeric payload where expected.
        import csv as _csv
        for p in csvs:
            with open(p) as f:
                rows = list(_csv.reader(f))
            assert len(rows) >= 2, p
        # Plots exist.
        figs = list((out / "plots").glob("*.png"))
        assert len(figs) == 11
        for p in figs:
            assert p.stat().st_size > 10_000
        # Metadata written.
        assert (out / "reports" / "environment.json").exists()
        assert (out / "reports" / "experiment_config.json").exists()
    finally:
        import shutil
        shutil.rmtree(out, ignore_errors=True)
