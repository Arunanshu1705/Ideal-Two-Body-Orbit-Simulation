"""Stage 12 tests: transferability window stats, bootstrap, leakage."""

import math
from pathlib import Path

import numpy as np
import pytest

from orbit_sim.experiments import calibration_transferability as ct

ROOT = Path(__file__).resolve().parents[1]


def _rec(day, log_err, sat="A", prod="pod", window="w", period="stage12",
         **kw):
    r = {"window": window, "period": period, "satellite": sat,
         "product": prod, "time_utc": f"{day}T00:00:00",
         "day": day, "year": int(day[:4]), "lat_deg": 50.0,
         "lon_deg": -100.0, "alt_m": 450e3, "lst_h": 12.0,
         "rho_obs": 2e-13, "rho_model": 3e-13, "log_err": log_err,
         "f107": 120.0, "f107a": 110.0, "ap": 10.0,
         "env_status": "definitive",
         "env_f107_status": "definitive", "env_flags": ""}
    r.update(kw)
    return r


def _window_recs(n_days=7, per_day=200, bias=0.5, seed=0,
                 window="wx", period="stage12", sat="A", prod="pod",
                 start_day=10):
    rng = np.random.default_rng(seed)
    recs = []
    for d in range(n_days):
        day = f"2024-05-{start_day + d:02d}"
        for i in range(per_day):
            recs.append(_rec(day, bias + rng.normal(0, 0.1),
                             sat=sat, prod=prod, window=window,
                             period=period))
    return recs


# ---------------------------------------------------------------------------
# group_stats / correction factor
# ---------------------------------------------------------------------------

def test_group_stats_correction_factor():
    recs = _window_recs(bias=0.5)
    st = ct.group_stats(recs)
    assert st["correction_C"] == pytest.approx(math.exp(-0.5), rel=0.05)
    assert st["geomean_ratio"] == pytest.approx(math.exp(0.5), rel=0.05)
    assert st["n_days"] == 7 and st["adequate"]


def test_group_stats_minimum_groups():
    recs = _window_recs(n_days=3, per_day=100)
    st = ct.group_stats(recs)
    assert not st["adequate"]          # < MIN_GROUP_DAYS
    assert ct.day_block_bootstrap(recs) is None


def test_group_stats_min_obs():
    recs = _window_recs(n_days=7, per_day=10)
    st = ct.group_stats(recs)
    assert not st["adequate"]          # 70 obs < MIN_GROUP_OBS


def test_correction_sign():
    # positive log_err (model high) -> C < 1
    recs = _window_recs(bias=0.4)
    assert ct.group_stats(recs)["correction_C"] < 1.0


# ---------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------

def test_bootstrap_reproducible():
    recs = _window_recs(seed=1)
    b1 = ct.day_block_bootstrap(recs, n_boot=30, seed=7)
    b2 = ct.day_block_bootstrap(recs, n_boot=30, seed=7)
    assert b1 == b2
    for stat in ("geomean", "C", "rmsle", "male"):
        ci = b1[stat]
        assert ci["p02.5"] <= ci["p50"] <= ci["p97.5"]


def test_bootstrap_ci_brackets_point():
    recs = _window_recs(bias=0.5, seed=2)
    b = ct.day_block_bootstrap(recs, n_boot=60, seed=3)
    st = ct.group_stats(recs)
    # point estimate inside or very near the CI
    assert b["C"]["p02.5"] <= st["correction_C"] * 1.5
    assert b["C"]["p97.5"] >= st["correction_C"] * 0.67


# ---------------------------------------------------------------------------
# chronological / satellite integrity
# ---------------------------------------------------------------------------

def test_expanding_window_no_future_leakage():
    """C_train for window k must not include window k or later."""
    recs = (_window_recs(bias=0.2, window="w1", period="stage10",
                         seed=10, start_day=1)
            + _window_recs(bias=0.9, window="w2", period="stage10",
                           seed=11, start_day=10)
            + _window_recs(bias=-0.3, window="t1", period="stage12",
                           seed=12, start_day=20))
    rows = ct.experiment_C_expanding(recs)
    by_win = {r["window"]: r for r in rows}
    # w1 has no prior -> excluded; w2 trained on w1 only (bias 0.2);
    # t1 trained on w1+w2 (mean bias 0.55)
    assert "w1" not in by_win
    assert by_win["w2"]["C_train"] == pytest.approx(math.exp(-0.2),
                                                    rel=0.1)
    assert by_win["t1"]["C_train"] == pytest.approx(
        math.exp(-0.55), rel=0.1)
    # and t1's C differs from w2's -> proves ordering matters
    assert by_win["t1"]["C_train"] != pytest.approx(
        by_win["w2"]["C_train"])


def test_lowo_excludes_window():
    recs = (_window_recs(bias=0.2, window="w1", period="stage10",
                         seed=20, start_day=1)
            + _window_recs(bias=0.8, window="w2", period="stage10",
                           seed=21, start_day=10))
    rows = ct.experiment_D_lowo(recs)
    assert len(rows) == 2
    r1 = next(r for r in rows if r["window"] == "w1")
    # LOWO for w1 trains on w2 only -> C = exp(-0.8)
    assert r1["C_lowo"] == pytest.approx(math.exp(-0.8), rel=0.1)


def test_cross_satellite_same_windows():
    recs = (_window_recs(bias=0.3, window="w1", sat="A", seed=30,
                         start_day=1)
            + _window_recs(bias=0.6, window="w1", sat="B", seed=31,
                           start_day=1)
            + _window_recs(bias=0.6, window="w2", sat="B", seed=32,
                           start_day=10))
    rows = ct.experiment_E_cross_satellite(recs)
    ab = next(r for r in rows if r["train_sat"] == "A"
              and r["eval_sat"] == "B")
    # eval restricted to windows where A exists -> only w1
    assert ab["n_windows"] == 1
    assert ab["C_train"] == pytest.approx(math.exp(-0.3), rel=0.1)
    # ba trains on B over w1+w2 -> mean bias 0.6
    ba = next(r for r in rows if r["train_sat"] == "B"
              and r["eval_sat"] == "A")
    assert ba["C_train"] == pytest.approx(math.exp(-0.6), rel=0.1)


def test_pod_vs_acc_matching():
    recs = (_window_recs(bias=0.4, window="w1", sat="A", prod="pod",
                         seed=40)
            + _window_recs(bias=0.1, window="w1", sat="A", prod="acc",
                           seed=41))
    rows = ct.experiment_F_pod_vs_acc(recs)
    subsets = {r["subset"]: r for r in rows}
    assert "pod_all" in subsets and "acc_all" in subsets
    # all records share (window, day, alt_bin) -> matched == all here
    assert subsets["pod_matched"]["n"] == subsets["pod_all"]["n"]


# ---------------------------------------------------------------------------
# loaders / artifact compatibility
# ---------------------------------------------------------------------------

def test_stage11_artifact_loads():
    p = ROOT / "results" / "calibration" / "artifacts" \
        / "selected_constant.json"
    if not p.exists():
        pytest.skip("Stage-11 artifact not present")
    m = CalibrationModel_ = __import__(
        "orbit_sim.calibration.msis_calibration",
        fromlist=["CalibrationModel"]).CalibrationModel.from_json(p)
    assert m.model_type == "constant"
    assert m.coefficients["C"] == pytest.approx(ct.STAGE11_C)


def test_new_records_have_window_labels():
    """If Stage-12 processed CSVs exist, every row must carry window."""
    d = ROOT / "results" / "calibration_transferability" / "csv"
    files = list(d.glob("t_*_comparison.csv")) if d.exists() else []
    if not files:
        pytest.skip("Stage-12 comparison CSVs not present")
    recs = ct.load_new_records()
    assert recs
    assert all(r["window"] for r in recs)
    assert all(r["period"] == "stage12" for r in recs)
    # new windows must not overlap Stage-10 window labels
    old = ct.load_old_records()
    old_wins = {r["window"] for r in old}
    new_wins = {r["window"] for r in recs}
    assert not (old_wins & new_wins)
