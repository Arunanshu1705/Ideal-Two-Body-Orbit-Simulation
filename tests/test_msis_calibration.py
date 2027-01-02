"""Stage 11 tests: MSIS calibration models, artifact, provider, leakage."""

import json
from pathlib import Path

import numpy as np
import pytest

from orbit_sim.calibration import msis_calibration as mc
from orbit_sim.calibration.msis_calibration import (
    CalibrationModel, apply_correction, features_from_mapping,
    fit_constant, fit_solar, fit_multivariable)

ROOT = Path(__file__).resolve().parents[1]


def _feats(n, f107=150.0, f107a=140.0, ap=10.0, alt_km=450.0,
           lat_deg=50.0, lst_h=12.0, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        out.append({
            "alt_km": alt_km + 5.0 * rng.standard_normal(),
            "lat_deg": lat_deg + 3.0 * rng.standard_normal(),
            "sin_lst1": np.sin(2 * np.pi * lst_h / 24.0),
            "cos_lst1": np.cos(2 * np.pi * lst_h / 24.0),
            "sin_lst2": np.sin(4 * np.pi * lst_h / 24.0),
            "cos_lst2": np.cos(4 * np.pi * lst_h / 24.0),
            "f107": f107 + 2.0 * rng.standard_normal(),
            "f107a": f107a + 2.0 * rng.standard_normal(),
            "ap": ap + 0.5 * rng.standard_normal(),
        })
    return out


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def test_features_from_mapping_lst_direct():
    f = features_from_mapping({
        "alt_m": 450e3, "lat_deg": 30.0, "lst_h": 6.0,
        "f107": 150.0, "f107a": 140.0, "ap": 12.0})
    assert f["alt_km"] == pytest.approx(450.0)
    assert f["sin_lst1"] == pytest.approx(np.sin(2 * np.pi * 6 / 24))
    assert f["cos_lst2"] == pytest.approx(np.cos(4 * np.pi * 6 / 24))


def test_features_from_mapping_requires_env():
    with pytest.raises((KeyError, ValueError)):
        features_from_mapping({"alt_m": 450e3, "lat_deg": 0.0,
                               "lst_h": 0.0})


# ---------------------------------------------------------------------------
# Constant model
# ---------------------------------------------------------------------------

def test_fit_constant_recovers_bias():
    e = np.full(1000, 0.5) + np.random.default_rng(1).normal(0, 0.1, 1000)
    m = fit_constant(e, training_info={"n_obs": 1000})
    assert m.model_type == "constant"
    assert m.coefficients["ln_c"] == pytest.approx(-np.mean(e))
    assert m.coefficients["C"] == pytest.approx(np.exp(-np.mean(e)))
    # corrected residual is centered
    e_cal = np.asarray(e) + np.array(
        [m.ln_correction({})[0]] * len(e))
    assert np.mean(e_cal) == pytest.approx(0.0, abs=1e-12)


def test_fit_constant_rejects_empty():
    with pytest.raises(ValueError):
        fit_constant([np.nan, np.inf, -np.inf])


# ---------------------------------------------------------------------------
# Solar model
# ---------------------------------------------------------------------------

def test_fit_solar_recovers_linear_dependence():
    rng = np.random.default_rng(2)
    feats = _feats(2000, seed=3)
    # true ln C = 0.4 - 0.002*(f107-150); e_log = -ln C + noise
    true_lnc = np.array([0.4 - 0.002 * (f["f107"] - 150.0)
                         for f in feats])
    e = -true_lnc + rng.normal(0, 0.05, len(feats))
    m = fit_solar(feats, e, feature_names=("f107",), lam=1.0)
    assert m.model_type == "solar"
    # standardized beta sign: higher f107 -> more negative ln C
    assert m.coefficients["beta_f107"] < 0
    fac, dom, oob = apply_correction(m, feats)
    assert dom.all()
    assert fac.min() > 0 and np.isfinite(fac).all()


def test_fit_solar_uses_train_stats_only():
    feats = _feats(500, f107=100.0, seed=4)
    feats2 = _feats(500, f107=300.0, seed=5)
    e = np.full(500, 0.3)
    m = fit_solar(feats, e, feature_names=("f107",))
    # prediction far outside training f107 domain is flagged
    _, dom, oob = m.ln_correction(
        {"f107": 300.0, "f107a": 140.0, "ap": 10.0,
         "alt_km": 450.0, "lat_deg": 0.0,
         "sin_lst1": 0.0, "cos_lst1": 1.0,
         "sin_lst2": 0.0, "cos_lst2": 1.0})
    assert not dom and oob >= 1


# ---------------------------------------------------------------------------
# Multivariable model
# ---------------------------------------------------------------------------

def test_fit_multivariable_ridge():
    feats = _feats(3000, seed=6)
    rng = np.random.default_rng(7)
    e = rng.normal(0.5, 0.2, len(feats))
    m = fit_multivariable(feats, e, lam=10.0)
    assert m.model_type == "multivariable"
    assert set(m.feature_names) == set(mc.MULTIVARIABLE_FEATURES)
    # all features have standardization stats and domain bounds
    for n in m.feature_names:
        assert n in m.feature_mean and n in m.feature_std
        assert m.domain_min[n] <= m.domain_max[n]
    fac, dom, oob = apply_correction(m, feats[:50])
    assert np.isfinite(fac).all() and fac.min() > 0


def test_multivariable_insufficient_data():
    feats = _feats(5, seed=8)
    with pytest.raises(ValueError):
        fit_multivariable(feats, np.full(5, 0.5))


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

def test_artifact_json_roundtrip(tmp_path):
    feats = _feats(200, seed=9)
    m = fit_multivariable(feats, np.full(200, 0.4), lam=10.0)
    p = tmp_path / "cal.json"
    m.to_json(p)
    m2 = CalibrationModel.from_json(p)
    assert m2.model_type == m.model_type
    assert m2.coefficients == pytest.approx(m.coefficients)
    assert m2.feature_names == m.feature_names
    f = feats[0]
    assert m.ln_correction(f) == pytest.approx(m2.ln_correction(f))


def test_artifact_rejects_bad_type(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"model_type": "neural_net"}))
    with pytest.raises(ValueError):
        CalibrationModel.from_json(p)


def test_artifact_rejects_missing_stats(tmp_path):
    d = fit_constant(np.full(10, 0.3)).to_dict()
    d["model_type"] = "solar"
    d["feature_names"] = ["f107"]
    d["feature_mean"] = {}
    d["feature_std"] = {}
    p = tmp_path / "bad2.json"
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        CalibrationModel.from_dict(d)


def test_artifact_rejects_non_dict():
    with pytest.raises(ValueError):
        CalibrationModel.from_dict([1, 2, 3])


# ---------------------------------------------------------------------------
# Domain / extrapolation
# ---------------------------------------------------------------------------

def test_out_of_domain_flagged_not_clipped():
    feats = _feats(300, alt_km=440.0, seed=10)
    m = fit_constant(np.full(300, 0.4))
    # constant model has no domain bounds -> always in domain
    ln_c, dom, oob = m.ln_correction({})
    assert dom and oob == 0
    feats2 = _feats(50, alt_km=800.0, seed=11)
    m2 = fit_multivariable(feats, np.full(300, 0.4))
    hi = {"alt_km": 900.0, "lat_deg": 0.0,
          "sin_lst1": 0.0, "cos_lst1": 1.0, "sin_lst2": 0.0,
          "cos_lst2": 1.0, "f107": 150.0, "f107a": 140.0, "ap": 10.0}
    ln_c, dom, oob = m2.ln_correction(hi)
    assert not dom and oob >= 1
    # prediction still returned (linear), never clipped to a bound
    assert np.isfinite(ln_c)


# ---------------------------------------------------------------------------
# Calibrated provider
# ---------------------------------------------------------------------------

class _FakeBase:
    name = "fake:nrlmsise00"

    def __init__(self, rho=2e-13):
        self.rho = rho
        self.calls = 0

    def utc_at(self, t_s):
        from datetime import datetime, timezone, timedelta
        return datetime(2020, 1, 1, tzinfo=timezone.utc) \
            + timedelta(seconds=float(t_s))

    def env_at(self, t_s):
        return {"f107": 150.0, "f107a": 140.0, "ap": 10.0,
                "utc": self.utc_at(t_s)}

    def geodetic_point(self, t_s, r_eci):
        return 50.0, -100.0, 440e3

    def density(self, t_s, r_vec, state_out=None):
        self.calls += 1
        if state_out is not None:
            state_out["rho_kg_m3"] = self.rho
        return self.rho


def test_calibrated_provider_scales_density():
    m = fit_constant(np.full(500, 0.5))   # ln_c = -0.5 -> C ~ 0.607
    base = _FakeBase(rho=2e-13)
    prov = mc.CalibratedDensityProvider(base, m)
    rho = prov.density(0.0, [1.0, 0.0, 0.0])
    assert rho == pytest.approx(2e-13 * np.exp(-0.5))


def test_calibrated_provider_state_out_diagnostics():
    m = fit_constant(np.full(500, 0.5))
    base = _FakeBase(rho=2e-13)
    prov = mc.CalibratedDensityProvider(base, m)
    so = {}
    rho = prov.density(100.0, [1.0, 0.0, 0.0], state_out=so)
    assert so["rho_raw_kg_m3"] == pytest.approx(2e-13)
    assert so["calibration"]["model_type"] == "constant"
    assert so["calibration"]["factor"] == pytest.approx(np.exp(-0.5))
    assert so["calibration"]["in_domain"] is True
    assert rho == pytest.approx(so["rho_raw_kg_m3"]
                              * so["calibration"]["factor"])


def test_calibrated_provider_never_modifies_base():
    m = fit_constant(np.full(500, 0.5))
    base = _FakeBase(rho=2e-13)
    prov = mc.CalibratedDensityProvider(base, m)
    prov.density(0.0, [1.0, 0.0, 0.0])
    assert base.density(0.0, [1.0, 0.0, 0.0]) == pytest.approx(2e-13)
    assert base.calls == 2


def test_calibrated_provider_fallback_on_bad_factor():
    # craft an artifact whose feature stats yield NaN correction
    m = CalibrationModel(model_type="solar",
                         coefficients={"intercept": float("nan"),
                                       "beta_f107": 0.0},
                         feature_names=["f107"],
                         feature_mean={"f107": 0.0},
                         feature_std={"f107": 1.0})
    base = _FakeBase(rho=2e-13)
    prov = mc.CalibratedDensityProvider(base, m)
    rho = prov.density(0.0, [1.0, 0.0, 0.0])
    assert np.isfinite(rho) and rho > 0


def test_calibrated_provider_type_check():
    with pytest.raises(TypeError):
        mc.CalibratedDensityProvider(_FakeBase(), {"not": "a model"})


# ---------------------------------------------------------------------------
# Partition isolation (structural, no data needed)
# ---------------------------------------------------------------------------

def test_partition_assignment_boundaries():
    from orbit_sim.experiments import calibration_experiments as ce
    base = {"product": "pod", "satellite": "A"}
    assert ce.assign_partition({**base, "year": 2017}) == "train"
    assert ce.assign_partition({**base, "year": 2022}) == "train"
    assert ce.assign_partition({**base, "year": 2023}) \
        == "temporal_holdout"
    assert ce.assign_partition({**base, "satellite": "B",
                                "year": 2020}) == "cross_sat_train_period"
    assert ce.assign_partition({**base, "satellite": "C",
                                "year": 2024}) == "cross_sat_holdout"
    assert ce.assign_partition({**base, "product": "acc",
                                "year": 2024}) == "acc_holdout"
    # no overlap: a record can only be in one partition
    parts = {ce.assign_partition({**base, "year": y}) for y in
             (2017, 2022, 2023, 2025)}
    assert parts == {"train", "temporal_holdout"}


# ---------------------------------------------------------------------------
# Bootstrap reproducibility
# ---------------------------------------------------------------------------

def _tiny_partition_records():
    recs = []
    for d in range(5):
        for i in range(4):
            recs.append({
                "set": "a_pod", "satellite": "A", "product": "pod",
                "time_utc": f"2024-05-{10 + d:02d}T00:{i * 15:02d}:00.000Z",
                "year": 2024, "lat_deg": 50.0 + i, "lon_deg": -100.0,
                "alt_m": 440e3, "lst_h": 12.0 + i,
                "rho_obs": 2e-13, "rho_model": 3e-13,
                "log_err": 0.4, "f107": 150.0, "f107a": 140.0,
                "ap": 10.0, "env_status": "ok",
                "env_f107_status": "definitive", "env_flags": ""})
    return recs


def test_bootstrap_reproducible(tmp_path, monkeypatch):
    from orbit_sim.experiments import calibration_experiments as ce
    monkeypatch.setattr(ce, "BOOT", tmp_path / "boot")
    monkeypatch.setattr(ce, "META", tmp_path / "meta")
    recs = _tiny_partition_records()
    m = fit_constant(np.full(len(recs), 0.4))
    models = {"uncalibrated": None, "constant": m, "selected": m}
    partitions = {"temporal_holdout": recs}
    out1 = ce.experiment_i_bootstrap(partitions, models,
                                     n_boot=20, seed=42)
    out2 = ce.experiment_i_bootstrap(partitions, models,
                                     n_boot=20, seed=42)
    assert out1 == out2
    th = out1["temporal_holdout"]
    assert th["n_day_groups"] == 5
    assert set(th["models"]) >= {"uncalibrated", "constant"}
    for k, dd in th["models"].items():
        for stat, ci in dd.items():
            if "diff_vs_uncal" == stat:
                continue
            assert ci["p02.5"] <= ci["p50"] <= ci["p97.5"]


# ---------------------------------------------------------------------------
# corrected_log_err sign convention
# ---------------------------------------------------------------------------

def test_corrected_residual_centers_bias():
    from orbit_sim.experiments.calibration_experiments import (
        corrected_log_err)
    e = np.full(100, 0.5)
    m = fit_constant(e)
    feats = [{}] * 100
    e_cal = corrected_log_err(m, feats, e)
    assert np.mean(e_cal) == pytest.approx(0.0, abs=1e-12)
    # and it must NOT double the bias (regression guard for sign bug)
    assert abs(np.mean(e_cal)) < abs(np.mean(e))
