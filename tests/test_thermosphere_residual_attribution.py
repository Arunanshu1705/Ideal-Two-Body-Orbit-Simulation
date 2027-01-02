"""Tests for Stage 13 residual attribution (unit-level, no I/O)."""

import numpy as np
import pytest

from orbit_sim.experiments import thermosphere_residual_attribution as tra
from orbit_sim.atmospheres import space_weather as sw


def _rec(**kw):
    r = {"window": "w_x", "period": "old", "day": "2020-01-01",
         "year": 2020, "satellite": "A", "product": "pod",
         "time_utc": "2020-01-01 00:00:00", "lat_deg": 45.0,
         "lon_deg": 10.0, "alt_m": 480e3, "lst_h": 12.0,
         "rho_obs": 1e-12, "rho_model": 1.5e-12,
         "log_err": float(np.log(1.5)), "f107": 100.0, "f107a": 95.0,
         "ap": 10.0}
    r.update(kw)
    return r


# --- ApHistory: trailing means, no future leakage -------------------------

def _series_with_ap(ap3h_row):
    """40-day series (min length); ap3h row = one day's 3-hourly vals."""
    dates = np.arange("2020-01-01", "2020-02-10", dtype="datetime64[D]")
    ap3h = np.tile(np.asarray(ap3h_row, dtype=float), (len(dates), 1))
    return sw.SpaceWeatherSeries(
        dates=dates, f107=np.full(len(dates), 100.0),
        f107a=np.full(len(dates), 100.0), ap=np.full(len(dates), 10.0),
        ap3h=ap3h)


def test_ap_history_trailing_mean():
    # ap3h = [1,2,3,4,5,6,7,8] each day -> trailing means differ by lag
    s = _series_with_ap([1, 2, 3, 4, 5, 6, 7, 8])
    h = tra.ApHistory(s)
    t = np.array([np.datetime64("2020-01-03T12:00:00", "s")])
    # interval containing 12:00 on Jan3 is index (2*8 + 4) = 20
    # trailing 8 intervals = idx 13..20 -> days Jan2 late + Jan3 early
    v8 = h.trailing_mean(t, 8)[0]
    assert np.isfinite(v8)
    # manually: intervals 13..20 cover Jan2 intervals 5-7 (6,7,8) and
    # Jan3 intervals 0-4 (1,2,3,4,5) -> mean = (6+7+8+1+2+3+4+5)/8 = 4.5
    assert v8 == pytest.approx(4.5)
    # 24h needs 24 trailing intervals; Jan3 idx=20 < 23 -> NaN
    assert np.isnan(h.trailing_mean(t, 24)[0])
    t2 = np.array([np.datetime64("2020-01-05T12:00:00", "s")])
    # idx = 4*8+4 = 36; intervals 13..36 = 3 full daily cycles -> 4.5
    assert h.trailing_mean(t2, 24)[0] == pytest.approx(4.5)


def test_ap_history_no_future_data():
    # change values AFTER the obs time; result must not change
    s1 = _series_with_ap([1, 2, 3, 4, 5, 6, 7, 8])
    h1 = tra.ApHistory(s1)
    t = np.array([np.datetime64("2020-01-02T00:00:00", "s")])
    v1 = h1.trailing_mean(t, 8)[0]
    s2 = _series_with_ap([1, 2, 3, 4, 5, 6, 7, 8])
    s2.ap3h[5:, :] = 999.0   # far-future days mutated
    h2 = tra.ApHistory(s2)
    v2 = h2.trailing_mean(t, 8)[0]
    assert v1 == pytest.approx(v2)


def test_ap_history_before_start_is_nan():
    s = _series_with_ap([5] * 8)
    h = tra.ApHistory(s)
    t = np.array([np.datetime64("2019-12-31T00:00:00", "s")])
    assert np.isnan(h.trailing_mean(t, 8)[0])


def test_attach_ap_history_adds_fields():
    s = _series_with_ap([4] * 8)
    recs = [_rec(time_utc="2020-01-03 12:00:00")]
    out = tra.attach_ap_history(recs, s)
    assert out[0]["ap_24h"] == pytest.approx(4.0)
    assert "ap_48h" in out[0] and "ap_72h" in out[0]
    # original record untouched
    assert "ap_24h" not in recs[0]


# --- solar phase / doy -----------------------------------------------------

def test_solar_phase_boundaries():
    assert tra.solar_phase(_rec(year=2014)) == "max24"
    assert tra.solar_phase(_rec(year=2017)) == "declining24"
    assert tra.solar_phase(_rec(year=2020)) == "minimum"
    assert tra.solar_phase(_rec(year=2023)) == "rising25"
    assert tra.solar_phase(_rec(year=2026)) == "max25"


def test_doy_of():
    # non-leap year convention
    assert tra.doy_of(_rec(time_utc="2020-03-01 00:00:00")) == 31 + 28 + 1
    assert tra.doy_of(_rec(time_utc="2020-12-31 00:00:00")) == 365


# --- matched cells ---------------------------------------------------------

def test_cell_key_bins():
    r1 = _rec(alt_m=465e3, lat_deg=10.0, lst_h=3.0, f107=150.0)
    r2 = _rec(alt_m=470e3, lat_deg=12.0, lst_h=4.0, f107=155.0)
    r3 = _rec(alt_m=490e3, lat_deg=10.0, lst_h=3.0, f107=150.0)
    assert tra._cell_key(r1) == tra._cell_key(r2)   # same 20km/30deg/6h/40sfu
    assert tra._cell_key(r1) != tra._cell_key(r3)   # different alt bin


# --- statistics ------------------------------------------------------------

def test_ridge_fit_recovers_signal():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(2000, 3))
    y = 2.0 * Z[:, 0] - Z[:, 1] + rng.normal(scale=0.1, size=2000)
    coef = tra._ridge_fit(Z, y, lam=1.0)
    assert coef[1] == pytest.approx(2.0, abs=0.1)
    assert coef[2] == pytest.approx(-1.0, abs=0.1)


def test_window_order_chronological():
    recs = [_rec(window="w_b", time_utc="2020-06-01 00:00:00"),
            _rec(window="w_a", time_utc="2019-01-01 00:00:00"),
            _rec(window="w_c", time_utc="2021-01-01 00:00:00")]
    assert tra.window_order(recs) == ["w_a", "w_b", "w_c"]


def test_experiment_A_min_group_filter(monkeypatch):
    # few records -> no rows written (use repo-local tmp; system temp
    # is not writable in this environment)
    import tempfile
    from pathlib import Path
    tmp = Path(tempfile.mkdtemp(dir=".pytest_tmp"))
    monkeypatch.setattr(tra, "MET", tmp)
    rows = tra.experiment_A_temporal([_rec()])
    assert rows == []
