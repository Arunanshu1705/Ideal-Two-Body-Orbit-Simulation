"""Stage 10 tests: Swarm HAPI parsing, env matching, metrics, QC."""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from orbit_sim.atmospheres import space_weather_sources as sws
from orbit_sim.observations import swarm as sw
from orbit_sim.observations import density_validation as dv

ROOT = Path(__file__).resolve().parents[1]
SIM_CSV = (ROOT / "results" / "space_weather" / "data" / "processed"
           / "space_weather_sim.csv")


def _iso(y, m, d, hh=0, mm=0, ss=0):
    return f"{y:04d}-{m:02d}-{d:02d}T{hh:02d}:{mm:02d}:{ss:02d}.000Z"


def _pod_csv(times, **kw):
    """Minimal HAPI CSV payload for the POD product."""
    lines = ["Timestamp,Latitude_GD,Longitude_GD,Height_GD,"
             "local_solar_time,density,density_orbitmean,validity_flag"]
    def val(key, default):
        v = kw.get(key, default(i) if callable(default) else default)
        return v[i] if isinstance(v, (list, tuple, np.ndarray)) else v

    for i, t in enumerate(times):
        lines.append(",".join(str(x) for x in [
            t,
            val("lat", lambda i: 50.0 + i * 0.01),
            val("lon", -100.0),
            val("alt", 440000.0),
            val("lst", 14.0),
            val("rho", lambda i: 2.0e-13 * (1 + 0.01 * i)),
            val("rho_om", 1.5e-13),
            val("flag", 0)]))
    return "\n".join(lines) + "\n"


def _obs_from_csv(text, dataset="SW_OPER_DNSAPOD_2_", sat="A"):
    return sw.parse_hapi_csv(text, dataset, sat, "pod")


# ---------------------------------------------------------------------------
# HAPI parsing
# ---------------------------------------------------------------------------

def test_parse_pod_csv_basic():
    text = _pod_csv([_iso(2020, 6, 15, 0), _iso(2020, 6, 15, 0, 0, 30)])
    obs = _obs_from_csv(text)
    assert obs.n == 2
    assert obs.product == "pod" and obs.satellite == "A"
    assert obs.lat_deg[0] == pytest.approx(50.0)
    assert obs.alt_m[0] == pytest.approx(440000.0)
    assert obs.density_kg_m3[0] == pytest.approx(2.0e-13)
    assert obs.density_orbitmean_kg_m3[0] == pytest.approx(1.5e-13)
    assert obs.validity_flag[0] == 0
    t = obs.times[0].astype("datetime64[us]").astype(object)
    assert t.replace(tzinfo=timezone.utc) == datetime(
        2020, 6, 15, 0, 0, tzinfo=timezone.utc)


def test_parse_acc_csv_no_flag_orbitmean():
    text = ("Timestamp,Latitude_GD,Longitude_GD,Height_GD,"
            "local_solar_time,density\n"
            + _iso(2020, 6, 15) + ",50,-100,440000,14,2e-13\n")
    obs = sw.parse_hapi_csv(text, "SW_OPER_DNSAACC_2_", "A", "acc")
    assert obs.n == 1
    assert np.isnan(obs.density_orbitmean_kg_m3[0])
    assert obs.validity_flag[0] == -1  # absent, not zero


def test_parse_missing_values_nan_not_dropped():
    text = ("Timestamp,Latitude_GD,Longitude_GD,Height_GD,"
            "local_solar_time,density,density_orbitmean,validity_flag\n"
            + _iso(2020, 6, 15) + ",,,440000,14,,1.5e-13,0\n")
    obs = _obs_from_csv(text)
    assert obs.n == 1
    assert np.isnan(obs.lat_deg[0]) and np.isnan(obs.density_kg_m3[0])


def test_parse_rejects_missing_columns():
    with pytest.raises(ValueError, match="missing columns"):
        sw.parse_hapi_csv("Timestamp,Latitude_GD\n2020-01-01T00:00:00Z,50\n",
                          "SW_OPER_DNSAPOD_2_", "A", "pod")


def test_hapi_window_limit_enforced():
    # raises before any network/file access; raw_dir need not exist
    with pytest.raises(ValueError, match="150"):
        sw.fetch_hapi_window("SW_OPER_DNSAPOD_2_",
                             "2020-01-01T00:00:00Z", "2020-07-01T00:00:00Z",
                             Path("_nonexistent_tmp"))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def test_density_metrics_basic():
    ro = np.array([1e-13, 2e-13, 3e-13])
    rm = np.array([1.1e-13, 1.8e-13, 3.3e-13])
    m = dv.density_metrics(ro, rm)
    assert m["n"] == 3
    assert m["mbe"] == pytest.approx(np.mean(rm - ro))
    assert m["mae"] == pytest.approx(np.mean(np.abs(rm - ro)))
    assert m["rmse"] == pytest.approx(np.sqrt(np.mean((rm - ro) ** 2)))
    assert m["mape"] == pytest.approx(
        100 * np.mean(np.abs((rm - ro) / ro)))
    assert m["geomean_ratio"] == pytest.approx(
        float(np.exp(np.mean(np.log(rm / ro)))))


def test_density_metrics_nonpositive_and_nan():
    ro = np.array([1e-13, -1e-13, np.nan, 2e-13])
    rm = np.array([1.1e-13, 1e-13, 1e-13, np.nan])
    m = dv.density_metrics(ro, rm)
    assert m["n"] == 2           # pairs with any NaN excluded
    assert m["n_nonpositive"] == 1
    assert m["n_rel"] == 1       # only the positive-obs pair
    assert m["n_log"] == 1       # only both-positive pair


def test_density_metrics_empty():
    m = dv.density_metrics([], [])
    assert m["n"] == 0 and np.isnan(m["mbe"])


# ---------------------------------------------------------------------------
# QC
# ---------------------------------------------------------------------------

def _fake_env_match(n, ok=True):
    return {
        "env_ok": np.full(n, ok, dtype=bool),
        "env_reason": np.array([""] * n, dtype=object),
        "f107": np.full(n, 100.0), "f107a": np.full(n, 100.0),
        "ap": np.full(n, 10.0), "ap_a": np.full((n, 7), 10.0),
        "env_status": np.array(["definitive"] * n, dtype=object),
        "env_f107_status": np.array(["unknown"] * n, dtype=object),
        "env_flags": [()] * n,
        "env_utc": np.full(n, np.datetime64("2020-01-01T00:00:00"),
                           dtype="datetime64[us]"),
    }


def _obs(times=None, **kw):
    n = kw.pop("n", 3)
    times = times if times is not None else [
        _iso(2020, 6, 15, h) for h in range(n)]
    return _obs_from_csv(_pod_csv(times, **kw))


def test_qc_flags_anomalous_and_bad_density():
    obs = _obs(n=4, rho=[2e-13, -1e-13, 2e-13, 2e-13],
               flag=[0, 0, 1, 0])
    em = _fake_env_match(4)
    mask, counts = dv.qc_mask(obs, em)
    assert mask.tolist() == [True, False, False, True]
    assert counts["validity_flag_nominal"] == 1
    assert counts["density_finite_positive"] == 1


def test_qc_env_unavailable_excluded():
    obs = _obs(n=3)
    em = _fake_env_match(3)
    em["env_ok"][1] = False
    mask, counts = dv.qc_mask(obs, em)
    assert mask.tolist() == [True, False, True]
    assert counts["env_available"] == 1


def test_qc_strict_env_rejects_imputed_f107a():
    obs = _obs(n=3)
    em = _fake_env_match(3)
    em["env_flags"][1] = ("f107a_uses_imputed",)
    em["env_status"][2] = "nowcast"
    mask, counts = dv.qc_mask(obs, em, strict_env=True)
    assert mask.tolist() == [True, False, False]
    assert counts["env_definitive_only"] == 2


def test_qc_duplicate_times():
    obs = _obs(times=[_iso(2020, 6, 15), _iso(2020, 6, 15),
                      _iso(2020, 6, 15, 1)])
    mask, _ = dv.qc_mask(obs, _fake_env_match(3))
    assert mask.sum() == 2  # one duplicate removed


# ---------------------------------------------------------------------------
# Stratification + orbit-mean
# ---------------------------------------------------------------------------

def test_stratified_metrics_bins():
    obs = _obs(n=6, alt=[300e3, 300e3, 400e3, 400e3, 500e3, 500e3],
               lat=[0, 0, 0, 60, 0, -60])
    # _pod_csv uses scalar kw for all rows; build custom instead
    text = ("Timestamp,Latitude_GD,Longitude_GD,Height_GD,"
            "local_solar_time,density,density_orbitmean,validity_flag\n")
    data = [(300e3, 0), (300e3, 0), (400e3, 0), (400e3, 60),
            (500e3, 0), (500e3, -60)]
    for i, (a, la) in enumerate(data):
        text += (f"{_iso(2020, 6, 15, i)}, {la}, -100, {a}, 14, "
                 f"{2e-13 * (1 + 0.1 * i)}, 1.5e-13, 0\n")
    obs = _obs_from_csv(text)
    em = _fake_env_match(6)
    rm = np.full(6, 2.2e-13)
    mask = np.ones(6, dtype=bool)
    strata = dv.stratified_metrics(obs, rm, em, mask,
                                   altitude_edges=[250e3, 350e3, 450e3, 550e3],
                                   lat_edges=[-30, 30])
    alt_bins = {r["bin"]: r["n"] for r in strata["altitude_m"]}
    assert alt_bins.get("250000-350000") == 2
    assert alt_bins.get("350000-450000") == 2
    assert alt_bins.get("450000-550000") == 2


def test_orbitmean_comparison():
    # 2 orbits worth of 30 s samples at ~5700 s period
    times = []
    base = datetime(2020, 6, 15, tzinfo=timezone.utc)
    for k in range(380):  # ~3.2 h > 2 periods at ~96 min
        times.append((base + __import__('datetime').timedelta(
            seconds=30 * k)).strftime("%Y-%m-%dT%H:%M:%S.000Z"))
    obs = _obs(times=times, rho_om=1.5e-13)
    rm = np.full(obs.n, 2.0e-13)
    mask = np.ones(obs.n, dtype=bool)
    om_obs, om_mod, n_orb = dv.orbitmean_comparison(obs, rm, mask)
    assert n_orb >= 2
    assert om_obs[0] == pytest.approx(1.5e-13)
    assert om_mod[0] == pytest.approx(2.0e-13)


# ---------------------------------------------------------------------------
# Integration with Stage 9 series
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not SIM_CSV.exists(), reason="Stage 9 CSV absent")
def test_match_environment_real_series():
    series = sws.series_from_extended_csv(SIM_CSV)
    text = _pod_csv([_iso(2020, 6, 15, 12), _iso(2020, 6, 16, 12)])
    obs = _obs_from_csv(text)
    em = dv.match_environment(obs, series)
    assert em["env_ok"].all()
    assert np.isfinite(em["f107"]).all()
    assert em["ap_a"].shape == (2, 7)
    assert em["env_utc"][0].astype("datetime64[D]") == np.datetime64(
        "2020-06-15")


@pytest.mark.skipif(not SIM_CSV.exists(), reason="Stage 9 CSV absent")
def test_predict_density_real():
    series = sws.series_from_extended_csv(SIM_CSV)
    obs = _obs_from_csv(_pod_csv([_iso(2020, 6, 15, 12)]))
    em = dv.match_environment(obs, series)
    rho, state = dv.predict_density(obs, em, 0)
    assert np.isfinite(rho) and rho > 0
    assert state["rho_kg_m3"] == pytest.approx(rho)
    # alt above model domain -> NaN + error, never exception
    obs2 = _obs_from_csv(_pod_csv([_iso(2020, 6, 15, 12)], alt=2000e3))
    em2 = dv.match_environment(obs2, series)
    rho2, st2 = dv.predict_density(obs2, em2, 0)
    assert np.isnan(rho2) and "error" in st2
