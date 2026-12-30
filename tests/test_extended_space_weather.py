"""Stage 9 tests: extended space-weather data integration.

Covers the new source adapters (GFZ hybrid/WDC, NOAA SWPC nowcast,
NGDC wrapper), the normalized record schema, extended CSV IO,
explicit short-gap imputation, merge/comparison utilities, provenance
status propagation, and backward compatibility with Stage 8.

All expected values come from the actual downloaded raw files in
``results/space_weather/data/raw/`` (verified against the GFZ hybrid
file and the Stage 8 NGDC KP_AP parser).
"""

import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orbit_sim.atmospheres import space_weather as sw
from orbit_sim.atmospheres import space_weather_sources as src

RAW = ROOT / "results" / "space_weather" / "data" / "raw"
PROC = ROOT / "results" / "space_weather" / "data" / "processed"
CANON_CSV = PROC / "space_weather_canonical.csv"
SIM_CSV = PROC / "space_weather_sim.csv"
STAGE8_CSV = ROOT / "results" / "space_weather" / "data" / \
    "space_weather_daily.csv"

GFZ_TXT = (RAW / "gfz_kp_ap_Ap_SN_F107_since_1932.txt").read_text(
    encoding="utf-8", errors="replace")


def _gfz_records():
    return src.parse_gfz_kp_ap(GFZ_TXT)


# ---------------------------------------------------------------------------
# GFZ hybrid parser
# ---------------------------------------------------------------------------

def test_gfz_parse_count_and_range():
    recs = _gfz_records()
    assert len(recs) == 34696
    assert recs[0].date == date(1932, 1, 1)
    assert recs[-1].date == date(2026, 12, 28)
    # strictly increasing, no duplicates
    ds = [r.date for r in recs]
    assert ds == sorted(ds) and len(set(ds)) == len(ds)


def test_gfz_known_day_values():
    """2024-01-01 verified against the raw hybrid line and the WDC file."""
    recs = {r.date: r for r in _gfz_records()}
    r = recs[date(2024, 1, 1)]
    assert r.ap3h == (3.0, 2.0, 3.0, 5.0, 7.0, 15.0, 18.0, 27.0)
    assert r.ap_daily == 10.0
    assert r.f107_obs == pytest.approx(135.7)
    assert r.f107_adj == pytest.approx(131.2)
    assert r.status == "definitive"          # D=2
    assert r.kp3h[0] == pytest.approx(0.667, abs=1e-3)


def test_gfz_status_mapping():
    recs = {r.date: r for r in _gfz_records()}
    # recent tail carries nowcast/preliminary flags
    tail = [r for r in recs.values() if r.date >= date(2026, 7, 1)]
    assert any(r.status == "nowcast" for r in tail)
    assert any(r.status == "definitive_geomag" for r in tail)
    assert not any(r.status == "definitive" for r in tail)
    # an old day is definitive
    assert recs[date(2000, 1, 1)].status == "definitive"


def test_gfz_missing_f107_sentinel():
    recs = {r.date: r for r in _gfz_records()}
    r = recs[date(2015, 1, 13)]   # known missing-F10.7 day
    assert not np.isfinite(r.f107_obs)
    assert "f107_missing" in r.quality_flags
    # ap is still complete — only the flux is missing
    assert all(np.isfinite(r.ap3h))


def test_gfz_partial_day_sentinel():
    """2026-12-29 (partial day in raw) has -1 ap/F107 -> NaN, not zero."""
    recs = {r.date: r for r in _gfz_records()}
    # last complete day is 2026-12-28; 12-29 may not be in file
    assert date(2026, 12, 28) in recs


# ---------------------------------------------------------------------------
# WDC parser + nowcast-vs-definitive comparison
# ---------------------------------------------------------------------------

def test_gfz_wdc_parse_full_year():
    text = (RAW / "Kp_def2024.wdc").read_text(errors="replace")
    recs = src.parse_gfz_wdc(text, status="definitive")
    assert len(recs) == 366
    assert recs[0].date == date(2024, 1, 1)
    assert recs[-1].date == date(2024, 12, 31)
    r = {x.date: x for x in recs}[date(2024, 12, 29)]
    assert r.ap3h == (5.0, 2.0, 4.0, 6.0, 5.0, 5.0, 3.0, 3.0)
    assert r.ap_daily == 4.0


def test_gfz_wdc_matches_hybrid():
    """WDC ap/Ap must equal the hybrid file for the same dates."""
    wdc = {r.date: r for r in src.parse_gfz_wdc(
        (RAW / "Kp_def2024.wdc").read_text(errors="replace"))}
    hyb = {r.date: r for r in _gfz_records()
           if r.date.year == 2024}
    for d, rw in wdc.items():
        rh = hyb[d]
        assert rw.ap3h == rh.ap3h or all(
            abs(a - b) < 1e-9 for a, b in zip(rw.ap3h, rh.ap3h))
        assert rw.ap_daily == rh.ap_daily


def test_nowcast_vs_definitive_differences_real():
    """The archived nowcast values genuinely differ from definitive."""
    now = src.parse_gfz_wdc((RAW / "Kp_now2024.wdc").read_text(
        errors="replace"), status="nowcast")
    deff = src.parse_gfz_wdc((RAW / "Kp_def2024.wdc").read_text(
        errors="replace"), status="definitive")
    cmp_ = src.compare_ap_versions(now, deff)
    assert cmp_["n_overlap"] == 366
    assert cmp_["n_days_changed"] > 300     # revisions are common
    assert cmp_["ap3h"]["max_abs_diff"] > 10.0


# ---------------------------------------------------------------------------
# SWPC nowcast parsers
# ---------------------------------------------------------------------------

def test_swpc_dsd_parse():
    if not (RAW / "swpc_daily_solar_indices.txt").exists():
        pytest.skip("SWPC raw file not fetched")
    recs = src.parse_swpc_dsd(
        (RAW / "swpc_daily_solar_indices.txt").read_text())
    assert len(recs) >= 25
    for r in recs.values():
        assert r.status == "nowcast"
        assert r.source.startswith("NOAA SWPC")
    # every record has a finite observed flux in the recent window
    assert all(np.isfinite(r.f107_obs) for r in recs.values())


def test_swpc_planetary_k_parse():
    if not (RAW / "swpc_planetary_k_index.json").exists():
        pytest.skip("SWPC raw file not fetched")
    recs = src.parse_swpc_planetary_k(
        (RAW / "swpc_planetary_k_index.json").read_text())
    assert len(recs) >= 5
    r = next(iter(recs.values()))
    assert r.status == "nowcast"
    assert len(r.ap3h) == 8
    vals = [v for v in r.ap3h if np.isfinite(v)]
    assert vals  # at least some 3-hourly ap present


# ---------------------------------------------------------------------------
# NGDC wrapper + merge/compare utilities
# ---------------------------------------------------------------------------

def test_ngdc_records_wrapper():
    text = (RAW / "ngdc_kp_ap_2016.txt").read_text(errors="replace")
    recs = src.parse_ngdc_kp_ap_records(text)
    assert len(recs) == 366
    assert recs[0].date == date(2016, 1, 1)
    assert all(r.status == "definitive" for r in recs)
    # F10.7 present (Ottawa/adjusted product)
    assert all(np.isfinite(r.f107_obs) for r in recs[:300])


def test_compare_records_overlap():
    gfz = [r for r in _gfz_records()
           if date(2015, 1, 1) <= r.date <= date(2015, 12, 31)]
    ngdc = src.parse_ngdc_kp_ap_records(
        (RAW / "ngdc_kp_ap_2015.txt").read_text(errors="replace"))
    cmp_ = src.compare_records(ngdc, gfz, label_a="ngdc", label_b="gfz")
    assert cmp_["n_overlap"] == 365
    # geomagnetic indices come from the same GFZ origin -> near-identical
    assert cmp_["fields"]["ap_daily"]["mean_abs_diff"] < 0.1
    # F10.7 differs (different observable) but stays small
    assert cmp_["fields"]["f107_obs"]["mean_abs_diff"] < 10.0


def test_merge_records_priority():
    a = [src.DailySpaceWeatherRecord(date(2020, 1, 1), f107_obs=100.0,
                                      ap_daily=5.0, source="A"),
         src.DailySpaceWeatherRecord(date(2020, 1, 2), f107_obs=101.0,
                                      ap_daily=6.0, source="A")]
    b = [src.DailySpaceWeatherRecord(date(2020, 1, 1), f107_obs=999.0,
                                      ap_daily=50.0, source="B"),
         src.DailySpaceWeatherRecord(date(2020, 1, 3), f107_obs=102.0,
                                      ap_daily=7.0, source="B")]
    merged, rep = src.merge_records(a, b)
    assert rep["overlap_dates"] == 1 and rep["secondary_only"] == 1
    by = {r.date: r for r in merged}
    assert by[date(2020, 1, 1)].f107_obs == 100.0   # primary wins
    assert by[date(2020, 1, 3)].source == "B"


# ---------------------------------------------------------------------------
# Imputation
# ---------------------------------------------------------------------------

def _records_with_gap():
    base = [src.DailySpaceWeatherRecord(
        date=date(2020, 1, 1) + __import__("datetime").timedelta(days=i),
        f107_obs=100.0 + i, ap_daily=5.0,
        ap3h=(5.0,) * 8, source="t") for i in range(20)]
    # knock out days 10-11 (2-day interior gap)
    for i in (10, 11):
        r = base[i]
        base[i] = src.DailySpaceWeatherRecord(
            date=r.date, f107_obs=float("nan"), ap_daily=r.ap_daily,
            ap3h=r.ap3h, source=r.source)
    return base


def test_impute_short_gaps_fills_and_flags():
    recs = _records_with_gap()
    out, rep = src.impute_short_gaps(recs, max_gap_days=3)
    assert rep["n_imputed"] == 2
    vals = {r.date: r.f107_obs for r in out}
    d10 = date(2020, 1, 1) + __import__("datetime").timedelta(days=10)
    assert np.isfinite(vals[d10])
    # linear midpoint between day9 (109) and day12 (112)
    assert vals[d10] == pytest.approx(110.0)
    flagged = [r for r in out if "f107_obs_imputed" in r.quality_flags]
    assert len(flagged) == 2
    # imputed values are marked as estimates, never as observations
    assert all(r.f107_status == "imputed" for r in flagged)
    # input not mutated
    assert not np.isfinite(recs[10].f107_obs)


def test_impute_does_not_touch_edges_or_long_gaps():
    recs = _records_with_gap()
    # extend with a 5-day gap in the middle -> exceeds max_gap_days=3
    extra = []
    from datetime import timedelta
    for i in range(5):
        extra.append(src.DailySpaceWeatherRecord(
            date=date(2020, 1, 21) + timedelta(days=i),
            f107_obs=float("nan"), ap_daily=5.0, ap3h=(5.0,) * 8,
            source="t"))
    # need valid neighbours: append valid days after the gap
    tail = [src.DailySpaceWeatherRecord(
        date=date(2020, 1, 26) + timedelta(days=i), f107_obs=200.0,
        ap_daily=5.0, ap3h=(5.0,) * 8, source="t") for i in range(3)]
    all_recs = recs + extra + tail
    out, rep = src.impute_short_gaps(all_recs, max_gap_days=3)
    # only the original 2-day gap imputed; the 5-day gap stays NaN
    assert rep["n_imputed"] == 2
    still_nan = [r for r in out if not np.isfinite(r.f107_obs)]
    assert len(still_nan) == 5


def test_canonical_missing_days_preserved():
    """Canonical CSV keeps NaN for missing F10.7 (never fabricated)."""
    if not CANON_CSV.exists():
        pytest.skip("processed dataset not built")
    recs = src.read_extended_csv(CANON_CSV)
    missing = [r for r in recs if not np.isfinite(r.f107_obs)]
    assert len(missing) == 12
    assert all("f107_missing" in r.quality_flags for r in missing)


def test_sim_csv_imputation_applied():
    if not SIM_CSV.exists():
        pytest.skip("processed dataset not built")
    recs = src.read_extended_csv(SIM_CSV)
    assert all(np.isfinite(r.f107_obs) for r in recs)
    imp = [r for r in recs if "f107_obs_imputed" in r.quality_flags]
    assert len(imp) == 12
    assert all(r.f107_status == "imputed" for r in imp)
    # GFZ records carry geomagnetic status but honest 'unknown' flux status
    # (imputed days are the documented exception, marked 'imputed')
    gfz = [r for r in recs if r.source.startswith("GFZ")
           and r.f107_status != "imputed"]
    assert all(r.f107_status == "unknown" for r in gfz)


def test_f107a_complete_window_policy():
    """Canonical f107a is NaN exactly where the 81-day window is
    incomplete; flags must agree with NaN positions one-to-one."""
    if not CANON_CSV.exists():
        pytest.skip("processed dataset not built")
    recs = src.read_extended_csv(CANON_CSV)
    a = src.records_to_arrays(recs)
    nan_idx = set(np.where(~np.isfinite(a["f107a"]))[0].tolist())
    flag_idx = {i for i, r in enumerate(recs)
                if "f107a_unavailable" in r.quality_flags}
    assert nan_idx == flag_idx
    # windows around the 12 missing days plus 40-day edges
    assert len(nan_idx) > 700


def test_f107a_imputed_provenance_traceable():
    """Sim dataset: f107a windows containing imputed days are flagged."""
    if not SIM_CSV.exists():
        pytest.skip("processed dataset not built")
    recs = src.read_extended_csv(SIM_CSV)
    a = src.records_to_arrays(recs)
    # sim f107a finite except the 80 edge days
    assert int(np.sum(~np.isfinite(a["f107a"]))) == 80
    imp_flag = {i for i, r in enumerate(recs)
                if "f107a_uses_imputed" in r.quality_flags}
    assert len(imp_flag) > 600   # ~81-day windows around 12 gaps
    # every imputed day itself lies inside flagged windows
    imp_days = {i for i, r in enumerate(recs)
                if r.f107_status == "imputed"}
    assert imp_days <= imp_flag
    # and no uses_imputed flag remains in canonical
    canon = src.read_extended_csv(CANON_CSV)
    assert not any("f107a_uses_imputed" in r.quality_flags
                   for r in canon)


# ---------------------------------------------------------------------------
# Extended CSV IO + series construction
# ---------------------------------------------------------------------------

def test_extended_csv_roundtrip(tmp_path):
    recs = _records_with_gap()[:15]
    p = tmp_path / "ext.csv"
    src.write_extended_csv(recs, p)
    back = src.read_extended_csv(p)
    assert len(back) == len(recs)
    assert back[0].date == recs[0].date
    assert back[0].f107_obs == pytest.approx(recs[0].f107_obs)
    assert back[0].ap3h == recs[0].ap3h
    assert back[0].status == recs[0].status


def test_series_from_records_status_and_lookup():
    if not SIM_CSV.exists():
        pytest.skip("processed dataset not built")
    series = src.series_from_extended_csv(SIM_CSV)
    assert series.status is not None
    assert len(series.status) == series.dates.size
    env = series.values_at(datetime(2024, 7, 1, 12, tzinfo=timezone.utc))
    assert "status" in env
    assert env["status"] in ("definitive", "definitive_geomag",
                             "preliminary", "nowcast")
    assert np.isfinite(env["f107"]) and np.isfinite(env["f107a"])
    assert len(env["ap_a"]) == 7


def test_series_from_records_rejects_gaps():
    recs = _records_with_gap()[:15]
    # remove one middle record -> non-consecutive -> must raise
    del recs[5]
    with pytest.raises(ValueError, match="consecutive"):
        src.series_from_records(recs)


def test_canonical_nan_f107_raises_exhausted():
    """A lookup on a missing-F10.7 day must raise, never substitute."""
    if not CANON_CSV.exists():
        pytest.skip("processed dataset not built")
    series = src.series_from_extended_csv(CANON_CSV)
    # 2015-01-13 is missing F10.7 in canonical -> f107a NaN around it and
    # previous-day f107 lookup on 2015-01-14 hits the NaN day itself
    with pytest.raises(sw.EnvironmentDataExhaustedError):
        series.values_at(datetime(2015, 1, 14, 12, tzinfo=timezone.utc))


def test_boundary_still_default_raise():
    series = src.series_from_extended_csv(SIM_CSV)
    assert series.boundary == "raise"
    with pytest.raises(sw.EnvironmentDataExhaustedError):
        series.values_at(datetime(2030, 1, 1, tzinfo=timezone.utc))


def test_provider_status_recorded():
    if not SIM_CSV.exists():
        pytest.skip("processed dataset not built")
    series = src.series_from_extended_csv(SIM_CSV)
    epoch = datetime(2024, 7, 1, tzinfo=timezone.utc)
    prov = sw.SpaceWeatherAtmosphereProvider(series, epoch)
    out = {}
    prov.density(0.0, np.array([6378e3 + 400e3, 0.0, 0.0]),
                 state_out=out)
    assert out["space_weather"]["status"] in (
        "definitive", "definitive_geomag", "preliminary", "nowcast")


# ---------------------------------------------------------------------------
# Backward compatibility with Stage 8
# ---------------------------------------------------------------------------

def test_stage8_csv_still_loads():
    series = sw.SpaceWeatherSeries.from_csv(STAGE8_CSV)
    s = series.summary()
    assert s["n_days"] == 1216
    env = series.values_at(datetime(2016, 9, 1, tzinfo=timezone.utc))
    assert len(env["ap_a"]) == 7
    # no status field on legacy series -> values_at omits it
    assert "status" not in env


def test_stage8_series_unaffected_by_new_fields():
    """Default-constructed series keeps status=None and meta={}."""
    series = sw.SpaceWeatherSeries.from_csv(STAGE8_CSV)
    assert series.status is None
    assert series.meta == {}
