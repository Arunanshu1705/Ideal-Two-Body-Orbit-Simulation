"""Stage 8 tests: time-varying space-weather series, provider, integration.

The synthetic series below is explicitly *not* observational data — it is a
controlled ramp/spike used to verify parsing, validation, interpolation
and boundary behaviour deterministically. One test embeds a real NOAA/NCEI
KP_AP record line (2017-09-08 storm) as a documented reference case.
"""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from orbit_sim.atmospheres import atmosphere as atm
from orbit_sim.atmospheres import space_weather as sw
from orbit_sim.atmospheres.space_weather import (
    EnvironmentDataExhaustedError, SpaceWeatherSeries,
    SpaceWeatherAtmosphereProvider, compute_f107a,
)
from orbit_sim.core.config import EARTH_RADIUS
from orbit_sim.integrators import reentry_integrator as ri
from orbit_sim.perturbations import drag_physics as dp
from orbit_sim.perturbations import reentry_analysis as ra
from orbit_sim.three_dimensional import orbits_3d, physics_3d as p3d

UTC = timezone.utc


def make_series(n=140, start="2016-01-01", f1070=100.0, ap0=10.0):
    """Synthetic series: f107 ramps +5/day, ap has a spike at day 60."""
    dates = np.array([np.datetime64(start) + np.timedelta64(i, "D")
                      for i in range(n)])
    f107 = f1070 + 0.5 * np.arange(n)
    ap = np.full(n, ap0)
    ap[60:63] = [50.0, 100.0, 60.0]
    ap3h = np.repeat(ap[:, None], 8, axis=1)
    # put the storm into the 12-15 UT slot of day 61
    ap3h[61, 4] = 200.0
    # Explicit constant f107a so lookups are valid across the whole
    # (short) synthetic series — the 81-day window would NaN the edges.
    return SpaceWeatherSeries.from_arrays(
        dates, f107, f107a=np.full(n, 120.0), ap=ap, ap3h=ap3h,
        source="synthetic-test", interp="step", boundary="raise")


def circ(alt_m, inc=45.0):
    a = EARTH_RADIUS + alt_m
    return orbits_3d.classical_elements_to_cartesian(
        a, 0.0, np.radians(inc), 0.7, 0.0, 0.0, mu=p3d.MU)


# ----------------------------------------------------------------------
# 1-2. Parsing / time-zone handling
# ----------------------------------------------------------------------

def test_utc_timestamp_parsing():
    s = make_series()
    v = s.values_at(datetime(2016, 1, 10, 0, 0, tzinfo=UTC))
    # day index 9; f107 is previous-day value = f107[8]
    assert v["day_index"] == 9
    assert v["f107"] == pytest.approx(100.0 + 0.5 * 8)
    assert v["ap"] == pytest.approx(10.0)


def test_timezone_aware_and_naive():
    s = make_series()
    aware = s.values_at(datetime(2016, 1, 10, 0, 0,
                                 tzinfo=timezone(timedelta(hours=2))))
    naive = s.values_at(datetime(2016, 1, 9, 22, 0))  # naive -> UTC
    # 2016-01-10 00:00+02:00 == 2016-01-09 22:00 UTC
    assert aware["utc"].hour == 22 and aware["day_index"] == naive["day_index"]
    assert aware["f107"] == naive["f107"]


def test_real_ngdc_record_parsing():
    # Genuine NOAA/NCEI KP_AP record: 2017-09-08 (storm day), Ap=106,
    # 3-hourly ap = [207,39,32,48,236,154,94,39], F10.7=118.5.
    real = ("1709082511148047435083736347487207 39 32 48236154 94 "
            "391061.98---118.50")
    assert len(real) == 71
    ap3 = [int(real[31 + 3 * j:34 + 3 * j]) for j in range(8)]
    assert ap3 == [207, 39, 32, 48, 236, 154, 94, 39]
    assert int(real[55:58]) == 106
    assert float(real[65:70]) == pytest.approx(118.5)


def test_real_dataset_file_parsing():
    """Parse the actual downloaded 2017 KP_AP file (skipped if absent)."""
    import pathlib
    raw = (pathlib.Path(__file__).resolve().parents[1]
           / "results" / "space_weather" / "data" / "raw"
           / "kp_ap_2017.txt")
    if not raw.exists():
        pytest.skip("raw KP_AP dataset not present")
    s = sw.SpaceWeatherSeries.from_files([raw])
    assert s.dates.size == 365
    # 2017-09-08 is day-of-year 251 -> index 250
    i = int(np.searchsorted(s.dates, np.datetime64("2017-09-08")))
    assert s.ap[i] == 106.0
    assert s.ap3h[i].max() == 236.0
    assert s.f107[i] == pytest.approx(118.5)


# ----------------------------------------------------------------------
# 3-4. Monotonic / duplicate rejection
# ----------------------------------------------------------------------

def test_nonconsecutive_dates_rejected():
    dates = np.array([np.datetime64("2016-01-01") + np.timedelta64(i, "D")
                      for i in range(140)])
    dates[70] += np.timedelta64(1, "D")  # introduce a gap
    with pytest.raises(ValueError, match="consecutive"):
        SpaceWeatherSeries.from_arrays(
            dates, np.full(140, 100.0), ap=np.full(140, 10.0),
            ap3h=np.full((140, 8), 10.0))


def test_duplicate_dates_rejected():
    dates = np.array([np.datetime64("2016-01-01") + np.timedelta64(i, "D")
                      for i in range(140)])
    dates[70] = dates[69]  # duplicate -> diff 0
    with pytest.raises(ValueError):
        SpaceWeatherSeries.from_arrays(
            dates, np.full(140, 100.0), ap=np.full(140, 10.0),
            ap3h=np.full((140, 8), 10.0))


# ----------------------------------------------------------------------
# 5-7. Invalid / missing values
# ----------------------------------------------------------------------

def test_invalid_f107_rejected():
    with pytest.raises(ValueError):
        SpaceWeatherSeries.from_arrays(
            make_series().dates, np.full(140, -5.0),
            ap=np.full(140, 10.0), ap3h=np.full((140, 8), 10.0))
    with pytest.raises(ValueError):
        SpaceWeatherSeries.from_arrays(
            make_series().dates, np.full(140, 5000.0),
            ap=np.full(140, 10.0), ap3h=np.full((140, 8), 10.0))


def test_invalid_ap_rejected():
    with pytest.raises(ValueError):
        SpaceWeatherSeries.from_arrays(
            make_series().dates, np.full(140, 100.0),
            ap=np.full(140, 500.0), ap3h=np.full((140, 8), 10.0))
    with pytest.raises(ValueError):
        SpaceWeatherSeries.from_arrays(
            make_series().dates, np.full(140, 100.0),
            ap=np.full(140, -1.0), ap3h=np.full((140, 8), 10.0))


def test_missing_value_not_substituted():
    s = make_series()
    s.f107[50] = np.nan
    s.f107a = compute_f107a(s.f107)  # NaN propagates through window
    with pytest.raises(EnvironmentDataExhaustedError):
        # day 50's f107a window [10..90] includes the NaN -> still finite?
        # f107a[50] is NaN only if any of days 10..90 missing -> yes.
        s.values_at(datetime(2016, 1, 1, tzinfo=UTC)
                    + timedelta(days=50, hours=12))


# ----------------------------------------------------------------------
# 8-10. Interpolation / boundary
# ----------------------------------------------------------------------

def test_linear_interpolation():
    dates = np.array([np.datetime64("2016-01-01") + np.timedelta64(i, "D")
                      for i in range(140)])
    f107 = np.full(140, 100.0); f107[10] = 200.0
    s = SpaceWeatherSeries.from_arrays(
        dates, f107, f107a=np.full(140, 120.0), ap=np.full(140, 10.0),
        ap3h=np.full((140, 8), 10.0), interp="linear")
    # linear between day 9 (100) and day 10 (200): at day10+0.5 -> 150
    v = s.values_at(datetime(2016, 1, 11, 12, 0, tzinfo=UTC))
    assert v["f107a"] == pytest.approx(120.0)  # constant f107a
    # f107 lookup uses previous day: at Jan 11 12:00, prev-day interp is
    # between Jan10 (200) and Jan11 (100) -> ~150
    assert 140.0 < v["f107"] < 160.0


def test_step_boundary_behavior():
    s = make_series()
    # Just before midnight: still day 9 values; just after: day 10.
    v_before = s.values_at(datetime(2016, 1, 10, 23, 59, tzinfo=UTC))
    v_after = s.values_at(datetime(2016, 1, 11, 0, 1, tzinfo=UTC))
    assert v_before["day_index"] == 9 and v_after["day_index"] == 10
    assert v_after["f107"] == pytest.approx(v_before["f107"] + 0.5)


def test_no_silent_extrapolation():
    s = make_series()
    with pytest.raises(EnvironmentDataExhaustedError):
        s.values_at(datetime(2015, 12, 31, tzinfo=UTC))
    with pytest.raises(EnvironmentDataExhaustedError):
        s.values_at(datetime(2016, 6, 1, tzinfo=UTC))
    # edge policy is explicit opt-in (explicit f107a so edges are valid)
    s_edge = SpaceWeatherSeries.from_arrays(
        s.dates, s.f107, f107a=np.full(s.dates.size, 120.0),
        ap=s.ap, ap3h=s.ap3h, interp="step", boundary="edge")
    v = s_edge.values_at(datetime(2030, 1, 1, tzinfo=UTC))
    assert np.isfinite(v["f107"])


# ----------------------------------------------------------------------
# 11-12. Reproducibility / t->UTC conversion
# ----------------------------------------------------------------------

def test_reproducible_lookup():
    s = make_series()
    t = datetime(2016, 3, 15, 7, 30, tzinfo=UTC)
    a = s.values_at(t); b = s.values_at(t)
    assert a == b


def test_provider_epoch_to_utc():
    s = make_series()
    ep = datetime(2016, 2, 1, 12, 0, tzinfo=UTC)
    prov = SpaceWeatherAtmosphereProvider(s, ep)
    assert prov.utc_at(0.0) == ep
    assert prov.utc_at(3600.0) == ep + timedelta(hours=1)
    env = prov.env_at(86400.0)
    assert env["utc"] == ep + timedelta(days=1)
    assert env["day_index"] == int(
        np.searchsorted(s.dates, np.datetime64("2016-02-02")))


# ----------------------------------------------------------------------
# 13-15. Dynamic inputs / coordinates / density sanity
# ----------------------------------------------------------------------

def test_dynamic_inputs_change_with_time():
    s = make_series()
    ep = datetime(2016, 2, 1, tzinfo=UTC)
    prov = SpaceWeatherAtmosphereProvider(s, ep)
    r = np.array([EARTH_RADIUS + 400e3, 0.0, 0.0])
    rho_early = prov.density(0.0, r)
    rho_late = prov.density(30 * 86400.0, r)  # ~Mar 2: ap spike day
    assert np.isfinite(rho_early) and np.isfinite(rho_late)
    assert rho_late > rho_early  # storm-time density enhancement


def test_geographic_coords_change_with_position():
    s = make_series()
    ep = datetime(2016, 2, 1, tzinfo=UTC)
    prov = SpaceWeatherAtmosphereProvider(s, ep)
    r1 = np.array([EARTH_RADIUS + 400e3, 0.0, 0.0])
    r2 = np.array([0.0, EARTH_RADIUS + 400e3, 0.0])
    g1 = prov.geodetic_point(0.0, r1)
    g2 = prov.geodetic_point(0.0, r2)
    assert g1[:2] != pytest.approx(g2[:2])
    # and with time (Earth rotation) at fixed ECI position
    g3 = prov.geodetic_point(3600.0, r1)
    assert g3[1] != pytest.approx(g1[1])


def test_density_finite_positive_in_domain():
    s = make_series()
    ep = datetime(2016, 2, 1, tzinfo=UTC)
    prov = SpaceWeatherAtmosphereProvider(s, ep)
    for alt in (150e3, 300e3, 600e3):
        r = np.array([EARTH_RADIUS + alt, 0.0, 0.0])
        rho = prov.density(12345.0, r)
        assert np.isfinite(rho) and rho > 0.0
    # ap-history mode equals daily mode far from storm? Just check both run.
    prov_h = SpaceWeatherAtmosphereProvider(s, ep, use_ap_history=True)
    rho_h = prov_h.density(61 * 86400.0 + 43200.0,
                           np.array([EARTH_RADIUS + 400e3, 0, 0]))
    assert np.isfinite(rho_h) and rho_h > 0.0


# ----------------------------------------------------------------------
# 16-18. Backward compatibility
# ----------------------------------------------------------------------

def test_constant_msis_unchanged():
    """Constant provider path must not pass flags/ap_a (Stage 6 behaviour)."""
    cfg = atm.NRLMSISE00Config(epoch=datetime(2016, 2, 1, tzinfo=UTC),
                               f107=140.0, f107a=135.0, ap=10.0)
    prov = atm.NRLMSISE00AtmosphereProvider(cfg)
    r = np.array([EARTH_RADIUS + 400e3, 0.0, 0.0])
    rho_prov = prov.density(0.0, r)
    lat, lon, alt = prov.geodetic_point(0.0, r)
    st = atm.nrlmsise00_state(cfg.epoch, alt, lat, lon,
                              f107=140.0, f107a=135.0, ap=10.0)
    assert rho_prov == pytest.approx(st["rho_kg_m3"], rel=1e-12)


def test_exponential_unchanged():
    rho = atm.atmospheric_density(
        400e3, config=atm.get_atmosphere_config("nominal"))
    assert rho == pytest.approx(3.725e-12)


def test_drag_uses_dynamic_density():
    s = make_series()
    ep = datetime(2016, 2, 1, tzinfo=UTC)
    prov = SpaceWeatherAtmosphereProvider(s, ep)
    st = circ(400e3)
    a_drag = dp.drag_acceleration_3d(
        st[:3], st[3:], atmosphere_fn=prov.density, t=1000.0,
        sat_config=dp.SatelliteDragConfig())
    assert np.all(np.isfinite(a_drag))
    assert np.linalg.norm(a_drag) > 0.0
    # sanity: same order as constant-MSIS drag at 400 km (~1e-8 m/s^2)
    assert 1e-10 < np.linalg.norm(a_drag) < 1e-6


# ----------------------------------------------------------------------
# 19-20. Re-entry path + energy/work consistency with dynamic atmosphere
# ----------------------------------------------------------------------

def test_reentry_event_with_dynamic_atmosphere():
    s = make_series()
    ep = datetime(2016, 2, 1, tzinfo=UTC)
    prov = SpaceWeatherAtmosphereProvider(s, ep)
    res = ri.propagate_rk45_reentry(
        circ(300e3), 5 * 86400.0, rtol=1e-6, epoch=ep,
        atmosphere_fn=prov.density,
        sat_config=dp.SatelliteDragConfig())
    assert res.status in ("reentry", "no_event")


def test_energy_work_consistent_dynamic():
    """J2-free run: mechanical energy change == integrated drag work."""
    s = make_series()
    ep = datetime(2016, 2, 1, tzinfo=UTC)
    prov = SpaceWeatherAtmosphereProvider(s, ep)
    sat = dp.SatelliteDragConfig()
    # rtol=1e-8 (production): RK45 energy drift is negligible vs drag.
    # (At rtol=1e-6 the non-symplectic secular drift ~73 kJ/kg over 10 d
    # swamps the ~4 kJ drag signal — measured, documented in Stage 8.)
    res = ri.propagate_rk45_reentry(
        circ(400e3), 10 * 86400.0, rtol=1e-8, epoch=ep,
        include_j2=False, atmosphere_fn=prov.density, sat_config=sat)
    assert res.status in ("reentry", "no_event")
    ana = ra.analyze_reentry(
        res, epoch=ep, sat_config=sat, atmosphere_fn=prov.density)
    W = ana.summary["integrated_drag_work_J_per_kg"]
    assert W < 0
    # J2 is disabled in the propagation, so the *Keplerian* specific energy
    # change must equal the integrated drag work. (analyze_reentry's
    # epsilon includes the J2 potential, whose ~50 kJ/kg oscillation would
    # swamp the drag signal — evaluate j2=0 energy directly.)
    t_end = res.t_event if np.isfinite(res.t_event) else res.sol.t[-1]
    y0, y1 = res.sol.sol(0.0), res.sol.sol(t_end)
    eps = lambda y: p3d.specific_energy_3d(
        y[:3], y[3:], mu=p3d.MU, j2=0.0, include_j2=False)
    dE_kep = eps(y1) - eps(y0)
    assert dE_kep < 0
    assert 0.9 < abs(W / dE_kep) < 1.1


def test_environment_exhausted_status():
    """A run past the series end reports environment_data_exhausted."""
    s = make_series(n=100)  # f107a valid only for indices 40..59
    ep = datetime(2016, 2, 20, tzinfo=UTC)  # index 50 -> ~9 days coverage
    prov = SpaceWeatherAtmosphereProvider(s, ep)
    # rtol=1e-7: lifetime ~1 yr >> ~7 weeks of remaining coverage, so the
    # run must hit the series end first (rtol=1e-5 would re-enter in days).
    res = ri.propagate_rk45_reentry(
        circ(400e3), 60 * 86400.0, rtol=1e-7, epoch=ep,
        atmosphere_fn=prov.density,
        sat_config=dp.SatelliteDragConfig())
    assert res.status == "environment_data_exhausted"
    assert not np.isfinite(res.t_event)


def test_ap_history_changes_density():
    """Switch-9 Ap-history mode must differ from daily-Ap mode at a storm."""
    s = make_series()
    ep = datetime(2016, 3, 1, tzinfo=UTC)  # day 60 spike inside series
    prov_daily = SpaceWeatherAtmosphereProvider(s, ep, use_ap_history=False)
    prov_hist = SpaceWeatherAtmosphereProvider(s, ep, use_ap_history=True)
    r = np.array([EARTH_RADIUS + 350e3, 0.0, 0.0])
    t_storm = (datetime(2016, 3, 2, 12, 0, tzinfo=UTC)
               - ep).total_seconds()
    rho_d = prov_daily.density(t_storm, r)
    rho_h = prov_hist.density(t_storm, r)
    assert np.isfinite(rho_d) and np.isfinite(rho_h)
    assert rho_d != pytest.approx(rho_h, rel=1e-9)
