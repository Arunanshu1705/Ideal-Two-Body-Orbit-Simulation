"""Stage 9: extended space-weather dataset experiments A–G.

Builds on the Stage 8 framework (``space_weather_experiments.run_case``)
without modifying orbital physics.  Canonical dataset: GFZ Potsdam hybrid
file (2010-01-01 -> present); simulation CSV uses explicitly flagged
short-gap F10.7 imputation.  NOAA/NCEI KP_AP retained for overlap checks.

Experiments
-----------
A  coverage/quality comparison: Stage 8 dataset vs extended dataset
B  overlapping-provider comparison (NOAA/NCEI vs GFZ indices + density)
C  historical-epoch re-entry runs on the extended dataset
   (2015-18 GFZ cross-check, 2019-21, 2022-24, recent)
D  definitive vs nowcast geomagnetic indices (GFZ WDC archives) —
   index-level deltas plus two propagations over 2024
E  continuous-coverage test across the Stage 8/9 boundary (2018-05-01)
F  F10.7 source comparison (GFZ obs vs adj vs NOAA Ottawa) at density level
G  environmental-data exhaustion on the extended dataset

Outputs under ``results/space_weather_extended/`` to keep Stage 8
outputs untouched; CSV/metadata mirror the Stage 8 layout.
"""

import csv
import json
import time
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from orbit_sim.atmospheres import space_weather as sw
from orbit_sim.atmospheres import space_weather_sources as src
from orbit_sim.atmospheres import atmosphere as atm
from orbit_sim.core.config import EARTH_RADIUS
from orbit_sim.experiments import space_weather_experiments as s8
from orbit_sim.three_dimensional import orbits_3d, physics_3d as p3d

ROOT = Path(__file__).resolve().parents[3]
SW8 = ROOT / "results" / "space_weather"
OUT = ROOT / "results" / "space_weather_extended"
DATA_DIR = OUT / "data"
CSV_DIR = OUT / "csv"
META_DIR = OUT / "metadata"
COMP_DIR = SW8 / "source_comparison"   # shared comparison outputs

PROC = SW8 / "data" / "processed"
CANON_CSV = PROC / "space_weather_canonical.csv"
SIM_CSV = PROC / "space_weather_sim.csv"
NOWCAST_CSV = PROC / "swpc_nowcast.csv"
STAGE8_CSV = SW8 / "data" / "space_weather_daily.csv"
RAW = SW8 / "data" / "raw"

RTOL = s8.RTOL
T_MAX_S = s8.T_MAX_S
H_REENTRY_M = s8.H_REENTRY_M
BASE_SAT = s8.BASE_SAT


# ----------------------------------------------------------------------
# Loading helpers
# ----------------------------------------------------------------------

def load_sim_series():
    return src.series_from_extended_csv(SIM_CSV)


def load_canonical_records(start=None, end=None):
    recs = src.read_extended_csv(CANON_CSV)
    if start is not None:
        recs = [r for r in recs if r.date >= start]
    if end is not None:
        recs = [r for r in recs if r.date <= end]
    return recs


def _records_with_ap(records, ap_by_date):
    """Return records with ap_daily/ap3h replaced by ``ap_by_date``."""
    out = []
    for r in records:
        rep = ap_by_date.get(r.date)
        if rep is None:
            out.append(r)
        else:
            ap3h, ap_daily = rep
            out.append(src.DailySpaceWeatherRecord(
                date=r.date, f107_obs=r.f107_obs, f107_adj=r.f107_adj,
                ap_daily=ap_daily, ap3h=ap3h, kp3h=r.kp3h,
                status="nowcast", f107_status=r.f107_status,
                quality_flags=r.quality_flags +
                ("geomag_nowcast_substituted",), source=r.source))
    return out


# ----------------------------------------------------------------------
# Experiment A: coverage / quality comparison (data-level, fast)
# ----------------------------------------------------------------------

def experiment_A_coverage():
    """Stage 8 dataset vs extended canonical/sim datasets."""
    s8_series = sw.SpaceWeatherSeries.from_csv(STAGE8_CSV)
    canon = src.read_extended_csv(CANON_CSV)
    sim = src.read_extended_csv(SIM_CSV)

    def _stats(recs_or_series):
        if isinstance(recs_or_series, sw.SpaceWeatherSeries):
            d = [str(x) for x in recs_or_series.dates]
            return {"n_days": len(d), "start": d[0], "end": d[-1]}
        ds = [r.date for r in recs_or_series]
        return {"n_days": len(ds), "start": str(ds[0]), "end": str(ds[-1])}

    def _missing_f107(recs):
        return [str(r.date) for r in recs
                if not np.isfinite(r.f107_obs)]

    def _status_counts(recs):
        c = {}
        for r in recs:
            c[r.status] = c.get(r.status, 0) + 1
        return c

    row = {
        "experiment": "A_coverage",
        "stage8_dataset": _stats(s8_series),
        "canonical_dataset": _stats(canon),
        "sim_dataset": _stats(sim),
        "canonical_status_counts": _status_counts(canon),
        "canonical_missing_f107_dates": _missing_f107(canon),
        "sim_imputed_dates": [
            str(r.date) for r in sim
            if "f107_obs_imputed" in r.quality_flags],
        "boundary_2018_05_01": {
            "stage8_end_exclusive": "2018-05-01",
            "canonical_has_day": any(r.date == date(2018, 5, 1)
                                     for r in canon),
            "sim_has_day": any(r.date == date(2018, 5, 1) for r in sim),
        },
    }
    return row


# ----------------------------------------------------------------------
# Experiment B: overlapping provider comparison
# ----------------------------------------------------------------------

def experiment_B_provider_comparison(series=None, verbose=True):
    """Index-level NOAA-vs-GFZ stats + density comparison on overlap."""
    comp_path = COMP_DIR / "ngdc_vs_gfz_overlap.json"
    index_stats = json.loads(comp_path.read_text()) \
        if comp_path.exists() else None

    # Density comparison: NOAA series vs GFZ series at identical epochs.
    s8_series = sw.SpaceWeatherSeries.from_csv(STAGE8_CSV)
    gfz_series = series or load_sim_series()
    epoch = datetime(2016, 9, 1, tzinfo=timezone.utc)
    rows = []
    for alt_km in (200.0, 300.0, 400.0):
        r_vec = np.array([EARTH_RADIUS + alt_km * 1e3, 0.0, 0.0])
        for t_days in (0.0, 90.0, 200.0):
            t = t_days * 86400.0
            try:
                p8 = sw.SpaceWeatherAtmosphereProvider(s8_series, epoch)
                rho8 = p8.density(t, r_vec)
            except Exception:
                rho8 = float("nan")
            try:
                pg = sw.SpaceWeatherAtmosphereProvider(gfz_series, epoch)
                rhog = pg.density(t, r_vec)
            except Exception:
                rhog = float("nan")
            rows.append({"alt_km": alt_km, "t_days": t_days,
                         "rho_noaa": rho8, "rho_gfz": rhog,
                         "rel_diff": (rhog - rho8) / rho8
                         if np.isfinite(rho8) and rho8 != 0 else float("nan")})
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    with open(CSV_DIR / "provider_density_comparison.csv", "w",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    return {"experiment": "B_provider_comparison",
            "index_stats": index_stats, "density_rows": rows}


# ----------------------------------------------------------------------
# Experiment C: historical epoch re-entry runs
# ----------------------------------------------------------------------

def experiment_C_epochs(verbose=True, series=None):
    """Re-entry runs from different historical epochs on extended data."""
    series = series or load_sim_series()
    st = s8.circular_state()
    rows = []
    epochs = [
        ("C_epoch_2015_2018_gfz", datetime(2015, 3, 1, tzinfo=timezone.utc),
         "cross-check vs Stage 8 NOAA run (same epoch/physics)"),
        ("C_epoch_2019_2021", datetime(2019, 3, 1, tzinfo=timezone.utc),
         "solar-minimum approach"),
        ("C_epoch_2022_2024", datetime(2022, 6, 1, tzinfo=timezone.utc),
         "declining phase of cycle 25"),
        ("C_epoch_recent", datetime(2025, 8, 1, tzinfo=timezone.utc),
         "most recent period; may exhaust data"),
    ]
    for tag, epoch, note in epochs:
        prov = sw.SpaceWeatherAtmosphereProvider(series, epoch)
        _, _, row = s8.run_case(
            tag, st, atmosphere_fn=prov.density, epoch=epoch,
            save_traj=(tag == "C_epoch_recent"), verbose=verbose,
            extra_meta={"experiment": "C_epoch", "epoch_note": note,
                        "dataset": "space_weather_sim.csv (GFZ+imputed)"})
        rows.append(row)
    return rows


# ----------------------------------------------------------------------
# Experiment D: definitive vs nowcast geomagnetic indices
# ----------------------------------------------------------------------

def _nowcast_ap_table(year):
    """date -> (ap3h tuple, ap_daily) from Kp_now{year}.wdc."""
    p = RAW / f"Kp_now{year}.wdc"
    recs = src.parse_gfz_wdc(p.read_text(errors="replace"),
                             source=f"GFZ Kp_now{year}", status="nowcast")
    return {r.date: (r.ap3h, r.ap_daily) for r in recs}


def experiment_D_definitive_vs_nowcast(verbose=True, series=None):
    """Index deltas (all years) + two 2024 propagations."""
    # 1) index-level comparison across all available WDC years
    comparisons = {}
    for y in range(2019, 2027):
        pn, pd_ = RAW / f"Kp_now{y}.wdc", RAW / f"Kp_def{y}.wdc"
        if not (pn.exists() and pd_.exists()):
            continue
        now = src.parse_gfz_wdc(pn.read_text(errors="replace"),
                                status="nowcast")
        deff = src.parse_gfz_wdc(pd_.read_text(errors="replace"),
                                 status="definitive")
        comparisons[str(y)] = src.compare_ap_versions(now, deff)
    COMP_DIR.mkdir(parents=True, exist_ok=True)
    (COMP_DIR / "wdc_nowcast_vs_definitive_full.json").write_text(
        json.dumps(comparisons, indent=2, default=str))

    # 2) propagation: 2024 window, definitive (canonical) vs nowcast-ap
    series = series or load_sim_series()
    st = s8.circular_state()
    epoch = datetime(2024, 7, 1, tzinfo=timezone.utc)
    rows = []

    prov_def = sw.SpaceWeatherAtmosphereProvider(series, epoch)
    _, _, row = s8.run_case(
        "D_definitive_2024", st, atmosphere_fn=prov_def.density,
        epoch=epoch, verbose=verbose,
        extra_meta={"experiment": "D_definitive_vs_nowcast",
                    "swept_param": "geomag_version",
                    "swept_value": "definitive"})
    rows.append(row)

    # nowcast-substituted series: canonical records, ap fields replaced
    # by Kp_now2024 as-issued values where available (F10.7 unchanged —
    # WDC files carry no solar indices; documented limitation).
    recs = load_canonical_records()
    now_ap = _nowcast_ap_table(2024)
    recs_now = _records_with_ap(recs, now_ap)
    # apply the SAME documented F10.7 gap imputation as the sim dataset
    # so both runs share identical solar inputs (only ap differs)
    recs_now, _ = src.impute_short_gaps(recs_now, max_gap_days=3)
    series_now = src.series_from_records(
        recs_now, source="canonical+Kp_now2024-ap-substitution")
    prov_now = sw.SpaceWeatherAtmosphereProvider(series_now, epoch)
    _, _, row = s8.run_case(
        "D_nowcast_ap_2024", st, atmosphere_fn=prov_now.density,
        epoch=epoch, verbose=verbose,
        extra_meta={"experiment": "D_definitive_vs_nowcast",
                    "swept_param": "geomag_version",
                    "swept_value": "nowcast_ap_substituted",
                    "note": "ap/ap3h from Kp_now2024.wdc; F10.7 unchanged"})
    rows.append(row)
    return {"index_comparisons": comparisons, "rows": rows}


# ----------------------------------------------------------------------
# Experiment E: continuous coverage across the Stage 8/9 boundary
# ----------------------------------------------------------------------

def experiment_E_boundary():
    """Verify uninterrupted lookups across 2018-04-30 -> 2018-05-01."""
    series = load_sim_series()
    i = int(np.searchsorted(series.dates, np.datetime64("2018-05-01")))
    prov = sw.SpaceWeatherAtmosphereProvider(
        series, datetime(2018, 4, 25, tzinfo=timezone.utc))
    samples = []
    ok = True
    for day in range(-3, 8):  # 2018-04-28 .. 2018-05-08
        t = (day + 3) * 86400.0 + 43200.0  # noon UTC each day
        try:
            env = prov.env_at(t)
            samples.append({"utc": env["utc"].isoformat(),
                            "f107": env["f107"], "f107a": env["f107a"],
                            "ap": env["ap"], "status": env.get("status")})
        except Exception as exc:
            ok = False
            samples.append({"error": str(exc)})
    # also verify consecutive dates have no gap at the boundary
    boundary_ok = bool(np.all(np.diff(series.dates).astype(int) == 1))
    return {"experiment": "E_boundary", "all_lookups_ok": ok,
            "series_consecutive": boundary_ok, "samples": samples,
            "note": "Stage 8 NOAA dataset ends 2018-04-30; extended "
                    "canonical/sim continues seamlessly (same GFZ "
                    "underlying indices)"}


# ----------------------------------------------------------------------
# Experiment F: F10.7 source comparison at density level
# ----------------------------------------------------------------------

def experiment_F_f107_sources(series=None, verbose=False):
    """Density sensitivity to F10.7 product choice (obs vs adj vs NOAA).

    Point evaluations only (no propagation): identical geometry/time,
    constant Ap, three F10.7 conventions — GFZ observed, GFZ adjusted,
    NOAA/NCEI Ottawa (via the Stage 8 series lookup on overlap days).
    """
    canon = load_canonical_records()
    by_date = {r.date: r for r in canon}
    arr = src.records_to_arrays(canon)
    f107a_by_date = {d: float(a) for d, a in
                     zip(arr["dates"], arr["f107a"])}
    s8_series = sw.SpaceWeatherSeries.from_csv(STAGE8_CSV)
    epoch = datetime(2016, 9, 1, tzinfo=timezone.utc)
    rows = []
    # sample days spread across the overlap window
    sample_dates = [date(2015, 3, 1), date(2016, 9, 1), date(2017, 9, 8),
                    date(2018, 3, 1)]
    for d in sample_dates:
        rec = by_date.get(d)
        if rec is None or not np.isfinite(rec.f107_obs):
            continue
        # NOAA value for same date via Stage-8 series lookup
        day_idx = int(np.searchsorted(s8_series.dates, np.datetime64(d)))
        f_noaa = float(s8_series.f107[day_idx]) \
            if day_idx < len(s8_series.f107) else float("nan")
        ap_daily = float(rec.ap_daily)
        ap3h = rec.ap3h
        for variant, f107, f107a in (
                ("gfz_observed", rec.f107_obs, np.nan),
                ("gfz_adjusted", rec.f107_adj, np.nan),
                ("noaa_ottawa", f_noaa, np.nan)):
            if not np.isfinite(f107):
                continue
            # use the day's own f107a from canonical for consistency
            f107a_day = f107a_by_date.get(np.datetime64(d), float("nan"))
            cfg = atm.NRLMSISE00Config(
                epoch=epoch, method="gtd7d", f107=float(f107),
                f107a=float(f107a_day) if np.isfinite(f107a_day)
                else float(f107), ap=ap_daily)
            prov = atm.NRLMSISE00AtmosphereProvider(cfg)
            r_vec = np.array([EARTH_RADIUS + 400e3, 0.0, 0.0])
            rho = prov.density(0.0, r_vec)
            rows.append({"date": str(d), "variant": variant,
                         "f107": float(f107), "f107a": cfg.f107a,
                         "ap": ap_daily, "rho_400km": rho})
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    with open(CSV_DIR / "f107_source_density.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    return {"experiment": "F_f107_sources", "rows": rows,
            "note": "constant-Ap point densities at 400 km spherical "
                    "altitude; isolates the F10.7 product choice"}


# ----------------------------------------------------------------------
# Experiment G: environmental data exhaustion
# ----------------------------------------------------------------------

def experiment_G_exhaustion(verbose=True, series=None):
    """Truncated extended dataset must yield environment_data_exhausted."""
    series = series or load_sim_series()
    st = s8.circular_state()
    epoch = datetime(2024, 1, 1, tzinfo=timezone.utc)
    i0 = int(np.searchsorted(series.dates, np.datetime64(epoch.date())))
    sub = sw.SpaceWeatherSeries(
        dates=series.dates[i0 - 10:i0 + 120],
        f107=series.f107[i0 - 10:i0 + 120],
        f107a=series.f107a[i0 - 10:i0 + 120],
        ap=series.ap[i0 - 10:i0 + 120],
        ap3h=series.ap3h[i0 - 10:i0 + 120],
        source="truncated:" + series.source,
        interp=series.interp, boundary=series.boundary,
        status=series.status[i0 - 10:i0 + 120]
        if series.status is not None else None)
    prov = sw.SpaceWeatherAtmosphereProvider(sub, epoch)
    _, _, row = s8.run_case(
        "G_data_exhausted", st, atmosphere_fn=prov.density, epoch=epoch,
        t_max=T_MAX_S, verbose=verbose,
        extra_meta={"experiment": "G_exhaustion",
                    "swept_param": "dataset_coverage_days", "swept_value": 120})
    return [row]


# ----------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------

def run_all(verbose=True):
    for d in (DATA_DIR, CSV_DIR, META_DIR):
        d.mkdir(parents=True, exist_ok=True)
    series = load_sim_series()
    meta = {"runs": [], "data_experiments": {}}

    def _flush():
        "=> persist run rows after every experiment (crash-safe)."""
        if not meta["runs"]:
            return
        keys = []
        for r in meta["runs"]:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(CSV_DIR / "extended_lifetime_metrics.csv", "w",
                  newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader(); w.writerows(meta["runs"])

    if verbose:
        print("Experiment A (coverage)...", flush=True)
    meta["data_experiments"]["A"] = experiment_A_coverage()

    if verbose:
        print("Experiment B (provider comparison)...", flush=True)
    meta["data_experiments"]["B"] = experiment_B_provider_comparison(
        series=series, verbose=verbose)

    if verbose:
        print("Experiment C (historical epochs)...", flush=True)
    rows_c = experiment_C_epochs(verbose=verbose, series=series)
    meta["runs"].extend(rows_c); _flush()

    if verbose:
        print("Experiment D (definitive vs nowcast)...", flush=True)
    dres = experiment_D_definitive_vs_nowcast(verbose=verbose, series=series)
    meta["data_experiments"]["D_index"] = dres["index_comparisons"]
    meta["runs"].extend(dres["rows"]); _flush()

    if verbose:
        print("Experiment E (boundary coverage)...", flush=True)
    meta["data_experiments"]["E"] = experiment_E_boundary()

    if verbose:
        print("Experiment F (F10.7 sources)...", flush=True)
    meta["data_experiments"]["F"] = experiment_F_f107_sources(series=series)

    if verbose:
        print("Experiment G (exhaustion)...", flush=True)
    rows_g = experiment_G_exhaustion(verbose=verbose, series=series)
    meta["runs"].extend(rows_g); _flush()

    meta["dataset"] = series.summary()
    meta["dataset_csv"] = str(SIM_CSV.relative_to(ROOT))
    meta["canonical_csv"] = str(CANON_CSV.relative_to(ROOT))
    meta["generated_utc"] = datetime.now(timezone.utc).isoformat()
    with open(META_DIR / "extended_space_weather_config.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)

    counts = {}
    for r in meta["runs"]:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print("\nRuns:", len(meta["runs"]), counts)
    return meta


if __name__ == "__main__":
    run_all()
