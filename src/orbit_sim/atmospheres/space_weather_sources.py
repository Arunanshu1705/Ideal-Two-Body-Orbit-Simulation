"""Stage 9: multi-source space-weather data adapters and dataset tools.

Independent source adapters producing a normalized daily record schema
(``DailySpaceWeatherRecord``), plus merge / overlap-comparison and
explicitly-flagged short-gap imputation utilities.

Sources implemented
-------------------
- ``parse_gfz_kp_ap``      GFZ Potsdam ``Kp_ap_Ap_SN_F107_since_1932.txt``
                           hybrid nowcast/definitive file (1932 -> present).
                           Provides Kp, eight 3-hourly ap, daily Ap,
                           sunspot number, F10.7obs and F10.7adj plus a
                           definitive/preliminary flag ``D``.
- ``parse_gfz_kp_ap_nowcast_3h``
                           GFZ ``Kp_ap_nowcast.txt`` 3-hourly Kp/ap
                           nowcast (last ~30 days, partial trailing day).
- ``parse_swpc_dsd``       NOAA SWPC ``daily-solar-indices.txt`` (DSD.txt,
                           last ~30 days): observed 10.7-cm flux + SN.
- ``parse_swpc_planetary_k``
                           NOAA SWPC ``noaa-planetary-k-index.json``
                           3-hourly estimated Kp and running ap (nowcast,
                           last ~8 days).
- ``parse_ngdc_kp_ap``     NOAA/NCEI KP_AP yearly files (already parsed by
                           ``SpaceWeatherSeries.from_ngdc_kp_ap``; wrapped
                           here into records for comparison).  Archive ends
                           2018-04; retained for overlap validation only.

Normalized record schema (one per UTC day)
------------------------------------------
    date            datetime.date (UTC calendar day)
    f107_obs        observed F10.7 [sfu]           (NaN if missing)
    f107_adj        adjusted F10.7 [sfu]           (NaN if unavailable)
    f107a           81-day centred mean (derived; NaN at edges/gaps)
    ap_daily        daily Ap                        (NaN if missing)
    ap3h            tuple of 8 three-hourly ap values (NaN allowed)
    kp3h            tuple of 8 three-hourly Kp values or None
    status          'definitive' | 'preliminary' | 'nowcast' | 'unknown'
    quality_flags   tuple of strings, e.g. 'f107_missing', 'f107_imputed',
                    'partial_day', 'ap_missing'
    source          provider identifier string

Honesty rules (Stage 9 section 17)
----------------------------------
- Missing provider values stay NaN; sentinels (-1, -1.0, -999) are mapped
  to NaN, never to zero or a substitute.
- ``impute_short_gaps`` is the ONLY imputation path.  It is explicit,
  length-limited, method-documented, and marks every affected record with
  the ``f107_imputed`` quality flag.  It is applied to F10.7 only (the
  flux varies smoothly); geomagnetic indices are never imputed.
- GFZ ``D`` flag mapping: 2 -> 'definitive', 1 -> 'definitive_geomag'
  (Kp/ap/Ap final, sunspot/flux still preliminary), 0 -> 'nowcast'.
"""

import csv
import json
import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from orbit_sim.atmospheres import space_weather as sw

# ---------------------------------------------------------------------------
# Record schema
# ---------------------------------------------------------------------------

STATUSES = ("definitive", "definitive_geomag", "preliminary", "nowcast",
            "unknown")


@dataclass
class DailySpaceWeatherRecord:
    """One normalized daily space-weather record (UTC calendar day).

    ``status`` is the *geomagnetic* provenance label derived from the
    GFZ ``D`` flag (Kp/ap/Ap definitive vs preliminary vs nowcast) —
    the D flag says nothing about F10.7, so solar flux carries its own
    ``f107_status`` field.  GFZ does not flag flux revision state;
    observed/adjusted F10.7 values are published measurements, so
    ``f107_status='unknown'`` is the honest label for GFZ records.
    """

    date: date
    f107_obs: float = float("nan")
    f107_adj: float = float("nan")
    ap_daily: float = float("nan")
    ap3h: tuple = field(default_factory=lambda: (float("nan"),) * 8)
    kp3h: tuple = None
    status: str = "unknown"
    f107_status: str = "unknown"
    quality_flags: tuple = field(default_factory=tuple)
    source: str = ""

    @property
    def f107a(self):
        return float("nan")  # filled by compute_f107a_series, not stored

    def with_flags(self, *flags):
        return DailySpaceWeatherRecord(
            date=self.date, f107_obs=self.f107_obs, f107_adj=self.f107_adj,
            ap_daily=self.ap_daily, ap3h=self.ap3h, kp3h=self.kp3h,
            status=self.status, f107_status=self.f107_status,
            quality_flags=tuple(sorted(set(self.quality_flags) | set(flags))),
            source=self.source)


# ---------------------------------------------------------------------------
# GFZ Potsdam parsers
# ---------------------------------------------------------------------------

_GFX_NCOLS = 28
# column layout (0-based after split):
# 0-2 y/m/d, 3 days, 4 days_m, 5 BSR, 6 dB,
# 7-14 Kp1..Kp8, 15-22 ap1..ap8, 23 Ap, 24 SN, 25 F10.7obs, 26 F10.7adj, 27 D


def _gfz_float(tok):
    try:
        v = float(tok)
    except (TypeError, ValueError):
        return float("nan")
    return v if v >= 0.0 else float("nan")  # -1/-1.0 sentinels -> NaN


def _gfz_status(d_flag):
    """Map GFZ D flag to a provenance status.

    D=2: Kp and sunspot number definitive -> 'definitive'.
    D=1: Kp (and hence ap/Ap) definitive but sunspot number preliminary
         -> 'definitive_geomag' (geomagnetic indices final, solar
         indices still preliminary).
    D=0: all values nowcast -> 'nowcast'.
    """
    try:
        d = int(d_flag)
    except (TypeError, ValueError):
        return "unknown"
    return {0: "nowcast", 1: "definitive_geomag", 2: "definitive"}.get(
        d, "unknown")


def parse_gfz_kp_ap(text, source="GFZ Potsdam Kp/Ap"):
    """Parse the GFZ ``Kp_ap_Ap_SN_F107_since_1932.txt`` hybrid file.

    Returns ``list[DailySpaceWeatherRecord]`` ordered by date.  Comment
    lines (``#``) and blank lines are skipped; malformed data lines are
    skipped.  ``D`` maps to status: 2 definitive, 1 preliminary, 0 nowcast.
    """
    records = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        if len(p) < _GFX_NCOLS:
            continue
        try:
            d = date(int(p[0]), int(p[1]), int(p[2]))
        except ValueError:
            continue
        ap3h = tuple(_gfz_float(p[15 + j]) for j in range(8))
        kp3h = tuple(_gfz_float(p[7 + j]) for j in range(8))
        rec = DailySpaceWeatherRecord(
            date=d,
            f107_obs=_gfz_float(p[25]),
            f107_adj=_gfz_float(p[26]),
            ap_daily=_gfz_float(p[23]),
            ap3h=ap3h, kp3h=kp3h,
            status=_gfz_status(p[27]),
            source=source)
        flags = []
        if not np.isfinite(rec.f107_obs):
            flags.append("f107_missing")
        if not np.isfinite(rec.f107_adj):
            flags.append("f107_adj_missing")
        if not all(np.isfinite(rec.ap3h)):
            flags.append("ap3h_incomplete")
        if not np.isfinite(rec.ap_daily):
            flags.append("ap_daily_missing")
        records.append(rec.with_flags(*flags))
    return records


def parse_gfz_kp_ap_nowcast_3h(text, source="GFZ Potsdam Kp/ap nowcast"):
    """Parse GFZ ``Kp_ap_nowcast.txt`` (3-hourly Kp/ap, ~last 30 days).

    Line format (blank separated):
        YYYY MM DD HH.MMM HH.MMM days days_frac Kp ap station_count status
    The interval start is ``HH.MMM`` UT; ``ap`` is the 3-hourly ap and
    Kp the 3-hourly Kp.  Returns ``(start_utc, kp, ap)`` tuples; partial
    trailing intervals carry -1 sentinels -> NaN.
    """
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        if len(p) < 10:
            continue
        try:
            y, m, dd = int(p[0]), int(p[1]), int(p[2])
            hh, mm = p[3].split(".")
            start = datetime(y, m, dd, int(hh), int(float("0." + mm) * 60),
                             tzinfo=timezone.utc)
            kp = _gfz_float(p[8])
            ap = _gfz_float(p[9])
        except (ValueError, IndexError):
            continue
        out.append((start, kp, ap))
    return out


# ---------------------------------------------------------------------------
# NOAA SWPC parsers (near-real-time nowcast)
# ---------------------------------------------------------------------------

def parse_swpc_dsd(text, source="NOAA SWPC DSD.txt"):
    """Parse ``daily-solar-indices.txt`` (last ~30 days).

    Columns: Date, Radio Flux 10.7cm, SESC Sunspot Number, ... Missing
    flux is ``-999`` -> NaN.  Returns ``{date: DailySpaceWeatherRecord}``
    with only F10.7 observed populated (status 'nowcast').
    """
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if len(line) < 20 or not line[:4].strip().isdigit():
            continue
        p = line.split()
        if len(p) < 5:
            continue
        try:
            d = date(int(p[0]), int(p[1]), int(p[2]))
        except ValueError:
            continue
        flux = p[3]
        try:
            f = float(flux)
        except ValueError:
            f = float("nan")
        if not math.isfinite(f) or f < 0:
            f = float("nan")
        rec = DailySpaceWeatherRecord(
            date=d, f107_obs=f, f107_status="nowcast",
            status="nowcast", source=source,
            quality_flags=tuple(() if math.isfinite(f)
                                else ("f107_missing",)))
        out[d] = rec
    return out


def parse_swpc_planetary_k(text, source="NOAA SWPC planetary K index"):
    """Parse ``noaa-planetary-k-index.json`` 3-hourly nowcast.

    Entries: ``{"time_tag": "...T00:00:00", "Kp": .., "a_running": ..,
    "station_count": ..}`` where ``a_running`` is the 3-hourly ap.
    Returns ``{date: DailySpaceWeatherRecord}`` with ap3h populated for
    the eight UT intervals present; daily Ap is the rounded mean of the
    available 3-hourly values (NaN if none).  Status 'nowcast'.
    """
    data = json.loads(text)
    by_day = {}
    for e in data:
        try:
            start = datetime.fromisoformat(e["time_tag"]).replace(
                tzinfo=timezone.utc)
        except (KeyError, ValueError):
            continue
        k = int(start.hour // 3)
        by_day.setdefault(start.date(), {})[k] = (
            float(e.get("Kp", float("nan"))),
            float(e.get("a_running", float("nan"))))
    out = {}
    for d, slots in by_day.items():
        ap3h = tuple(slots.get(k, (float("nan"),) * 2)[1]
                     for k in range(8))
        kp3h = tuple(slots.get(k, (float("nan"),) * 2)[0]
                     for k in range(8))
        vals = [v for v in ap3h if math.isfinite(v)]
        ap_daily = float(np.round(np.mean(vals))) if vals else float("nan")
        flags = [] if len(vals) == 8 else ["ap3h_incomplete"]
        if not math.isfinite(ap_daily):
            flags.append("ap_daily_missing")
        out[d] = DailySpaceWeatherRecord(
            date=d, ap_daily=ap_daily, ap3h=ap3h, kp3h=kp3h,
            status="nowcast", source=source,
            quality_flags=tuple(flags))
    return out


def parse_gfz_wdc(text, source="GFZ WDC", status="unknown"):
    """Parse GFZ WDC-format yearly Kp files (``Kp_defYYYY.wdc`` /
    ``Kp_nowYYYY.wdc``).

    Fixed-width layout (1-based cols per ``wdc_fmt.txt``):
        1-6   date (yy mm dd, space separated)
        13-28 eight 3-hourly Kp (units of 1/3, missing=99) — NOT parsed
        32-55 eight 3-hourly ap (i3 each, blank = missing)
        56-58 daily Ap (i3)
        59-61 Cp, 62 C9

    Kp/ap/Ap only — WDC files carry NO solar indices (F10.7 not reported
    from 2007).  Returns ``list[DailySpaceWeatherRecord]`` with ap fields
    populated and status set by the caller ('definitive' for ``Kp_def*``,
    'nowcast' for ``Kp_now*``).
    """
    records = []
    for line in text.splitlines():
        if not line or line.startswith("#") or len(line) < 58:
            continue
        try:
            yy, mm, dd = (int(line[0:2]), int(line[2:4]), int(line[4:6]))
            d = date(2000 + yy, mm, dd)
        except ValueError:
            continue
        ap3h = tuple(sw._parse_float(line[31 + 3 * j:34 + 3 * j], "ap")
                     for j in range(8))
        rec = DailySpaceWeatherRecord(
            date=d, ap_daily=sw._parse_float(line[55:58], "Ap"),
            ap3h=ap3h, status=status, source=source)
        flags = []
        if not all(math.isfinite(x) for x in ap3h):
            flags.append("ap3h_incomplete")
        if not math.isfinite(rec.ap_daily):
            flags.append("ap_daily_missing")
        records.append(rec.with_flags(*flags))
    return records


def compare_ap_versions(now_records, def_records, label_now="nowcast",
                        label_def="definitive"):
    """Compare nowcast-as-issued vs definitive ap/Ap for identical dates.

    Uses only the geomagnetic fields (WDC files have no F10.7).  Returns
    overlap statistics plus the list of dates with any difference.
    """
    inow, idef = index_records(now_records), index_records(def_records)
    common = sorted(set(inow) & set(idef))
    ap_diffs, ap3h_diffs, changed_days = [], [], []
    for d in common:
        rn, rd = inow[d], idef[d]
        day_changed = False
        if math.isfinite(rn.ap_daily) and math.isfinite(rd.ap_daily):
            df = abs(rn.ap_daily - rd.ap_daily)
            ap_diffs.append(df)
            day_changed |= df > 0
        for a, b in zip(rn.ap3h, rd.ap3h):
            if math.isfinite(a) and math.isfinite(b):
                df = abs(a - b)
                ap3h_diffs.append(df)
                day_changed |= df > 0
        if day_changed:
            changed_days.append(str(d))
    arr = np.array(ap_diffs) if ap_diffs else np.array([np.nan])
    arr3 = np.array(ap3h_diffs) if ap3h_diffs else np.array([np.nan])
    return {
        "label_nowcast": label_now, "label_definitive": label_def,
        "n_nowcast": len(now_records), "n_definitive": len(def_records),
        "n_overlap": len(common),
        "ap_daily": {
            "max_abs_diff": float(np.nanmax(arr)),
            "mean_abs_diff": float(np.nanmean(arr)),
            "n_identical": int(np.sum(arr == 0)),
            "n_compared": len(ap_diffs),
        },
        "ap3h": {
            "max_abs_diff": float(np.nanmax(arr3)),
            "mean_abs_diff": float(np.nanmean(arr3)),
            "n_identical": int(np.sum(arr3 == 0)),
            "n_compared": len(ap3h_diffs),
        },
        "n_days_changed": len(changed_days),
        "changed_dates": changed_days,
    }


# ---------------------------------------------------------------------------
# NOAA/NCEI KP_AP wrapper (comparison source)
# ---------------------------------------------------------------------------

def parse_ngdc_kp_ap_records(text, year_hint=None, source="NOAA NCEI KP_AP"):
    """Wrap the NGDC KP_AP fixed-width yearly file into records.

    Columns (0-based char slices, per ``kp_ap.fmt``): date cols 0-5,
    eight 3-hourly ap cols 31-56, daily Ap cols 55-57, F10.7 cols 65-69,
    flux qualifier col 70 ('3' = no observation).  F10.7 here is the
    Ottawa 1700-UT flux — a DIFFERENT observable than GFZ's DRAO noon
    flux; compare carefully (see source_comparison report).
    """
    records = []
    for line in text.splitlines():
        line = line.rstrip("\n")
        if len(line) < 71 or not line[:6].strip().isdigit():
            continue
        try:
            y, m, dd = int(line[0:2]), int(line[2:4]), int(line[4:6])
            d = date(y + 2000 if y < 50 else y, m, dd)
        except ValueError:
            continue
        qual = line[70:71].strip()
        f = sw._parse_float(line[65:70], "f107")
        if qual == "3" or not math.isfinite(f):
            f = float("nan")
        ap3h = tuple(sw._parse_float(line[31 + 3 * j:34 + 3 * j], "ap3h")
                     for j in range(8))
        rec = DailySpaceWeatherRecord(
            date=d, f107_obs=f, f107_status="definitive",
            ap_daily=sw._parse_float(line[55:58], "ap"),
            ap3h=ap3h, status="definitive", source=source)
        flags = []
        if not math.isfinite(f):
            flags.append("f107_missing")
        if not all(math.isfinite(x) for x in ap3h):
            flags.append("ap3h_incomplete")
        records.append(rec.with_flags(*flags))
    return records


# ---------------------------------------------------------------------------
# Series construction / extended CSV IO
# ---------------------------------------------------------------------------

EXTENDED_COLUMNS = (
    ["date_utc", "f107_observed", "f107_adjusted", "f107a",
     "ap_daily"]
    + [f"ap_{h:02d}_{h + 3:02d}" for h in range(0, 24, 3)]
    + ["data_status", "f107_status", "quality_flags", "data_source"]
)


def records_to_arrays(records):
    """records -> dict of numpy arrays (dates datetime64[D])."""
    dates = np.array([np.datetime64(r.date) for r in records],
                     dtype="datetime64[D]")
    return {
        "dates": dates,
        "f107": np.array([r.f107_obs for r in records], dtype=float),
        "f107_adj": np.array([r.f107_adj for r in records], dtype=float),
        "f107a": sw.compute_f107a(
            np.array([r.f107_obs for r in records], dtype=float)),
        "ap": np.array([r.ap_daily for r in records], dtype=float),
        "ap3h": np.array([list(r.ap3h) for r in records], dtype=float),
        "status": np.array([r.status for r in records]),
        "f107_status": np.array([r.f107_status for r in records]),
        "flags": [r.quality_flags for r in records],
        "source": [r.source for r in records],
    }


def series_from_records(records, interp="step", boundary="raise",
                        source=""):
    """Build a ``SpaceWeatherSeries`` from normalized records.

    Uses ``f107_obs`` as the model F10.7 input (observed flux, per GFZ /
    Tapping 2013 recommendation for atmospheric studies) and the daily
    Ap + eight 3-hourly ap values unchanged.  Per-day status labels are
    carried on ``series.status``.
    """
    a = records_to_arrays(records)
    order = np.argsort(a["dates"])
    dates = a["dates"][order]
    if np.any(np.diff(dates).astype(int) != 1):
        raise ValueError(
            "records must cover consecutive UTC days (fill or trim "
            "gaps explicitly before building a series)")
    series = sw.SpaceWeatherSeries.from_arrays(
        dates, a["f107"][order], f107a=a["f107a"][order],
        ap=a["ap"][order], ap3h=a["ap3h"][order],
        source=source or "+".join(sorted({r.source for r in records})),
        interp=interp, boundary=boundary,
        status=a["status"][order])
    series.meta = {"extended": True,
                   "flags": [a["flags"][i] for i in order],
                   "f107_status": [a["f107_status"][i] for i in order],
                   "sources": [a["source"][i] for i in order]}
    return series


def write_extended_csv(records, path):
    """Write normalized records to the extended CSV schema."""
    a = records_to_arrays(records)
    order = np.argsort(a["dates"])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(EXTENDED_COLUMNS)
        for i in order:
            row = [str(a["dates"][i])]
            for key in ("f107", "f107_adj", "f107a", "ap"):
                v = a[key][i]
                row.append("" if not np.isfinite(v) else f"{v:.4f}")
            row += ["" if not np.isfinite(v) else f"{v:.0f}"
                    for v in a["ap3h"][i]]
            row += [a["status"][i], a["f107_status"][i],
                    "|".join(a["flags"][i]),
                    a["source"][i]]
            w.writerow(row)


def read_extended_csv(path):
    """Read an extended-schema CSV back into records (NaN preserved)."""
    records = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ap3h = tuple(sw._parse_float(row[c], c)
                         for c in EXTENDED_COLUMNS[5:13])
            flags = tuple(x for x in
                          (row.get("quality_flags") or "").split("|") if x)
            rec = DailySpaceWeatherRecord(
                date=datetime.strptime(row["date_utc"].strip()[:10],
                                       "%Y-%m-%d").date(),
                f107_obs=sw._parse_float(row["f107_observed"], "f107"),
                f107_adj=sw._parse_float(row["f107_adjusted"], "f107_adj"),
                ap_daily=sw._parse_float(row["ap_daily"], "ap"),
                ap3h=ap3h,
                status=row.get("data_status") or "unknown",
                f107_status=row.get("f107_status") or "unknown",
                quality_flags=flags,
                source=row.get("data_source") or "")
            records.append(rec)
    return records


def series_from_extended_csv(path, interp="step", boundary="raise"):
    """Load an extended CSV directly as a SpaceWeatherSeries."""
    return series_from_records(read_extended_csv(path), interp=interp,
                               boundary=boundary, source=str(path))


# ---------------------------------------------------------------------------
# Imputation (explicit, bounded, flagged)
# ---------------------------------------------------------------------------

def impute_short_gaps(records, max_gap_days=3, field_name="f107_obs",
                      method="linear"):
    """Fill short interior NaN runs in ``field_name`` — explicit opt-in.

    Only *isolated* missing runs of length ``<= max_gap_days`` that have
    valid neighbours on BOTH sides are imputed (linear interpolation
    between the bounding observed values, or 'nearest'/'constant' not
    implemented).  Runs touching either end of the series, longer runs,
    and all other fields are left untouched.  Every imputed record gets
    the ``{field_name}_imputed`` quality flag.

    Returns ``(new_records, report_dict)``; the input is not mutated.
    """
    if method != "linear":
        raise ValueError("only method='linear' is implemented")
    recs = list(records)
    vals = np.array([getattr(r, field_name) for r in recs], dtype=float)
    n = len(recs)
    finite = np.isfinite(vals)
    imputed_idx = []
    i = 0
    while i < n:
        if finite[i]:
            i += 1
            continue
        j = i
        while j < n and not finite[j]:
            j += 1
        gap = j - i
        if 0 < i and j < n and gap <= max_gap_days:
            v0, v1 = vals[i - 1], vals[j]
            for k in range(i, j):
                w = (k - (i - 1)) / (j - (i - 1))
                vals[k] = v0 * (1 - w) + v1 * w
                imputed_idx.append(k)
        i = j
    new = []
    for k, r in enumerate(recs):
        if k in imputed_idx:
            new.append(r.with_flags(f"{field_name}_imputed"))
        else:
            new.append(r)
    # rebuild with updated values
    out = []
    for k, r in enumerate(new):
        if field_name == "f107_obs":
            out.append(DailySpaceWeatherRecord(
                date=r.date, f107_obs=float(vals[k]), f107_adj=r.f107_adj,
                ap_daily=r.ap_daily, ap3h=r.ap3h, kp3h=r.kp3h,
                status=r.status,
                # imputed value is an estimate, not an observation
                f107_status="imputed" if k in imputed_idx
                else r.f107_status,
                quality_flags=r.quality_flags, source=r.source))
        else:
            raise ValueError(f"imputation for {field_name} not supported")
    report = {
        "field": field_name, "method": method,
        "max_gap_days": max_gap_days,
        "n_imputed": len(imputed_idx),
        "imputed_dates": [str(recs[k].date) for k in imputed_idx],
    }
    return out, report


def annotate_f107a_provenance(records, window=81):
    """Flag records whose derived 81-day F10.7a is affected.

    Adds quality flags (non-destructive, returns new records):
      * ``f107a_unavailable`` — the centred window is incomplete
        (series edges or missing/imputed-neighbour gaps), so f107a is
        NaN and must not be used;
      * ``f107a_uses_imputed`` — the window includes at least one day
        whose F10.7 was imputed, so the average is an estimate derived
        partly from non-observed values (traceable, never hidden).

    The flag lives on the *day record* because that is the only
    per-day channel in the schema; ``f107a`` itself is a derived
    column recomputed from ``f107_observed``.
    """
    a = records_to_arrays(records)
    order = np.argsort(a["dates"])
    dates = a["dates"][order]
    f107a = a["f107a"][order]
    flags_sorted = [tuple(f for f in a["flags"][i]
                          if not f.startswith("f107a_"))
                    for i in order]
    half = window // 2
    out_flags = [set(f) for f in flags_sorted]
    n = len(dates)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        if not np.isfinite(f107a[i]):
            out_flags[i].add("f107a_unavailable")
        elif any("f107_obs_imputed" in flags_sorted[j]
                 or a["f107_status"][order[j]] == "imputed"
                 for j in range(lo, hi)):
            out_flags[i].add("f107a_uses_imputed")
    # rebuild records in original order with recomputed flags
    # (with_flags() only unions, so construct directly to allow removal
    # of stale f107a_* annotations)
    new = []
    for k, r in enumerate(records):
        pos = int(np.where(order == k)[0][0])
        new.append(DailySpaceWeatherRecord(
            date=r.date, f107_obs=r.f107_obs, f107_adj=r.f107_adj,
            ap_daily=r.ap_daily, ap3h=r.ap3h, kp3h=r.kp3h,
            status=r.status, f107_status=r.f107_status,
            quality_flags=tuple(sorted(out_flags[pos])),
            source=r.source))
    return new


# ---------------------------------------------------------------------------
# Merge / comparison
# ---------------------------------------------------------------------------

def index_records(records):
    return {r.date: r for r in records}


def compare_records(records_a, records_b, fields=("f107_obs", "ap_daily",
                                                  "ap3h"),
                    label_a="A", label_b="B"):
    """Overlap comparison between two record sets.

    Returns a dict with per-field statistics over dates present in BOTH
    sets: count, missing counts, max/mean absolute difference.  Fields
    that are not comparable (e.g. F10.7 from different observatories) are
    still reported numerically — interpretation is left to the report.
    """
    ia, ib = index_records(records_a), index_records(records_b)
    common = sorted(set(ia) & set(ib))
    out = {
        "label_a": label_a, "label_b": label_b,
        "n_records_a": len(records_a), "n_records_b": len(records_b),
        "n_overlap": len(common),
        "a_only": len(set(ia) - set(ib)), "b_only": len(set(ib) - set(ia)),
        "a_range": [str(min(ia)), str(max(ia))] if ia else None,
        "b_range": [str(min(ib)), str(max(ib))] if ib else None,
        "status_a": _status_counts(records_a),
        "status_b": _status_counts(records_b),
        "fields": {},
    }
    for field_name in fields:
        diffs, n_both, n_missing = [], 0, 0
        for d in common:
            va = getattr(ia[d], field_name)
            vb = getattr(ib[d], field_name)
            if field_name == "ap3h":
                ok_a = all(math.isfinite(x) for x in va)
                ok_b = all(math.isfinite(x) for x in vb)
                if ok_a and ok_b:
                    diffs.extend(abs(x - y) for x, y in zip(va, vb))
                    n_both += 8
                else:
                    n_missing += 1
            else:
                if math.isfinite(va) and math.isfinite(vb):
                    diffs.append(abs(va - vb))
                    n_both += 1
                else:
                    n_missing += 1
        arr = np.array(diffs) if diffs else np.array([np.nan])
        out["fields"][field_name] = {
            "n_compared": n_both, "n_missing_either": n_missing,
            "max_abs_diff": float(np.nanmax(arr)),
            "mean_abs_diff": float(np.nanmean(arr)),
            "exact_match_frac": float(np.mean(arr == 0.0)) if diffs else 0.0,
        }
    return out


def _status_counts(records):
    counts = {}
    for r in records:
        counts[r.status] = counts.get(r.status, 0) + 1
    return counts


def merge_records(primary, secondary, priority_fields=None):
    """Merge two record sets; ``primary`` wins on overlapping dates.

    ``priority_fields`` optionally restricts which fields are taken from
    primary vs secondary — not needed for the canonical build (GFZ is
    authoritative for every field), but kept for completeness.
    Overlap conflicts are counted in the returned report; values are
    NEVER averaged.
    """
    ip, isec = index_records(primary), index_records(secondary)
    merged = dict(ip)
    conflicts = {"overlap_dates": 0, "secondary_only": 0}
    for d, r in isec.items():
        if d in merged:
            conflicts["overlap_dates"] += 1
        else:
            merged[d] = r
            conflicts["secondary_only"] += 1
    return [merged[d] for d in sorted(merged)], conflicts
