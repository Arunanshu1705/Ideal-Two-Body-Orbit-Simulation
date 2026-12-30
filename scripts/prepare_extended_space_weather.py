"""Stage 9: build normalized space-weather datasets from raw files.

Reads ``results/space_weather/data/raw/`` and writes to
``results/space_weather/data/processed/``:

    space_weather_canonical.csv   GFZ hybrid records, NaN preserved,
                                  per-day status + quality flags
    space_weather_sim.csv         same records with EXPLICIT short-gap
                                  F10.7 imputation (<=3 isolated days,
                                  linear, flagged 'f107_imputed')
    swpc_nowcast.csv              NOAA SWPC near-real-time supplement
                                  (status 'nowcast'; F10.7 from DSD.txt,
                                  3-hourly ap from planetary-K JSON)
    dataset_metadata_extended.json provenance, coverage, imputation report

Canonical source policy: GFZ Potsdam is authoritative for Kp/ap/Ap and
distributes the DRAO/NRC F10.7obs/F10.7adj product itself, so a single
provider covers all variables through the present day.  NOAA/NCEI KP_AP
(same GFZ geomagnetic indices + Ottawa F10.7) is retained for overlap
validation only — its F10.7 is a different observable (1700 UT vs
local-noon) and is NOT merged into the canonical series.

Usage:
    python scripts/prepare_extended_space_weather.py [--start 2010-01-01]
"""

import argparse
import json
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from orbit_sim.atmospheres import space_weather_sources as src

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "space_weather" / "data" / "raw"
PROC = ROOT / "results" / "space_weather" / "data" / "processed"
COMP = ROOT / "results" / "space_weather" / "source_comparison"

GFZ_FILE = RAW / "gfz_kp_ap_Ap_SN_F107_since_1932.txt"


def _read(name):
    return (RAW / name).read_text(encoding="utf-8", errors="replace")


def build_canonical(start=date(2010, 1, 1)):
    recs = src.parse_gfz_kp_ap(_read(GFZ_FILE.name))
    recs = [r for r in recs if r.date >= start]
    return recs


def build_swpc_nowcast():
    """Merge DSD F10.7 and planetary-K ap into one nowcast record set."""
    dsd = src.parse_swpc_dsd(_read("swpc_daily_solar_indices.txt"))
    pk = src.parse_swpc_planetary_k(_read("swpc_planetary_k_index.json"))
    days = sorted(set(dsd) | set(pk))
    out = []
    for d in days:
        f = dsd.get(d)
        k = pk.get(d)
        rec = src.DailySpaceWeatherRecord(
            date=d,
            f107_obs=f.f107_obs if f else float("nan"),
            ap_daily=k.ap_daily if k else float("nan"),
            ap3h=k.ap3h if k else (float("nan"),) * 8,
            kp3h=k.kp3h if k else None,
            status="nowcast",
            quality_flags=tuple(sorted(set(
                (f.quality_flags if f else ())
                + (k.quality_flags if k else ("ap3h_incomplete",))
                + (() if (f and k) else ("partial_source",))))),
            source="NOAA SWPC DSD+K-index")
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--max-gap", type=int, default=3,
                    help="max isolated missing-day run imputed in sim CSV")
    args = ap.parse_args()
    start = date.fromisoformat(args.start)

    PROC.mkdir(parents=True, exist_ok=True)
    COMP.mkdir(parents=True, exist_ok=True)

    canonical = build_canonical(start)
    canonical = src.annotate_f107a_provenance(canonical)
    src.write_extended_csv(canonical, PROC / "space_weather_canonical.csv")

    sim, imp = src.impute_short_gaps(canonical, max_gap_days=args.max_gap)
    sim = src.annotate_f107a_provenance(sim)
    src.write_extended_csv(sim, PROC / "space_weather_sim.csv")

    nowcast = build_swpc_nowcast()
    src.write_extended_csv(nowcast, PROC / "swpc_nowcast.csv")

    # ---- overlap comparison: NOAA/NCEI KP_AP vs GFZ (same window) ----
    ngdc_recs = []
    for y in range(2015, 2019):
        p = RAW / f"ngdc_kp_ap_{y}.txt"
        if p.exists():
            ngdc_recs += src.parse_ngdc_kp_ap_records(_read(p.name))
    gfz_overlap = [r for r in canonical
                   if date(2015, 1, 1) <= r.date <= date(2018, 4, 30)]
    cmp_ngdc = src.compare_records(
        ngdc_recs, gfz_overlap, label_a="NOAA_NGDC_KP_AP",
        label_b="GFZ")
    (COMP / "ngdc_vs_gfz_overlap.json").write_text(
        json.dumps(cmp_ngdc, indent=2, default=str))

    # GFZ obs vs adjusted (same provider, documented separately)
    cmp_f107 = src.compare_records(
        [r for r in canonical], [r for r in canonical],
        fields=("f107_obs",), label_a="f107_obs", label_b="f107_obs")
    # obs-vs-adj needs paired access; compute directly
    deltas = [abs(r.f107_obs - r.f107_adj) for r in canonical
              if np.isfinite(r.f107_obs) and np.isfinite(r.f107_adj)]
    f107_oa = {
        "n_compared": len(deltas),
        "max_abs_diff": float(max(deltas)) if deltas else None,
        "mean_abs_diff": float(np.mean(deltas)) if deltas else None,
    }

    a = src.records_to_arrays(sim)
    order = np.argsort(a["dates"])
    status_counts = {}
    for s in a["status"][order]:
        status_counts[s] = status_counts.get(s, 0) + 1
    flag_counts = {}
    for fl in a["flags"]:
        for x in fl:
            flag_counts[x] = flag_counts.get(x, 0) + 1

    meta = {
        "prepared_utc": datetime.now(timezone.utc).isoformat(),
        "canonical": {
            "file": "space_weather_canonical.csv",
            "source": "GFZ Potsdam Kp_ap_Ap_SN_F107_since_1932.txt",
            "source_url": ("https://kp.gfz-potsdam.de/fileadmin/"
                           "files_for_gfz_cms/"
                           "Kp_ap_Ap_SN_F107_since_1932.txt"),
            "coverage_start": str(canonical[0].date),
            "coverage_end": str(canonical[-1].date),
            "n_records": len(canonical),
            "f107_field": "f107_observed (DRAO/NRC, recommended for "
                          "atmospheric studies per Tapping 2013)",
            "status_counts": status_counts,
            "quality_flag_counts": flag_counts,
        },
        "sim_imputation": {
            "file": "space_weather_sim.csv",
            "policy": "explicit opt-in; linear interpolation across "
                      "isolated missing F10.7 runs only",
            "max_gap_days": args.max_gap,
            "report": imp,
        },
        "nowcast": {
            "file": "swpc_nowcast.csv",
            "sources": ["NOAA SWPC DSD.txt (F10.7 observed, ~30 d)",
                        "NOAA SWPC planetary-k-index.json "
                        "(3-hourly Kp/ap, ~8 d)"],
            "n_records": len(nowcast),
            "coverage": [str(nowcast[0].date), str(nowcast[-1].date)]
            if nowcast else None,
            "note": "supplementary near-real-time product; NOT merged "
                    "into canonical (GFZ already covers through yesterday)",
        },
        "source_comparison": {
            "ngdc_vs_gfz": "source_comparison/ngdc_vs_gfz_overlap.json",
            "gfz_f107_obs_vs_adj": f107_oa,
        },
        "conventions": {
            "data_status": "geomagnetic provenance from GFZ D flag: "
                           "2->definitive, 1->definitive_geomag "
                           "(Kp/ap/Ap final, SN preliminary), "
                           "0->nowcast.  D says NOTHING about F10.7.",
            "f107_status": "separate solar-flux provenance: 'unknown' "
                           "for GFZ (flux revision state not flagged), "
                           "'nowcast' for SWPC, 'definitive' for the "
                           "final NGDC archive, 'imputed' for filled "
                           "gaps.  Observed and adjusted flux are never "
                           "merged.",
            "f107_model_input": "previous-day observed F10.7 "
                                "(NRLMSISE-00 convention, unchanged)",
            "f107a": "centred 81-day mean of observed F10.7; NaN where "
                     "the full window is unavailable.  Days flagged "
                     "'f107a_unavailable' have NaN; 'f107a_uses_imputed' "
                     "marks averages that include imputed days.",
            "ap_history": "eight 3-hourly ap per UTC day -> MSIS "
                          "7-element ap_a array (switch 9 = -1)",
            "missing_data": "NaN preserved in canonical; short F10.7 "
                            "gaps imputed only in sim CSV and flagged",
        },
    }
    (PROC / "dataset_metadata_extended.json").write_text(
        json.dumps(meta, indent=2, default=str))
    print(json.dumps({k: meta[k] for k in ("canonical", "sim_imputation")},
                     indent=2, default=str)[:2000])
    print("nowcast records:", len(nowcast))
    print("ngdc-vs-gfz overlap:", cmp_ngdc["n_overlap"], "dates")
    for f, s in cmp_ngdc["fields"].items():
        print(f"  {f}: max|d|={s['max_abs_diff']:.3f} "
              f"mean|d|={s['mean_abs_diff']:.3f} n={s['n_compared']}")


if __name__ == "__main__":
    main()
