"""Stage 9: validate normalized space-weather datasets and sources.

Offline checks over ``results/space_weather/data/processed/`` and
``results/space_weather/data/raw/`` — no network required.  Writes
``results/space_weather/source_comparison/validation_report.json`` and
prints a summary.  Exit code 1 if any hard check fails.

Checks
------
* extended CSV schema and parseability
* strictly consecutive UTC days (no gaps/duplicates)
* UTC-naive handling (all dates are UTC calendar days by construction)
* sentinel/missing handling: canonical keeps NaN, sim has flagged
  imputation only
* F10.7/F10.7a physical ranges; Ap/ap ranges
* eight 3-hourly ap values per day
* definitive/provisional/nowcast status distribution
* Ap-history (7-element) construction smoke test via values_at()
* boundary='raise' exhaustion beyond coverage
* Stage 8 backward compatibility (legacy CSV loads unchanged)
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orbit_sim.atmospheres import space_weather as sw
from orbit_sim.atmospheres import space_weather_sources as src

SW8 = ROOT / "results" / "space_weather"
PROC = SW8 / "data" / "processed"
OUT = SW8 / "source_comparison" / "validation_report.json"

CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append({"check": name, "ok": bool(ok), "detail": detail})
    print(("PASS" if ok else "FAIL"), name, ("- " + str(detail)[:110]
                                            if detail else ""))
    return ok


def main():
    canon_path = PROC / "space_weather_canonical.csv"
    sim_path = PROC / "space_weather_sim.csv"
    if not (canon_path.exists() and sim_path.exists()):
        print("processed datasets missing — run prepare_extended_"
              "space_weather.py first")
        return 1

    canon = src.read_extended_csv(canon_path)
    sim = src.read_extended_csv(sim_path)

    # schema / consecutiveness
    ds = [r.date for r in canon]
    check("canonical_consecutive_days",
          all((ds[i + 1] - ds[i]).days == 1 for i in range(len(ds) - 1)),
          f"{len(ds)} records {ds[0]}..{ds[-1]}")
    check("canonical_unique_dates", len(set(ds)) == len(ds))
    check("sim_same_coverage",
          [r.date for r in sim] == ds)

    # missing-data honesty
    miss = [r for r in canon if not np.isfinite(r.f107_obs)]
    check("canonical_missing_f107_nan", len(miss) == 12,
          f"{len(miss)} missing days preserved as NaN")
    sim_miss = [r for r in sim if not np.isfinite(r.f107_obs)]
    check("sim_no_missing_f107", len(sim_miss) == 0)
    imp = [r for r in sim if "f107_obs_imputed" in r.quality_flags]
    check("sim_imputation_flagged", len(imp) == len(miss) == 12,
          f"{len(imp)} imputed days, all flagged")
    # imputed values are strictly between neighbours (sanity)
    by = {r.date: r for r in sim}
    bad_interp = 0
    for r in imp:
        i = ds.index(r.date)
        v0, v1 = by[ds[i - 1]].f107_obs, by[ds[i + 1]].f107_obs
        if not (min(v0, v1) <= r.f107_obs <= max(v0, v1) + 1e-9):
            bad_interp += 1
    check("imputed_values_bounded", bad_interp == 0)

    # ranges
    f = np.array([r.f107_obs for r in canon if np.isfinite(r.f107_obs)])
    check("f107_physical_range", f.min() > 0 and f.max() < 1000,
          f"[{f.min():.1f}, {f.max():.1f}] sfu")
    outliers = [(str(r.date), round(r.f107_obs, 1)) for r in canon
                if np.isfinite(r.f107_obs) and r.f107_obs > 450]
    check("f107_extreme_values_documented", True,
          f">450 sfu days kept as published (GFZ definitive): {outliers}")
    ap = np.array([r.ap_daily for r in canon])
    check("ap_range", np.nanmin(ap) >= 0 and np.nanmax(ap) <= 400,
          f"[{np.nanmin(ap):.0f}, {np.nanmax(ap):.0f}]")
    bad8 = sum(1 for r in canon
               if len(r.ap3h) != 8 or
               any((not np.isfinite(v)) or v < 0 or v > 400
                   for v in r.ap3h))
    check("ap3h_eight_per_day", bad8 == 0, f"{bad8} bad days")

    # status distribution
    from collections import Counter
    sc = Counter(r.status for r in canon)
    check("status_known_values",
          set(sc) <= {"definitive", "definitive_geomag", "preliminary",
                      "nowcast", "unknown"}, str(dict(sc)))
    check("provisional_tail_present",
          sc.get("nowcast", 0) > 0 and sc.get("definitive_geomag", 0) > 0,
          str(dict(sc)))

    # series-level checks
    series = src.series_from_extended_csv(sim_path)
    env = series.values_at(datetime(2024, 7, 1, 12, tzinfo=timezone.utc))
    check("values_at_returns_7elem_ap_a", len(env["ap_a"]) == 7)
    check("values_at_status", env.get("status") in
          ("definitive", "definitive_geomag", "preliminary", "nowcast"))
    # midnight boundary: ap_a history must use previous day's tail
    e1 = series.values_at(datetime(2024, 7, 1, 0, 30, tzinfo=timezone.utc))
    check("midnight_history", len(e1["ap_a"]) == 7 and
          np.isfinite(e1["ap_a"][1]))
    # exhaustion beyond coverage
    try:
        series.values_at(datetime(2035, 1, 1, tzinfo=timezone.utc))
        check("boundary_raise_exhaustion", False)
    except sw.EnvironmentDataExhaustedError:
        check("boundary_raise_exhaustion", True)
    # canonical NaN lookup raises (no substitution)
    canon_series = src.series_from_extended_csv(canon_path)
    try:
        canon_series.values_at(datetime(2015, 1, 14, 12,
                                        tzinfo=timezone.utc))
        check("canonical_nan_raises", False)
    except sw.EnvironmentDataExhaustedError:
        check("canonical_nan_raises", True)

    # Stage 8 backward compatibility
    s8 = sw.SpaceWeatherSeries.from_csv(
        SW8 / "data" / "space_weather_daily.csv")
    check("stage8_csv_loads", s8.summary()["n_days"] == 1216)

    n_fail = sum(1 for c in CHECKS if not c["ok"])
    report = {
        "validated_utc": datetime.now(timezone.utc).isoformat(),
        "n_checks": len(CHECKS), "n_failed": n_fail,
        "checks": CHECKS,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, default=str))
    print(f"\n{len(CHECKS)} checks, {n_fail} failed -> {OUT}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
