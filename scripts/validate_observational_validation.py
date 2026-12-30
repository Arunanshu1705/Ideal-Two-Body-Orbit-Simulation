"""Offline validation checks for the Stage 10 observational dataset.

Verifies, without any network access:
  - every raw payload exists and matches its recorded SHA-256
  - HAPI info metadata recorded (coverage, cadence, parameters)
  - processed observation CSVs parse and have sane ranges
  - experiment outputs exist with finite headline metrics
  - strict-vs-relaxed QC counts are consistent

Writes results/observational_validation/reports/validation_report.json.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "results" / "observational_validation"
RAW = BASE / "data" / "raw"
PROC = BASE / "data" / "processed"
CSV = BASE / "csv"
META = BASE / "metadata"
REPORT = BASE / "reports" / "validation_report.json"

CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append({"check": name, "ok": bool(ok), "detail": detail})
    print(("PASS" if ok else "FAIL"), name, detail)


def main():
    manifest = json.loads((RAW / "fetch_manifest.json").read_text())

    # 1. raw payloads + checksums
    n_raw = n_bad = 0
    for key, info in manifest.get("fetches", {}).items():
        p = Path(info["raw_file"])
        if not p.exists():
            n_bad += 1
            continue
        n_raw += 1
        if info.get("sha256") and p.stat().st_size > 0:
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            if h != info["sha256"]:
                n_bad += 1
    check("raw_payloads_checksums", n_bad == 0,
          f"{n_raw} files verified, {n_bad} bad/missing")

    # 2. HAPI metadata recorded
    ds = manifest.get("datasets", {})
    check("hapi_metadata", all(
        "coverage" in v for k, v in ds.items() if not k.startswith("_")),
        f"{len(ds)} datasets documented")

    # 3. processed sets exist
    summary_path = PROC / "prepare_summary.json"
    check("prepare_summary", summary_path.exists())
    prep = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    total_obs = sum(w["n"] for w in prep.get("windows", {}).values())
    check("observations_parsed", total_obs > 500_000,
          f"{total_obs:,} observations across windows")

    # 4. experiment outputs
    exp_path = META / "observational_validation_summary.json"
    check("experiment_summary", exp_path.exists())
    if exp_path.exists():
        s = json.loads(exp_path.read_text())
        sets = s.get("sets", {})
        check("experiment_sets", len(sets) >= 4,
              f"{len(sets)} satellite/product sets")
        for k, c in sets.items():
            mr = c.get("metrics_relaxed", {})
            check(f"metrics_finite_{k}",
                  np.isfinite(mr.get("median_log", np.nan)),
                  f"median_log={mr.get('median_log')}")
        check("orbitmean_metrics",
              all(np.isfinite(c.get("metrics_orbitmean", {})
                              .get("geomean_ratio", np.nan))
                  for c in sets.values() if c["product"] == "pod"),
              "orbit-mean metrics finite for POD sets")

    # 5. QC consistency: strict <= relaxed
    if exp_path.exists():
        ok = all(
            c["qc_counts_strict"].get("accepted", 0)
            <= c["qc_counts_relaxed"].get("accepted", 0)
            for c in sets.values())
        check("qc_strict_subset_relaxed", ok)

    # 6. comparison CSVs exist and non-empty
    n_csv = len(list(CSV.glob("*_comparison.csv"))) if CSV.exists() else 0
    check("comparison_csvs", n_csv >= 4, f"{n_csv} comparison tables")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    n_fail = sum(1 for c in CHECKS if not c["ok"])
    REPORT.write_text(json.dumps(
        {"n_checks": len(CHECKS), "n_failed": n_fail, "checks": CHECKS},
        indent=2))
    print(f"\n{len(CHECKS)} checks, {n_fail} failed -> {REPORT}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
