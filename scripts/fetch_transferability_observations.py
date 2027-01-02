"""Fetch additional independent Swarm density windows (Stage 12).

Downloads six NEW 7-day windows that do NOT overlap any Stage-10
observation window, from periods before and after the Stage-11
calibration holdouts:

- t01 2014-12 : early mission, high solar activity (cycle 24 decline)
- t02 2015-09 : moderate-high activity
- t03 2016-03 : declining phase, lower F10.7
- t04 2025-09 : post-Stage-10, pre-ACC-coverage-end
- t05 2026-03 : recent, rising activity
- t06 2026-08 : latest available POD coverage

POD on all three satellites; ACC (Swarm-A and Swarm-C only — B's ACC
coverage ends 2025-11 and HAPI serves ACC mainly for 2024+) on the
t04 window only.  Raw payloads + SHA-256 + retrieval metadata are
preserved under ``results/calibration_transferability/data/raw/`` —
a separate directory so Stage-10/11 artifacts stay untouched.

Usage:
    python scripts/fetch_transferability_observations.py [--only pod_a]
        [--window t01_early_2014dec]
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from orbit_sim.observations import swarm as sw  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "calibration_transferability" / "data" / "raw"
META = RAW / "fetch_manifest.json"

WINDOWS = [
    ("t01_early_2014dec", "2014-12-15T00:00:00Z", "2014-12-22T00:00:00Z"),
    ("t02_high_2015sep", "2015-09-15T00:00:00Z", "2015-09-22T00:00:00Z"),
    ("t03_low_2016mar", "2016-03-15T00:00:00Z", "2016-03-22T00:00:00Z"),
    ("t04_recent_2025sep", "2025-09-15T00:00:00Z", "2025-09-22T00:00:00Z"),
    ("t05_recent_2026mar", "2026-03-15T00:00:00Z", "2026-03-22T00:00:00Z"),
    ("t06_recent_2026aug", "2026-08-15T00:00:00Z", "2026-08-22T00:00:00Z"),
]

# ACC only where coverage exists: A and C through ~2025-11 / 2026-05.
ACC_WINDOWS = {
    "A": ["t04_recent_2025sep"],
    "C": ["t04_recent_2025sep"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None,
                    help="e.g. pod_a, pod_b, pod_c, acc_a, acc_c")
    ap.add_argument("--window", default=None)
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    manifest = {"retrieved_utc": datetime.now(timezone.utc).isoformat(),
                "hapi_base": sw.HAPI_BASE, "windows": WINDOWS,
                "datasets": {}, "fetches": {}, "errors": []}
    if META.exists():
        old = json.loads(META.read_text())
        manifest["datasets"] = old.get("datasets", {})
        manifest["fetches"] = old.get("fetches", {})

    jobs = []
    for sat in ("A", "B", "C"):
        jobs.append((f"pod_{sat.lower()}", sw.POD_DATASETS[sat], "pod",
                     sat, WINDOWS))
    for sat, labels in ACC_WINDOWS.items():
        jobs.append((f"acc_{sat.lower()}", sw.ACC_DATASETS[sat], "acc",
                     sat, [(l, s, e) for l, s, e in WINDOWS
                           if l in labels]))

    for name, dataset, product, sat, wins in jobs:
        if args.only and name != args.only:
            continue
        for label, s, e in wins:
            if args.window and label != args.window:
                continue
            key = f"{name}:{label}"
            try:
                info_ds = manifest["datasets"].setdefault(dataset, {})
                if "coverage" not in info_ds:
                    info_ds.update(sw.hapi_info(dataset, raw_dir=RAW))
                    info_ds["coverage"] = {
                        "start": info_ds.get("startDate"),
                        "stop": info_ds.get("stopDate"),
                        "cadence": info_ds.get("cadence")}
                payload, info = sw.fetch_hapi_window(
                    dataset, sw._as_utc(s), sw._as_utc(e), RAW)
                manifest["fetches"][key] = info
                print(f"OK {key}: {info['n_rows']} rows "
                      f"({info['bytes']} B)", flush=True)
            except Exception as exc:
                manifest["errors"].append({"job": key, "error": str(exc)})
                print(f"FAIL {key}: {exc}", file=sys.stderr, flush=True)

    META.write_text(json.dumps(manifest, indent=2))
    print(f"\nmanifest -> {META}  ({len(manifest['errors'])} errors)")
    return 1 if manifest["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
