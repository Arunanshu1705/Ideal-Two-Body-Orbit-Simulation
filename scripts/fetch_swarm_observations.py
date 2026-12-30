"""Fetch ESA Swarm DNSxPOD_2 / DNSxACC_2 density observations via HAPI.

Stage 10 acquisition script.  Downloads bounded time windows from the
official unauthenticated VirES-for-Swarm HAPI service
(https://vires.services/hapi) and preserves every raw payload plus
SHA-256 checksums and retrieval metadata under
``results/observational_validation/data/raw/``.

Sampling strategy (documented in the Stage 10 report)
-----------------------------------------------------
Eight 7-day windows for the POD product on all three Swarm satellites,
chosen to span:

- strong geomagnetic activity : 2017-09 (Sep 2017 storm),
                                 2024-05 (May 2024 "Gannon" storm),
                                 2025-06 (elevated Ap)
- quiet conditions             : 2019-07, 2020-06 (solar minimum)
- moderate / rising activity   : 2021-11
- high solar flux              : 2022-12, 2024-08 (F10.7 ~ 150-250)
- different seasons            : Jun, Jul, Nov, Dec, Aug, May, Sep

The ACC product is fetched for Swarm-A on three contrasting windows
(quiet 2019-07, storm 2024-05, solar-max 2024-08) as the secondary
dataset.  All windows lie inside the Stage 9 environmental coverage
(2010-01-01 -> 2026-12-28); no environmental extrapolation is needed.

Offline use: the raw payloads are self-contained; ``--from-raw`` skips
all network access (used by the prepare step).

Usage:
    python scripts/fetch_swarm_observations.py [--only pod_a|acc_a|...]
                                               [--window IDX]
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from orbit_sim.observations import swarm as sw  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "observational_validation" / "data" / "raw"
META = RAW / "fetch_manifest.json"

# (label, start, stop) — all UTC, 7-day windows.
WINDOWS = [
    ("w01_storm_2017sep", "2017-09-08T00:00:00Z", "2017-09-15T00:00:00Z"),
    ("w02_quiet_2019jul", "2019-07-15T00:00:00Z", "2019-07-22T00:00:00Z"),
    ("w03_quiet_2020jun", "2020-06-15T00:00:00Z", "2020-06-22T00:00:00Z"),
    ("w04_rising_2021nov", "2021-11-04T00:00:00Z", "2021-11-11T00:00:00Z"),
    ("w05_elev_2022dec", "2022-12-20T00:00:00Z", "2022-12-27T00:00:00Z"),
    ("w06_storm_2024may", "2024-05-07T00:00:00Z", "2024-05-14T00:00:00Z"),
    ("w07_solarmax_2024aug", "2024-08-15T00:00:00Z", "2024-08-22T00:00:00Z"),
    ("w08_highap_2025jun", "2025-06-15T00:00:00Z", "2025-06-22T00:00:00Z"),
]

# ACC secondary dataset: Swarm-A on three contrasting windows.
ACC_WINDOWS = ["w02_quiet_2019jul", "w06_storm_2024may",
               "w07_solarmax_2024aug"]


def window_map():
    return {label: (sw._as_utc(s), sw._as_utc(e)) for label, s, e in WINDOWS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None,
                    help="e.g. pod_a, pod_b, pod_c, acc_a")
    ap.add_argument("--window", default=None,
                    help="window label to fetch (default: all)")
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
    jobs.append(("acc_a", sw.ACC_DATASETS["A"], "acc", "A",
                 [(l, s, e) for l, s, e in WINDOWS if l in ACC_WINDOWS]))

    for name, dataset, product, sat, wins in jobs:
        if args.only and name != args.only:
            continue
        for label, s, e in wins:
            if args.window and label != args.window:
                continue
            key = f"{name}:{label}"
            try:
                # dataset info (cached per dataset in manifest)
                info_ds = manifest["datasets"].setdefault(
                    dataset, {})
                if "coverage" not in info_ds:
                    info_ds.update(sw.hapi_info(dataset, raw_dir=RAW))
                    info_ds["coverage"] = {
                        "start": info_ds.get("startDate"),
                        "stop": info_ds.get("stopDate"),
                        "cadence": info_ds.get("cadence")}
                payload, info = sw.fetch_hapi_window(
                    dataset, s, e, RAW)
                manifest["fetches"][key] = info
                print(f"OK {key}: {info['n_rows']} rows "
                      f"({info['bytes']} B) -> {Path(info['raw_file']).name}")
            except Exception as exc:
                manifest["errors"].append({"job": key, "error": str(exc)})
                print(f"FAIL {key}: {exc}", file=sys.stderr)

    META.write_text(json.dumps(manifest, indent=2))
    n_err = len(manifest["errors"])
    print(f"\nmanifest -> {META}  ({n_err} errors)")
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
