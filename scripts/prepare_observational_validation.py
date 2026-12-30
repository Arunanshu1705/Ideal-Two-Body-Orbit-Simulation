"""Prepare normalized Swarm observation tables from raw HAPI payloads.

Reads ``results/observational_validation/data/raw/`` (fetched by
``scripts/fetch_swarm_observations.py``), parses each payload with the
verified HAPI schema, and writes per-window normalized CSVs plus
per-satellite/product combined tables under ``data/processed/``.

Fully offline: operates only on files already present in ``data/raw/``.
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from orbit_sim.observations import swarm as sw  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "observational_validation" / "data" / "raw"
PROC = ROOT / "results" / "observational_validation" / "data" / "processed"
META = RAW / "fetch_manifest.json"

DATASET_INFO = {
    "SW_OPER_DNSAPOD_2_": ("pod", "A"),
    "SW_OPER_DNSBPOD_2_": ("pod", "B"),
    "SW_OPER_DNSCPOD_2_": ("pod", "C"),
    "SW_OPER_DNSAACC_2_": ("acc", "A"),
    "SW_OPER_DNSBACC_2_": ("acc", "B"),
    "SW_OPER_DNSCACC_2_": ("acc", "C"),
}


def load_all():
    """Parse every raw payload -> {key: SwarmObservationSet}."""
    manifest = json.loads(META.read_text()) if META.exists() else {}
    fetches = manifest.get("fetches", {})
    sets = {}
    for key, info in fetches.items():
        dataset = info["dataset"]
        product, sat = DATASET_INFO[dataset]
        payload = Path(info["raw_file"]).read_bytes()
        if not payload.strip():
            # Documented empty window (e.g. ACC gap) — skip, keep raw file.
            continue
        obs = sw.parse_hapi_csv(payload, dataset, sat, product,
                                meta={"fetch": info,
                                      "window": key.split(":", 1)[1]})
        sets[key] = obs
    return sets, manifest


def main():
    PROC.mkdir(parents=True, exist_ok=True)
    sets, manifest = load_all()
    summary = {"n_windows": len(sets), "windows": {}, "totals": {}}

    # per-window processed CSVs + combined per satellite/product
    combined = defaultdict(list)
    for key, obs in sorted(sets.items()):
        wdir = PROC / "windows" / key.replace(":", "_")
        wdir.mkdir(parents=True, exist_ok=True)
        csv_path = wdir / "observations.csv"
        sw.write_observations_csv(obs, csv_path)
        summary["windows"][key] = {
            "n": obs.n, "dataset": obs.dataset, "satellite": obs.satellite,
            "product": obs.product, "csv": str(csv_path),
            "time_start": str(obs.times[0]) if obs.n else None,
            "time_end": str(obs.times[-1]) if obs.n else None,
            "alt_range_m": [float(np.nanmin(obs.alt_m)),
                            float(np.nanmax(obs.alt_m))],
            "n_flag_anomalous": int(np.count_nonzero(
                obs.validity_flag == 1)),
        }
        combined[(obs.satellite, obs.product)].append(obs)

    for (sat, prod), parts in sorted(combined.items()):
        times = np.concatenate([p.times for p in parts])
        order = np.argsort(times, kind="stable")
        merged = sw.SwarmObservationSet(
            dataset="+".join(sorted({p.dataset for p in parts})),
            satellite=sat, product=prod,
            times=np.concatenate([p.times for p in parts])[order],
            lat_deg=np.concatenate([p.lat_deg for p in parts])[order],
            lon_deg=np.concatenate([p.lon_deg for p in parts])[order],
            alt_m=np.concatenate([p.alt_m for p in parts])[order],
            lst_h=np.concatenate([p.lst_h for p in parts])[order],
            density_kg_m3=np.concatenate(
                [p.density_kg_m3 for p in parts])[order],
            density_orbitmean_kg_m3=np.concatenate(
                [p.density_orbitmean_kg_m3 for p in parts])[order],
            validity_flag=np.concatenate(
                [p.validity_flag for p in parts])[order],
            meta={"windows": [p.meta.get("window") for p in parts]})
        out = PROC / f"swarm_{sat.lower()}_{prod}_all.csv"
        sw.write_observations_csv(merged, out)
        summary["totals"][f"{sat}_{prod}"] = {
            "n": merged.n, "csv": str(out),
            "start": str(merged.times[0]), "end": str(merged.times[-1])}
        print(f"{sat}/{prod}: {merged.n} obs -> {out.name}")

    (PROC / "prepare_summary.json").write_text(
        json.dumps(summary, indent=2))
    print(f"summary -> {PROC / 'prepare_summary.json'}")


if __name__ == "__main__":
    sys.exit(main())
