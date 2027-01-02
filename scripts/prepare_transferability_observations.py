"""Prepare Stage-12 transferability comparison tables (offline).

Reads the raw HAPI payloads fetched by
``scripts/fetch_transferability_observations.py`` under
``results/calibration_transferability/data/raw/``, evaluates
NRLMSISE-00 at each observation's actual position/epoch using the
Stage-9 space-weather series (identical configuration to Stage 10),
applies the same relaxed QC, and writes per-(satellite,product)
comparison CSVs under ``results/calibration_transferability/csv/``.

Every row carries a ``window`` label so temporal-transfer experiments
can group by independent 7-day windows.  Stage-10/11 outputs are not
modified.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from orbit_sim.atmospheres import space_weather_sources as sws  # noqa: E402
from orbit_sim.observations import density_validation as dv  # noqa: E402
from orbit_sim.observations import swarm as sw  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "results" / "calibration_transferability"
RAW = BASE / "data" / "raw"
PROC = BASE / "data" / "processed"
CSV = BASE / "csv"
META = BASE / "metadata"
SIM_CSV = (ROOT / "results" / "space_weather" / "data" / "processed"
           / "space_weather_sim.csv")

DATASET_INFO = {
    "SW_OPER_DNSAPOD_2_": ("pod", "A"),
    "SW_OPER_DNSBPOD_2_": ("pod", "B"),
    "SW_OPER_DNSCPOD_2_": ("pod", "C"),
    "SW_OPER_DNSAACC_2_": ("acc", "A"),
    "SW_OPER_DNSCACC_2_": ("acc", "C"),
}


def load_sets():
    manifest = json.loads((RAW / "fetch_manifest.json").read_text())
    sets = {}
    for key, info in manifest.get("fetches", {}).items():
        dataset = info["dataset"]
        product, sat = DATASET_INFO[dataset]
        payload = Path(info["raw_file"]).read_bytes()
        if not payload.strip():
            continue
        obs = sw.parse_hapi_csv(payload, dataset, sat, product,
                                meta={"fetch": info,
                                      "window": key.split(":", 1)[1]})
        sets[key] = obs
    return sets


def comparison_rows(obs, comp):
    mask = comp["qc_mask_relaxed"]
    em = comp["env_match"]
    idx = np.where(mask)[0]
    rows = []
    for i in idx:
        ro = obs.density_kg_m3[i]
        rm = comp["rho_model"][i]
        rows.append({
            "time_utc": str(obs.times[i].astype("datetime64[us]")
                            .astype(object)),
            "window": obs.meta.get("window", ""),
            "satellite": obs.satellite, "product": obs.product,
            "lat_deg": obs.lat_deg[i], "lon_deg": obs.lon_deg[i],
            "alt_m": obs.alt_m[i], "lst_h": obs.lst_h[i],
            "rho_obs": ro, "rho_model": rm,
            "log_err": (float(np.log(rm / ro))
                        if ro > 0 and np.isfinite(rm) and rm > 0
                        else float("nan")),
            "f107": em["f107"][i], "f107a": em["f107a"][i],
            "ap": em["ap"][i],
            "env_status": em["env_status"][i],
            "env_f107_status": em["env_f107_status"][i],
            "env_flags": "|".join(em["env_flags"][i]),
        })
    return rows


def main():
    PROC.mkdir(parents=True, exist_ok=True)
    CSV.mkdir(parents=True, exist_ok=True)
    META.mkdir(parents=True, exist_ok=True)
    sets = load_sets()
    print(f"{len(sets)} non-empty observation sets")

    series = sws.series_from_extended_csv(SIM_CSV)

    # group sets by (satellite, product); evaluate each window set then
    # merge rows (keeps window label per row)
    groups = {}
    for key, obs in sets.items():
        groups.setdefault((obs.satellite, obs.product), []).append(
            (key, obs))

    summary = {"n_sets": len(sets), "windows": {}, "sets_out": {}}
    for (sat, prod), parts in sorted(groups.items()):
        all_rows = []
        n_acc = 0
        for key, obs in sorted(parts):
            comp = dv.build_comparison(obs, series)
            rows = comparison_rows(obs, comp)
            all_rows.extend(rows)
            n_acc += comp["qc_counts_relaxed"].get("accepted", 0)
            summary["windows"][key] = {
                "n_raw": int(obs.n), "n_accepted": len(rows),
                "window": obs.meta.get("window"),
                "satellite": sat, "product": prod,
                "alt_range_m": [float(np.nanmin(obs.alt_m)),
                                float(np.nanmax(obs.alt_m))]}
            print(f"  {key}: {obs.n} obs -> {len(rows)} accepted",
                  flush=True)
        tag = f"{sat.lower()}_{prod}"
        out = CSV / f"t_{tag}_comparison.csv"
        if all_rows:
            keys = sorted({k for r in all_rows for k in r})
            with open(out, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                for r in all_rows:
                    w.writerow({k: ("" if isinstance(v, float)
                                    and not np.isfinite(v) else v)
                                for k, v in r.items()})
        summary["sets_out"][tag] = {
            "n": len(all_rows), "csv": str(out),
            "satellite": sat, "product": prod}
        print(f"{sat}/{prod}: {len(all_rows)} rows -> {out.name}",
              flush=True)

    (META / "transferability_prepare_summary.json").write_text(
        json.dumps(summary, indent=2, default=str))
    print("summary ->",
          META / "transferability_prepare_summary.json")


if __name__ == "__main__":
    sys.exit(main())
