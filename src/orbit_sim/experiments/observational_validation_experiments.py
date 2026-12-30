"""Stage 10 observational-validation experiments A-I.

Compares ESA Swarm satellite-derived thermospheric densities
(DNSxPOD_2 primary, DNSxACC_2 secondary) against NRLMSISE-00 evaluated
at each observation's actual geodetic position and UTC epoch, using the
Stage 9 extended space-weather series for F10.7/F10.7a/Ap inputs.

IMPORTANT: this is an *uncalibrated baseline*.  No atmospheric
parameter, scale factor or drag coefficient is tuned here.

Inputs (all offline, produced by earlier scripts):
  - Swarm observations : results/observational_validation/data/processed/
                          swarm_{a,b,c}_{pod,acc}_all.csv is NOT used —
                          the experiment re-parses raw HAPI payloads so
                          checksums/provenance stay attached.  The parsed
                          sets are cached under data/processed/obs_cache/.
  - Environment series  : results/space_weather/data/processed/
                          space_weather_sim.csv  (imputation-flagged;
                          used for the working comparison)
                          space_weather_canonical.csv (strict, NaN kept;
                          used for the definitive-only sensitivity check
                          via env provenance flags — see Exp I)

Outputs: results/observational_validation/csv/*.csv,
         results/observational_validation/metadata/*.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from orbit_sim.atmospheres import space_weather_sources as sws  # noqa: E402
from orbit_sim.observations import swarm as sw  # noqa: E402
from orbit_sim.observations import density_validation as dv  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "results" / "observational_validation" / "data" / "raw"
PROC = ROOT / "results" / "observational_validation" / "data" / "processed"
CACHE = PROC / "obs_cache"
OUT_CSV = ROOT / "results" / "observational_validation" / "csv"
OUT_META = ROOT / "results" / "observational_validation" / "metadata"

SIM_CSV = (ROOT / "results" / "space_weather" / "data" / "processed"
           / "space_weather_sim.csv")
CANON_CSV = (ROOT / "results" / "space_weather" / "data" / "processed"
             / "space_weather_canonical.csv")

DATASET_INFO = {
    "SW_OPER_DNSAPOD_2_": ("pod", "A"),
    "SW_OPER_DNSBPOD_2_": ("pod", "B"),
    "SW_OPER_DNSCPOD_2_": ("pod", "C"),
    "SW_OPER_DNSAACC_2_": ("acc", "A"),
    "SW_OPER_DNSBACC_2_": ("acc", "B"),
    "SW_OPER_DNSCACC_2_": ("acc", "C"),
}


def load_observation_sets():
    """Parse raw payloads -> per (satellite, product, window) sets.

    Results are cached as .npz under data/processed/obs_cache so repeated
    experiment runs stay offline and fast.
    """
    manifest = json.loads((RAW / "fetch_manifest.json").read_text())
    sets = []
    CACHE.mkdir(parents=True, exist_ok=True)
    for key, info in sorted(manifest.get("fetches", {}).items()):
        dataset = info["dataset"]
        product, sat = DATASET_INFO[dataset]
        window = key.split(":", 1)[1]
        cache = CACHE / f"{key.replace(':', '_')}.npz"
        meta = {"fetch": info, "window": window}
        if cache.exists():
            z = np.load(cache, allow_pickle=False)
            obs = sw.SwarmObservationSet(
                dataset=dataset, satellite=sat, product=product,
                times=z["times"], lat_deg=z["lat_deg"],
                lon_deg=z["lon_deg"], alt_m=z["alt_m"],
                lst_h=z["lst_h"], density_kg_m3=z["density_kg_m3"],
                density_orbitmean_kg_m3=z["density_orbitmean_kg_m3"],
                validity_flag=z["validity_flag"], meta=meta)
        else:
            payload = Path(info["raw_file"]).read_bytes()
            if not payload.strip():
                continue  # documented empty window (ACC gap)
            obs = sw.parse_hapi_csv(payload, dataset, sat, product,
                                    meta=meta)
            np.savez_compressed(
                cache, times=obs.times, lat_deg=obs.lat_deg,
                lon_deg=obs.lon_deg, alt_m=obs.alt_m, lst_h=obs.lst_h,
                density_kg_m3=obs.density_kg_m3,
                density_orbitmean_kg_m3=obs.density_orbitmean_kg_m3,
                validity_flag=obs.validity_flag)
        sets.append(obs)
    return sets


def merge_sets(sets):
    """Merge observation sets sharing (satellite, product)."""
    groups = {}
    for o in sets:
        groups.setdefault((o.satellite, o.product), []).append(o)
    merged = []
    for (sat, prod), parts in sorted(groups.items()):
        times = np.concatenate([p.times for p in parts])
        order = np.argsort(times, kind="stable")
        merged.append(sw.SwarmObservationSet(
            dataset="+".join(sorted({p.dataset for p in parts})),
            satellite=sat, product=prod,
            times=times[order],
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
            meta={"windows": [p.meta.get("window") for p in parts]}))
    return merged


def _rows_to_csv(path, rows):
    import csv
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = sorted({k for r in rows for k in r})
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if isinstance(v, float) and not np.isfinite(v)
                            else v) for k, v in r.items()})


def _metric_row(met, **extra):
    row = {"n": met["n"]}
    for k in ("mbe", "mae", "rmse", "mape", "median_abs_rel",
              "mean_rel", "mean_log", "median_log", "std_log",
              "geomean_ratio", "n_rel", "n_log", "n_nonpositive"):
        row[k] = met.get(k, float("nan"))
    row.update(extra)
    return row


def run_experiment(obs_sets, series):
    """Run A-I for every merged observation set; return summary dict."""
    OUT_CSV.mkdir(parents=True, exist_ok=True)
    OUT_META.mkdir(parents=True, exist_ok=True)

    comparisons = {}
    for obs in obs_sets:
        comp = dv.build_comparison(obs, series)
        key = f"{obs.satellite}_{obs.product}"
        comparisons[key] = comp
        _dump_set_results(comp, key)

    # Cross-set experiments
    exp_f = experiment_f_pod_vs_acc(comparisons)
    exp_g = experiment_g_satellites(comparisons)
    exp_i = experiment_i_provenance(comparisons, series)

    summary = {
        "environment_series": series.summary(),
        "sim_csv": str(SIM_CSV),
        "canonical_csv": str(CANON_CSV),
        "n_observation_sets": len(comparisons),
        "sets": {k: {
            "n_obs": int(c["obs"].n),
            "satellite": c["obs"].satellite,
            "product": c["obs"].product,
            "metrics_relaxed": c["metrics_relaxed"],
            "metrics_strict": c["metrics_strict"],
            "metrics_orbitmean": c["metrics_orbitmean"],
            "n_orbits": c["n_orbits"],
            "qc_counts_relaxed": c["qc_counts_relaxed"],
            "qc_counts_strict": c["qc_counts_strict"],
        } for k, c in comparisons.items()},
        "experiment_f_pod_vs_acc": exp_f,
        "experiment_g_satellites": exp_g,
        "experiment_i_provenance": exp_i,
    }
    (OUT_META / "observational_validation_summary.json").write_text(
        json.dumps(summary, indent=2, default=str))
    return summary, comparisons


def _dump_set_results(comp, key):
    obs = comp["obs"]
    tag = key.lower()

    # A + baseline metrics
    _rows_to_csv(OUT_CSV / f"{tag}_baseline_metrics.csv", [
        _metric_row(comp["metrics_relaxed"], qc="relaxed"),
        _metric_row(comp["metrics_strict"], qc="strict")])

    # B orbit-mean
    _rows_to_csv(OUT_CSV / f"{tag}_orbitmean_metrics.csv", [
        _metric_row(comp["metrics_orbitmean"], n_orbits=comp["n_orbits"])])

    # C/D/E stratified tables
    for stratum, rows in comp["strata"].items():
        _rows_to_csv(OUT_CSV / f"{tag}_strata_{stratum}.csv",
                     [_metric_row(r, stratum=r["stratum"], bin=r["bin"])
                      for r in rows])

    # H QC sensitivity detail
    _rows_to_csv(OUT_CSV / f"{tag}_qc_counts.csv", [
        {"qc": "relaxed", **comp["qc_counts_relaxed"]},
        {"qc": "strict", **comp["qc_counts_strict"]}])

    # Per-observation comparison table (accepted relaxed rows only, to
    # keep size sane) with full environmental provenance.
    mask = comp["qc_mask_relaxed"]
    em = comp["env_match"]
    rows = []
    idx = np.where(mask)[0]
    # cap at 200k rows per set for CSV size
    if idx.size > 200_000:
        idx = idx[np.linspace(0, idx.size - 1, 200_000).astype(int)]
    for i in idx:
        rows.append({
            "time_utc": str(obs.times[i].astype("datetime64[us]")
                            .astype(object)),
            "satellite": obs.satellite, "product": obs.product,
            "lat_deg": obs.lat_deg[i], "lon_deg": obs.lon_deg[i],
            "alt_m": obs.alt_m[i], "lst_h": obs.lst_h[i],
            "rho_obs": obs.density_kg_m3[i],
            "rho_model": comp["rho_model"][i],
            "rel_err": ((comp["rho_model"][i] - obs.density_kg_m3[i])
                        / obs.density_kg_m3[i]
                        if obs.density_kg_m3[i] > 0 else float("nan")),
            "log_err": (float(np.log(comp["rho_model"][i]
                                     / obs.density_kg_m3[i]))
                        if obs.density_kg_m3[i] > 0
                        and comp["rho_model"][i] > 0 else float("nan")),
            "f107": em["f107"][i], "f107a": em["f107a"][i],
            "ap": em["ap"][i],
            "env_status": em["env_status"][i],
            "env_f107_status": em["env_f107_status"][i],
            "env_flags": "|".join(em["env_flags"][i]),
        })
    _rows_to_csv(OUT_CSV / f"{tag}_comparison.csv", rows)


def experiment_f_pod_vs_acc(comparisons):
    """POD vs ACC: metrics side-by-side + daily-mean obs comparison."""
    out = {"metrics": {}, "daily_mean_comparison": {}}
    for key, comp in comparisons.items():
        sat, prod = comp["obs"].satellite, comp["obs"].product
        out["metrics"][key] = {
            "relaxed": comp["metrics_relaxed"],
            "strict": comp["metrics_strict"]}
        if prod != "pod":
            continue
        acc_key = f"{sat}_acc"
        if acc_key not in comparisons:
            continue
        pod, acc = comp["obs"], comparisons[acc_key]["obs"]
        # daily mean observed density per window day for each product
        def daily(obs):
            days = obs.times.astype("datetime64[D]")
            res = {}
            for d in np.unique(days):
                m = days == d
                res[str(d)] = float(np.nanmean(obs.density_kg_m3[m]))
            return res
        dp, da = daily(pod), daily(acc)
        common = sorted(set(dp) & set(da))
        if common:
            vp = np.array([dp[d] for d in common])
            va = np.array([da[d] for d in common])
            out["daily_mean_comparison"][sat] = density_metrics_safe(vp, va)
    return out


def density_metrics_safe(a, b):
    m = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    if m.sum() < 3:
        return {"n": int(m.sum())}
    le = np.log(b[m] / a[m])
    return {"n": int(m.sum()),
            "mean_log_acc_over_pod": float(np.mean(le)),
            "median_log_acc_over_pod": float(np.median(le)),
            "geomean_ratio_acc_over_pod": float(np.exp(np.mean(le)))}


def experiment_g_satellites(comparisons):
    """Per-satellite POD metrics (A/B/C kept separate)."""
    out = {}
    for key, comp in comparisons.items():
        if comp["obs"].product != "pod":
            continue
        out[comp["obs"].satellite] = {
            "n_obs": int(comp["obs"].n),
            "relaxed": comp["metrics_relaxed"],
            "strict": comp["metrics_strict"],
            "orbitmean": comp["metrics_orbitmean"],
            "n_orbits": comp["n_orbits"]}
    return out


def experiment_i_provenance(comparisons, series):
    """Strict definitive-input subset vs relaxed (imputed/non-def ok)."""
    out = {}
    for key, comp in comparisons.items():
        if comp["obs"].product != "pod":
            continue
        out[key] = {
            "strict_definitive": comp["metrics_strict"],
            "relaxed": comp["metrics_relaxed"],
            "n_strict": comp["qc_counts_strict"].get("accepted"),
            "n_relaxed": comp["qc_counts_relaxed"].get("accepted"),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", default=str(SIM_CSV),
                    help="extended space-weather CSV (default: sim)")
    ap.add_argument("--canonical-check", action="store_true",
                    help="also evaluate with the strict canonical CSV")
    args = ap.parse_args()

    series = sws.series_from_extended_csv(args.series)
    sets = load_observation_sets()
    merged = merge_sets(sets)
    print(f"loaded {len(sets)} windows -> {len(merged)} sets: "
          + ", ".join(f"{o.satellite}/{o.product}({o.n})" for o in merged))

    summary, comparisons = run_experiment(merged, series)

    if args.canonical_check and Path(CANON_CSV).exists():
        canon = sws.series_from_extended_csv(CANON_CSV)
        # canonical has NaN f107a windows; values_at raises for those obs
        # -> they become env_unavailable, which is the honest behaviour.
        comp_canon = {}
        for obs in merged:
            if obs.product != "pod":
                continue
            comp = dv.build_comparison(obs, canon)
            comp_canon[f"{obs.satellite}_{obs.product}"] = {
                "n_env_ok": int(comp["env_match"]["env_ok"].sum()),
                "n_obs": obs.n,
                "metrics_relaxed": comp["metrics_relaxed"],
            }
            print(f"canonical {obs.satellite}: env_ok "
                  f"{comp['env_match']['env_ok'].sum()}/{obs.n}")
        (OUT_META / "canonical_series_check.json").write_text(
            json.dumps(comp_canon, indent=2, default=str))

    print("done ->", OUT_CSV, OUT_META)
    for k, c in summary["sets"].items():
        mr = c["metrics_relaxed"]
        print(f"{k}: n={c['n_obs']} MAPE={mr['mape']:.1f}% "
              f"medlog={mr['median_log']:.3f} geomean_ratio="
              f"{mr['geomean_ratio']:.3f}")


if __name__ == "__main__":
    sys.exit(main())
