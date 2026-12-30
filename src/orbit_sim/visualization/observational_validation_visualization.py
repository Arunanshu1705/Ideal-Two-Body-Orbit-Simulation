"""Stage 10 observational-validation figures (15 plots).

Reads the processed comparison CSVs produced by
``observational_validation_experiments`` plus the fetch manifest and
writes PNGs to ``results/observational_validation/plots/``.
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CSV = ROOT / "results" / "observational_validation" / "csv"
RAW = ROOT / "results" / "observational_validation" / "data" / "raw"
PROC = ROOT / "results" / "observational_validation" / "data" / "processed"
OUT = ROOT / "results" / "observational_validation" / "plots"


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _f(rows, key):
    return np.array([float(r[key]) if r.get(key) not in (None, "")
                     else np.nan for r in rows])


def _load(tag):
    return _read_csv(CSV / f"{tag}_comparison.csv")


def _arr(rows, key):
    out = []
    for r in rows:
        try:
            out.append(float(r[key]))
        except (TypeError, ValueError):
            out.append(np.nan)
    return np.array(out)


def _times(rows):
    return [r["time_utc"] for r in rows]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads(
        (ROOT / "results" / "observational_validation" / "metadata"
         / "observational_validation_summary.json").read_text())

    sets = {k: _load(k) for k in summary["sets"]}

    # 1. Observed vs model density (Swarm-A POD, log-log)
    rows = sets.get("A_pod", [])
    ro, rm = _arr(rows, "rho_obs"), _arr(rows, "rho_model")
    ok = np.isfinite(ro) & np.isfinite(rm) & (ro > 0) & (rm > 0)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(ro[ok], rm[ok], s=1, alpha=0.15, c="tab:blue")
    lim = [min(ro[ok].min(), rm[ok].min()), max(ro[ok].max(), rm[ok].max())]
    ax.plot(lim, lim, "k--", lw=1, label="1:1")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Observed density [kg/m$^3$] (Swarm-A POD)")
    ax.set_ylabel("NRLMSISE-00 density [kg/m$^3$]")
    ax.set_title(f"Observed vs predicted density  (n={ok.sum():,})")
    ax.legend(); fig.tight_layout()
    fig.savefig(OUT / "01_obs_vs_model.png", dpi=130); plt.close(fig)

    # 2. Density time series (one window, every ~200th point for clarity)
    rows = sets.get("A_pod", [])
    w6 = [r for r in rows if r["time_utc"].startswith("2024-05")]
    t = _times(w6)[::200]
    ro6 = _arr(w6, "rho_obs")[::200]
    rm6 = _arr(w6, "rho_model")[::200]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.semilogy(range(len(t)), ro6, ".", ms=2, label="Swarm-A POD observed")
    ax.semilogy(range(len(t)), rm6, ".", ms=2, label="NRLMSISE-00")
    ax.set_xlabel("sample index (30 s cadence, May 2024 storm window)")
    ax.set_ylabel("density [kg/m$^3$]")
    ax.set_title("Density time series — 2024-05 storm window")
    ax.legend(); fig.tight_layout()
    fig.savefig(OUT / "02_density_timeseries.png", dpi=130); plt.close(fig)

    # 3. Density ratio vs altitude
    alt, rat = _arr(rows, "alt_m") / 1e3, _arr(rows, "rho_model") / _arr(rows, "rho_obs")
    ok = np.isfinite(rat) & (rat > 0) & np.isfinite(alt)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(alt[ok], rat[ok], s=1, alpha=0.1)
    ax.axhline(1.0, color="k", ls="--", lw=1)
    ax.set_xlabel("Geodetic altitude [km]"); ax.set_ylabel("model/obs ratio")
    ax.set_title("Density ratio vs altitude (Swarm-A POD)")
    fig.tight_layout(); fig.savefig(OUT / "03_ratio_vs_altitude.png", dpi=130)
    plt.close(fig)

    # 4. Logarithmic error distribution
    le = _arr(rows, "log_err")
    le = le[np.isfinite(le)]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(le, bins=200, density=True, color="tab:blue", alpha=0.7)
    ax.axvline(0, color="k", ls="--", lw=1)
    ax.set_xlabel("log(model/obs)"); ax.set_ylabel("density")
    ax.set_title(f"Log-density error distribution  (n={le.size:,}, "
                 f"median={np.median(le):.3f})")
    fig.tight_layout(); fig.savefig(OUT / "04_log_error_dist.png", dpi=130)
    plt.close(fig)

    # 5. Error vs latitude
    lat, le = _arr(rows, "lat_deg"), _arr(rows, "log_err")
    ok = np.isfinite(le)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.scatter(lat[ok], le[ok], s=1, alpha=0.08)
    ax.axhline(0, color="k", ls="--", lw=1)
    ax.set_xlabel("Geodetic latitude [deg]"); ax.set_ylabel("log(model/obs)")
    ax.set_title("Log error vs latitude")
    fig.tight_layout(); fig.savefig(OUT / "05_error_vs_latitude.png", dpi=130)
    plt.close(fig)

    # 6. Error vs local solar time
    lst, le = _arr(rows, "lst_h"), _arr(rows, "log_err")
    ok = np.isfinite(le)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.scatter(lst[ok], le[ok], s=1, alpha=0.08)
    ax.axhline(0, color="k", ls="--", lw=1)
    ax.set_xlabel("Local solar time [h]"); ax.set_ylabel("log(model/obs)")
    ax.set_title("Log error vs local solar time")
    fig.tight_layout(); fig.savefig(OUT / "06_error_vs_lst.png", dpi=130)
    plt.close(fig)

    # 7. Error vs F10.7
    f107, le = _arr(rows, "f107"), _arr(rows, "log_err")
    ok = np.isfinite(le) & np.isfinite(f107)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(f107[ok], le[ok], s=1, alpha=0.08)
    ax.axhline(0, color="k", ls="--", lw=1)
    ax.set_xlabel("F10.7 (previous-day, sfu)"); ax.set_ylabel("log(model/obs)")
    ax.set_title("Log error vs solar activity (F10.7)")
    fig.tight_layout(); fig.savefig(OUT / "07_error_vs_f107.png", dpi=130)
    plt.close(fig)

    # 8. Error vs Ap
    ap, le = _arr(rows, "ap"), _arr(rows, "log_err")
    ok = np.isfinite(le) & np.isfinite(ap)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(ap[ok], le[ok], s=1, alpha=0.08)
    ax.axhline(0, color="k", ls="--", lw=1)
    ax.set_xlabel("Daily Ap"); ax.set_ylabel("log(model/obs)")
    ax.set_title("Log error vs geomagnetic activity (Ap)")
    fig.tight_layout(); fig.savefig(OUT / "08_error_vs_ap.png", dpi=130)
    plt.close(fig)

    # 9. Orbit-mean vs instantaneous (per-orbit means of obs vs model)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(ro[ok], rm[ok], s=1, alpha=0.1, label="instantaneous")
    # orbit-mean comparison rows are in the orbitmean metrics; plot daily means
    days = np.array([t[:10] for t in _times(rows)])
    udays = sorted(set(days))
    dm_o = [np.nanmean(ro[days == d]) for d in udays]
    dm_m = [np.nanmean(rm[days == d]) for d in udays]
    dm_o, dm_m = np.array(dm_o), np.array(dm_m)
    okd = np.isfinite(dm_o) & np.isfinite(dm_m) & (dm_o > 0) & (dm_m > 0)
    ax.scatter(dm_o[okd], dm_m[okd], s=30, c="red", marker="x",
               label="daily means")
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Observed density [kg/m$^3$]")
    ax.set_ylabel("NRLMSISE-00 density [kg/m$^3$]")
    ax.set_title("Instantaneous vs aggregated comparison (Swarm-A POD)")
    ax.legend(); fig.tight_layout()
    fig.savefig(OUT / "09_orbitmean_vs_instant.png", dpi=130); plt.close(fig)

    # 10. POD vs ACC daily-mean densities
    acc = sets.get("A_acc", [])
    if acc:
        days_a = np.array([t[:10] for t in _times(acc)])
        ra = _arr(acc, "rho_obs")
        common = sorted(set(days) & set(days_a))
        vp = np.array([np.nanmean(ro[days == d]) for d in common])
        va = np.array([np.nanmean(ra[days_a == d]) for d in common])
        okc = np.isfinite(vp) & np.isfinite(va) & (vp > 0) & (va > 0)
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.scatter(vp[okc], va[okc], s=40)
        l2 = [min(vp[okc].min(), va[okc].min()),
              max(vp[okc].max(), va[okc].max())]
        ax.plot(l2, l2, "k--", lw=1)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("POD daily-mean density [kg/m$^3$]")
        ax.set_ylabel("ACC daily-mean density [kg/m$^3$]")
        ax.set_title(f"POD vs ACC observed density, daily means "
                     f"(n={okc.sum()} days)")
        fig.tight_layout()
        fig.savefig(OUT / "10_pod_vs_acc.png", dpi=130); plt.close(fig)
    else:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "ACC comparison unavailable", ha="center")
        fig.savefig(OUT / "10_pod_vs_acc.png", dpi=130); plt.close(fig)

    # 11. Satellite comparison: median log error per satellite (POD)
    fig, ax = plt.subplots(figsize=(7, 4))
    meds, ns = [], []
    for sat in ("A", "B", "C"):
        r = sets.get(f"{sat}_pod", [])
        le_s = _arr(r, "log_err"); le_s = le_s[np.isfinite(le_s)]
        meds.append(np.median(le_s)); ns.append(le_s.size)
    ax.bar(["Swarm-A", "Swarm-B", "Swarm-C"], meds, color="tab:blue")
    ax.axhline(0, color="k", lw=0.8)
    for i, n in enumerate(ns):
        ax.text(i, meds[i], f"n={n:,}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("median log(model/obs)")
    ax.set_title("Satellite-specific density bias (POD)")
    fig.tight_layout(); fig.savefig(OUT / "11_satellite_comparison.png",
                                    dpi=130); plt.close(fig)

    # 12. Residual heatmap: altitude x latitude (median log err)
    alt_km, lat_d, le = _arr(rows, "alt_m") / 1e3, _arr(rows, "lat_deg"), _arr(rows, "log_err")
    ok = np.isfinite(le)
    ab = np.linspace(alt_km[ok].min(), alt_km[ok].max(), 8)
    lb = np.linspace(-90, 90, 7)
    H = np.full((len(ab) - 1, len(lb) - 1), np.nan)
    ia = np.clip(np.digitize(alt_km[ok], ab) - 1, 0, len(ab) - 2)
    il = np.clip(np.digitize(lat_d[ok], lb) - 1, 0, len(lb) - 2)
    H = np.full((len(ab) - 1, len(lb) - 1), np.nan)
    for a in range(len(ab) - 1):
        for l in range(len(lb) - 1):
            m = ok & (ia == a) & (il == l)
            if m.sum() > 20:
                H[a, l] = np.median(le[m])
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(H, origin="lower", aspect="auto",
                   extent=[lb[0], lb[-1], ab[0], ab[-1]], cmap="RdBu_r",
                   vmin=-1, vmax=1)
    ax.set_xlabel("latitude [deg]"); ax.set_ylabel("altitude [km]")
    ax.set_title("Median log(model/obs) — altitude x latitude")
    fig.colorbar(im, label="median log error")
    fig.tight_layout(); fig.savefig(OUT / "12_residual_alt_lat.png", dpi=130)
    plt.close(fig)

    # 13. Residual heatmap: altitude x LST
    lst_h = _arr(rows, "lst_h")
    ok = np.isfinite(le)
    sb = np.linspace(0, 24, 7)
    H2 = np.full((len(ab) - 1, len(sb) - 1), np.nan)
    isa = np.clip(np.digitize(alt_km[ok], ab) - 1, 0, len(ab) - 2)
    isl = np.clip(np.digitize(lst_h[ok] % 24, sb) - 1, 0, len(sb) - 2)
    for a in range(len(ab) - 1):
        for l in range(len(sb) - 1):
            m = ok & (isa == a) & (isl == l)
            if m.sum() > 20:
                H2[a, l] = np.median(le[m])
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(H2, origin="lower", aspect="auto",
                   extent=[sb[0], sb[-1], ab[0], ab[-1]], cmap="RdBu_r",
                   vmin=-1, vmax=1)
    ax.set_xlabel("local solar time [h]"); ax.set_ylabel("altitude [km]")
    ax.set_title("Median log(model/obs) — altitude x LST")
    fig.colorbar(im, label="median log error")
    fig.tight_layout(); fig.savefig(OUT / "13_residual_alt_lst.png", dpi=130)
    plt.close(fig)

    # 14. QC exclusion summary (Swarm-A POD)
    qc = _read_csv(CSV / "a_pod_qc_counts.csv")
    fig, ax = plt.subplots(figsize=(9, 4))
    labels = [r["qc"] for r in qc]
    keys = [k for k in qc[0] if k != "qc"]
    x = np.arange(len(labels))
    for j, k in enumerate(keys):
        ax.bar(x + j * 0.4 - 0.2, [float(r[k]) for r in qc],
               width=0.4, label=k)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("count"); ax.set_yscale("log")
    ax.set_title("QC exclusion counts (Swarm-A POD)")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "14_qc_exclusions.png", dpi=130)
    plt.close(fig)

    # 15. Coverage timeline
    manifest = json.loads((RAW / "fetch_manifest.json").read_text())
    fig, ax = plt.subplots(figsize=(11, 4))
    colors = {"pod": "tab:blue", "acc": "tab:red"}
    for key, info in manifest["fetches"].items():
        name = key.split(":")[0]
        prod = "acc" if "acc" in name else "pod"
        sat = name.split("_")[1].upper()
        s = np.datetime64(info["start_utc"][:19].replace("T", " "))
        e = np.datetime64(info["stop_utc"][:19].replace("T", " "))
        y = {"A": 0, "B": 1, "C": 2}[sat] + (0.15 if prod == "acc" else 0)
        ax.barh(y, (e - s) / np.timedelta64(1, "D"), left=s, height=0.12,
                color=colors[prod], alpha=0.8)
    ax.set_yticks([0, 1, 2]); ax.set_yticklabels(
        ["Swarm-A", "Swarm-B", "Swarm-C"])
    ax.set_xlabel("UTC"); ax.set_title("Observational data coverage timeline")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="tab:blue", label="DNSxPOD_2"),
                       Patch(color="tab:red", label="DNSxACC_2")],
              loc="lower left")
    fig.tight_layout(); fig.savefig(OUT / "15_coverage_timeline.png", dpi=130)
    plt.close(fig)

    print("wrote 15 plots ->", OUT)


if __name__ == "__main__":
    main()
