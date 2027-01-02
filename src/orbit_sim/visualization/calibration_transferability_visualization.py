"""Stage 12 transferability figures.

Reads ``results/calibration_transferability/metrics|metadata`` and the
Stage-10/11 comparison CSVs (for covariate-residual panels) and writes
PNGs to ``results/calibration_transferability/plots/``.
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "results" / "calibration_transferability"
MET = BASE / "metrics"
META = BASE / "metadata"
BOOT = BASE / "bootstrap"
RES = BASE / "plots"
OLD_CSV = ROOT / "results" / "observational_validation" / "csv"

STAGE11_C = 0.6008868993171619


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _f(rows, key):
    return np.array([float(r[key]) if r.get(key) not in (None, "")
                     else np.nan for r in rows])


def _window_middate(win):
    """Approximate mid-date label for sorting windows chronologically."""
    order = {
        "t01_early_2014dec": "2014-12-18", "t02_high_2015sep": "2015-09-18",
        "t03_low_2016mar": "2016-03-18", "w01_storm_2017sep": "2017-09-11",
        "w02_quiet_2019jul": "2019-07-18", "w03_quiet_2020jun": "2020-06-18",
        "w04_rising_2021nov": "2021-11-07", "w05_elev_2022dec": "2022-12-23",
        "w06_storm_2024may": "2024-05-10", "w07_solarmax_2024aug":
        "2024-08-18", "w08_highap_2025jun": "2025-06-18",
        "t04_recent_2025sep": "2025-09-18", "t05_recent_2026mar":
        "2026-03-18", "t06_recent_2026aug": "2026-08-18"}
    return order.get(win, win)


def main():
    RES.mkdir(parents=True, exist_ok=True)

    # ---- 1/2: window correction factors + CIs -------------------------
    a = _read_csv(MET / "A_window_corrections.csv")
    pod = [r for r in a if r["scope"] == "pod_all_sats"]
    pod.sort(key=lambda r: _window_middate(r["window"]))
    xs = np.arange(len(pod))
    labels = [r["window"] for r in pod]
    cvals = np.array([float(r["correction_C"]) for r in pod])
    geo = np.array([float(r["geomean_ratio"]) for r in pod])
    per = [r["period"] for r in pod]

    # bootstrap CI lookup
    bs = {}
    bpath = META / "A_window_bootstrap.json"
    if bpath.exists():
        bs = json.loads(bpath.read_text())

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    ax = axes[0]
    for i, (r, c) in enumerate(zip(pod, cvals)):
        key = f"{r['period']}:{r['window']}"
        ci = bs.get(key, {}).get("C")
        if ci:
            ax.errorbar(i, ci["p50"],
                        yerr=[[ci["p50"] - ci["p02.5"]],
                              [ci["p97.5"] - ci["p50"]]],
                        fmt="o", color=("tab:red" if r["period"]
                                        == "stage12" else "tab:blue"),
                        capsize=3)
        else:
            ax.plot(i, c, "o",
                    color="tab:red" if r["period"] == "stage12"
                    else "tab:blue")
    ax.axhline(STAGE11_C, color="k", ls="--", lw=1,
               label=f"Stage-11 C={STAGE11_C:.3f}")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.set_ylabel("Window correction factor C_j = exp(-mean e)")
    ax.set_title("Window-specific calibration factors "
                 "(POD, all satellites; day-block bootstrap 95% CI; "
                 "red = new independent Stage-12 windows)")
    ax.legend()
    ax = axes[1]
    ax.bar(xs, geo, color=["tab:red" if p == "stage12" else "tab:blue"
                           for p in per])
    ax.axhline(1.0, color="k", ls="--", lw=1)
    ax.set_ylabel("Geometric-mean model/obs ratio")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
    fig.tight_layout()
    fig.savefig(RES / "01_window_corrections.png", dpi=140)
    plt.close(fig)

    # ---- 3: RMSLE uncal vs calibrated per window ------------------------
    g = _read_csv(MET / "G_independent_transfer.csv")
    g.sort(key=lambda r: _window_middate(r["window"]))
    xs = np.arange(len(g))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    w = 0.38
    ax.bar(xs - w / 2,
           [float(r["uncal_rmsle"]) for r in g], w, label="uncalibrated")
    ax.bar(xs + w / 2,
           [float(r["cal11_rmsle"]) for r in g], w,
           label=f"C={STAGE11_C:.3f} (Stage 11)")
    ax.set_xticks(xs)
    ax.set_xticklabels([r["window"] for r in g], rotation=60,
                       ha="right", fontsize=7)
    ax.set_ylabel("RMSLE")
    ax.set_title("Per-window RMSLE: uncalibrated vs Stage-11 correction")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RES / "02_rmsle_by_window.png", dpi=140)
    plt.close(fig)

    # ---- 4: geomean ratio uncal vs calibrated ---------------------------
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(xs - w / 2, [float(r["uncal_geomean"]) for r in g], w,
           label="uncalibrated")
    ax.bar(xs + w / 2, [float(r["cal11_geomean"]) for r in g], w,
           label=f"C={STAGE11_C:.3f}")
    ax.axhline(1.0, color="k", ls="--", lw=1)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["window"] for r in g], rotation=60,
                       ha="right", fontsize=7)
    ax.set_ylabel("Geometric-mean model/obs ratio")
    ax.set_title("Per-window density ratio: uncalibrated vs Stage-11")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RES / "03_geomean_by_window.png", dpi=140)
    plt.close(fig)

    # ---- 5-10: residual vs covariates (POD, all periods) ----------------
    # load a deterministic subsample from new CSVs + reuse stage-11 bins
    dep = _read_csv(MET / "B_dependence_bins.csv")
    specs = [("f107", "F10.7 [sfu]"), ("f107a", "F10.7a [sfu]"),
             ("ap", "Daily Ap"), ("alt_km", "Altitude [km]"),
             ("lat_deg", "Latitude [deg]"), ("lst_h", "Local solar time [h]")]
    for cov, xlabel in specs:
        rows = [r for r in dep if r["covariate"] == cov]
        if not rows:
            continue
        import re
        def _bin_center(b):
            nums = re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", b)
            if len(nums) >= 2:
                return 0.5 * (float(nums[0]) + float(nums[-1]))
            return float(nums[0]) if nums else np.nan
        rows = [r for r in rows
                if np.isfinite(_bin_center(r["bin"]))]
        if not rows:
            continue
        xc = np.array([_bin_center(r["bin"]) for r in rows])
        order = np.argsort(xc)
        rows = [rows[i] for i in order]
        xc = xc[order]
        cy = [float(r["correction_C"]) for r in rows]
        gy = [float(r["geomean_ratio"]) for r in rows]
        ns = [int(float(r["n"])) for r in rows]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(xc, cy, "o-", color="tab:blue", label="C_j = exp(-mean e)")
        ax.axhline(STAGE11_C, color="k", ls="--", lw=1,
                   label=f"Stage-11 C={STAGE11_C:.3f}")
        ax.axhline(1.0, color="gray", ls=":", lw=1)
        ax2 = ax.twinx()
        ax2.bar(xc, gy, width=0.6 * np.min(np.diff(xc))
                if len(xc) > 1 else 1.0, alpha=0.25, color="tab:gray",
                label="geomean ratio")
        ax2.set_ylabel("Geometric-mean ratio", color="gray")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Window/bin correction factor C", color="tab:blue")
        ax.set_title(f"Bias vs {xlabel} (all POD observations)")
        for x, n in zip(xc, ns):
            ax.annotate(f"n={n}", (x, 1.0), textcoords="offset points",
                        xytext=(0, -12), fontsize=6, ha="center",
                        color="gray")
        fig.tight_layout()
        fig.savefig(RES / f"04_bias_vs_{cov}.png", dpi=140)
        plt.close(fig)

    # ---- 11: satellite comparison ---------------------------------------
    e = _read_csv(MET / "E_cross_satellite.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    labels = [f"{r['train_sat']}->{r['eval_sat']}" for r in e]
    x = np.arange(len(e))
    ax.bar(x - 0.2, [float(r["uncal_rmsle"]) for r in e], 0.4,
           label="uncalibrated")
    ax.bar(x + 0.2, [float(r["cal_rmsle"]) for r in e], 0.4,
           label="cross-sat calibrated")
    ax.bar(x + 0.55, [float(r["oracle_rmsle"]) for r in e], 0.4,
           label="oracle (self-fit)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("RMSLE")
    ax.set_title("Cross-satellite transfer (identical windows)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "05_cross_satellite.png", dpi=140)
    plt.close(fig)

    # ---- 12: POD vs ACC -----------------------------------------------
    f = _read_csv(MET / "F_pod_vs_acc.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    subs = [r["subset"] for r in f]
    x = np.arange(len(f))
    ax.bar(x - 0.2, [float(r["geomean_ratio"]) for r in f], 0.4,
           label="geomean ratio")
    ax.bar(x + 0.2, [float(r["correction_C"]) for r in f], 0.4,
           label="C_j")
    ax.axhline(1.0, color="k", ls="--", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(subs, fontsize=8)
    ax.set_ylabel("Ratio / correction factor")
    ax.set_title("POD vs ACC bias (matched day x 10 km-altitude subsets)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "06_pod_vs_acc.png", dpi=140)
    plt.close(fig)

    # ---- 13: expanding-window transfer ---------------------------------
    c = _read_csv(MET / "C_expanding_window_transfer.csv")
    c.sort(key=lambda r: _window_middate(r["window"]))
    xs = np.arange(len(c))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    w = 0.38
    ax.bar(xs - w / 2, [float(r["uncal_rmsle"]) for r in c], w,
           label="uncalibrated")
    ax.bar(xs + w / 2, [float(r["cal_rmsle"]) for r in c], w,
           label="expanding-window C")
    ax.set_xticks(xs)
    ax.set_xticklabels([r["window"] for r in c], rotation=60,
                       ha="right", fontsize=7)
    ax.set_ylabel("RMSLE")
    ax.set_title("Rolling (expanding-window) calibration transfer")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RES / "07_expanding_window.png", dpi=140)
    plt.close(fig)

    # ---- 14: LOWO stage-10 ----------------------------------------------
    d = _read_csv(MET / "D_lowo_stage10.csv")
    xs = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    w = 0.38
    ax.bar(xs - w / 2, [float(r["uncal_rmsle"]) for r in d], w,
           label="uncalibrated")
    ax.bar(xs + w / 2, [float(r["cal_rmsle"]) for r in d], w,
           label="LOWO constant")
    ax.set_xticks(xs)
    ax.set_xticklabels([r["window"] for r in d], rotation=45,
                       ha="right", fontsize=8)
    ax.set_ylabel("RMSLE")
    ax.set_title("Leave-one-window-out within Stage-10 windows")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RES / "08_lowo_stage10.png", dpi=140)
    plt.close(fig)

    # ---- 15: window C vs drivers ----------------------------------------
    h = _read_csv(MET / "H_window_C_vs_drivers.csv")
    if h:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for ax, dk, xl in ((axes[0], "mean_f107", "Window mean F10.7 [sfu]"),
                           (axes[1], "mean_ap", "Window mean Ap")):
            x = np.array([float(r[dk]) for r in h])
            y = np.array([float(r["C_window"]) for r in h])
            col = ["tab:red" if r["period"] == "stage12" else "tab:blue"
                   for r in h]
            ax.scatter(x, y, c=col, s=40)
            for r, xi, yi in zip(h, x, y):
                ax.annotate(r["window"].split("_")[0], (xi, yi),
                            fontsize=6)
            ax.axhline(STAGE11_C, color="k", ls="--", lw=1)
            ax.set_xlabel(xl)
            ax.set_ylabel("Window C_j")
        fig.suptitle("Window correction factor vs environmental drivers")
        fig.tight_layout()
        fig.savefig(RES / "09_window_C_vs_drivers.png", dpi=140)
        plt.close(fig)

    print(f"plots -> {RES}")


if __name__ == "__main__":
    main()
