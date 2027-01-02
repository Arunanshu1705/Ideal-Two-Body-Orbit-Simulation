"""Stage 11 calibration figures.

Reads the Stage-10 comparison CSVs (for residual diagnostics) and the
Stage-11 outputs under ``results/calibration/`` and writes PNGs to
``results/calibration/plots/``.
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from orbit_sim.experiments import calibration_experiments as ce

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results" / "calibration"
RES = OUT / "plots"
MET = OUT / "metrics"
META = OUT / "metadata"
BOOT = OUT / "bootstrap"


def _f(rows, key):
    out = np.empty(len(rows))
    for i, r in enumerate(rows):
        try:
            out[i] = float(r[key])
        except (TypeError, ValueError, KeyError):
            out[i] = np.nan
    return out


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _binned(x, y, edges, min_n=30):
    """Return (centers, mean, sem, n) per bin."""
    idx = np.digitize(x, edges) - 1
    xc, ym, ns = [], [], []
    for b in range(len(edges) - 1):
        m = idx == b
        n = int(m.sum())
        if n < min_n:
            continue
        xc.append(0.5 * (edges[b] + edges[b + 1]))
        ym.append(float(np.nanmean(y[m])))
        ns.append(n)
    return np.array(xc), np.array(ym), np.array(ns)


def _scatter_sample(recs, key, max_n=4000, seed=0):
    """Deterministic thin sample of (x, log_err) for scatter plots."""
    rng = np.random.default_rng(seed)
    vals = np.array([r[key] for r in recs], dtype=float)
    e = np.array([r["log_err"] for r in recs], dtype=float)
    ok = np.isfinite(vals) & np.isfinite(e)
    vals, e = vals[ok], e[ok]
    if vals.size > max_n:
        pick = rng.choice(vals.size, max_n, replace=False)
        vals, e = vals[pick], e[pick]
    return vals, e


def main():
    RES.mkdir(parents=True, exist_ok=True)
    recs = ce.load_comparisons()
    train = [r for r in recs if ce.assign_partition(r) == "train"]
    print(f"loaded {len(recs)} records ({len(train)} train)")

    e_all = np.array([r["log_err"] for r in train])

    # ---- residual dependence (binned mean log residual, train only) ----
    specs = [
        ("altitude", "alt_m", np.linspace(400e3, 540e3, 15),
         "Altitude [km]", lambda v: v * 1e-3),
        ("latitude", "lat_deg", np.linspace(-90, 90, 13),
         "Geodetic latitude [deg]", lambda v: v),
        ("lst", "lst_h", np.linspace(0, 24, 13),
         "Local solar time [h]", lambda v: v),
        ("f107", "f107", np.array([60, 80, 100, 120, 140, 160, 180, 220]),
         "F10.7 [sfu]", lambda v: v),
        ("f107a", "f107a", np.array([60, 80, 100, 120, 140, 160, 180, 220]),
         "F10.7a [sfu]", lambda v: v),
        ("ap", "ap", np.array([0, 5, 10, 15, 20, 30, 50, 100, 200]),
         "Daily Ap", lambda v: v),
    ]
    for name, key, edges, xlabel, xform in specs:
        x = np.array([r[key] for r in train], dtype=float)
        ok = np.isfinite(x) & np.isfinite(e_all)
        x, y = xform(x[ok]), e_all[ok]
        edges_t = xform(edges)
        xc, ym, ns = _binned(x, y, edges_t)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.axhline(0.0, color="k", lw=0.8, ls="--")
        ax.plot(xc, ym, "o-", color="tab:blue")
        for xi, yi, ni in zip(xc, ym, ns):
            ax.annotate(f"n={ni}", (xi, yi), textcoords="offset points",
                        xytext=(0, 6), fontsize=6, ha="center",
                        color="gray")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(r"Mean log residual $\ln(\rho_{model}/\rho_{obs})$")
        ax.set_title(f"NRLMSISE-00 residual vs {name} (Swarm-A train 2017-2022)")
        fig.tight_layout()
        fig.savefig(RES / f"01_residual_vs_{name}.png", dpi=140)
        plt.close(fig)

    # scatter versions for the four key drivers (subsampled)
    for name, key in (("altitude", "alt_m"), ("latitude", "lat_deg"),
                      ("lst", "lst_h"), ("f107", "f107"),
                      ("f107a", "f107a"), ("ap", "ap")):
        x, y = _scatter_sample(train, key)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.scatter(x, y, s=1.5, alpha=0.15, color="tab:blue")
        ax.axhline(0.0, color="k", lw=0.8, ls="--")
        ax.set_xlabel(name)
        ax.set_ylabel(r"$\ln(\rho_{model}/\rho_{obs})$")
        ax.set_title(f"Residual scatter vs {name} "
                     f"(n={x.size} sample of {len(train)})")
        fig.tight_layout()
        fig.savefig(RES / f"02_scatter_{name}.png", dpi=140)
        plt.close(fig)

    # ---- distributions by categorical variables ----
    def _dist_plot(title, groups, fname):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        data = [np.asarray(g) for g in groups.values()]
        labels = list(groups.keys())
        data = [d[np.isfinite(d)] for d in data]
        ax.boxplot(data, tick_labels=labels, showfliers=False)
        ax.axhline(0.0, color="k", lw=0.8, ls="--")
        ax.set_ylabel(r"$\ln(\rho_{model}/\rho_{obs})$")
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(RES / fname, dpi=140)
        plt.close(fig)

    _dist_plot("Residual distribution by satellite (train period)",
               {s: [r["log_err"] for r in train
                    if r["satellite"] == s] for s in ("A", "B", "C")},
               "03_dist_by_satellite.png")
    _dist_plot("Residual distribution by year",
               {str(y): [r["log_err"] for r in train if r["year"] == y]
                for y in range(2017, 2023)},
               "04_dist_by_year.png")
    f107 = np.array([r["f107"] for r in train])
    _dist_plot("Residual distribution by solar activity (F10.7)",
               {"F10.7<70": [r["log_err"] for r, f in zip(train, f107)
                             if f < 70],
                "70-120": [r["log_err"] for r, f in zip(train, f107)
                           if 70 <= f < 120],
                "120-180": [r["log_err"] for r, f in zip(train, f107)
                            if 120 <= f < 180],
                ">=180": [r["log_err"] for r, f in zip(train, f107)
                          if f >= 180]},
               "05_dist_by_solar_activity.png")
    ap = np.array([r["ap"] for r in train])
    _dist_plot("Residual distribution by geomagnetic activity (Ap)",
               {"Ap<10": [r["log_err"] for r, a in zip(train, ap)
                          if a < 10],
                "10-30": [r["log_err"] for r, a in zip(train, ap)
                          if 10 <= a < 30],
                "30-70": [r["log_err"] for r, a in zip(train, ap)
                          if 30 <= a < 70],
                ">=70": [r["log_err"] for r, a in zip(train, ap)
                         if a >= 70]},
               "06_dist_by_geomag_activity.png")

    # ---- 2D heatmap: altitude x F10.7 ----
    alt = np.array([r["alt_m"] for r in train]) * 1e-3
    f107v = np.array([r["f107"] for r in train])
    ok = np.isfinite(alt) & np.isfinite(f107v) & np.isfinite(e_all)
    alt, f107v, ev = alt[ok], f107v[ok], e_all[ok]
    ae = np.linspace(alt.min(), alt.max(), 12)
    fe = np.array([60, 90, 120, 150, 180, 220])
    H = np.full((len(fe) - 1, len(ae) - 1), np.nan)
    N = np.zeros_like(H)
    ai = np.clip(np.digitize(alt, ae) - 1, 0, H.shape[1] - 1)
    fi = np.clip(np.digitize(f107v, fe) - 1, 0, H.shape[0] - 1)
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            m = (fi == i) & (ai == j)
            N[i, j] = m.sum()
            if m.sum() >= 50:
                H[i, j] = np.mean(ev[m])
    fig, ax = plt.subplots(figsize=(7, 5))
    ae_c = 0.5 * (ae[:-1] + ae[1:])
    fe_c = 0.5 * (fe[:-1] + fe[1:])
    im = ax.pcolormesh(ae_c, fe_c, H, cmap="RdBu_r",
                       vmin=-0.4, vmax=0.4, shading="nearest")
    ax.set_xlabel("Altitude [km]")
    ax.set_ylabel("F10.7 [sfu]")
    ax.set_title("Mean log residual: altitude x F10.7 (train)")
    fig.colorbar(im, ax=ax, label=r"$\ln(\rho_{model}/\rho_{obs})$")
    fig.tight_layout()
    fig.savefig(RES / "07_heatmap_alt_f107.png", dpi=140)
    plt.close(fig)

    # ---- observed vs predicted (log-log, subsample) ----
    ro = np.array([r["rho_obs"] for r in train])
    rm = np.array([r["rho_model"] for r in train])
    ok = np.isfinite(ro) & np.isfinite(rm) & (ro > 0) & (rm > 0)
    ro, rm = ro[ok], rm[ok]
    if ro.size > 8000:
        pick = np.random.default_rng(0).choice(ro.size, 8000,
                                               replace=False)
        ro, rm = ro[pick], rm[pick]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(ro, rm, s=2, alpha=0.2, color="tab:blue")
    lo = np.log10(min(ro.min(), rm.min()))
    hi = np.log10(max(ro.max(), rm.max()))
    ax.plot([10 ** lo, 10 ** hi], [10 ** lo, 10 ** hi], "k--", lw=1,
            label="model = observed")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"Observed density $\rho_{obs}$ [kg/m$^3$]")
    ax.set_ylabel(r"NRLMSISE-00 $\rho_{model}$ [kg/m$^3$]")
    ax.set_title(f"Observed vs predicted density (n={ro.size} sample)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RES / "08_obs_vs_pred.png", dpi=140)
    plt.close(fig)

    # ---- partition metrics bar chart ----
    pm_path = MET / "CDEFG_partition_metrics.csv"
    if pm_path.exists():
        rows = _read_csv(pm_path)
        lut = {}
        for r in rows:
            if r["model"] in ("uncalibrated", "constant", "selected"):
                lut[(r["partition"], r["model"])] = (
                    float(r["geomean_ratio"]), float(r["rmsle"]))
        partitions = sorted({p for p, _ in lut})
        models = ["uncalibrated", "constant", "selected"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for ax, mi, ylabel in ((axes[0], 0, "Geometric-mean ratio"),
                               (axes[1], 1, "RMSLE")):
            x = np.arange(len(partitions))
            w = 0.25
            for k, mname in enumerate(models):
                vals = [lut.get((p_, mname), (np.nan,) * 2)[mi]
                        for p_ in partitions]
                ax.bar(x + (k - 1) * w, vals, w, label=mname)
            ax.axhline(1.0 if mi == 2 else 0.0, color="k", lw=0.8,
                       ls="--")
            ax.set_xticks(x)
            ax.set_xticklabels(partitions, rotation=30, ha="right",
                               fontsize=8)
            ax.set_ylabel(ylabel)
        axes[0].legend(fontsize=8)
        fig.suptitle("Holdout performance by partition and model")
        fig.tight_layout()
        fig.savefig(RES / "09_partition_metrics.png", dpi=140)
        plt.close(fig)

    # ---- LOWO-CV comparison ----
    cv_path = META / "H_lowo_cv_summary.json"
    if cv_path.exists():
        cv = json.loads(cv_path.read_text())
        names = [k for k in cv if k != "uncalibrated"]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        x = np.arange(len(names) + 1)
        labels = ["uncalibrated"] + names
        rms = [cv.get("uncalibrated", {}).get("rmsle", np.nan)] + \
              [cv[k]["rmsle"] for k in names]
        male = [cv.get("uncalibrated", {}).get("male", np.nan)] + \
               [cv[k]["male"] for k in names]
        ax.bar(x - 0.2, rms, 0.4, label="RMSLE")
        ax.bar(x + 0.2, male, 0.4, label="MALE")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("Log-error metric (train LOWO-CV)")
        ax.set_title("Leave-one-window-out CV on training partition")
        ax.legend()
        fig.tight_layout()
        fig.savefig(RES / "10_lowo_cv.png", dpi=140)
        plt.close(fig)

    # ---- bootstrap CIs ----
    bs_path = META / "I_bootstrap_summary.json"
    if bs_path.exists():
        bs = json.loads(bs_path.read_text())
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
        for ax, pname in zip(axes, ("temporal_holdout",
                                    "cross_sat_holdout")):
            if pname not in bs:
                continue
            models = bs[pname]["models"]
            keys = [k for k in models
                    if "geo" in models[k]]
            ypos = np.arange(len(keys))
            for i, k in enumerate(keys):
                ci = models[k]["geo"]
                ax.errorbar(ci["p50"], i,
                            xerr=[[ci["p50"] - ci["p02.5"]],
                                  [ci["p97.5"] - ci["p50"]]],
                            fmt="o", capsize=4, label=k)
            ax.axvline(1.0, color="k", lw=0.8, ls="--")
            ax.set_yticks(ypos)
            ax.set_yticklabels(keys, fontsize=8)
            ax.set_xlabel("Geometric-mean ratio (day-block bootstrap 95% CI)")
            ax.set_title(pname)
        fig.suptitle("Bootstrap uncertainty on holdout geomean ratio")
        fig.tight_layout()
        fig.savefig(RES / "11_bootstrap_ci.png", dpi=140)
        plt.close(fig)

    # ---- orbital lifetimes ----
    j_path = MET / "J_orbital_lifetimes.csv"
    if j_path.exists():
        rows = _read_csv(j_path)
        ok = [r for r in rows if r.get("status") == "reentry"
              and r.get("t_event_days") not in ("", "nan")]
        if ok:
            epochs = sorted({r["epoch"] for r in ok})
            cases = sorted({r["atmosphere"] for r in ok})
            fig, ax = plt.subplots(figsize=(8, 4.5))
            x = np.arange(len(cases))
            w = 0.8 / max(len(epochs), 1)
            for k, ep in enumerate(epochs):
                vals = [next((float(r["t_event_days"]) for r in ok
                              if r["epoch"] == ep and r["atmosphere"] == c),
                             np.nan) for c in cases]
                ax.bar(x + (k - len(epochs) / 2 + 0.5) * w, vals, w,
                       label=ep)
            ax.set_xticks(x)
            ax.set_xticklabels(cases, rotation=30, ha="right", fontsize=8)
            ax.set_ylabel("Time to 100 km interface [days]")
            ax.set_title("Orbital decay sensitivity to density model")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(RES / "12_orbital_lifetimes.png", dpi=140)
            plt.close(fig)

    print(f"plots -> {RES}")


if __name__ == "__main__":
    main()
