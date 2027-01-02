"""Stage 13 residual-attribution figures.

Reads ``results/residual_attribution/metrics|metadata`` and writes
PNGs to ``results/residual_attribution/plots/``.
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "results" / "residual_attribution"
MET = BASE / "metrics"
META = BASE / "metadata"
RES = BASE / "plots"

WINDOW_DATE = {
    "t01_early_2014dec": "2014-12-18", "t02_high_2015sep": "2015-09-18",
    "t03_low_2016mar": "2016-03-18", "w01_storm_2017sep": "2017-09-11",
    "w02_quiet_2019jul": "2019-07-18", "w03_quiet_2020jun": "2020-06-18",
    "w04_rising_2021nov": "2021-11-07", "w05_elev_2022dec": "2022-12-23",
    "w06_storm_2024may": "2024-05-10", "w07_solarmax_2024_aug":
    "2024-08-18", "w08_highap_2025jun": "2025-06-18",
    "t04_recent_2025sep": "2025-09-18", "t05_recent_2026mar":
    "2026-03-18", "t06_recent_2026aug": "2026-08-18"}


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _exists(name):
    return (MET / name).exists()


def _chrono(rows):
    return sorted(rows, key=lambda r: WINDOW_DATE.get(r.get("window", ""),
                                                      r.get("window", "")))


def _bar_by(rows, xkey, ykey, ax, color="tab:blue", label=None):
    xs = [r[xkey] for r in rows]
    ys = [float(r[ykey]) for r in rows]
    ax.bar(xs, ys, color=color, label=label)
    ax.axhline(1.0, color="k", lw=0.8, ls="--")


def main():
    RES.mkdir(parents=True, exist_ok=True)

    # ---- 1: temporal residual series ---------------------------------
    if _exists("A_temporal_aggregates.csv"):
        a = _read_csv(MET / "A_temporal_aggregates.csv")
        pod = _chrono([r for r in a if r["level"] == "window"
                       and r["scope"] == "pod_all"])
        fig, ax = plt.subplots(figsize=(11, 5))
        xs = np.arange(len(pod))
        ax.plot(xs, [float(r["geomean_ratio"]) for r in pod], "o-",
                label="geomean rho_model/rho_obs")
        ax.plot(xs, [float(r["correction_C"]) for r in pod], "s--",
                label="window correction C_j", alpha=0.7)
        ax.set_xticks(xs)
        ax.set_xticklabels([r["window"] for r in pod], rotation=60,
                           ha="right", fontsize=7)
        ax.set_ylabel("density ratio / correction factor")
        ax.set_title("NRLMSISE-00 residuals by observation window "
                     "(POD, all satellites)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(RES / "01_temporal_residual_series.png", dpi=140)
        plt.close(fig)

        # year + month aggregates
        yrs = [r for r in a if r["level"] == "year"]
        mos = [r for r in a if r["level"] == "month"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        _bar_by(yrs, "year", "geomean_ratio", axes[0], "tab:green")
        axes[0].set_title("Yearly aggregates (POD)")
        _bar_by(mos, "month", "geomean_ratio", axes[1], "tab:orange")
        axes[1].set_title("Month-of-year aggregates (POD)")
        for ax in axes:
            ax.set_ylabel("geomean rho_model/rho_obs")
        fig.tight_layout()
        fig.savefig(RES / "02_year_month_aggregates.png", dpi=140)
        plt.close(fig)

    # ---- 2: solar analysis ---------------------------------------------
    if _exists("B_solar_analysis.csv"):
        b = _read_csv(MET / "B_solar_analysis.csv")
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        for ax, cov in zip(axes, ("f107", "f107a", "f107_minus_f107a")):
            rows = [r for r in b if r["covariate"] == cov]
            _bar_by(rows, "bin", "geomean_ratio", ax, "tab:purple")
            ax.set_title(f"residual vs {cov}")
            ax.tick_params(axis="x", rotation=45)
        ph = [r for r in b if r["covariate"] == "solar_phase"]
        fig2, ax2 = plt.subplots(figsize=(8, 4))
        _bar_by(ph, "bin", "geomean_ratio", ax2, "tab:brown")
        ax2.set_title("residual by approximate solar-cycle phase (POD)")
        ax2.tick_params(axis="x", rotation=30)
        fig2.tight_layout()
        fig2.savefig(RES / "03_solar_phase.png", dpi=140)
        plt.close(fig2)
        fig.tight_layout()
        fig.savefig(RES / "03_solar_flux_residual.png", dpi=140)
        plt.close(fig)

    # ---- 3: geomagnetic history ---------------------------------------
    if _exists("C_geomagnetic_history.csv"):
        c = _read_csv(MET / "C_geomagnetic_history.csv")
        feats = ["ap", "ap_24h", "ap_48h", "ap_72h"]
        fig, axes = plt.subplots(1, 4, figsize=(14, 4), sharey=True)
        for ax, feat in zip(axes, feats):
            rows = [r for r in c if r["feature"] == feat]
            _bar_by(rows, "bin", "geomean_ratio", ax, "tab:cyan")
            ax.set_title(feat)
            ax.tick_params(axis="x", rotation=45)
        axes[0].set_ylabel("geomean rho_model/rho_obs")
        fig.suptitle("Residual vs instantaneous and trailing Ap "
                     "(trailing windows end at observation time)")
        fig.tight_layout()
        fig.savefig(RES / "04_geomagnetic_history.png", dpi=140)
        plt.close(fig)

    # ---- 4: geometry & season ------------------------------------------
    if _exists("DE_geometry_season.csv"):
        de = _read_csv(MET / "DE_geometry_season.csv")
        covs = ["alt_km", "lat_deg", "lst_h", "doy", "lon_deg"]
        fig, axes = plt.subplots(2, 3, figsize=(13, 8))
        axes = axes.ravel()
        for ax, cov in zip(axes, covs):
            rows = [r for r in de if r["covariate"] == cov]
            _bar_by(rows, "bin", "geomean_ratio", ax, "tab:olive")
            ax.set_title(cov)
            ax.tick_params(axis="x", rotation=45, labelsize=7)
        axes[-1].axis("off")
        fig.suptitle("Residual vs geophysical/orbital covariates (POD)")
        fig.tight_layout()
        fig.savefig(RES / "05_geometry_season.png", dpi=140)
        plt.close(fig)

    # ---- 5: matched-condition spread -----------------------------------
    fpath = MET / "F_matched_cells.csv"
    if fpath.exists():
        f = _read_csv(fpath)
        spreads = np.array([float(r["mean_e_spread"]) for r in f])
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(spreads, bins=30, color="teal")
        ax.set_xlabel("within-cell window-to-window spread of mean "
                      "log-residual")
        ax.set_ylabel("count")
        ax.set_title(f"Matched-condition residual spread "
                     f"(n={len(f)} cells spanning >=3 windows)")
        fig.tight_layout()
        fig.savefig(RES / "06_matched_condition_spread.png", dpi=140)
        plt.close(fig)

    # ---- 6: altitude drift vs residual ---------------------------------
    if _exists("G_altitude_drift.csv"):
        g = _read_csv(MET / "G_altitude_drift.csv")
        fig, ax = plt.subplots(figsize=(7, 5))
        for sat, mk in (("A", "o"), ("B", "s"), ("C", "^")):
            rs = [r for r in g if r["satellite"] == sat]
            ax.scatter([float(r["mean_alt_km"]) for r in rs],
                       [float(r["mean_e"]) for r in rs], marker=mk,
                       label=f"Swarm-{sat}", s=45)
        for r in g:
            if r["satellite"] == "A":
                ax.annotate(r["window"].split("_")[0],
                            (float(r["mean_alt_km"]), float(r["mean_e"])),
                            fontsize=6, alpha=0.7)
        ax.set_xlabel("window mean altitude (km)")
        ax.set_ylabel("window mean log-residual")
        ax.set_title("Altitude drift vs residual (window means, POD)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(RES / "07_altitude_drift.png", dpi=140)
        plt.close(fig)

    # ---- 7: POD vs ACC ---------------------------------------------------
    if _exists("H_pod_vs_acc.csv"):
        h = _read_csv(MET / "H_pod_vs_acc.csv")
        wins = sorted({r["window"] for r in h},
                      key=lambda w: WINDOW_DATE.get(w, w))
        fig, ax = plt.subplots(figsize=(9, 4))
        x = np.arange(len(wins))
        for subset, mk, lab in (("pod", "o", "POD"),
                                ("acc", "s", "ACC"),
                                ("pod_matched", "^", "POD (ACC-matched)")):
            ys = []
            for w in wins:
                row = [r for r in h if r["window"] == w
                       and r["subset"] == subset]
                ys.append(float(row[0]["geomean_ratio"]) if row else np.nan)
            ax.plot(x, ys, mk + "-", label=lab)
        ax.set_xticks(x)
        ax.set_xticklabels([w[:12] for w in wins], rotation=45, ha="right",
                           fontsize=7)
        ax.set_ylabel("geomean rho_model/rho_obs")
        ax.set_title("POD vs ACC residuals on shared windows")
        ax.legend()
        fig.tight_layout()
        fig.savefig(RES / "08_pod_vs_acc.png", dpi=140)
        plt.close(fig)

    # ---- 8: attribution models ------------------------------------------
    ipath = META / "I_attribution_models.json"
    if ipath.exists():
        i = json.loads(ipath.read_text())
        names = list(i.keys())
        vals = [i[n]["mean_rmsle"] for n in names]
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(names, vals, color="slateblue")
        ax.set_ylabel("mean leave-one-window-out RMSLE")
        ax.set_title("Incremental statistical attribution models "
                     "(POD subsample, ridge)")
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(RES / "09_attribution_models.png", dpi=140)
        plt.close(fig)

    # ---- 9: JB2008 comparison -------------------------------------------
    jpath = MET / "J_window_model_comparison.csv"
    if jpath.exists():
        j = _read_csv(jpath)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for model, ax in zip(("msis", "jb2008"), axes):
            rows = [r for r in j if r["model"] == model]
            rows = _chrono(rows)
            ax.plot([r["window"][:12] for r in rows],
                    [float(r["geomean_ratio"]) for r in rows], "o-",
                    label=model)
            ax.axhline(1.0, color="k", lw=0.8, ls="--")
            ax.set_title(f"{model} geomean ratio by window")
            ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        fig.savefig(RES / "10_jb2008_comparison.png", dpi=140)
        plt.close(fig)

    print(f"plots -> {RES}")


if __name__ == "__main__":
    main()
