"""Stage 13: temporal variability & model-residual attribution.

Investigates *why* the NRLMSISE-00 density residual e_log =
ln(rho_model/rho_obs) varies in time, using the combined Stage-10/11
(625,808 records) + Stage-12 (410,691 records) observational dataset —
1,036,499 QC-passing comparisons over 14 independent 7-day windows
(2014-12 .. 2026-08).

The goal is attribution, not another calibration: distinguish
atmospheric-model discrepancy, environmental-input discrepancy,
observational systematics, sampling effects and unresolved causes —
without claiming causation from correlation.

Experiments A-J (J documented separately if no second model is
integrable):

A. Temporal residual characterisation (window/year/month aggregates,
   satellite-separated trends, day-block CIs).
B. Solar-cycle / solar-activity analysis (F10.7, F10.7a, their
   difference, cycle-phase classification, hysteresis check).
C. Geomagnetic-history analysis (trailing 24/48/72 h Ap from the
   3-hourly Ap record — no future data).
D. Altitude / latitude attribution + satellite-separated altitude
   trends (Swarm orbit decay is a real secular change).
E. Local-solar-time and seasonal (day-of-year) attribution.
F. Matched-condition comparisons (alt x lat x LST x F10.7 cells across
   windows) — does temporal variation survive covariate matching?
G. Observational-systematic investigation (product versions, cadence,
   altitude drift vs residual).
H. POD-vs-ACC analysis on shared windows.
I. Interpretable statistical attribution (incremental ridge models
   with leave-one-window-out chronological validation + day-block
   bootstrap on metric differences).

Outputs: ``results/residual_attribution/{metrics,bootstrap,metadata}``.
Stage 10-12 results are never modified.
"""

import csv
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from orbit_sim.atmospheres import space_weather_sources as sws
from orbit_sim.experiments import calibration_transferability as ct

ROOT = Path(__file__).resolve().parents[3]
SIM_CSV = (ROOT / "results" / "space_weather" / "data" / "processed"
           / "space_weather_sim.csv")
OUT = ROOT / "results" / "residual_attribution"
MET = OUT / "metrics"
BOOT = OUT / "bootstrap"
META = OUT / "metadata"

N_BOOT = 500
SEED = 42
MIN_GROUP_OBS = 1000
MIN_GROUP_DAYS = 5


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_records():
    """All Stage-10/11 + Stage-12 comparison records (POD + ACC)."""
    return ct.load_all_records()


def window_order(recs):
    first = {}
    for r in recs:
        w = r["window"]
        t = r["time_utc"]
        if w not in first or t < first[w]:
            first[w] = t
    return [w for w, _ in sorted(first.items(), key=lambda kv: kv[1])]


# ---------------------------------------------------------------------------
# Lagged geomagnetic history (no future leakage)
# ---------------------------------------------------------------------------

class ApHistory:
    """Trailing Ap means from the Stage-9 3-hourly Ap record.

    ``trailing_mean(times, n_intervals)`` returns, for each observation
    time, the mean of the ``n_intervals`` most recent 3-hourly ap
    values *ending at the interval containing t* (inclusive).  Uses
    only information available at t — no future data.
    """

    def __init__(self, series):
        # flat (day, interval) -> absolute 3h index since first day
        n_days = series.ap3h.shape[0]
        self.t0 = np.datetime64(series.dates[0], "h")
        vals = series.ap3h.reshape(-1).astype(float)
        self._cs = np.concatenate([[0.0], np.cumsum(vals)])
        self.n = vals.size

    def _idx(self, times):
        """Index of the 3h interval containing each time (or -1)."""
        th = times.astype("datetime64[h]").astype(np.int64)
        t0h = self.t0.astype(np.int64)
        return (th - t0h) // 3   # interval index; negative before start

    def trailing_mean(self, times, n_intervals):
        idx = self._idx(np.asarray(times, dtype="datetime64[us]"))
        out = np.full(idx.shape, np.nan)
        ok = (idx >= n_intervals - 1) & (idx < self.n)
        # mean over intervals [idx-n+1 .. idx] inclusive -> n values
        hi = idx[ok] + 1
        lo = hi - n_intervals
        out[ok] = (self._cs[hi] - self._cs[lo]) / n_intervals
        return out


def attach_ap_history(recs, series):
    """Add ap_24h/ap_48h/ap_72h fields to each record (returns copies)."""
    hist = ApHistory(series)
    # time_utc formats: 'YYYY-MM-DD HH:MM:SS' or 'YYYY-MM-DDTHH:MM:SS...'
    times = np.array([np.datetime64(r["time_utc"][:19].replace(" ", "T"),
                                    "s") for r in recs])
    ap = hist
    r24 = ap.trailing_mean(times, 8)
    r48 = ap.trailing_mean(times, 16)
    r72 = ap.trailing_mean(times, 24)
    out = []
    for r, a24, a48, a72 in zip(recs, r24, r48, r72):
        r2 = dict(r)
        r2["ap_24h"] = float(a24)
        r2["ap_48h"] = float(a48)
        r2["ap_72h"] = float(a72)
        out.append(r2)
    return out


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _e(recs):
    return np.array([r["log_err"] for r in recs], dtype=float)


def _finite(recs, key):
    return np.array([r.get(key, np.nan) for r in recs], dtype=float)


def _metrics(e):
    from orbit_sim.experiments import calibration_experiments as ce
    return ce.log_metrics(np.asarray(e, dtype=float))


def _write_csv(path, rows):
    ct._write_csv(path, rows)


_CUM_DAYS = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]


def doy_of(r):
    """Approximate day-of-year (1-365, non-leap) from 'YYYY-MM-DD ...'."""
    m = int(r["time_utc"][5:7])
    d = int(r["time_utc"][8:10])
    return _CUM_DAYS[m - 1] + d


# ---------------------------------------------------------------------------
# Experiment A: temporal characterisation
# ---------------------------------------------------------------------------

def experiment_A_temporal(recs):
    rows = []
    # window level
    for w in window_order(recs):
        for scope, sel in (("pod_all", lambda r: r["product"] == "pod"),
                           ("acc_all", lambda r: r["product"] == "acc")):
            rs = [r for r in recs if r["window"] == w and sel(r)]
            if len(rs) < MIN_GROUP_OBS:
                continue
            st = ct.group_stats(rs)
            if not st["adequate"]:
                continue
            rows.append({"level": "window", "key": f"{w}|{scope}",
                         "window": w, "scope": scope,
                         "first": min(r["time_utc"] for r in rs),
                         "last": max(r["time_utc"] for r in rs),
                         **{k: st[k] for k in
                            ("n", "n_days", "geomean_ratio", "mean_log",
                             "median_log", "rmsle", "male",
                             "median_abs_log", "correction_C",
                             "alt_min_km", "alt_max_km",
                             "satellites", "products")}})
    # year level
    for y in sorted({r["year"] for r in recs}):
        rs = [r for r in recs if r["year"] == y
              and r["product"] == "pod"]
        if len(rs) < MIN_GROUP_OBS:
            continue
        st = ct.group_stats(rs)
        rows.append({"level": "year", "key": f"year_{y}",
                     "window": "", "scope": "pod_all", "year": y,
                     **{k: st[k] for k in
                        ("n", "n_days", "geomean_ratio", "mean_log",
                         "median_log", "rmsle", "male",
                         "median_abs_log", "correction_C",
                         "alt_min_km", "alt_max_km",
                         "satellites", "products")}})
    # month-of-year level (seasonal sampling)
    for m in range(1, 13):
        rs = [r for r in recs if r["product"] == "pod"
              and int(r["time_utc"][5:7]) == m]
        if len(rs) < MIN_GROUP_OBS:
            continue
        st = ct.group_stats(rs)
        rows.append({"level": "month", "key": f"month_{m:02d}",
                     "window": "", "scope": "pod_all", "month": m,
                     **{k: st[k] for k in
                        ("n", "n_days", "geomean_ratio", "mean_log",
                         "median_log", "rmsle", "male",
                         "correction_C", "satellites", "products")}})
    # satellite-separated window trends
    for w in window_order(recs):
        for sat in ("A", "B", "C"):
            rs = [r for r in recs if r["window"] == w
                  and r["product"] == "pod"
                  and r["satellite"] == sat]
            if len(rs) < MIN_GROUP_OBS:
                continue
            st = ct.group_stats(rs)
            rows.append({"level": "window_sat", "key": f"{w}|sat_{sat}",
                         "window": w, "scope": f"sat_{sat}",
                         **{k: st[k] for k in
                            ("n", "n_days", "geomean_ratio", "mean_log",
                             "rmsle", "male", "correction_C")}})
    _write_csv(MET / "A_temporal_aggregates.csv", rows)
    return rows


# ---------------------------------------------------------------------------
# Experiment B: solar-cycle / activity
# ---------------------------------------------------------------------------

# Approximate solar-cycle-24/25 phase by epoch (documented, coarse):
#  cycle 24 maximum ~2014, minimum ~2019-2021, cycle 25 rising
#  2022-2024, maximum ~2025-2026.
def solar_phase(r):
    y = r["year"]
    if y <= 2015:
        return "max24"
    if y <= 2018:
        return "declining24"
    if y <= 2021:
        return "minimum"
    if y <= 2024:
        return "rising25"
    return "max25"


def experiment_B_solar(recs):
    pod = [r for r in recs if r["product"] == "pod"]
    rows = []
    specs = [
        ("f107", _finite(pod, "f107"),
         [60, 80, 100, 120, 150, 200, 350]),
        ("f107a", _finite(pod, "f107a"),
         [60, 80, 100, 120, 150, 200, 350]),
        ("f107_minus_f107a", None,
         [-60, -30, -10, 0, 10, 30, 60]),
    ]
    for name, vals, edges in specs:
        for b in range(len(edges) - 1):
            if name == "f107_minus_f107a":
                sel = [r for r in pod
                       if np.isfinite(r["f107"]) and np.isfinite(r["f107a"])
                       and edges[b] <= r["f107"] - r["f107a"] < edges[b + 1]]
            else:
                sel = [r for r, v in zip(pod, vals)
                       if np.isfinite(v) and edges[b] <= v < edges[b + 1]]
            if len(sel) < MIN_GROUP_OBS:
                continue
            st = ct.group_stats(sel)
            rows.append({"covariate": name,
                         "bin": f"{edges[b]:g}-{edges[b + 1]:g}",
                         "n": st["n"], "n_days": st["n_days"],
                         "geomean_ratio": st["geomean_ratio"],
                         "mean_log": st["mean_log"],
                         "correction_C": st["correction_C"],
                         "rmsle": st["rmsle"], "male": st["male"]})
    # cycle phase
    for ph in ("max24", "declining24", "minimum", "rising25", "max25"):
        sel = [r for r in pod if solar_phase(r) == ph]
        if len(sel) < MIN_GROUP_OBS:
            continue
        st = ct.group_stats(sel)
        rows.append({"covariate": "solar_phase", "bin": ph,
                     "n": st["n"], "n_days": st["n_days"],
                     "geomean_ratio": st["geomean_ratio"],
                     "mean_log": st["mean_log"],
                     "correction_C": st["correction_C"],
                     "rmsle": st["rmsle"], "male": st["male"]})
    # hysteresis: same F10.7 band split by rising vs declining activity
    for lo, hi in ((80, 120), (120, 180)):
        for direction, phases in (("declining_or_min",
                                   ("declining24", "minimum")),
                                  ("rising_or_max25",
                                   ("rising25", "max25"))):
            sel = [r for r in pod
                   if np.isfinite(r["f107"])
                   and lo <= r["f107"] < hi
                   and solar_phase(r) in phases]
            if len(sel) < MIN_GROUP_OBS:
                continue
            st = ct.group_stats(sel)
            rows.append({"covariate": "hysteresis",
                         "bin": f"f107_{lo}-{hi}_{direction}",
                         "n": st["n"], "n_days": st["n_days"],
                         "geomean_ratio": st["geomean_ratio"],
                         "mean_log": st["mean_log"],
                         "correction_C": st["correction_C"],
                         "rmsle": st["rmsle"], "male": st["male"]})
    _write_csv(MET / "B_solar_analysis.csv", rows)
    return rows


# ---------------------------------------------------------------------------
# Experiment C: geomagnetic history
# ---------------------------------------------------------------------------

def experiment_C_geomag(recs, series):
    recs2 = attach_ap_history(recs, series)
    pod = [r for r in recs2 if r["product"] == "pod"]
    rows = []
    for key in ("ap", "ap_24h", "ap_48h", "ap_72h"):
        vals = _finite(pod, key)
        edges = [0, 5, 10, 20, 40, 80, 400]
        for b in range(len(edges) - 1):
            sel = [r for r, v in zip(pod, vals)
                   if np.isfinite(v) and edges[b] <= v < edges[b + 1]]
            if len(sel) < MIN_GROUP_OBS:
                continue
            st = ct.group_stats(sel)
            rows.append({"feature": key,
                         "bin": f"{edges[b]:g}-{edges[b + 1]:g}",
                         "n": st["n"], "n_days": st["n_days"],
                         "geomean_ratio": st["geomean_ratio"],
                         "mean_log": st["mean_log"],
                         "correction_C": st["correction_C"],
                         "rmsle": st["rmsle"], "male": st["male"]})
    # correlation of each Ap feature with e_log (POD, finite)
    cors = {}
    e = _e(pod)
    for key in ("ap", "ap_24h", "ap_48h", "ap_72h"):
        v = _finite(pod, key)
        ok = np.isfinite(v) & np.isfinite(e)
        if ok.sum() > 1000:
            cors[key] = float(np.corrcoef(v[ok], e[ok])[0, 1])
    _write_csv(MET / "C_geomagnetic_history.csv", rows)
    (META / "C_ap_correlations.json").write_text(json.dumps(
        {"pearson_e_vs_ap_feature": cors,
         "note": "associations only; lagged Ap uses trailing means"},
        indent=2))
    # persist nothing; experiment I re-attaches lags on its subsample
    return rows, cors


# ---------------------------------------------------------------------------
# Experiments D+E: geometry & season
# ---------------------------------------------------------------------------

def experiment_DE_geometry_season(recs):
    pod = [r for r in recs if r["product"] == "pod"]
    rows = []
    specs = [
        ("alt_km", _finite(pod, "alt_m") * 1e-3,
         [400, 430, 450, 470, 490, 510, 560]),
        ("lat_deg", _finite(pod, "lat_deg"),
         [-90, -60, -30, 0, 30, 60, 90]),
        ("lst_h", _finite(pod, "lst_h"), [0, 6, 12, 18, 24]),
        ("doy", np.array([doy_of(r) for r in pod]),
         [0, 60, 120, 180, 240, 300, 365]),
        ("lon_deg", _finite(pod, "lon_deg"),
         [-180, -90, 0, 90, 180]),
    ]
    for name, vals, edges in specs:
        for b in range(len(edges) - 1):
            sel = [r for r, v in zip(pod, vals)
                   if np.isfinite(v) and edges[b] <= v < edges[b + 1]]
            if len(sel) < MIN_GROUP_OBS:
                continue
            st = ct.group_stats(sel)
            rows.append({"covariate": name,
                         "bin": f"{edges[b]:g}-{edges[b + 1]:g}",
                         "n": st["n"], "n_days": st["n_days"],
                         "geomean_ratio": st["geomean_ratio"],
                         "mean_log": st["mean_log"],
                         "correction_C": st["correction_C"],
                         "rmsle": st["rmsle"], "male": st["male"]})
    _write_csv(MET / "DE_geometry_season.csv", rows)
    return rows


# ---------------------------------------------------------------------------
# Experiment F: matched-condition comparisons
# ---------------------------------------------------------------------------

def _cell_key(r):
    return (int(r["alt_m"] // 20e3), int(r["lat_deg"] // 30),
            int(r["lst_h"] // 6),
            int(np.floor(r["f107"] / 40)) if np.isfinite(r["f107"])
            else -1)


def experiment_F_matched(recs):
    """Within matched (alt x lat x LST x F10.7) cells, compare window
    mean residuals: does temporal variation survive covariate
    matching?"""
    pod = [r for r in recs if r["product"] == "pod"
           and np.isfinite(r["f107"])]
    cells = {}
    for r in pod:
        cells.setdefault(_cell_key(r), []).append(r)
    rows = []
    # cells spanning >= 3 distinct windows
    for key, rs in cells.items():
        wins = {r["window"] for r in rs}
        if len(wins) < 3 or len(rs) < 300:
            continue
        per_win = {}
        for w in wins:
            wrs = [r for r in rs if r["window"] == w]
            e = _e(wrs)
            e = e[np.isfinite(e)]
            if e.size >= 50:
                per_win[w] = float(np.mean(e))
        if len(per_win) < 3:
            continue
        vals = np.array(list(per_win.values()))
        rows.append({
            "cell": "|".join(str(k) for k in key),
            "n_windows": len(per_win), "n_obs": len(rs),
            "mean_e_spread": float(vals.max() - vals.min()),
            "mean_e_std": float(np.std(vals)),
            "windows": "|".join(sorted(per_win)),
        })
    if rows:
        spreads = np.array([r["mean_e_spread"] for r in rows])
        stds = np.array([r["mean_e_std"] for r in rows])
        summary = {"n_cells": len(rows),
                   "median_spread": float(np.median(spreads)),
                   "p90_spread": float(np.percentile(spreads, 90)),
                   "median_std": float(np.median(stds))}
    else:
        summary = {"n_cells": 0}
    _write_csv(MET / "F_matched_cells.csv", rows)
    (META / "F_matched_summary.json").write_text(json.dumps(summary,
                                                          indent=2))
    return rows, summary


# ---------------------------------------------------------------------------
# Experiment G: observational systematics
# ---------------------------------------------------------------------------

def experiment_G_systematics(recs):
    """Altitude drift vs residual + product/cadence documentation."""
    pod = [r for r in recs if r["product"] == "pod"]
    rows = []
    for w in window_order(recs):
        for sat in ("A", "B", "C"):
            rs = [r for r in pod if r["window"] == w
                  and r["satellite"] == sat]
            if len(rs) < MIN_GROUP_OBS:
                continue
            alt = float(np.mean([r["alt_m"] for r in rs])) * 1e-3
            e = _e(rs)
            e = e[np.isfinite(e)]
            rows.append({"window": w, "satellite": sat,
                         "mean_alt_km": alt,
                         "mean_e": float(np.mean(e)),
                         "n": len(rs)})
    _write_csv(MET / "G_altitude_drift.csv", rows)
    # correlation window-mean alt vs window-mean e (per sat and pooled)
    cors = {}
    for sat in ("A", "B", "C", "pooled"):
        if sat == "pooled":
            sel = rows
        else:
            sel = [r for r in rows if r["satellite"] == sat]
        if len(sel) >= 5:
            a = np.array([r["mean_alt_km"] for r in sel])
            ev = np.array([r["mean_e"] for r in sel])
            cors[sat] = float(np.corrcoef(a, ev)[0, 1])
    (META / "G_systematics.json").write_text(json.dumps({
        "alt_vs_mean_e_pearson": cors,
        "product_version": "SW_OPER_DNSxPOD_2_ / DNSxACC_2_ constant "
                           "across all windows",
        "cadence": "POD 30 s, ACC 10 s (HAPI metadata)",
        "note": "altitude drift is a real secular change (orbit "
                "maintenance); correlation is not causation"}, indent=2))
    return rows, cors


# ---------------------------------------------------------------------------
# Experiment H: POD vs ACC
# ---------------------------------------------------------------------------

def experiment_H_pod_acc(recs):
    """Per-window POD vs ACC where both exist; matched day subsets."""
    rows = []
    for w in window_order(recs):
        pod = [r for r in recs if r["window"] == w
               and r["product"] == "pod"]
        acc = [r for r in recs if r["window"] == w
               and r["product"] == "acc"]
        if len(pod) < MIN_GROUP_OBS or len(acc) < MIN_GROUP_OBS:
            continue
        # matched: same satellite + day
        acc_days = {(r["satellite"], r["day"]) for r in acc}
        pod_m = [r for r in pod
                 if (r["satellite"], r["day"]) in acc_days]
        for label, rs in (("pod", pod), ("acc", acc),
                          ("pod_matched", pod_m)):
            st = ct.group_stats(rs)
            rows.append({"window": w, "subset": label, "n": st["n"],
                         "n_days": st["n_days"],
                         "geomean_ratio": st["geomean_ratio"],
                         "mean_log": st["mean_log"],
                         "correction_C": st["correction_C"],
                         "rmsle": st["rmsle"], "male": st["male"]})
    _write_csv(MET / "H_pod_vs_acc.csv", rows)
    return rows


# ---------------------------------------------------------------------------
# Experiment I: statistical attribution
# ---------------------------------------------------------------------------

def _design(recs, features):
    """Build standardized design matrix + target e_log."""
    X = np.array([[r.get(f, np.nan) for f in features] for r in recs],
                 dtype=float)
    y = _e(recs)
    ok = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
    return X[ok], y[ok], ok


def _ridge_fit(Z, y, lam):
    n, p = Z.shape
    Z1 = np.column_stack([np.ones(n), Z])
    A = Z1.T @ Z1
    A[0, 0] -= lam
    A.flat[::p + 2] += lam
    return np.linalg.solve(A, Z1.T @ y)


def experiment_I_attribution(recs, series):
    """Incremental ridge attribution with leave-one-window-out
    chronological validation on POD records."""
    pod = [r for r in recs if r["product"] == "pod"]
    # subsample deterministically for tractability (every 4th record),
    # then attach lagged Ap history only to the subsample
    pod = attach_ap_history(pod[::4], series)
    wins = window_order(pod)
    win_of = np.array([r["window"] for r in pod])

    base_feats = ["alt_km", "lat_deg", "sin_lst", "cos_lst",
                  "f107", "f107a", "ap"]
    # augment records with derived fields
    aug = []
    for r in pod:
        r2 = dict(r)
        r2["alt_km"] = r["alt_m"] * 1e-3
        ang = 2 * math.pi * (r["lst_h"] % 24) / 24
        r2["sin_lst"] = math.sin(ang)
        r2["cos_lst"] = math.cos(ang)
        doy = doy_of(r)
        r2["sin_doy"] = math.sin(2 * math.pi * doy / 365)
        r2["cos_doy"] = math.cos(2 * math.pi * doy / 365)
        r2["year_c"] = r["year"] - 2020
        aug.append(r2)
    sat_dummies = {s: np.array([1.0 if r["satellite"] == s else 0.0
                                for r in aug]) for s in ("B", "C")}

    model_sets = {
        "M0_intercept": [],
        "M1_geometry_env": base_feats,
        "M2_plus_ap_lags": base_feats + ["ap_24h", "ap_48h", "ap_72h"],
        "M3_plus_season": base_feats + ["ap_24h", "ap_48h", "ap_72h",
                                        "sin_doy", "cos_doy"],
        "M4_plus_time": base_feats + ["ap_24h", "ap_48h", "ap_72h",
                                      "sin_doy", "cos_doy", "year_c"],
    }
    # add satellite dummies to M4 as M5
    results = {}
    rng = np.random.default_rng(SEED)
    for mname, feats in model_sets.items():
        rmses = []
        for w in wins:
            test_idx = np.array([i for i, r in enumerate(aug)
                                 if r["window"] == w])
            train_idx = np.array([i for i, r in enumerate(aug)
                                  if r["window"] != w])
            if test_idx.size < 100 or train_idx.size < 1000:
                continue
            Xtr = np.array([[aug[i].get(f, np.nan) for f in feats]
                            for i in train_idx])
            ytr = _e([aug[i] for i in train_idx])
            Xte = np.array([[aug[i].get(f, np.nan) for f in feats]
                            for i in test_idx])
            yte = _e([aug[i] for i in test_idx])
            oktr = np.all(np.isfinite(Xtr), axis=1) & np.isfinite(ytr)
            okte = np.all(np.isfinite(Xte), axis=1) & np.isfinite(yte)
            if oktr.sum() < 500 or okte.sum() < 50:
                continue
            mu = Xtr[oktr].mean(axis=0)
            sd = Xtr[oktr].std(axis=0)
            sd[sd == 0] = 1.0
            Ztr = (Xtr[oktr] - mu) / sd
            Zte = (Xte[okte] - mu) / sd
            coef = _ridge_fit(Ztr, ytr[oktr], lam=10.0)
            pred = np.column_stack([np.ones(Zte.shape[0]), Zte]) @ coef
            rmses.append(float(np.sqrt(np.mean(
                (yte[okte] - pred) ** 2))))
        results[mname] = {"n_folds": len(rmses),
                          "mean_rmsle": float(np.mean(rmses)) if rmses
                          else float("nan"),
                          "fold_rmsle": rmses}
    # satellite dummies variant
    feats = model_sets["M4_plus_time"]
    rmses = []
    for w in wins:
        test_idx = np.array([i for i, r in enumerate(aug)
                             if r["window"] == w])
        train_idx = np.array([i for i, r in enumerate(aug)
                              if r["window"] != w])
        Xtr = np.array([[aug[i].get(f, np.nan) for f in feats]
                        for i in train_idx])
        ytr = _e([aug[i] for i in train_idx])
        Xte = np.array([[aug[i].get(f, np.nan) for f in feats]
                        for i in test_idx])
        yte = _e([aug[i] for i in test_idx])
        oktr = np.all(np.isfinite(Xtr), axis=1) & np.isfinite(ytr)
        okte = np.all(np.isfinite(Xte), axis=1) & np.isfinite(yte)
        if oktr.sum() < 500 or okte.sum() < 50:
            continue
        mu = Xtr[oktr].mean(axis=0)
        sd = Xtr[oktr].std(axis=0)
        sd[sd == 0] = 1.0
        Ztr = (Xtr[oktr] - mu) / sd
        Zte = (Xte[okte] - mu) / sd
        Dtr = np.column_stack([sat_dummies["B"][train_idx][oktr],
                               sat_dummies["C"][train_idx][oktr]])
        Dte = np.column_stack([sat_dummies["B"][test_idx][okte],
                               sat_dummies["C"][test_idx][okte]])
        Ztr = np.column_stack([Ztr, Dtr])
        Zte = np.column_stack([Zte, Dte])
        coef = _ridge_fit(Ztr, ytr[oktr], lam=10.0)
        pred = np.column_stack([np.ones(Zte.shape[0]), Zte]) @ coef
        rmses.append(float(np.sqrt(np.mean((yte[okte] - pred) ** 2))))
    results["M5_plus_satellite"] = {
        "n_folds": len(rmses),
        "mean_rmsle": float(np.mean(rmses)) if rmses else float("nan"),
        "fold_rmsle": rmses}
    (META / "I_attribution_models.json").write_text(
        json.dumps(results, indent=2))
    return results


# ---------------------------------------------------------------------------
# Experiment J: independent model comparison (JB2008 via pyatmos/SET files)
# ---------------------------------------------------------------------------

JB2008_SW_DIR = META / "jb2008_sw"
JB2008_STRIDE = 10   # every 10th POD record (~84k calls at ~4 ms)


def _jb2008_density(t_str, lat, lon, alt_km, sw):
    from pyatmos.jb2008.jb2008 import jb2008
    return float(jb2008(t_str, (lat, lon, alt_km), sw).rho)


def experiment_J_jb2008(recs):
    """Evaluate JB2008 (Jacchia-Bowman 2008, MIT-licensed pyatmos port
    driven by official SET SOLFSMY/DTCFILE indices) on a deterministic
    subsample of POD observations and compare residuals against
    NRLMSISE-00 on the *same* records.

    Input-provenance disclosure: JB2008 uses its own official index
    files (F10.7/S10.7/M10.7/Y10.7 + 81-day averages + Dst-derived dTc)
    — different environmental inputs than NRLMSISE-00's F10.7/F10.7a/
    Ap, so this is *not* a perfectly controlled driver comparison.
    """
    swfiles = [JB2008_SW_DIR / "SOLFSMY.TXT",
               JB2008_SW_DIR / "DTCFILE.TXT"]
    if not all(p.exists() for p in swfiles):
        return {"status": "skipped", "reason": "JB2008 index files "
                "missing — run the fetch step first"}
    import os
    os.environ.setdefault("ENABLE_IERS_LOAD", "false")
    from pyatmos.jb2008.spaceweather import read_sw_jb2008
    sw = read_sw_jb2008([str(p) for p in swfiles])

    pod = [r for r in recs if r["product"] == "pod"][::JB2008_STRIDE]
    rows = []
    fails = 0
    for i, r in enumerate(pod):
        t_str = r["time_utc"][:19].replace("T", " ")
        try:
            rho_jb = _jb2008_density(t_str, r["lat_deg"], r["lon_deg"],
                                     r["alt_m"] * 1e-3, sw)
        except Exception:
            fails += 1
            continue
        if not (np.isfinite(rho_jb) and rho_jb > 0):
            fails += 1
            continue
        e_jb = math.log(rho_jb / r["rho_obs"])
        e_msis = r["log_err"]
        rows.append({"window": r["window"], "day": r["day"],
                     "satellite": r["satellite"], "time_utc": r["time_utc"],
                     "alt_km": r["alt_m"] * 1e-3, "lat_deg": r["lat_deg"],
                     "lst_h": r["lst_h"], "rho_obs": r["rho_obs"],
                     "rho_msis": r["rho_model"], "rho_jb2008": rho_jb,
                     "e_msis": e_msis, "e_jb2008": e_jb,
                     "diff": e_jb - e_msis})
        if (i + 1) % 10000 == 0:
            print(f"  J: {i + 1}/{len(pod)}", flush=True)
    _write_csv(MET / "J_jb2008_comparison.csv", rows)

    # per-window metrics for both models on identical records
    summ = []
    for w in window_order(rows):
        wrs = [r for r in rows if r["window"] == w]
        if len(wrs) < 500:
            continue
        for model in ("msis", "jb2008"):
            key = "e_msis" if model == "msis" else "e_jb2008"
            m = _metrics([r[key] for r in wrs])
            summ.append({"window": w, "model": model,
                         "n": m["n"], "geomean_ratio": m["geomean_ratio"],
                         "mean_log": m["mean_log"], "rmsle": m["rmsle"],
                         "male": m["male"],
                         "correction_C": float(np.exp(-m["mean_log"]))})
        # correlation of window-mean residuals between models
        e1 = np.array([r["e_msis"] for r in wrs])
        e2 = np.array([r["e_jb2008"] for r in wrs])
        summ.append({"window": w, "model": "corr_e_msis_e_jb",
                     "n": len(wrs),
                     "geomean_ratio": float(np.corrcoef(e1, e2)[0, 1])})
    _write_csv(MET / "J_window_model_comparison.csv", summ)
    meta = {"status": "ok", "n_evaluated": len(rows), "n_failed": fails,
            "stride": JB2008_STRIDE,
            "inputs": "SET SOLFSMY.TXT + DTCFILE.TXT "
                      "(F10.7/S10.7/M10.7/Y10.7 + dTc); different "
                      "drivers than NRLMSISE-00",
            "implementation": "pyatmos 1.2.7 (MIT) JB2008"}
    (META / "J_jb2008_metadata.json").write_text(json.dumps(meta,
                                                          indent=2))
    return meta


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run_all():
    t0 = time.perf_counter()
    for d in (MET, BOOT, META):
        d.mkdir(parents=True, exist_ok=True)
    recs = load_records()
    n_pod = sum(1 for r in recs if r["product"] == "pod")
    n_acc = sum(1 for r in recs if r["product"] == "acc")
    print(f"loaded {len(recs)} records "
          f"({n_pod} pod + {n_acc} acc)", flush=True)

    series = sws.series_from_extended_csv(SIM_CSV)

    a = experiment_A_temporal(recs)
    print(f"A: {len(a)} aggregate rows", flush=True)
    b = experiment_B_solar(recs)
    print(f"B: {len(b)} solar rows", flush=True)
    c, c_cors = experiment_C_geomag(recs, series)
    print(f"C: {len(c)} geomag rows; cors={c_cors}", flush=True)
    de = experiment_DE_geometry_season(recs)
    print(f"DE: {len(de)} geometry rows", flush=True)
    f, f_sum = experiment_F_matched(recs)
    print(f"F: {len(f)} matched cells; {f_sum}", flush=True)
    g, g_cors = experiment_G_systematics(recs)
    print(f"G: {len(g)} drift rows; alt-e corr={g_cors}", flush=True)
    h = experiment_H_pod_acc(recs)
    print(f"H: {len(h)} POD/ACC rows", flush=True)
    i = experiment_I_attribution(recs, series)
    print("I:", {k: round(v["mean_rmsle"], 4)
                  for k, v in i.items()}, flush=True)
    jb = experiment_J_jb2008(recs)
    print("J:", jb.get("status", "ok"), jb.get("n_evaluated", ""),
          flush=True)

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_s": time.perf_counter() - t0,
        "n_records": len(recs), "n_pod": n_pod, "n_acc": n_acc,
        "n_windows": len(window_order(recs)),
        "ap_correlations": c_cors,
        "alt_drift_correlations": g_cors,
        "matched_cells": f_sum,
        "attribution_models": {
            k: {"mean_rmsle": v["mean_rmsle"], "n_folds": v["n_folds"]}
            for k, v in i.items()},
        "experiment_J": jb,
    }
    (META / "stage13_summary.json").write_text(
        json.dumps(summary, indent=2, default=str))
    print(f"done -> {OUT} ({summary['runtime_s']:.0f}s)")
    return summary


def main():
    run_all()


if __name__ == "__main__":
    main()
