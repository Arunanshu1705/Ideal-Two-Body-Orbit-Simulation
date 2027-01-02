"""Stage 12: transferability of the Stage-11 NRLMSISE-00 calibration.

Investigates whether the constant correction C = 0.601 (fitted on
Swarm-A POD 2017-2022) generalizes to independent observational
periods, using:

- the Stage-10/11 comparison tables (``results/observational_validation``,
  625,808 records, windows w01-w08 — previously used for fitting and
  model selection), and
- six NEW independent windows (t01-t06, 2014-12 .. 2026-08) fetched in
  Stage 12 under ``results/calibration_transferability`` — never used
  for any Stage-11 fitting or selection.

Experiments
-----------
A. Window-specific correction factors C_j = exp(-mean e_j) with
   day-block bootstrap CIs (minimum group requirements enforced).
B. Dependence of the bias on F10.7 / F10.7a / Ap / altitude / latitude
   / LST / satellite / product / year.
C. Expanding-window (rolling) transfer: C estimated from all windows
   strictly before window w, evaluated on w — chronological, no future
   data.
D. Leave-one-window-out within the Stage-10 windows.
E. Cross-satellite transfer on identical windows (exact temporal
   overlap by construction).
F. POD-vs-ACC comparison on shared windows (matched day subsets).
G. Independent transfer test: Stage-11 C applied to the new windows,
   vs uncalibrated and vs oracle window-specific C.
H. Window-level dependence of C_j on mean environmental drivers.

Outputs under ``results/calibration_transferability/``:
``metrics/``, ``bootstrap/``, ``metadata/``, ``predictions/``.
Stage-10/11 results are never modified.
"""

import csv
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from orbit_sim.calibration.msis_calibration import CalibrationModel
from orbit_sim.experiments import calibration_experiments as ce

ROOT = Path(__file__).resolve().parents[3]
OLD_CSV = ROOT / "results" / "observational_validation" / "csv"
NEW_CSV = ROOT / "results" / "calibration_transferability" / "csv"
ART11 = ROOT / "results" / "calibration" / "artifacts"
OUT = ROOT / "results" / "calibration_transferability"
MET = OUT / "metrics"
BOOT = OUT / "bootstrap"
PRED = OUT / "predictions"
META = OUT / "metadata"

STAGE11_C = 0.6008868993171619   # selected_constant.json coefficient C
MIN_GROUP_DAYS = 5
MIN_GROUP_OBS = 1000
N_BOOT = 500
SEED = 42

NEW_WINDOWS = ["t01_early_2014dec", "t02_high_2015sep", "t03_low_2016mar",
               "t04_recent_2025sep", "t05_recent_2026mar",
               "t06_recent_2026aug"]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _f(row, key, default=np.nan):
    v = row.get(key, "")
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def load_old_records():
    """Stage-10/11 comparison rows, tagged period='stage10'."""
    recs = ce.load_comparisons()
    for r in recs:
        r["window"] = ce.window_label(r["time_utc"][:10])
        r["period"] = "stage10"
        r["day"] = r["time_utc"][:10]
    return recs


def load_new_records():
    """Stage-12 comparison rows from t_*_comparison.csv files."""
    recs = []
    for path in sorted(NEW_CSV.glob("t_*_comparison.csv")):
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                recs.append({
                    "set": path.stem,
                    "window": row.get("window", ""),
                    "period": "stage12",
                    "satellite": row["satellite"],
                    "product": row["product"],
                    "time_utc": row["time_utc"],
                    "day": row["time_utc"][:10],
                    "year": int(row["time_utc"][:4]),
                    "lat_deg": _f(row, "lat_deg"),
                    "lon_deg": _f(row, "lon_deg"),
                    "alt_m": _f(row, "alt_m"),
                    "lst_h": _f(row, "lst_h"),
                    "rho_obs": _f(row, "rho_obs"),
                    "rho_model": _f(row, "rho_model"),
                    "log_err": _f(row, "log_err"),
                    "f107": _f(row, "f107"),
                    "f107a": _f(row, "f107a"),
                    "ap": _f(row, "ap"),
                    "env_status": row.get("env_status", ""),
                    "env_f107_status": row.get("env_f107_status", ""),
                    "env_flags": row.get("env_flags", ""),
                })
    return recs


def load_all_records():
    old = load_old_records()
    new = load_new_records()
    for r in old:
        r.setdefault("day", r["time_utc"][:10])
    return old + new


# ---------------------------------------------------------------------------
# Grouped statistics + day-block bootstrap
# ---------------------------------------------------------------------------

def group_stats(recs):
    """Metrics + group counts for a record list (finite log_err only)."""
    e = np.array([r["log_err"] for r in recs], dtype=float)
    e = e[np.isfinite(e)]
    met = ce.log_metrics(e)
    days = {r["day"] for r in recs}
    sats = sorted({r["satellite"] for r in recs})
    prods = sorted({r["product"] for r in recs})
    alts = np.array([r["alt_m"] for r in recs], dtype=float)
    met.update({
        "n_days": len(days),
        "n_satellites": len(sats),
        "satellites": "|".join(sats),
        "products": "|".join(prods),
        "alt_min_km": float(np.nanmin(alts) * 1e-3),
        "alt_max_km": float(np.nanmax(alts) * 1e-3),
        "correction_C": float(math.exp(-met["mean_log"]))
        if met.get("n") else float("nan"),
        "adequate": bool(met.get("n", 0) >= MIN_GROUP_OBS
                         and len(days) >= MIN_GROUP_DAYS),
    })
    return met


def day_block_bootstrap(recs, n_boot=N_BOOT, seed=SEED):
    """Day-block bootstrap CIs for geomean ratio, correction C, RMSLE,
    MALE.  Returns dict of {stat: {p02.5,p50,p97.5}} or None if the
    group fails the minimum-size requirement."""
    st = group_stats(recs)
    if not st["adequate"]:
        return None
    e = np.array([r["log_err"] for r in recs], dtype=float)
    days = np.array([r["day"] for r in recs])
    ok = np.isfinite(e)
    e, days = e[ok], days[ok]
    uniq = np.array(sorted(set(days)))
    day_idx = {d: np.where(days == d)[0] for d in uniq}
    rng = np.random.default_rng(seed)
    stats = {"geomean": [], "C": [], "rmsle": [], "male": []}
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([day_idx[d] for d in pick])
        eb = e[idx]
        stats["geomean"].append(float(np.exp(np.mean(eb))))
        stats["C"].append(float(math.exp(-np.mean(eb))))
        stats["rmsle"].append(float(np.sqrt(np.mean(eb ** 2))))
        stats["male"].append(float(np.mean(np.abs(eb))))
    return {k: {"p02.5": float(np.percentile(v, 2.5)),
                "p50": float(np.percentile(v, 50)),
                "p97.5": float(np.percentile(v, 97.5))}
            for k, v in stats.items()}


def _write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = sorted({k for r in rows for k in r})
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if isinstance(v, float)
                            and not np.isfinite(v) else v)
                        for k, v in r.items()})


def _cal_metrics(recs, factor):
    """Metrics after multiplying model density by ``factor``."""
    e = np.array([r["log_err"] for r in recs], dtype=float)
    e = e[np.isfinite(e)] + math.log(factor)
    return ce.log_metrics(e)


# ---------------------------------------------------------------------------
# Experiment A: window-specific corrections
# ---------------------------------------------------------------------------

def experiment_A_window_corrections(recs):
    """C_j per window (POD pooled across sats) + per-satellite rows."""
    rows = []
    boots = {}
    groups = {}
    for r in recs:
        if r["product"] != "pod":
            continue
        groups.setdefault((r["period"], r["window"]), []).append(r)
    for (period, win), rs in sorted(groups.items()):
        if not rs:
            continue
        st = group_stats(rs)
        if not st["adequate"]:
            st["adequate"] = False
            st["flag"] = "insufficient_groups"
        ci = day_block_bootstrap(rs, n_boot=N_BOOT)
        boots[f"{period}:{win}"] = ci
        row = {"period": period, "window": win, "scope": "pod_all_sats",
               "factor": "C_window", **{k: v for k, v in st.items()
                                          if k != "adequate"},
               "adequate": st["adequate"]}
        if "flag" in st:
            row["flag"] = st["flag"]
        rows.append(row)
        # per-satellite within window
        for sat in ("A", "B", "C"):
            srs = [r for r in rs if r["satellite"] == sat]
            if len(srs) < MIN_GROUP_OBS:
                continue
            sst = group_stats(srs)
            rows.append({"period": period, "window": win,
                         "scope": f"sat_{sat}",
                         "factor": "C_window",
                         **{k: v for k, v in sst.items()
                            if k != "adequate"},
                         "adequate": sst["adequate"]})
    _write_csv(MET / "A_window_corrections.csv", rows)
    BOOT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(BOOT / "A_window_bootstrap.npz",
                        **{k.replace(":", "__"): np.array(
                            [ci[s][p] for s in ci
                             for p in ("p02.5", "p50", "p97.5")])
                           for k, ci in boots.items() if ci})
    (META / "A_window_bootstrap.json").write_text(
        json.dumps(boots, indent=2, default=str))
    return rows, boots


# ---------------------------------------------------------------------------
# Experiment B: dependence of bias on covariates
# ---------------------------------------------------------------------------

def _binned_group(recs, key_fn, edges, label):
    idx = np.digitize(np.array([key_fn(r) for r in recs], dtype=float),
                      edges) - 1
    out = []
    for b in range(len(edges) - 1):
        rs = [r for r, i in zip(recs, idx) if i == b]
        if len(rs) < MIN_GROUP_OBS:
            continue
        st = group_stats(rs)
        out.append({"bin": f"{edges[b]:g}-{edges[b + 1]:g}", "n": st["n"],
                    "n_days": st["n_days"],
                    "geomean_ratio": st["geomean_ratio"],
                    "correction_C": st["correction_C"],
                    "rmsle": st["rmsle"], "male": st["male"],
                    "mean_log": st["mean_log"]})
    return out


def experiment_B_dependence(recs):
    pod = [r for r in recs if r["product"] == "pod"]
    specs = [
        ("f107", lambda r: r["f107"],
         [60, 80, 100, 120, 150, 200, 350]),
        ("f107a", lambda r: r["f107a"],
         [60, 80, 100, 120, 150, 200, 350]),
        ("ap", lambda r: r["ap"], [0, 5, 10, 20, 40, 80, 400]),
        ("alt_km", lambda r: r["alt_m"] * 1e-3,
         [400, 430, 450, 470, 490, 510, 560]),
        ("lat_deg", lambda r: r["lat_deg"], [-90, -60, -30, 0, 30, 60, 90]),
        ("lst_h", lambda r: r["lst_h"], [0, 6, 12, 18, 24]),
        ("year", lambda r: r["year"],
         [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022,
          2023, 2024, 2025, 2026, 2027]),
    ]
    all_rows = []
    for name, fn, edges in specs:
        for row in _binned_group(pod, fn, edges, name):
            all_rows.append({"covariate": name, **row})
    # categorical strata
    for strat, key in (("satellite", "satellite"), ("product", "product"),
                       ("period", "period"), ("window", "window")):
        groups = {}
        for r in recs:
            groups.setdefault(r[key], []).append(r)
        for label, rs in sorted(groups.items()):
            if len(rs) < MIN_GROUP_OBS:
                continue
            st = group_stats(rs)
            all_rows.append({"covariate": strat, "bin": str(label),
                             "n": st["n"], "n_days": st["n_days"],
                             "geomean_ratio": st["geomean_ratio"],
                             "correction_C": st["correction_C"],
                             "rmsle": st["rmsle"], "male": st["male"],
                             "mean_log": st["mean_log"]})
    _write_csv(MET / "B_dependence_bins.csv", all_rows)
    return all_rows


# ---------------------------------------------------------------------------
# Experiments C/D: rolling + LOWO transfer
# ---------------------------------------------------------------------------

def _window_order(recs):
    """Chronological POD window order across both periods."""
    wins = {}
    for r in recs:
        if r["product"] != "pod":
            continue
        wins.setdefault(r["window"], r["day"])
    return [w for w, _ in sorted(wins.items(),
                                 key=lambda kv: min(
                                     r["time_utc"] for r in recs
                                     if r["window"] == kv[0]))]


def experiment_C_expanding(recs):
    """C estimated from all strictly-earlier POD windows -> eval window."""
    order = _window_order(recs)
    pod_by_win = {w: [r for r in recs
                      if r["product"] == "pod" and r["window"] == w]
                  for w in order}
    rows = []
    for i, w in enumerate(order):
        prior = [r for j in range(i) for r in pod_by_win[order[j]]]
        cur = pod_by_win[w]
        if len(cur) < MIN_GROUP_OBS or len(prior) < MIN_GROUP_OBS:
            continue
        e_prior = np.array([r["log_err"] for r in prior])
        e_prior = e_prior[np.isfinite(e_prior)]
        c_train = math.exp(-float(np.mean(e_prior)))
        uncal = ce.log_metrics(np.array(
            [r["log_err"] for r in cur]))
        cal = _cal_metrics(cur, c_train)
        c_oracle = group_stats(cur)["correction_C"]
        rows.append({
            "window": w, "period": cur[0]["period"],
            "n_train_prior_windows": i,
            "n_train_obs": int(len(prior)),
            "C_train": c_train,
            "C_oracle_window": c_oracle if np.isfinite(c_oracle)
            else float("nan"),
            "uncal_geomean": uncal["geomean_ratio"],
            "uncal_rmsle": uncal["rmsle"], "uncal_male": uncal["male"],
            "cal_geomean": cal["geomean_ratio"],
            "cal_rmsle": cal["rmsle"], "cal_male": cal["male"],
            "cal_vs_uncal_rmsle_improvement":
                1.0 - cal["rmsle"] / uncal["rmsle"]
                if uncal["rmsle"] else float("nan"),
        })
    _write_csv(MET / "C_expanding_window_transfer.csv", rows)
    return rows


def experiment_D_lowo(recs):
    """Leave-one-window-out constant correction within stage10 windows."""
    old_pod = [r for r in recs
               if r["product"] == "pod" and r["period"] == "stage10"]
    wins = sorted({r["window"] for r in old_pod})
    rows = []
    for w in wins:
        train = [r for r in old_pod if r["window"] != w]
        test = [r for r in old_pod if r["window"] == w]
        if len(test) < MIN_GROUP_OBS:
            continue
        e_tr = np.array([r["log_err"] for r in train])
        e_tr = e_tr[np.isfinite(e_tr)]
        c = math.exp(-float(np.mean(e_tr)))
        uncal = ce.log_metrics(np.array([r["log_err"] for r in test]))
        cal = _cal_metrics(test, c)
        rows.append({"window": w, "C_lowo": c, "n_test": len(test),
                     "uncal_geomean": uncal["geomean_ratio"],
                     "uncal_rmsle": uncal["rmsle"],
                     "cal_geomean": cal["geomean_ratio"],
                     "cal_rmsle": cal["rmsle"],
                     "cal_male": cal["male"],
                     "uncal_male": uncal["male"]})
    _write_csv(MET / "D_lowo_stage10.csv", rows)
    return rows


# ---------------------------------------------------------------------------
# Experiment E: cross-satellite transfer (identical windows)
# ---------------------------------------------------------------------------

def experiment_E_cross_satellite(recs):
    """C trained on satellite X (all its POD windows) evaluated on Y
    restricted to the SAME windows -> exact temporal overlap."""
    pod = [r for r in recs if r["product"] == "pod"]
    sats = sorted({r["satellite"] for r in pod})
    all_windows = sorted({r["window"] for r in pod})
    rows = []
    for src in sats:
        src_recs = [r for r in pod if r["satellite"] == src]
        e_src = np.array([r["log_err"] for r in src_recs])
        e_src = e_src[np.isfinite(e_src)]
        c_src = math.exp(-float(np.mean(e_src)))
        src_windows = {r["window"] for r in src_recs}
        for dst in sats:
            if dst == src:
                continue
            # same windows only
            test = [r for r in pod if r["satellite"] == dst
                    and r["window"] in src_windows]
            if len(test) < MIN_GROUP_OBS:
                continue
            uncal = ce.log_metrics(np.array([r["log_err"] for r in test]))
            cal = _cal_metrics(test, c_src)
            # oracle: C fit on dst itself (in-sample reference)
            e_dst = np.array([r["log_err"] for r in test])
            e_dst = e_dst[np.isfinite(e_dst)]
            c_dst = math.exp(-float(np.mean(e_dst)))
            cal_dst = _cal_metrics(test, c_dst)
            rows.append({
                "train_sat": src, "eval_sat": dst,
                "n_eval": len(test), "n_windows": len(src_windows),
                "C_train": c_src, "C_oracle_eval": c_dst,
                "uncal_geomean": uncal["geomean_ratio"],
                "uncal_rmsle": uncal["rmsle"], "uncal_male": uncal["male"],
                "cal_geomean": cal["geomean_ratio"],
                "cal_rmsle": cal["rmsle"], "cal_male": cal["male"],
                "oracle_rmsle": cal_dst["rmsle"]})
    _write_csv(MET / "E_cross_satellite.csv", rows)
    return rows


# ---------------------------------------------------------------------------
# Experiment F: POD vs ACC
# ---------------------------------------------------------------------------

def experiment_F_pod_vs_acc(recs):
    """Compare POD and ACC on shared windows; matched day x altitude-bin
    subsets plus full-set metrics."""
    rows = []
    # group key: (window, day, alt_bin 10 km)
    def key(r):
        return (r["window"], r["day"], int(r["alt_m"] // 10e3))
    pod = [r for r in recs if r["product"] == "pod"]
    acc = [r for r in recs if r["product"] == "acc"]
    acc_keys = {key(r) for r in acc}
    pod_matched = [r for r in pod if key(r) in acc_keys]
    for label, subset in (("pod_all", pod), ("acc_all", acc),
                          ("pod_matched", pod_matched), ("acc_matched", acc)):
        if not subset:
            continue
        st = group_stats(subset)
        rows.append({"subset": label, "n": st["n"],
                     "n_days": st["n_days"],
                     "geomean_ratio": st["geomean_ratio"],
                     "correction_C": st["correction_C"],
                     "rmsle": st["rmsle"], "male": st["male"],
                     "mean_log": st["mean_log"]})
    _write_csv(MET / "F_pod_vs_acc.csv", rows)
    return rows


# ---------------------------------------------------------------------------
# Experiment G: independent transfer of the Stage-11 correction
# ---------------------------------------------------------------------------

def experiment_G_independent_transfer(recs, c11=STAGE11_C):
    """Apply C11 (and an 'all-old-windows' constant) to every window;
    report uncalibrated vs calibrated metrics per window."""
    pod = [r for r in recs if r["product"] == "pod"]
    old = [r for r in pod if r["period"] == "stage10"]
    e_old = np.array([r["log_err"] for r in old])
    e_old = e_old[np.isfinite(e_old)]
    c_all_old = math.exp(-float(np.mean(e_old)))

    wins = sorted({(r["period"], r["window"]) for r in pod})
    rows = []
    for period, w in wins:
        rs = [r for r in pod if r["period"] == period
              and r["window"] == w]
        if len(rs) < MIN_GROUP_OBS:
            continue
        st = group_stats(rs)
        uncal = ce.log_metrics(np.array([r["log_err"] for r in rs]))
        cal11 = _cal_metrics(rs, c11)
        calold = _cal_metrics(rs, c_all_old)
        cor = st["correction_C"]
        rows.append({
            "period": period, "window": w, "n": st["n"],
            "n_days": st["n_days"],
            "C_window_oracle": cor if np.isfinite(cor) else float("nan"),
            "uncal_geomean": uncal["geomean_ratio"],
            "uncal_rmsle": uncal["rmsle"], "uncal_male": uncal["male"],
            "cal11_geomean": cal11["geomean_ratio"],
            "cal11_rmsle": cal11["rmsle"], "cal11_male": cal11["male"],
            "cal11_rmsle_improvement":
                1.0 - cal11["rmsle"] / uncal["rmsle"]
                if uncal["rmsle"] else float("nan"),
            "calold_geomean": calold["geomean_ratio"],
            "calold_rmsle": calold["rmsle"],
        })
    _write_csv(MET / "G_independent_transfer.csv", rows)
    meta = {"C_stage11": c11, "C_all_stage10_windows": c_all_old,
            "n_stage10_pod": int(len(old))}
    (META / "G_transfer_config.json").write_text(json.dumps(meta, indent=2))
    return rows, meta


# ---------------------------------------------------------------------------
# Experiment H: window-level dependence of C_j on drivers
# ---------------------------------------------------------------------------

def experiment_H_window_dependence(win_rows, recs):
    """Correlate per-window C_j with window-mean F10.7/F10.7a/Ap/alt."""
    pod = [r for r in recs if r["product"] == "pod"]
    drv = {}
    for w in {r["window"] for r in pod}:
        rs = [r for r in pod if r["window"] == w]
        drv[w] = {
            "mean_f107": float(np.nanmean([r["f107"] for r in rs])),
            "mean_f107a": float(np.nanmean([r["f107a"] for r in rs])),
            "mean_ap": float(np.nanmean([r["ap"] for r in rs])),
            "mean_alt_km": float(np.nanmean([r["alt_m"] for r in rs])
                                 * 1e-3),
        }
    out = []
    for row in win_rows:
        if row.get("scope") != "pod_all_sats" or not row.get("adequate"):
            continue
        w = row["window"]
        if w not in drv:
            continue
        out.append({"window": w, "period": row["period"],
                    "C_window": row["correction_C"],
                    "geomean": row["geomean_ratio"], "n": row["n"],
                    **drv[w]})
    _write_csv(MET / "H_window_C_vs_drivers.csv", out)
    # correlations (report only; ~14 points -> weak evidence)
    cors = {}
    if len(out) >= 5:
        cvals = np.array([r["C_window"] for r in out])
        for k in ("mean_f107", "mean_f107a", "mean_ap", "mean_alt_km"):
            x = np.array([r[k] for r in out])
            ok = np.isfinite(x) & np.isfinite(cvals)
            if ok.sum() >= 5:
                cors[k] = float(np.corrcoef(x[ok], cvals[ok])[0, 1])
    (META / "H_window_correlations.json").write_text(
        json.dumps({"n_windows": len(out), "pearson_vs_C": cors,
                    "caveat": "~14 windows; correlation is not causation"},
                   indent=2))
    return out, cors


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run_all():
    t0 = time.perf_counter()
    for d in (MET, BOOT, PRED, META):
        d.mkdir(parents=True, exist_ok=True)
    recs = load_all_records()
    n_old = sum(1 for r in recs if r["period"] == "stage10")
    n_new = sum(1 for r in recs if r["period"] == "stage12")
    print(f"loaded {len(recs)} records "
          f"({n_old} stage10 + {n_new} stage12)", flush=True)

    a_rows, a_boot = experiment_A_window_corrections(recs)
    print(f"A: {len(a_rows)} window rows", flush=True)
    b_rows = experiment_B_dependence(recs)
    print(f"B: {len(b_rows)} bin rows", flush=True)
    c_rows = experiment_C_expanding(recs)
    print(f"C: {len(c_rows)} expanding-window rows", flush=True)
    d_rows = experiment_D_lowo(recs)
    print(f"D: {len(d_rows)} LOWO rows", flush=True)
    e_rows = experiment_E_cross_satellite(recs)
    print(f"E: {len(e_rows)} cross-sat rows", flush=True)
    f_rows = experiment_F_pod_vs_acc(recs)
    print(f"F: {len(f_rows)} POD/ACC rows", flush=True)
    g_rows, g_meta = experiment_G_independent_transfer(recs)
    print(f"G: {len(g_rows)} transfer rows", flush=True)
    h_rows, h_cors = experiment_H_window_dependence(a_rows, recs)
    print(f"H: {len(h_rows)} driver rows; cors={h_cors}", flush=True)

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_s": time.perf_counter() - t0,
        "n_records": len(recs), "n_stage10": n_old, "n_stage12": n_new,
        "stage11_C": STAGE11_C,
        "min_group_days": MIN_GROUP_DAYS,
        "min_group_obs": MIN_GROUP_OBS,
        "n_boot": N_BOOT, "seed": SEED,
        "window_C_stage12": {
            r["window"]: r["correction_C"]
            for r in a_rows
            if r["period"] == "stage12" and r["scope"] == "pod_all_sats"
            and r.get("adequate")},
        "transfer_G": g_meta,
        "H_correlations": h_cors,
    }
    (META / "stage12_summary.json").write_text(
        json.dumps(summary, indent=2, default=str))
    print(f"done -> {OUT}  ({summary['runtime_s']:.0f}s)")
    return summary


def main():
    run_all()


if __name__ == "__main__":
    main()
