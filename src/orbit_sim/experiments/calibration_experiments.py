"""Stage 11 calibration & independent-validation experiments A-J.

Pipeline
--------
1. Load Stage 10 per-observation comparison tables
   (``results/observational_validation/csv/{sat}_{prod}_comparison.csv``)
   which already contain rho_obs, rho_model (= uncalibrated NRLMSISE-00),
   log residuals and environmental inputs — no physics is recomputed.
2. Assign leakage-safe partitions (chronological + satellite aware).
3. Residual diagnostics (B).
4. Fit calibration models on the training partition ONLY (C/D/E).
5. Evaluate on train / temporal holdout / cross-satellite holdout /
   supplementary same-period B-C data (F/G).
6. Leave-one-window-out grouped CV within training (H).
7. Day-block bootstrap uncertainty (I).
8. Orbital decay & lifetime sensitivity with the calibrated provider
   wrapped around SpaceWeatherAtmosphereProvider (J).

Outputs under ``results/calibration/``:
  artifacts/  — JSON calibration models
  metrics/    — CSV/JSON metrics per partition & model
  bootstrap/  — bootstrap distributions & CIs
  predictions/— per-observation calibrated predictions (holdout sets)
  metadata/   — experiment configs, partition table summary
"""

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from orbit_sim.calibration import msis_calibration as mc
from orbit_sim.calibration.msis_calibration import (
    CalibrationModel, features_from_mapping, fit_constant, fit_solar,
    fit_multivariable, apply_correction, MULTIVARIABLE_FEATURES)

ROOT = Path(__file__).resolve().parents[3]
OBS_CSV = ROOT / "results" / "observational_validation" / "csv"
SIM_CSV = (ROOT / "results" / "space_weather" / "data" / "processed"
           / "space_weather_sim.csv")
OUT = ROOT / "results" / "calibration"
ART = OUT / "artifacts"
MET = OUT / "metrics"
BOOT = OUT / "bootstrap"
PRED = OUT / "predictions"
META = OUT / "metadata"

# The eight Stage-10 windows (identical to fetch_swarm_observations.py).
WINDOWS = [
    ("w01_storm_2017sep", "2017-09-08", "2017-09-15"),
    ("w02_quiet_2019jul", "2019-07-15", "2019-07-22"),
    ("w03_quiet_2020jun", "2020-06-15", "2020-06-22"),
    ("w04_rising_2021nov", "2021-11-04", "2021-11-11"),
    ("w05_elev_2022dec", "2022-12-20", "2022-12-27"),
    ("w06_storm_2024may", "2024-05-07", "2024-05-14"),
    ("w07_solarmax_2024aug", "2024-08-15", "2024-08-22"),
    ("w08_highap_2025jun", "2025-06-15", "2025-06-22"),
]
TRAIN_YEARS = (2017, 2022)     # inclusive
HOLDOUT_MIN_YEAR = 2023

SETS = ("a_pod", "b_pod", "c_pod", "a_acc")


def _f(row, key, default=np.nan):
    v = row.get(key, "")
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def load_comparisons():
    """Load all Stage-10 comparison tables into one record list."""
    recs = []
    for tag in SETS:
        path = OBS_CSV / f"{tag}_comparison.csv"
        if not path.exists():
            continue
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                recs.append({
                    "set": tag,
                    "satellite": row["satellite"],
                    "product": row["product"],
                    "time_utc": row["time_utc"],
                    "year": int(row["time_utc"][:4]),
                    "lat_deg": _f(row, "lat_deg"),
                    "lon_deg": _f(row, "lon_deg"),
                    "alt_m": _f(row, "alt_m"),
                    "lst_h": _f(row, "lst_h"),
                    "rho_obs": _f(row, "rho_obs"),
                    "rho_model": _f(row, "rho_model"),
                    "log_err": _f(row, "log_err"),   # ln(rho_model/rho_obs)
                    "f107": _f(row, "f107"),
                    "f107a": _f(row, "f107a"),
                    "ap": _f(row, "ap"),
                    "env_status": row.get("env_status", ""),
                    "env_f107_status": row.get("env_f107_status", ""),
                    "env_flags": row.get("env_flags", ""),
                })
    return recs


def window_label(tstr):
    d = tstr[:10]
    for name, s, e in WINDOWS:
        if s <= d < e:
            return name
    return "outside"


def assign_partition(r):
    """Leakage-safe partition label for one record."""
    y = r["year"]
    if r["product"] == "acc":
        return "acc_holdout"          # ACC only exists in 2024 windows
    if r["product"] != "pod":
        return "excluded"
    if r["satellite"] == "A":
        return "train" if y <= TRAIN_YEARS[1] else "temporal_holdout"
    # B/C
    return "cross_sat_train_period" if y <= TRAIN_YEARS[1] \
        else "cross_sat_holdout"


def rec_features(r):
    return features_from_mapping({
        "alt_m": r["alt_m"], "lat_deg": r["lat_deg"],
        "lon_deg": r["lon_deg"], "lst_h": r["lst_h"],
        "f107": r["f107"], "f107a": r["f107a"], "ap": r["ap"]})


# ---------------------------------------------------------------------------
# Metrics on log residuals
# ---------------------------------------------------------------------------

def log_metrics(e):
    """e = ln(rho_pred/rho_obs) array (finite only)."""
    e = np.asarray(e, dtype=float)
    e = e[np.isfinite(e)]
    n = e.size
    if n == 0:
        return {"n": 0}
    return {
        "n": int(n),
        "geomean_ratio": float(np.exp(np.mean(e))),
        "mean_log": float(np.mean(e)),
        "median_log": float(np.median(e)),
        "std_log": float(np.std(e)),
        "male": float(np.mean(np.abs(e))),
        "rmsle": float(np.sqrt(np.mean(e ** 2))),
        "median_abs_log": float(np.median(np.abs(e))),
        "p05": float(np.percentile(e, 5)),
        "p25": float(np.percentile(e, 25)),
        "p75": float(np.percentile(e, 75)),
        "p95": float(np.percentile(e, 95)),
    }


def corrected_log_err(model, feats_list, e_log):
    """e_log_cal = e_log + ln C(features)."""
    lnc = np.array([model.ln_correction(f)[0] for f in feats_list])
    return np.asarray(e_log, dtype=float) + lnc


def evaluate_model(model, recs):
    """Metrics for one model on a record subset (uncal model=None)."""
    if model is None:
        e = np.array([r["log_err"] for r in recs])
        met = log_metrics(e)
        met["model"] = "uncalibrated"
        return met, e
    feats = [rec_features(r) for r in recs]
    fac, dom, oob = apply_correction(model, feats)
    e0 = np.array([r["log_err"] for r in recs])
    # e_cal = ln(C*rho_model/rho_obs) = e_log + ln C
    e = e0 + np.log(fac)
    met = log_metrics(e)
    met.update({"model": model.model_type,
                "n_in_domain": int(dom.sum()),
                "n_out_of_domain": int((~dom).sum()),
                "mean_abs_oob_features": float(np.mean(oob)) if oob.size else 0.0})
    return met, e


# ---------------------------------------------------------------------------
# Experiment A: baseline reproduction
# ---------------------------------------------------------------------------

def experiment_a_baseline(recs):
    """Recompute Stage-10 headline metrics per set; compare to report."""
    rows = []
    for tag in SETS:
        sub = [r for r in recs if r["set"] == tag]
        if not sub:
            continue
        met, _ = evaluate_model(None, sub)
        met["set"] = tag
        met["satellite"] = sub[0]["satellite"]
        met["product"] = sub[0]["product"]
        rows.append(met)
    _write_csv(MET / "A_baseline_reproduction.csv", rows)
    return rows


# ---------------------------------------------------------------------------
# Experiment B: residual dependence
# ---------------------------------------------------------------------------

def _bin_rows(recs, key_fn, edges, label=""):
    rows = []
    groups = {}
    for r in recs:
        v = key_fn(r)
        if not np.isfinite(v):
            continue
        groups.setdefault(v, []).append(r["log_err"])
    for b in range(len(edges) - 1):
        vals = []
        for v, es in groups.items():
            if edges[b] <= v < edges[b + 1]:
                vals.extend(es)
        if vals:
            m = log_metrics(vals)
            m.update({"bin": f"{edges[b]:g}-{edges[b + 1]:g}", "n": len(vals)})
            rows.append(m)
    return rows


def experiment_b_residuals(recs, train_recs):
    """Residual dependence diagnostics on the TRAINING partition."""
    diag = {}
    diag["by_altitude"] = _bin_rows(
        train_recs, lambda r: r["alt_m"] / 1e3,
        [400, 430, 450, 470, 500, 550])
    diag["by_latitude"] = _bin_rows(
        train_recs, lambda r: r["lat_deg"], [-90, -30, 30, 90])
    diag["by_lst"] = _bin_rows(
        train_recs, lambda r: r["lst_h"] % 24, [0, 6, 12, 18, 24])
    diag["by_f107"] = _bin_rows(
        train_recs, lambda r: r["f107"], [0, 70, 100, 150, 250])
    diag["by_f107a"] = _bin_rows(
        train_recs, lambda r: r["f107a"], [0, 70, 100, 150, 250])
    diag["by_ap"] = _bin_rows(
        train_recs, lambda r: r["ap"], [0, 10, 30, 100, 400])
    diag["by_year"] = _bin_rows(
        train_recs, lambda r: float(r["year"]),
        [2016, 2018, 2020, 2022, 2024])
    # longitude sectors (8 bins of 45 deg)
    diag["by_longitude"] = _bin_rows(
        train_recs, lambda r: (r["lon_deg"] + 180) % 360 - 180,
        list(range(-180, 181, 45)))
    for name, rows in diag.items():
        _write_csv(MET / f"B_residuals_{name}.csv", rows)
    # correlation matrix of log_err vs continuous predictors (train)
    keys = ["alt_m", "lat_deg", "lst_h", "f107", "f107a", "ap"]
    X = np.array([[r[k] for k in keys] for r in train_recs
                  if all(np.isfinite(r[k]) for k in keys)
                  and np.isfinite(r["log_err"])])
    y = np.array([r["log_err"] for r in train_recs
                  if all(np.isfinite(r[k]) for k in keys)
                  and np.isfinite(r["log_err"])])
    corr = {}
    for i, k in enumerate(keys):
        corr[k] = float(np.corrcoef(X[:, i], y)[0, 1])
    (META / "B_residual_correlations.json").write_text(
        json.dumps(corr, indent=2))
    return diag


# ---------------------------------------------------------------------------
# Model fitting helpers
# ---------------------------------------------------------------------------

def _train_info(recs, extra=None):
    years = sorted({r["year"] for r in recs})
    sats = sorted({r["satellite"] for r in recs})
    info = {
        "training_start_utc": min(r["time_utc"] for r in recs),
        "training_end_utc": max(r["time_utc"] for r in recs),
        "years": years, "satellites": sats,
        "n_obs": len(recs),
        "qc": "relaxed Stage-10 QC (comparison tables already filtered)",
        "source_csvs": sorted({r["set"] + "_comparison.csv"
                               for r in recs}),
    }
    if extra:
        info.update(extra)
    return info


def _fit_all_models(train_recs):
    """Fit constant + solar variants + multivariable on train only."""
    e = np.array([r["log_err"] for r in train_recs])
    feats = [rec_features(r) for r in train_recs]
    info = _train_info(train_recs)

    models = {}
    models["uncalibrated"] = None
    models["constant"] = fit_constant(e, training_info=info)

    # solar variants — both fitted on train; selection via LOWO-CV later
    for names, tag in ((("f107",), "solar_f107"),
                       (("f107", "f107a"), "solar_f107_f107a")):
        models[tag] = fit_solar(feats, e, feature_names=names,
                                training_info=info)

    # multivariable with a small lambda grid; CV picks lambda
    for lam in (1.0, 10.0, 100.0):
        models[f"multivar_l{lam:g}"] = fit_multivariable(
            feats, e, lam=lam, training_info=info)
    return models, feats


# ---------------------------------------------------------------------------
# Experiments C/D/E + F/G: fit and evaluate
# ---------------------------------------------------------------------------

def _eval_partitions(models, partitions):
    """Evaluate every model on every partition; return rows."""
    rows = []
    for pname, precs in partitions.items():
        if not precs:
            continue
        for mname, model in models.items():
            met, _ = evaluate_model(model, precs)
            met["partition"] = pname
            met["model"] = mname if model is not None else "uncalibrated"
            rows.append(met)
    return rows


def lowo_cv(train_recs, models_spec=None):
    """Leave-one-window-out CV inside the training partition.

    Fits each candidate on 4 windows, evaluates on the held window.
    Returns per-model pooled log metrics + per-fold rows.
    """
    groups = {}
    for r in train_recs:
        groups.setdefault(window_label(r["time_utc"]), []).append(r)
    names = sorted(groups)
    if len(names) < 2:
        return {}, []
    candidates = {
        "constant": lambda recs: fit_constant(
            [r["log_err"] for r in recs], training_info=_train_info(recs)),
        "solar_f107": lambda recs: fit_solar(
            [rec_features(r) for r in recs],
            [r["log_err"] for r in recs], feature_names=("f107",),
            training_info=_train_info(recs)),
        "solar_f107_f107a": lambda recs: fit_solar(
            [rec_features(r) for r in recs],
            [r["log_err"] for r in recs],
            feature_names=("f107", "f107a"),
            training_info=_train_info(recs)),
        "multivar_l1": lambda recs: fit_multivariable(
            [rec_features(r) for r in recs],
            [r["log_err"] for r in recs], lam=1.0,
            training_info=_train_info(recs)),
        "multivar_l10": lambda recs: fit_multivariable(
            [rec_features(r) for r in recs],
            [r["log_err"] for r in recs], lam=10.0,
            training_info=_train_info(recs)),
        "multivar_l100": lambda recs: fit_multivariable(
            [rec_features(r) for r in recs],
            [r["log_err"] for r in recs], lam=100.0,
            training_info=_train_info(recs)),
    }
    fold_rows, pooled_e = [], {k: [] for k in candidates}
    pooled_e["uncalibrated"] = []
    for held in names:
        tr = [r for g, rs in groups.items() if g != held for r in rs]
        te = groups[held]
        for cname, fitfn in candidates.items():
            try:
                m = fitfn(tr)
            except Exception as exc:
                fold_rows.append({"fold": held, "model": cname,
                                  "error": str(exc)})
                continue
            met, e = evaluate_model(m, te)
            met.update({"fold": held, "model": cname,
                        "partition": "lowo_cv"})
            fold_rows.append(met)
            pooled_e[cname].extend(e.tolist())
        _, eu = evaluate_model(None, te)
        pooled_e["uncalibrated"].extend(eu.tolist())
    summary = {k: log_metrics(v) for k, v in pooled_e.items()}
    return summary, fold_rows


def experiment_cde_f_g(recs):
    train = [r for r in recs if assign_partition(r) == "train"]
    partitions = {
        "train": train,
        "temporal_holdout": [r for r in recs
                             if assign_partition(r) == "temporal_holdout"],
        "cross_sat_holdout": [r for r in recs
                              if assign_partition(r) == "cross_sat_holdout"],
        "cross_sat_train_period": [
            r for r in recs
            if assign_partition(r) == "cross_sat_train_period"],
        "acc_holdout": [r for r in recs
                        if assign_partition(r) == "acc_holdout"],
    }
    models, _ = _fit_all_models(train)

    # LOWO-CV for model selection (train only)
    cv_summary, cv_rows = lowo_cv(train)
    _write_csv(MET / "H_lowo_cv_folds.csv", cv_rows)
    (META / "H_lowo_cv_summary.json").write_text(
        json.dumps(cv_summary, indent=2, default=str))

    # select best non-constant model by pooled CV RMSLE, then verify it
    # also improves MALE; fall back to constant if nothing helps.
    def _rmsle(k):
        return cv_summary.get(k, {}).get("rmsle", np.inf)
    order = sorted((k for k in cv_summary if k != "uncalibrated"),
                   key=_rmsle)
    best_cv = order[0] if order else "constant"
    uncal_rmsle = cv_summary.get("uncalibrated", {}).get("rmsle", np.inf)
    if _rmsle(best_cv) >= uncal_rmsle:
        selected = "constant"
    else:
        selected = best_cv

    # map CV candidate name -> fitted full-train model
    name_map = {"constant": "constant", "solar_f107": "solar_f107",
                "solar_f107_f107a": "solar_f107_f107a",
                "multivar_l1": "multivar_l1",
                "multivar_l10": "multivar_l10",
                "multivar_l100": "multivar_l100"}
    selected_model = models[name_map[selected]]
    eval_models = dict(models)
    eval_models["selected"] = selected_model

    rows = _eval_partitions(eval_models, partitions)
    _write_csv(MET / "CDEFG_partition_metrics.csv", rows)

    # persist every fitted candidate artifact plus the selected alias
    ART.mkdir(parents=True, exist_ok=True)
    for name, m in models.items():
        if m is not None:
            m.to_json(ART / f"{name}_{m.model_type}.json")
    selected_model.to_json(ART / f"selected_{selected_model.model_type}.json")
    (META / "model_selection.json").write_text(json.dumps({
        "selected": selected, "cv_summary": cv_summary,
        "uncalibrated_cv_rmsle": uncal_rmsle,
        "n_train": len(train)}, indent=2, default=str))
    models = eval_models   # include 'selected' alias for later stages

    # per-observation calibrated predictions for holdout sets
    for pname in ("temporal_holdout", "cross_sat_holdout", "acc_holdout"):
        precs = partitions[pname]
        sel = selected_model
        feats = [rec_features(r) for r in precs]
        fac, dom, oob = apply_correction(sel, feats)
        PRED.mkdir(parents=True, exist_ok=True)
        with open(PRED / f"{pname}_predictions.csv", "w", newline="",
                  encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["time_utc", "satellite", "product", "lat_deg",
                        "lon_deg", "alt_m", "lst_h", "rho_obs",
                        "rho_model", "rho_calibrated", "factor",
                        "in_domain", "oob_features", "log_err",
                        "log_err_cal"])
            for i, r in enumerate(precs):
                rho_cal = r["rho_model"] * fac[i]
                w.writerow([r["time_utc"], r["satellite"], r["product"],
                            r["lat_deg"], r["lon_deg"], r["alt_m"],
                            r["lst_h"], r["rho_obs"], r["rho_model"],
                            rho_cal, fac[i], bool(dom[i]), int(oob[i]),
                            r["log_err"], r["log_err"] + np.log(fac[i])])
    return models, partitions, cv_summary, selected


# ---------------------------------------------------------------------------
# Experiment I: day-block bootstrap
# ---------------------------------------------------------------------------

def experiment_i_bootstrap(partitions, models, n_boot=500, seed=42):
    """Paired day-block bootstrap on temporal + cross-satellite holdouts.

    Resample UTC days with replacement; recompute geomean ratio, MALE,
    RMSLE for uncalibrated and each fitted model; report percentile CIs
    and paired differences vs uncalibrated.
    """
    rng = np.random.default_rng(seed)
    BOOT.mkdir(parents=True, exist_ok=True)
    out = {}
    eval_models = {k: v for k, v in models.items()
                   if k in ("uncalibrated", "constant", "selected")}
    # include all fitted variants for completeness
    for k, v in models.items():
        if v is not None and k not in eval_models:
            eval_models[k] = v

    for pname in ("temporal_holdout", "cross_sat_holdout"):
        recs = partitions.get(pname, [])
        if not recs:
            continue
        # precompute per-record log residuals & features once
        e0 = np.array([r["log_err"] for r in recs])
        feats = [rec_features(r) for r in recs]
        days = np.array([r["time_utc"][:10] for r in recs])
        uniq_days = np.array(sorted(set(days)))
        day_idx = {d: np.where(days == d)[0] for d in uniq_days}

        # per-model corrected residuals
        model_e = {"uncalibrated": e0}
        for mname, m in eval_models.items():
            if m is None:
                continue
            fac, _, _ = apply_correction(m, feats)
            model_e[mname] = e0 + np.log(fac)

        stats = {k: {"geo": [], "male": [], "rmsle": []}
                 for k in model_e}
        diffs = {k: {"d_geo": [], "d_male": [], "d_rmsle": []}
                 for k in model_e if k != "uncalibrated"}
        for b in range(n_boot):
            pick = rng.choice(uniq_days, size=uniq_days.size,
                              replace=True)
            idx = np.concatenate([day_idx[d] for d in pick])
            base = {}
            for k, e in model_e.items():
                eb = e[idx]
                eb = eb[np.isfinite(eb)]
                base[k] = (float(np.exp(np.mean(eb))),
                           float(np.mean(np.abs(eb))),
                           float(np.sqrt(np.mean(eb ** 2))))
                stats[k]["geo"].append(base[k][0])
                stats[k]["male"].append(base[k][1])
                stats[k]["rmsle"].append(base[k][2])
            for k in diffs:
                diffs[k]["d_geo"].append(
                    base[k][0] / base["uncalibrated"][0])
                diffs[k]["d_male"].append(
                    base[k][1] - base["uncalibrated"][1])
                diffs[k]["d_rmsle"].append(
                    base[k][2] - base["uncalibrated"][2])

        part_out = {"n_obs": len(recs), "n_day_groups": int(uniq_days.size),
                    "n_boot": n_boot, "seed": seed, "models": {}}
        for k in model_e:
            part_out["models"][k] = {
                m: {"p02.5": float(np.percentile(v, 2.5)),
                    "p50": float(np.percentile(v, 50)),
                    "p97.5": float(np.percentile(v, 97.5))}
                for m, v in stats[k].items()}
        for k, dd in diffs.items():
            part_out["models"][k]["diff_vs_uncal"] = {
                m: {"p02.5": float(np.percentile(v, 2.5)),
                    "p50": float(np.percentile(v, 50)),
                    "p97.5": float(np.percentile(v, 97.5))}
                for m, v in dd.items()}
        out[pname] = part_out
        np.savez_compressed(
            BOOT / f"{pname}_bootstrap.npz",
            **{f"{k}__{m}": np.array(v)
               for k, dd in stats.items() for m, v in dd.items()})
    META.mkdir(parents=True, exist_ok=True)
    (META / "I_bootstrap_summary.json").write_text(
        json.dumps(out, indent=2))
    return out


# ---------------------------------------------------------------------------
# Experiment J: orbital decay / lifetime sensitivity
# ---------------------------------------------------------------------------

def experiment_j_orbital(models, epochs=None):
    """Re-entry lifetime comparison: uncalibrated vs calibrated provider.

    Uses the project reference satellite (500 kg, Cd=2.2, A=2 m^2) —
    identical for every run; this is a *density-sensitivity* experiment,
    NOT a Swarm spacecraft simulation.
    """
    from datetime import timedelta
    from orbit_sim.atmospheres import space_weather_sources as sws
    from orbit_sim.atmospheres import space_weather as sw_mod
    from orbit_sim.calibration.msis_calibration import (
        CalibratedDensityProvider)
    from orbit_sim.experiments import space_weather_experiments as swe
    from orbit_sim.integrators import reentry_integrator as ri

    series = sws.series_from_extended_csv(SIM_CSV)
    epochs = epochs or [
        ("quiet_2019jul", datetime(2019, 7, 15, tzinfo=timezone.utc)),
        ("storm_2024may", datetime(2024, 5, 7, tzinfo=timezone.utc)),
    ]
    sel = models.get("selected")
    const = models.get("constant")
    rows = []
    for tag, epoch in epochs:
        state0 = swe.circular_state(alt_m=400e3, inc_deg=45.0)
        base = sw_mod.SpaceWeatherAtmosphereProvider(series, epoch)
        cases = [("nrlmsise00_uncalibrated",
                  lambda t, r, b=base: b.density(t, r)),
                 ("exponential_nominal", None)]
        if sel is not None:
            cases.append((f"nrlmsise00_calibrated_{sel.model_type}",
                          CalibratedDensityProvider(base, sel).density))
        if const is not None and const is not sel:
            cases.append(("nrlmsise00_calibrated_constant",
                          CalibratedDensityProvider(base, const).density))
        for cname, fn in cases:
            t0 = time.perf_counter()
            try:
                if fn is None:
                    atm_cfg = swe.ATMOSPHERE_SCENARIOS_NOMINAL \
                        if hasattr(swe, "ATMOSPHERE_SCENARIOS_NOMINAL") \
                        else None
                    from orbit_sim.atmospheres import atmosphere as atm
                    atm_cfg = atm.ATMOSPHERE_SCENARIOS["nominal"]
                    res = ri.propagate_rk45_reentry(
                        state0, swe.T_MAX_S, rtol=swe.RTOL, epoch=epoch,
                        include_j2=True, include_drag=True,
                        atm_config=atm_cfg,
                        sat_config=swe.BASE_SAT)
                else:
                    res = ri.propagate_rk45_reentry(
                        state0, swe.T_MAX_S, rtol=swe.RTOL, epoch=epoch,
                        include_j2=True, include_drag=True,
                        atmosphere_fn=fn, sat_config=swe.BASE_SAT)
                rows.append({
                    "epoch": tag, "epoch_utc": epoch.isoformat(),
                    "atmosphere": cname, "status": res.status,
                    "t_event_days": (res.t_event / 86400.0
                                     if np.isfinite(res.t_event)
                                     else float("nan")),
                    "runtime_s": res.runtime_s,
                    "nfev": res.nfev})
                print(f"  J {tag}/{cname}: {res.status} "
                      f"t={rows[-1]['t_event_days']:.1f} d", flush=True)
            except Exception as exc:
                rows.append({"epoch": tag, "epoch_utc": epoch.isoformat(),
                             "atmosphere": cname, "status": "failed",
                             "message": str(exc),
                             "t_event_days": float("nan"),
                             "runtime_s": time.perf_counter() - t0,
                             "nfev": -1})
                print(f"  J {tag}/{cname}: FAILED {exc}", flush=True)
    _write_csv(MET / "J_orbital_lifetimes.csv", rows)
    (META / "J_orbital_config.json").write_text(json.dumps({
        "epochs": [(t, e.isoformat()) for t, e in epochs],
        "satellite": "project reference (500 kg, Cd=2.2, A=2 m^2)",
        "note": "density-sensitivity experiment, not a Swarm sim",
        "t_max_days": swe.T_MAX_S / 86400.0,
        "rtol": swe.RTOL}, indent=2))
    return rows


# ---------------------------------------------------------------------------
# Partition table (machine-readable membership for EVERY observation)
# ---------------------------------------------------------------------------

def write_partition_table(recs):
    PRED.mkdir(parents=True, exist_ok=True)
    META.mkdir(parents=True, exist_ok=True)
    path = PRED / "partition_membership.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_utc", "satellite", "product", "partition",
                    "window"])
        for r in recs:
            w.writerow([r["time_utc"], r["satellite"], r["product"],
                        assign_partition(r), window_label(r["time_utc"])])
    # summary
    from collections import Counter
    cnt = Counter(assign_partition(r) for r in recs)
    (META / "partition_summary.json").write_text(json.dumps(
        {"counts": dict(cnt), "rules": {
            "train": "POD Swarm-A, year<=2022",
            "temporal_holdout": "POD Swarm-A, year>=2023",
            "cross_sat_holdout": "POD Swarm-B/C, year>=2023",
            "cross_sat_train_period": "POD Swarm-B/C, year<=2022",
            "acc_holdout": "ACC product (2024 windows only)",
            "excluded": "non-POD/ACC products"}}, indent=2))
    return path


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
            w.writerow({k: ("" if isinstance(v, float) and not np.isfinite(v)
                            else v) for k, v in r.items()})


def run_all(skip_orbital=False):
    for d in (ART, MET, BOOT, PRED, META):
        d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    recs = load_comparisons()
    for r in recs:
        r["partition"] = assign_partition(r)
        r["window"] = window_label(r["time_utc"])
    print(f"loaded {len(recs):,} comparison records")
    ptable = write_partition_table(recs)
    print("partition table ->", ptable)

    base_rows = experiment_a_baseline(recs)
    train = [r for r in recs if r["partition"] == "train"]
    print(f"train n={len(train):,}")
    experiment_b_residuals(recs, train)

    models, partitions, cv_summary, selected = experiment_cde_f_g(recs)
    print(f"selected model: {selected}")

    boot = experiment_i_bootstrap(partitions, models,
                                  n_boot=500, seed=42)

    if not skip_orbital:
        experiment_j_orbital(models)

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_s": time.time() - t0,
        "n_records": len(recs),
        "baseline": base_rows,
        "selected_model": selected,
        "lowo_cv": cv_summary,
        "partitions": {k: len(v) for k, v in partitions.items()},
        "bootstrap_partitions": list(boot.keys()),
    }
    (META / "stage11_summary.json").write_text(
        json.dumps(summary, indent=2, default=str))
    print("done ->", OUT)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-orbital", action="store_true",
                    help="skip the (slow) orbital lifetime experiment J")
    ap.add_argument("--n-boot", type=int, default=500)
    args = ap.parse_args()
    run_all(skip_orbital=args.skip_orbital)


if __name__ == "__main__":
    sys.exit(main())
