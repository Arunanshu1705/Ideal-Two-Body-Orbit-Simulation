"""Density comparison metrics, quality control and stratified analysis.

Stage 10 compares satellite-derived thermospheric densities
(ESA Swarm DNSxPOD_2 / DNSxACC_2) with NRLMSISE-00 predictions evaluated
at the *actual* observation geodetic position and UTC epoch, driven by
the Stage 9 space-weather series.

Conventions
-----------
- ``e_i = rho_model - rho_obs``  (absolute error, kg/m^3)
- ``e_r_i = e_i / rho_obs``      (relative error; only rho_obs > 0)
- Log error ``ln(rho_model/rho_obs)`` only where both densities > 0.
- Non-positive observed densities are NEVER silently dropped: they are
  counted and reported separately (``n_nonpositive``) and excluded from
  relative/log metrics with an explicit reason.
- Environmental lookups use ``SpaceWeatherSeries.values_at`` with the
  project's documented stepwise policy and boundary='raise'; an
  observation outside coverage or at a missing/imputed-dependent value
  is marked ``env_unavailable`` — never extrapolated.
"""

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from orbit_sim.atmospheres import atmosphere as atm
from orbit_sim.atmospheres import space_weather as sw
from orbit_sim.atmospheres.space_weather import EnvironmentDataExhaustedError
from orbit_sim.observations.swarm import SwarmObservationSet

# Same switch array as SpaceWeatherAtmosphereProvider: switch 0 selects
# kg/m^3 output path and switch 9 = -1 selects the 7-element Ap history.
MSIS_FLAGS = [0] + [1] * 23
MSIS_FLAGS[9] = -1
MSIS_METHOD = "gtd7d"


# ---------------------------------------------------------------------------
# Environmental matching
# ---------------------------------------------------------------------------

def _day_provenance(series, day_index):
    """Pull per-day status/flags/f107_status for a series day index."""
    meta = getattr(series, "meta", {}) or {}
    flags = meta.get("flags") or []
    f107s = meta.get("f107_status") or []
    status = getattr(series, "status", None)
    return {
        "env_status": (str(status[day_index])
                       if status is not None and day_index < len(status)
                       else "unknown"),
        "env_flags": (flags[day_index] if day_index < len(flags) else ()),
        "env_f107_status": (f107s[day_index]
                            if day_index < len(f107s) else "unknown"),
    }


def match_environment(obs, series):
    """Look up Stage 9 environmental inputs for every observation.

    Returns a dict of arrays aligned with ``obs``:
      env_ok        bool — values_at succeeded
      env_reason    str  — '' or the exhaustion reason
      f107, f107a, ap, ap_a (list of 7) for accepted rows (NaN otherwise)
      env_status, env_flags (tuple), env_f107_status
      env_utc       datetime64[us]
    """
    n = obs.n
    out = {
        "env_ok": np.zeros(n, dtype=bool),
        "env_reason": np.array([""] * n, dtype=object),
        "f107": np.full(n, np.nan), "f107a": np.full(n, np.nan),
        "ap": np.full(n, np.nan),
        "ap_a": np.full((n, 7), np.nan),
        "env_status": np.array(["unknown"] * n, dtype=object),
        "env_f107_status": np.array(["unknown"] * n, dtype=object),
        "env_flags": [()] * n,
        "env_utc": np.full(n, np.datetime64("NaT", "us"),
                           dtype="datetime64[us]"),
    }
    for i in range(n):
        utc = obs.times[i].astype("datetime64[us]").astype(object)
        try:
            env = series.values_at(utc)
        except EnvironmentDataExhaustedError as exc:
            out["env_reason"][i] = str(exc)
            continue
        except (ValueError, IndexError) as exc:
            out["env_reason"][i] = f"lookup_error: {exc}"
            continue
        prov = _day_provenance(series, env["day_index"])
        out["env_ok"][i] = True
        out["f107"][i] = env["f107"]
        out["f107a"][i] = env["f107a"]
        out["ap"][i] = env["ap"]
        out["ap_a"][i] = env["ap_a"]
        out["env_utc"][i] = np.datetime64(
            env["utc"].replace(tzinfo=None), "us")
        out["env_status"][i] = prov["env_status"]
        out["env_f107_status"][i] = prov["env_f107_status"]
        out["env_flags"][i] = tuple(prov["env_flags"])
    return out


# ---------------------------------------------------------------------------
# Model evaluation at observation coordinates
# ---------------------------------------------------------------------------

def predict_density(obs, env_match, i):
    """NRLMSISE-00 density at observation i's position and UTC epoch.

    Returns (rho_kg_m3, state_dict) or (nan, {"error": ...}).
    """
    utc = obs.times[i].astype("datetime64[us]").astype(object)
    if utc.tzinfo is None:
        utc = utc.replace(tzinfo=timezone.utc)
    try:
        state = atm.nrlmsise00_state(
            utc, float(obs.alt_m[i]), float(obs.lat_deg[i]),
            float(obs.lon_deg[i]),
            f107=float(env_match["f107"][i]),
            f107a=float(env_match["f107a"][i]),
            ap=float(env_match["ap"][i]),
            ap_a=[float(v) for v in env_match["ap_a"][i]],
            flags=MSIS_FLAGS, method=MSIS_METHOD)
        return state["rho_kg_m3"], state
    except Exception as exc:  # model domain / non-finite inputs
        return float("nan"), {"error": str(exc)}


def evaluate_all(obs, env_match):
    """Predict density for every env_ok observation. Returns array."""
    rho_m = np.full(obs.n, np.nan)
    states = [None] * obs.n
    for i in range(obs.n):
        if not env_match["env_ok"][i]:
            continue
        rho, st = predict_density(obs, env_match, i)
        rho_m[i] = rho
        states[i] = st
    return rho_m, states


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def density_metrics(rho_obs, rho_mod):
    """Full metric set for paired observed/model densities.

    rho_obs, rho_mod : array-like, may contain NaN (skipped per-metric).
    Non-positive observed values are excluded from relative and log
    metrics and counted in ``n_nonpositive``.
    """
    ro = np.asarray(rho_obs, dtype=float)
    rm = np.asarray(rho_mod, dtype=float)
    m = np.isfinite(ro) & np.isfinite(rm)
    ro, rm = ro[m], rm[m]
    n = ro.size
    out = {"n": int(n)}
    if n == 0:
        for k in ("mbe", "mae", "rmse", "mape", "median_abs_rel",
                  "mean_log", "median_log", "std_log",
                  "geomean_ratio", "n_rel", "n_log", "n_nonpositive"):
            out[k] = float("nan")
        return out
    e = rm - ro
    out["mbe"] = float(np.mean(e))
    out["mae"] = float(np.mean(np.abs(e)))
    out["rmse"] = float(np.sqrt(np.mean(e ** 2)))

    pos = ro > 0
    out["n_nonpositive"] = int((~pos).sum())
    ro_p, rm_p = ro[pos], rm[pos]
    n_rel = int(ro_p.size)
    out["n_rel"] = n_rel
    if n_rel:
        rel = (rm_p - ro_p) / ro_p
        out["mape"] = float(100.0 * np.mean(np.abs(rel)))
        out["median_abs_rel"] = float(np.median(np.abs(rel)))
        out["mean_rel"] = float(np.mean(rel))

    both_pos = rm_p > 0   # ro_p already restricted to rho_obs > 0
    n_log = int(both_pos.sum())
    out["n_log"] = n_log
    if n_log:
        le = np.log(rm_p[both_pos] / ro_p[both_pos])
        out["mean_log"] = float(np.mean(le))
        out["median_log"] = float(np.median(le))
        out["std_log"] = float(np.std(le))
        out["geomean_ratio"] = float(np.exp(np.mean(le)))
    else:
        for k in ("mean_log", "median_log", "std_log", "geomean_ratio"):
            out[k] = float("nan")
    return out


# ---------------------------------------------------------------------------
# Quality control
# ---------------------------------------------------------------------------

QC_RULES = (
    "validity_flag_nominal",   # POD flag == 0; ACC has no flag -> pass
    "density_finite_positive", # density_kg_m3 finite and > 0
    "altitude_range",          # 100 km <= alt <= 1000 km
    "lat_lon_range",           # lat [-90,90], lon [-180,180] finite
    "time_finite",             # timestamp parseable (always true here)
    "no_duplicate_time",       # exact timestamp duplicates removed (keep first)
    "env_available",           # Stage 9 lookup succeeded
    "env_definitive_only",     # optional strict: definitive geomag + flux
    "orbitmean_finite",        # optional: orbitmean present and > 0
)


def qc_mask(obs, env_match, *, strict_env=False, require_orbitmean=False,
            keep_duplicates=False):
    """Boolean QC mask + per-rule exclusion counts.

    ``strict_env`` additionally requires env_status in
    {definitive, definitive_geomag} AND no f107a_uses_imputed /
    f107a_unavailable flag AND env_f107_status in
    {definitive, unknown}.  This is the "strict definitive" subset of
    Experiment I.
    """
    n = obs.n
    mask = np.ones(n, dtype=bool)
    counts = {}

    def rule(name, ok):
        nonlocal mask
        counts[name] = int(np.count_nonzero(mask & ~ok))
        mask &= ok

    # validity flag: POD 0=nominal,1=anomalous; ACC flag == -1 (absent)
    vf = obs.validity_flag
    rule("validity_flag_nominal",
         (vf == 0) | (vf == -1))
    rule("density_finite_positive",
         np.isfinite(obs.density_kg_m3) & (obs.density_kg_m3 > 0))
    rule("altitude_range",
         np.isfinite(obs.alt_m) & (obs.alt_m >= 100e3) & (obs.alt_m <= 1000e3))
    rule("lat_lon_range",
         np.isfinite(obs.lat_deg) & np.isfinite(obs.lon_deg)
         & (np.abs(obs.lat_deg) <= 90) & (np.abs(obs.lon_deg) <= 180))
    rule("time_finite", np.isfinite(obs.times.astype("datetime64[ns]").astype(np.int64)))
    if not keep_duplicates:
        _, first_idx = np.unique(obs.times, return_index=True)
        dup_ok = np.zeros(n, dtype=bool)
        dup_ok[np.sort(first_idx)] = True
        rule("no_duplicate_time", dup_ok)
    rule("env_available", env_match["env_ok"])

    if strict_env:
        ok = np.array([
            env_match["env_ok"][i]
            and env_match["env_status"][i] in
            ("definitive", "definitive_geomag")
            and not ({"f107a_uses_imputed", "f107a_unavailable"}
                     & set(env_match["env_flags"][i]))
            and env_match["env_f107_status"][i] in ("definitive", "unknown")
            for i in range(n)], dtype=bool)
        rule("env_definitive_only", ok)

    if require_orbitmean:
        om = obs.density_orbitmean_kg_m3
        rule("orbitmean_finite", np.isfinite(om) & (om > 0))

    counts["accepted"] = int(mask.sum())
    counts["total"] = int(n)
    return mask, counts


# ---------------------------------------------------------------------------
# Stratified analysis
# ---------------------------------------------------------------------------

def _bin_indices(values, edges):
    """Return list of (label, mask) for np.digitize bins."""
    v = np.asarray(values, dtype=float)
    idx = np.digitize(v, edges) - 1
    out = []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            out.append((f"{edges[b]:g}-{edges[b + 1]:g}", m))
    lo = idx < 0
    hi = idx >= len(edges) - 1
    if lo.any():
        out.insert(0, (f"<{edges[0]:g}", lo))
    if hi.any():
        out.append((f">={edges[-1]:g}", hi))
    return out


def stratified_metrics(obs, rho_model, env_match, mask, *,
                       altitude_edges=None, lat_edges=None,
                       lst_edges=None, f107_edges=None, ap_edges=None):
    """Compute density metrics per stratum.

    Returns dict[str, list[dict]] keyed by stratum name.  Each row has
    ``bin``, ``n``, metric fields and the stratum key.
    """
    ro = obs.density_kg_m3
    idx_all = np.where(mask)[0]
    strata = {
        "altitude_m": (obs.alt_m, altitude_edges or
                       [200e3, 300e3, 350e3, 400e3, 450e3, 500e3, 600e3]),
        "latitude_deg": (obs.lat_deg, lat_edges or [-90, -30, 30, 90]),
        "lst_h": (obs.lst_h, lst_edges or [0, 6, 12, 18, 24]),
        "f107": (env_match["f107"], f107_edges or [70, 100, 150, 250]),
        "ap": (env_match["ap"], ap_edges or [0, 10, 30, 100, 400]),
        "satellite": (np.array([obs.satellite] * obs.n, dtype=object), None),
        "product": (np.array([obs.product] * obs.n, dtype=object), None),
    }
    out = {}
    for name, (vals, edges) in strata.items():
        rows = []
        if edges is None:
            for label in sorted(set(vals[idx_all])):
                m = mask & (vals == label)
                met = density_metrics(ro[m], rho_model[m])
                met.update({"stratum": name, "bin": str(label)})
                rows.append(met)
        else:
            for label, bm in _bin_indices(vals[idx_all], edges):
                # bm indexes into idx_all; rebuild a full-size mask
                full = np.zeros(obs.n, dtype=bool)
                full[idx_all[bm]] = True
                m = mask & full
                met = density_metrics(ro[m], rho_model[m])
                met.update({"stratum": name, "bin": label})
                rows.append(met)
        out[name] = rows
    return out


# ---------------------------------------------------------------------------
# Orbit-mean aggregation (Experiment B)
# ---------------------------------------------------------------------------

def orbit_period_s(alt_m):
    """Keplerian period for a circular orbit at geodetic altitude."""
    mu = 3.986004418e14
    r_earth = 6378137.0
    a = r_earth + float(np.nanmean(alt_m))
    return 2.0 * math.pi * math.sqrt(a ** 3 / mu)


def orbitmean_comparison(obs, rho_model, mask):
    """Compare product ``density_orbitmean`` with model orbit-averages.

    Observations are grouped into non-overlapping intervals of one
    Keplerian orbital period (from mean altitude).  The model orbit-mean
    is the arithmetic mean of predicted densities over the accepted
    observations inside each interval — a documented approximation of
    the product's orbit-mean inversion, which itself averages over one
    orbit of POD arcs.

    Returns (obs_orbitmean, model_orbitmean, n_orbits).
    """
    ok = mask & np.isfinite(obs.density_orbitmean_kg_m3) \
        & (obs.density_orbitmean_kg_m3 > 0) & np.isfinite(rho_model)
    idx = np.where(ok)[0]
    if idx.size == 0:
        return (np.array([]), np.array([]), 0)
    period = orbit_period_s(obs.alt_m[idx])
    t0 = obs.times[idx[0]].astype("datetime64[us]").astype(np.int64)
    orbit_id = ((obs.times[idx].astype("datetime64[us]").astype(np.int64)
                 - t0) // int(period * 1e6))
    om_obs, om_mod = [], []
    for oid in np.unique(orbit_id):
        sel = orbit_id == oid
        om_obs.append(float(np.mean(
            obs.density_orbitmean_kg_m3[idx[sel]])))
        om_mod.append(float(np.mean(rho_model[idx[sel]])))
    return np.array(om_obs), np.array(om_mod), len(om_obs)


# ---------------------------------------------------------------------------
# Convenience: build a comparison table for one observation set
# ---------------------------------------------------------------------------

def build_comparison(obs, series):
    """Full pipeline for one SwarmObservationSet.

    Returns dict with keys: obs (input), env_match, rho_model, qc_mask,
    qc_counts, strata, metrics_strict, metrics_relaxed.
    """
    env_match = match_environment(obs, series)
    rho_model, states = evaluate_all(obs, env_match)

    mask_relaxed, counts_relaxed = qc_mask(obs, env_match)
    mask_strict, counts_strict = qc_mask(obs, env_match, strict_env=True)

    metrics_relaxed = density_metrics(obs.density_kg_m3[mask_relaxed],
                                      rho_model[mask_relaxed])
    metrics_strict = density_metrics(obs.density_kg_m3[mask_strict],
                                     rho_model[mask_strict])
    strata = stratified_metrics(obs, rho_model, env_match, mask_relaxed)

    om_obs, om_mod, n_orbits = orbitmean_comparison(obs, rho_model,
                                                  mask_relaxed)
    metrics_orbitmean = density_metrics(om_obs, om_mod)

    return {
        "obs": obs, "env_match": env_match, "rho_model": rho_model,
        "states": states,
        "qc_mask_relaxed": mask_relaxed, "qc_counts_relaxed": counts_relaxed,
        "qc_mask_strict": mask_strict, "qc_counts_strict": counts_strict,
        "metrics_relaxed": metrics_relaxed,
        "metrics_strict": metrics_strict,
        "metrics_orbitmean": metrics_orbitmean,
        "n_orbits": n_orbits,
        "strata": strata,
    }
