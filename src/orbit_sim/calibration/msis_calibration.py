"""Calibrated NRLMSISE-00 density corrections (Stage 11).

The Stage 10 observational validation showed NRLMSISE-00 systematically
overpredicts Swarm-derived thermospheric density (geometric-mean ratio
~1.58).  This module implements a small family of *physically
interpretable* multiplicative corrections fitted exclusively on a
training partition, with explicit leakage prevention, domain bounds and
a JSON-serializable calibration artifact.

Models (all corrections apply to MASS DENSITY ONLY — species number
densities and temperatures remain raw NRLMSISE-00 outputs):

- ``constant``      : rho_cal = C * rho_model,
                      ln C = -mean(e_log) on the training set.
- ``solar``         : ln C = b0 + b1*z(f107) [+ b2*z(f107a)] —
                      activity-dependent correction; features are
                      standardized with training statistics.
- ``multivariable`` : ln C = b0 + sum_j b_j * z_j over a small set of
                      standardized, physically motivated predictors
                      (altitude, latitude, local-solar-time harmonics,
                      F10.7, F10.7a, Ap) fitted by ridge regression.

All fits happen in log space:  e_log = ln(rho_model/rho_obs), so the
corrected log residual is  e_log_cal = e_log + ln C(features)
(ln C is fitted as -e_log, i.e. negative for an overpredicting model).

Leakage prevention is structural: ``fit_*`` functions accept only the
training feature matrix; the artifact records the training date range,
satellite set, observation count and feature-domain bounds.  Prediction
flags ``in_domain=False`` when any feature lies outside the training
range — predictions are still returned (documented linear behaviour)
but the flag is propagated to ``state_out`` for diagnostics.  Nothing
is silently clipped.

The original ``NRLMSISE00AtmosphereProvider`` /
``SpaceWeatherAtmosphereProvider`` are untouched; calibration is an
optional wrapper (``CalibratedDensityProvider``).
"""

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

MODEL_VERSION = "msis-cal-1.0"

# Multivariable feature spec: name -> extractor key used on a feature
# dict.  LST enters as sin/cos harmonics (circular variable).
MULTIVARIABLE_FEATURES = (
    "alt_km", "lat_deg", "sin_lst1", "cos_lst1", "sin_lst2", "cos_lst2",
    "f107", "f107a", "ap",
)


# ---------------------------------------------------------------------------
# Feature extraction (shared by observation tables and the live provider)
# ---------------------------------------------------------------------------

def features_from_mapping(m):
    """Build the multivariable feature vector from a mapping.

    Required keys: alt_m (or alt_km), lat_deg, lst_h (or lon_deg+utc),
    f107, f107a, ap.  ``lst_h`` may be supplied directly; otherwise it is
    computed from longitude and UTC via GMST (same convention as the
    Swarm product's local_solar_time).
    """
    alt_km = float(m.get("alt_km", np.nan))
    if not np.isfinite(alt_km):
        alt_km = float(m.get("alt_m", np.nan)) * 1e-3
    lat = float(m["lat_deg"])
    lst = m.get("lst_h")
    if lst is None or not np.isfinite(float(lst)):
        from orbit_sim.three_dimensional import earth_frame as ef
        utc = m.get("utc")
        if utc is None:
            raise ValueError("features need lst_h or utc+lon_deg")
        gmst_deg = math.degrees(ef.gmst_rad(ef._as_utc(utc)))
        lst = (float(m["lon_deg"]) + gmst_deg) / 15.0 % 24.0
    lst = float(lst) % 24.0
    ang = 2.0 * math.pi * lst / 24.0
    return {
        "alt_km": alt_km,
        "lat_deg": lat,
        "sin_lst1": math.sin(ang), "cos_lst1": math.cos(ang),
        "sin_lst2": math.sin(2 * ang), "cos_lst2": math.cos(2 * ang),
        "f107": float(m["f107"]), "f107a": float(m["f107a"]),
        "ap": float(m["ap"]),
    }


def design_matrix(feats_list, names):
    """(n, len(names)) raw feature matrix."""
    return np.array([[f[name] for name in names] for f in feats_list],
                    dtype=float)


# ---------------------------------------------------------------------------
# Calibration artifact
# ---------------------------------------------------------------------------

@dataclass
class CalibrationModel:
    """Serializable calibration artifact.

    coefficients : dict of float — model parameters (see fit functions).
    feature_names: list[str] — predictors used (multivariable/solar).
    feature_mean / feature_std : standardization statistics (train only).
    domain_min / domain_max    : per-feature training range (raw units).
    training : dict — dates, satellites, n_obs, csv ids, qc config.
    metrics  : dict — training metrics at fit time.
    """

    model_type: str
    coefficients: dict = field(default_factory=dict)
    feature_names: list = field(default_factory=list)
    feature_mean: dict = field(default_factory=dict)
    feature_std: dict = field(default_factory=dict)
    domain_min: dict = field(default_factory=dict)
    domain_max: dict = field(default_factory=dict)
    training: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    version: str = MODEL_VERSION
    created_utc: str = ""

    # -- prediction ----------------------------------------------------
    def ln_correction(self, feats):
        """Return (ln C, in_domain_bool, n_out_of_domain_features)."""
        if self.model_type == "constant":
            return float(self.coefficients["ln_c"]), True, 0
        oob = 0
        z = []
        for name in self.feature_names:
            v = float(feats[name])
            lo, hi = self.domain_min.get(name), self.domain_max.get(name)
            if lo is not None and not (lo <= v <= hi):
                oob += 1
            mu, sd = (self.feature_mean.get(name, 0.0),
                      self.feature_std.get(name, 1.0))
            z.append((v - mu) / sd if sd else 0.0)
        b = self.coefficients
        val = float(b.get("intercept", 0.0))
        for i, name in enumerate(self.feature_names):
            val += float(b.get(f"beta_{name}", 0.0)) * z[i]
        return val, oob == 0, oob

    def correction_factor(self, feats):
        ln_c, in_domain, oob = self.ln_correction(feats)
        return math.exp(ln_c), in_domain, oob

    # -- serialization -------------------------------------------------
    def to_dict(self):
        return {
            "model_type": self.model_type,
            "coefficients": {k: float(v) for k, v in
                             self.coefficients.items()},
            "feature_names": list(self.feature_names),
            "feature_mean": {k: float(v) for k, v in
                             self.feature_mean.items()},
            "feature_std": {k: float(v) for k, v in
                            self.feature_std.items()},
            "domain_min": {k: float(v) for k, v in
                           self.domain_min.items()},
            "domain_max": {k: float(v) for k, v in
                           self.domain_max.items()},
            "training": self.training,
            "metrics": self.metrics,
            "version": self.version,
            "created_utc": self.created_utc,
        }

    def to_json(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_dict(cls, d):
        if not isinstance(d, dict):
            raise ValueError("calibration artifact must be a dict")
        mt = d.get("model_type")
        if mt not in ("constant", "solar", "multivariable"):
            raise ValueError(f"unknown model_type {mt!r}")
        m = cls(model_type=mt,
                coefficients={k: float(v) for k, v in
                              d.get("coefficients", {}).items()},
                feature_names=list(d.get("feature_names", [])),
                feature_mean={k: float(v) for k, v in
                              d.get("feature_mean", {}).items()},
                feature_std={k: float(v) for k, v in
                             d.get("feature_std", {}).items()},
                domain_min={k: float(v) for k, v in
                            d.get("domain_min", {}).items()},
                domain_max={k: float(v) for k, v in
                            d.get("domain_max", {}).items()},
                training=d.get("training", {}),
                metrics=d.get("metrics", {}),
                version=d.get("version", MODEL_VERSION),
                created_utc=d.get("created_utc", ""))
        # sanity: multivariable needs stats for every feature
        if mt != "constant":
            for name in m.feature_names:
                if name not in m.feature_mean or name not in m.feature_std:
                    raise ValueError(
                        f"artifact missing standardization for {name!r}")
        return m

    @classmethod
    def from_json(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))


# ---------------------------------------------------------------------------
# Fitting (training partition only — callers enforce partition isolation)
# ---------------------------------------------------------------------------

def _standardize_stats(X, names):
    mean = {n: float(np.mean(X[:, i])) for i, n in enumerate(names)}
    std = {n: (float(np.std(X[:, i])) or 1.0) for i, n in enumerate(names)}
    return mean, std


def _domain_stats(feats_list, names):
    dmin, dmax = {}, {}
    for n in names:
        vals = np.array([f[n] for f in feats_list], dtype=float)
        dmin[n] = float(np.nanmin(vals))
        dmax[n] = float(np.nanmax(vals))
    return dmin, dmax


def _ridge_fit(Z, y, lam):
    """Ridge regression with intercept (unpenalized). Returns coefs."""
    n, p = Z.shape
    Z1 = np.column_stack([np.ones(n), Z])
    A = Z1.T @ Z1
    A[0, 0] -= lam            # don't penalize intercept
    A.flat[::p + 2] += lam    # penalize slopes
    b = Z1.T @ y
    return np.linalg.solve(A, b)


def fit_constant(e_log_train, training_info=None, metrics=None):
    """Model A: ln C = -mean(e_log)."""
    e = np.asarray(e_log_train, dtype=float)
    e = e[np.isfinite(e)]
    if e.size == 0:
        raise ValueError("no finite training residuals")
    ln_c = -float(np.mean(e))
    return CalibrationModel(
        model_type="constant",
        coefficients={"ln_c": ln_c, "C": math.exp(ln_c)},
        training=training_info or {},
        metrics=metrics or {},
        created_utc=datetime.now(timezone.utc).isoformat())


def fit_solar(feats_train, e_log_train, feature_names=("f107",),
              lam=1.0, training_info=None, metrics=None):
    """Model B: ln C = b0 + sum b_j z_j over standardized solar features.

    Target: corrected residual e_log - ln C should have zero mean, i.e.
    we fit ln C ≈ e_log itself (so that e_log - ln C ≈ 0).  Wait — sign:
    e_log = ln(rho_model/rho_obs) > 0 means model high; we want
    ln C = -e_log on average so rho_cal = C*rho_model ≈ rho_obs.
    """
    e = np.asarray(e_log_train, dtype=float)
    X = design_matrix(feats_train, list(feature_names))
    ok = np.isfinite(e) & np.all(np.isfinite(X), axis=1)
    X, y = X[ok], -e[ok]          # fit ln C = -e_log
    mean, std = _standardize_stats(X, feature_names)
    Z = np.column_stack([(X[:, i] - mean[n]) / std[n]
                         for i, n in enumerate(feature_names)])
    coef = _ridge_fit(Z, y, lam)
    kept = [f for f, k in zip(feats_train, ok) if k]
    dmin, dmax = _domain_stats(kept, feature_names)
    coefs = {"intercept": float(coef[0])}
    coefs.update({f"beta_{n}": float(coef[i + 1])
                  for i, n in enumerate(feature_names)})
    return CalibrationModel(
        model_type="solar", coefficients=coefs,
        feature_names=list(feature_names),
        feature_mean=mean, feature_std=std,
        domain_min=dmin, domain_max=dmax,
        training=training_info or {}, metrics=metrics or {},
        created_utc=datetime.now(timezone.utc).isoformat())


def fit_multivariable(feats_train, e_log_train,
                      feature_names=MULTIVARIABLE_FEATURES,
                      lam=10.0, training_info=None, metrics=None):
    """Model C: ridge fit of ln C over standardized physical features."""
    e = np.asarray(e_log_train, dtype=float)
    X = design_matrix(feats_train, list(feature_names))
    ok = np.isfinite(e) & np.all(np.isfinite(X), axis=1)
    X, y = X[ok], -e[ok]
    if X.shape[0] < len(feature_names) + 5:
        raise ValueError("insufficient training rows for multivariable fit")
    mean, std = _standardize_stats(X, feature_names)
    Z = np.column_stack([(X[:, i] - mean[n]) / std[n]
                         for i, n in enumerate(feature_names)])
    coef = _ridge_fit(Z, y, lam)
    kept = [f for f, k in zip(feats_train, ok) if k]
    dmin, dmax = _domain_stats(kept, feature_names)
    coefs = {"intercept": float(coef[0])}
    coefs.update({f"beta_{n}": float(coef[i + 1])
                  for i, n in enumerate(feature_names)})
    return CalibrationModel(
        model_type="multivariable", coefficients=coefs,
        feature_names=list(feature_names),
        feature_mean=mean, feature_std=std,
        domain_min=dmin, domain_max=dmax,
        training=training_info or {}, metrics=metrics or {},
        created_utc=datetime.now(timezone.utc).isoformat())


# ---------------------------------------------------------------------------
# Batch correction (observation tables)
# ---------------------------------------------------------------------------

def apply_correction(model, feats_list):
    """Return (factors, in_domain_flags, oob_counts) for feature dicts."""
    fac, dom, oob = [], [], []
    for f in feats_list:
        c, ok, n = model.correction_factor(f)
        fac.append(c); dom.append(ok); oob.append(n)
    return np.array(fac), np.array(dom, dtype=bool), np.array(oob)


# ---------------------------------------------------------------------------
# Calibrated atmosphere provider (optional wrapper)
# ---------------------------------------------------------------------------

class CalibratedDensityProvider:
    """Wrap any atmosphere provider and scale its mass density.

    ``density(t_s, r_vec, state_out=None)`` calls the wrapped provider,
    evaluates the calibration correction from the provider's own
    environmental/geodetic state, and returns ``C * rho``.  When
    ``state_out`` is given it receives both ``rho_raw_kg_m3`` and
    ``calibration`` diagnostics (factor, model version, in-domain flag).

    Compatible with ``drag_physics``/``reentry_integrator`` through the
    same ``density(t, r)`` callable interface.  The wrapped provider is
    never modified.
    """

    def __init__(self, base_provider, calibration):
        if not isinstance(calibration, CalibrationModel):
            raise TypeError("calibration must be a CalibrationModel")
        self.base = base_provider
        self.calibration = calibration

    @property
    def name(self):
        return f"{self.base.name}:calibrated({self.calibration.model_type})"

    def utc_at(self, t_s):
        return self.base.utc_at(t_s)

    def geodetic_point(self, t_s, r_eci):
        return self.base.geodetic_point(t_s, r_eci)

    def _env_at(self, t_s):
        """Environmental indices at t_s from the base provider."""
        if hasattr(self.base, "env_at"):
            return self.base.env_at(t_s)
        cfg = getattr(self.base, "config", None)
        if cfg is not None:
            return {"f107": float(cfg.f107), "f107a": float(cfg.f107a),
                    "ap": float(cfg.ap), "utc": self.utc_at(t_s)}
        raise AttributeError(
            f"provider {self.base!r} exposes no env_at or config")

    def density(self, t_s, r_vec, state_out=None):
        t_s = float(t_s)
        rho_raw = float(self.base.density(t_s, r_vec))
        env = self._env_at(t_s)
        lat, lon, alt = self.geodetic_point(t_s, r_vec)
        utc = env.get("utc") or self.utc_at(t_s)
        lst = None
        try:
            from orbit_sim.three_dimensional import earth_frame as ef
            gmst_deg = math.degrees(ef.gmst_rad(ef._as_utc(utc)))
            lst = (lon + gmst_deg) / 15.0 % 24.0
        except Exception:
            lst = None
        feats = features_from_mapping({
            "alt_m": alt, "lat_deg": lat, "lon_deg": lon, "lst_h": lst,
            "utc": utc,
            "f107": env.get("f107"), "f107a": env.get("f107a"),
            "ap": env.get("ap"),
        })
        factor, in_domain, oob = self.calibration.correction_factor(feats)
        rho_cal = rho_raw * factor
        if not (np.isfinite(rho_cal) and rho_cal > 0.0):
            # safeguard: never emit non-finite/non-positive density;
            # fall back to the raw (still valid) NRLMSISE-00 value.
            rho_cal = rho_raw
            factor = 1.0
        if state_out is not None:
            state_out["rho_raw_kg_m3"] = rho_raw
            state_out["calibration"] = {
                "factor": float(factor),
                "model_type": self.calibration.model_type,
                "version": self.calibration.version,
                "in_domain": bool(in_domain),
                "oob_features": int(oob),
            }
        return rho_cal
