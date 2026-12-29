"""Altitude-dependent atmospheric density models for Stage 5 LEO drag.

Provides a configurable exponential atmosphere baseline anchored at 400 km
altitude, plus an optional interface for the empirical NRLMSISE-00 model
(requires the external ``nrlmsise00`` package and explicit space-weather
inputs; never fabricates solar or geomagnetic indices).

Note on exponential approximation:
    rho(h) = rho_ref * exp(-(h - h_ref) / H)
is a single-scale-height approximation valid only over a limited altitude
band near h_ref. It does not capture diurnal/latitudinal bulges, solar-cycle
variations, or compositional transitions across atmospheric layers.
"""

import math
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta

import numpy as np
from orbit_sim.three_dimensional import earth_frame as ef
@dataclass(frozen=True)
class AtmosphereConfig:
    """Configuration for an atmospheric density model (SI units)."""

    name: str
    h_ref_m: float
    rho_ref_kg_m3: float
    scale_height_m: float
    h_min_m: float = 100_000.0
    h_max_m: float = 2_500_000.0
    model_type: str = "exponential"  # "exponential" or "nrlmsise00"
    description: str = ""

    def __post_init__(self):
        if self.model_type not in ("exponential", "nrlmsise00"):
            raise ValueError(f"Unsupported model_type: {self.model_type!r}")
        for field_name in (
            "h_ref_m", "rho_ref_kg_m3", "scale_height_m", "h_min_m", "h_max_m"
        ):
            val = float(getattr(self, field_name))
            if not np.isfinite(val):
                raise ValueError(f"{field_name} must be finite, got {val}")
        if self.rho_ref_kg_m3 < 0.0:
            raise ValueError("rho_ref_kg_m3 must be non-negative")
        if self.scale_height_m <= 0.0:
            raise ValueError("scale_height_m must be positive")
        if self.h_min_m >= self.h_max_m:
            raise ValueError("h_min_m must be strictly less than h_max_m")

    def to_dict(self):
        return asdict(self)


# Predefined scenarios anchored at h_ref = 400 km.
# Nominal rho_ref (3.725e-12 kg/m^3) and H (58.2 km) follow Vallado (2013)
# Table 8-4 for 400 km altitude; low and high scenarios represent illustrative
# solar-minimum and solar-maximum thermospheric density brackets.
ATMOSPHERE_SCENARIOS = {
    "low": AtmosphereConfig(
        name="low",
        h_ref_m=400_000.0,
        rho_ref_kg_m3=7.0e-13,
        scale_height_m=48_000.0,
        description="Illustrative low-density (solar minimum) exponential atmosphere at 400 km.",
    ),
    "nominal": AtmosphereConfig(
        name="nominal",
        h_ref_m=400_000.0,
        rho_ref_kg_m3=3.725e-12,
        scale_height_m=58_200.0,
        description="Nominal exponential atmosphere anchored at Vallado (2013) 400 km reference.",
    ),
    "high": AtmosphereConfig(
        name="high",
        h_ref_m=400_000.0,
        rho_ref_kg_m3=1.5e-11,
        scale_height_m=68_000.0,
        description="Illustrative high-density (solar maximum) exponential atmosphere at 400 km.",
    ),
}


def get_atmosphere_config(name="nominal"):
    """Return a predefined AtmosphereConfig ('low', 'nominal', or 'high')."""
    if name not in ATMOSPHERE_SCENARIOS:
        raise ValueError(
            f"Unknown atmosphere scenario {name!r}; "
            f"choose from {tuple(ATMOSPHERE_SCENARIOS)}"
        )
    return ATMOSPHERE_SCENARIOS[name]


def atmospheric_density(
    altitude_m,
    config=None,
    *,
    utc_time=None,
    lat_deg=None,
    lon_deg=None,
    f107=None,
    f107a=None,
    ap=None,
):
    """Compute atmospheric mass density rho(h) in kg/m^3.

    Parameters
    ----------
    altitude_m : float
        Geometric altitude above spherical Earth (m). Must lie within
        [config.h_min_m, config.h_max_m].
    config : AtmosphereConfig, optional
        Atmosphere configuration. Defaults to the 'nominal' exponential model.
    utc_time, lat_deg, lon_deg, f107, f107a, ap : optional
        Required only when ``config.model_type == 'nrlmsise00'``.
    """
    if config is None:
        config = ATMOSPHERE_SCENARIOS["nominal"]

    h = float(altitude_m)
    if not np.isfinite(h):
        raise ValueError(f"altitude_m must be finite, got {altitude_m}")
    if h < config.h_min_m or h > config.h_max_m:
        raise ValueError(
            f"altitude_m={h:.1f} m is outside supported domain "
            f"[{config.h_min_m:.1f}, {config.h_max_m:.1f}] m"
        )

    if config.model_type == "exponential":
        return float(
            config.rho_ref_kg_m3
            * math.exp(-(h - config.h_ref_m) / config.scale_height_m)
        )

    # Optional NRLMSISE-00 interface
    try:
        from nrlmsise00 import msise_model  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "nrlmsise00 package is not installed; install it or use model_type='exponential'"
        ) from exc

    missing = [
        k for k, v in (
            ("utc_time", utc_time),
            ("lat_deg", lat_deg),
            ("lon_deg", lon_deg),
            ("f107", f107),
            ("f107a", f107a),
            ("ap", ap),
        )
        if v is None
    ]
    if missing:
        raise ValueError(
            f"NRLMSISE-00 requires explicit environmental inputs: {', '.join(missing)}"
        )

    if config.model_type == "nrlmsise00":
        state = nrlmsise00_state(
            utc_time, altitude_m, lat_deg, lon_deg,
            f107=f107, f107a=f107a, ap=ap,
        )
        return state["rho_kg_m3"]

    raise ValueError(f"Unsupported model_type: {config.model_type!r}")


# ---------------------------------------------------------------------------
# NRLMSISE-00 empirical atmosphere (Stage 6)
# ---------------------------------------------------------------------------
#
# Backed by the ``nrlmsise00`` package (v0.1.2), a Python/C interface to the
# NRLMSISE-00 empirical thermosphere model (Picone, Hedin, Drob & Aikin,
# 2002). The package exposes ``msise_model(time, alt_km, lat_deg, lon_deg,
# f107a, f107, ap, ...)`` returning:
#   densities[0..8] : number densities in cm^-3 for
#       He, O, N2, O2, AR, (total mass density g/cm^3 at index 5),
#       H, N, anomalous O
#   temperatures    : [T_exosphere K, T_at_alt K]
#
# IMPORTANT unit conventions:
#   - indices 0-4,6-8 are NUMBER densities in cm^-3 -> x1e6 for m^-3.
#   - index 5 is TOTAL MASS density in g/cm^3 -> x1000 for kg/m^3.
#   Number densities must never be summed and treated as mass density.
#
# NRLMSISE-00 expects GEODETIC latitude/longitude (deg) and altitude in km
# above the WGS84 ellipsoid, plus explicit solar/geomagnetic indices:
#   f107  : daily 10.7-cm radio flux (previous day), solar units
#   f107a : 81-day centered mean of f107
#   ap    : daily geomagnetic index
# ``method='gtd7d'`` includes anomalous oxygen in the total mass density;
# ``method='gtd7'`` excludes it. We default to 'gtd7d'.

NRLMSISE00_PACKAGE_VERSION = "0.1.2"
NRLMSISE00_MODEL_VERSION = "NRLMSISE-00 (Picone et al., 2002) via nrlmsise00"

# Species index map into the densities array returned by msise_model.
_MSIS_SPECIES = {
    "he": 0, "o": 1, "n2": 2, "o2": 3, "ar": 4,
    "h": 6, "n": 7, "o_anomalous": 8,
}


def _require_env(name, value):
    if value is None:
        raise ValueError(
            f"NRLMSISE-00 requires an explicit {name}; "
            "no default space-weather inputs are substituted"
        )
    return value


def nrlmsise00_state(
    time,
    alt_m,
    lat_deg,
    lon_deg,
    *,
    f107,
    f107a,
    ap,
    ap_a=None,
    method="gtd7d",
    flags=None,
):
    """Evaluate NRLMSISE-00 at one point; return densities and temperatures.

    Parameters
    ----------
    time : datetime.datetime
        UTC date/time (naive treated as UTC; aware converted to UTC).
    alt_m : float
        Geodetic altitude above the WGS84 ellipsoid (m). Valid range
        0 <= alt <= 1000 km (model domain; no extrapolation).
    lat_deg, lon_deg : float
        Geodetic latitude [-90, 90] and longitude [-180, 180] (deg east).
    f107, f107a, ap : float
        REQUIRED solar/geomagnetic indices. No defaults are substituted.
    ap_a : sequence of 7 floats, optional
        Extended ap history for flags[9] use; passed through unchanged.
    flags : sequence of 24 ints, optional
        NRLMSISE-00 switch array; passed through unchanged. Switch 9 = -1
        selects the ``ap_a`` history array (Stage 8 time-varying Ap).
    method : {"gtd7", "gtd7d"}
        'gtd7d' (default) includes anomalous oxygen in total mass density.

    Returns
    -------
    dict with keys:
        rho_kg_m3      total mass density [kg/m^3]  (= densities[5] * 1000)
        number_density_m3  dict of species -> number density [m^-3]
                           (= densities[i] * 1e6)
        T_exosphere_K, T_at_alt_K  [K]
        inputs         echo of validated inputs for reproducibility
    """
    try:
        from nrlmsise00 import msise_model
    except ImportError as exc:
        raise ImportError(
            "nrlmsise00 package is required for model_type='nrlmsise00'; "
            "install it via `pip install nrlmsise00`"
        ) from exc

    dt = ef._as_utc(_require_env("time (datetime)", time))
    h_km = float(_require_env("alt_m", alt_m)) * 1e-3
    lat = float(_require_env("lat_deg", lat_deg))
    lon = float(_require_env("lon_deg", lon_deg))
    f107_v = float(_require_env("f107", f107))
    f107a_v = float(_require_env("f107a", f107a))
    ap_v = float(_require_env("ap", ap))

    for name, val in (("alt_m", alt_m), ("lat_deg", lat_deg),
                      ("lon_deg", lon_deg), ("f107", f107),
                      ("f107a", f107a), ("ap", ap)):
        if not np.isfinite(float(val)):
            raise ValueError(f"{name} must be finite, got {val}")
    if not (0.0 <= h_km <= 1000.0):
        raise ValueError(
            f"NRLMSISE-00 altitude {h_km:.1f} km outside model domain "
            "[0, 1000] km; no extrapolation is performed"
        )
    if not (-90.0 <= lat <= 90.0):
        raise ValueError(f"lat_deg must be in [-90, 90], got {lat}")
    if not (-180.0 <= lon <= 180.0):
        raise ValueError(f"lon_deg must be in [-180, 180], got {lon}")
    if f107_v <= 0.0 or f107a_v <= 0.0:
        raise ValueError("f107 and f107a must be positive")
    if ap_v < 0.0:
        raise ValueError("ap must be non-negative")
    if method not in ("gtd7", "gtd7d"):
        raise ValueError(f"method must be 'gtd7' or 'gtd7d', got {method!r}")

    kwargs = {}
    if ap_a is not None:
        kwargs["ap_a"] = list(ap_a)
    if flags is not None:
        kwargs["flags"] = list(flags)
    densities, temperatures = msise_model(
        dt, h_km, lat, lon, f107a_v, f107_v, ap_v,
        method=method, **kwargs,
    )

    number_density_m3 = {
        name: float(densities[idx]) * 1e6  # cm^-3 -> m^-3
        for name, idx in _MSIS_SPECIES.items()
    }
    return {
        "rho_kg_m3": float(densities[5]) * 1000.0,  # g/cm^3 -> kg/m^3
        "number_density_m3": number_density_m3,
        "T_exosphere_K": float(temperatures[0]),
        "T_at_alt_K": float(temperatures[1]),
        "inputs": {
            "time_utc": dt.isoformat(),
            "alt_m": alt_m,
            "lat_deg": lat,
            "lon_deg": lon,
            "f107": f107_v,
            "f107a": f107a_v,
            "ap": ap_v,
            "method": method,
        },
    }


@dataclass(frozen=True)
class NRLMSISE00Config:
    """Configuration for the empirical NRLMSISE-00 atmosphere (SI + indices).

    epoch : datetime
        UTC epoch corresponding to simulation t = 0 s. Atmospheric
        evaluation at propagation time t uses epoch + t.
    f107, f107a, ap : float
        REQUIRED solar/geomagnetic inputs (no silent defaults):
        daily F10.7 flux, 81-day mean F10.7, daily Ap index.
    ap_a : tuple of 7 floats, optional
        Extended Ap history passed to the model when needed.
    method : {"gtd7", "gtd7d"}
        Model variant; 'gtd7d' includes anomalous oxygen.
    fixed_lat_deg, fixed_lon_deg : float or None
        If both are given, the atmosphere is evaluated at this FIXED
        location for all times (illustrative fixed-environment mode).
        If None, the sub-satellite geodetic point is computed from the
        ECI position and elapsed time (requires Earth rotation).
    """

    epoch: datetime
    f107: float
    f107a: float
    ap: float
    name: str = "nrlmsise00"
    ap_a: tuple = ()
    method: str = "gtd7d"
    fixed_lat_deg: float = None
    fixed_lon_deg: float = None
    h_min_m: float = 0.0
    h_max_m: float = 1_000_000.0

    def __post_init__(self):
        ef._as_utc(self.epoch)  # validates type; result unused (naive=UTC)
        for fname in ("f107", "f107a", "ap"):
            v = float(getattr(self, fname))
            if not np.isfinite(v):
                raise ValueError(f"{fname} must be finite, got {v}")
        if self.f107 <= 0.0 or self.f107a <= 0.0:
            raise ValueError("f107 and f107a must be positive")
        if self.ap < 0.0:
            raise ValueError("ap must be non-negative")
        if self.method not in ("gtd7", "gtd7d"):
            raise ValueError(f"method must be 'gtd7' or 'gtd7d'")
        if (self.fixed_lat_deg is None) != (self.fixed_lon_deg is None):
            raise ValueError(
                "fixed_lat_deg and fixed_lon_deg must be set together or "
                "both left as None"
            )
        if self.fixed_lat_deg is not None:
            if not (-90.0 <= float(self.fixed_lat_deg) <= 90.0):
                raise ValueError("fixed_lat_deg must be in [-90, 90]")
            if not (-180.0 <= float(self.fixed_lon_deg) <= 180.0):
                raise ValueError("fixed_lon_deg must be in [-180, 180]")
        if not (0.0 <= self.h_min_m < self.h_max_m <= 1_000_000.0):
            raise ValueError("h_min_m/h_max_m outside NRLMSISE-00 domain")

    def to_dict(self):
        d = asdict(self)
        d["epoch"] = ef._as_utc(self.epoch).isoformat()
        d["ap_a"] = list(self.ap_a)
        return d


class ExponentialAtmosphereProvider:
    """Density provider wrapping the existing exponential model.

    Ignores time and position except for altitude; reproduces Stage-5
    behaviour exactly when backed by an exponential AtmosphereConfig.
    """

    def __init__(self, config=None):
        self.config = config or ATMOSPHERE_SCENARIOS["nominal"]

    @property
    def name(self):
        return f"exponential:{self.config.name}"

    def density(self, t_s, r_vec):
        r = np.asarray(r_vec, dtype=float)
        from orbit_sim.core.config import EARTH_RADIUS
        alt = float(np.linalg.norm(r)) - EARTH_RADIUS
        return atmospheric_density(alt, config=self.config)


class NRLMSISE00AtmosphereProvider:
    """Time- and position-dependent NRLMSISE-00 density provider.

    density(t_s, r_eci) -> rho [kg/m^3].

    - t_s   : seconds since ``config.epoch`` (UTC).
    - r_eci : satellite position in the inertial frame (m).
    - With fixed_lat_deg/fixed_lon_deg set, a fixed-location evaluation is
      used (documented illustrative mode, NOT a global atmosphere).
    - Otherwise the sub-satellite geodetic point is computed via GMST +
      WGS84 geodetic conversion (earth_frame module).
    """

    def __init__(self, config):
        if not isinstance(config, NRLMSISE00Config):
            raise TypeError("config must be an NRLMSISE00Config")
        self.config = config

    @property
    def name(self):
        return "nrlmsise00"

    def utc_at(self, t_s):
        return ef._as_utc(self.config.epoch) + timedelta(seconds=float(t_s))

    def geodetic_point(self, t_s, r_eci):
        """Return (lat_deg, lon_deg, alt_m) for the satellite at t_s."""
        cfg = self.config
        if cfg.fixed_lat_deg is not None:
            r = np.asarray(r_eci, dtype=float)
            # Altitude above the spherical Earth for fixed-location mode;
            # documented approximation (geodetic alt ~ spherical alt here).
            from orbit_sim.core.config import EARTH_RADIUS
            alt = float(np.linalg.norm(r)) - EARTH_RADIUS
            return float(cfg.fixed_lat_deg), float(cfg.fixed_lon_deg), alt
        return ef.geodetic_from_eci(r_eci, cfg.epoch, float(t_s))

    def density(self, t_s, r_vec, state_out=None):
        """Total mass density rho [kg/m^3] at (t_s, r_vec)."""
        lat, lon, alt = self.geodetic_point(t_s, r_vec)
        state = nrlmsise00_state(
            self.utc_at(t_s), alt, lat, lon,
            f107=self.config.f107, f107a=self.config.f107a,
            ap=self.config.ap, ap_a=self.config.ap_a or None,
            method=self.config.method,
        )
        if state_out is not None:
            state_out.update(state)
        return state["rho_kg_m3"]
