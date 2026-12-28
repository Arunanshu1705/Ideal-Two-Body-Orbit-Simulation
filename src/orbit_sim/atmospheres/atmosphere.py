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

import numpy as np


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

    densities, _ = msise_model(
        utc_time, h * 1e-3, float(lat_deg), float(lon_deg),
        float(f107a), float(f107), float(ap),
    )
    # densities[5] is total mass density in g/cm^3 -> convert to kg/m^3 (* 1000)
    return float(densities[5]) * 1000.0
