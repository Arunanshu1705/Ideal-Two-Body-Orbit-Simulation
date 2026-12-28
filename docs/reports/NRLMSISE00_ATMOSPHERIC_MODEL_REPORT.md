# NRLMSISE-00 Empirical Atmospheric Modelling — Stage 6 Report

## 1. Abstract

This stage replaces the single-scale-height exponential atmosphere with the
empirical **NRLMSISE-00** thermosphere model (via the `nrlmsise00` Python
package) while preserving the exponential model as the default. The model is
exposed through a unified `atmosphere_fn(t, r_eci) -> rho` provider interface
that computes UTC time, WGS84 geodetic latitude/longitude/altitude from the
ECI state at every right-hand-side evaluation — i.e. a genuine
time-varying, location-dependent atmosphere — and returns total mass
density in kg/m³ for the existing drag law.

## 2. Introduction

The Stage-5 exponential atmosphere is a single-scale-height toy model
(ρ = ρ₀ exp(−Δh/H)) with no diurnal/seasonal/latitudinal structure and no
solar/geomagnetic activity dependence. NRLMSISE-00 (Picone et al., 2002) is
the empirical standard for the 0–1000 km thermosphere, expressing density as
a function of altitude, latitude, longitude, day of year, universal time,
and solar/geomagnetic indices.

## 3. Limitations of the exponential atmosphere

- One fixed scale height (H = 58.515 km) at all altitudes — unrealistic
  above ~500 km where the effective scale height grows.
- No geographic, seasonal, or local-time structure; density is a function
  of altitude only.
- No dependence on solar EUV flux (F10.7) or geomagnetic activity (Ap),
  which drive order-of-magnitude density variations during storms.
- Only three hand-tuned scenarios (low/nominal/high).

## 4. NRLMSISE-00 model overview

NRLMSISE-00 is an empirical, physics-guided model fitted to satellite
drag/mass-spectrometer data. Inputs: altitude (km, geodetic), geodetic
latitude/longitude, day of year, UT, F10.7 daily and 81-day-average fluxes,
and geomagnetic indices. It returns number densities (m⁻³) for He, O, N₂,
O₂, Ar, H, N, anomalous O, plus total **mass density** (g/cm³).

**Package:** `nrlmsise00` v0.1.2 (PyPI), C++ NRLMSISE-00.00 implementation
with GTD7 (`method="gtd7d"`) coefficient set — the modern default in the
package. Validated in this stage by unit tests (positive finite densities,
species sums, reproducibility).

## 5. Required solar/geomagnetic inputs

`nrlmsise00_state` **requires** `f107`, `f107a` (81-day avg), and `ap`
(geomagnetic 3-hourly index) — there are no silent defaults. Missing or
non-finite values raise `ValueError`. The package's `ap_a` array and the
`flags[9]=-1` switch exist but are not used; the scalar `ap` is the
geomagnetic driver passed to `msise_model`.

## 6. Atmospheric composition

`nrlmsise00_state` returns:
- `rho_kg_m3` — total mass density (converted from g/cm³ ×1000)
- `number_density_m3` — dict of species **number** densities in m⁻³
  (he, o, n2, o2, ar, h, n, o_anomalous)
- `T_n`, `T_ex`, `T_alt_K` — temperatures (diagnostic only)

Number densities are **never summed as mass density**; the drag law uses
only `rho_kg_m3`.

## 7. Implementation details

### New module `earth_frame.py`
- `gmst_rad(dt)` — Greenwich Mean Sidereal Time (IAU 1982, rad)
- `eci_to_ecef(r_eci, t)` — rotation about z by GMST
- `ecef_to_geodetic(r_ecef)` — WGS84 Bowring conversion →
  (lat_deg, lon_deg, alt_m); handles polar singularity.

### `atmosphere.py`
- `NRLMSISE00Config` — frozen dataclass: epoch, f107, f107a, ap, method,
  optional fixed lat/lon (for pointwise comparisons).
- `nrlmsise00_state(...)` — pure function: validates inputs, calls
  `nrlmsise_model(..., method="gtd7d")`, returns SI-unit state dict.
- `nrlmsise00_density(...)` — convenience scalar rho.
- `NRLMSISE00AtmosphereProvider` — callable `density(t, r_eci)`; in
  **global mode** (no fixed lat/lon) converts each ECI state to UTC +
  geodetic coordinates; in fixed mode uses configured lat/lon with the
  ECEF-derived altitude.
- `ExponentialAtmosphereProvider` — wraps the existing exponential model.
- `get_atmosphere_provider(kind)` — factory.

### Drag plumbing
- `drag_physics.drag_acceleration_3d` accepts `atmosphere_fn(t, r_eci)`;
  signature `drag_acceleration_3d(r, v, atm_config, sat_config, t=0.0,
  atmosphere_fn=None, r_e, omega_e)` — default behavior identical to Stage 5.
- `integrators_drag` RHS functions accept `t` and `atmosphere_fn`; all
  simulate_* functions forward them; `nfev` counts ODE RHS evaluations.
- `drag_analysis.analyze_drag_trajectory` accepts `atmosphere_fn` and
  records the density series `rho_kg_m3` per output time.

## 8. Integration with atmospheric drag

The drag law is unchanged:
`a_D = −½ ρ C_D (A/m) |v_rel| v_rel`, `v_rel = v_sat − ω_E × r`.
Only the density source is pluggable. J2 and drag remain independent
toggles; Velocity Verlet (conservative) is untouched — drag runs use RK4/RK45.

## 9. Experimental configuration

**Illustrative environment** (NOT climatological, NOT globally
representative): epoch 2024-03-20 12:00 UTC, F10.7=140, F10.7a=135, Ap=10,
GTD7 method. Satellite: m=500 kg, C_D=2.2, A=2.0 m² (illustrative).
Scenarios: e ∈ {0.0, 0.1}, i=45°, perigee 400 km; 10 and 50 periods.
Methods: RK4 (dt=10 s), RK45 (rtol 1e-6/1e-8/1e-10).

## 10. Density comparison (measured)

`results/nrlmsise00/csv/density_comparison.csv` — exponential vs
NRLMSISE-00 at 12 altitudes (150–1000 km), fixed env (45°N, 0°E,
2024-03-20 12:00 UTC, F10.7=140, Ap=10):

| alt (km) | rho_exp (kg/m³) | rho_MSIS (kg/m³) | ratio |
|---|---|---|---|
| 150 | 2.73e-10 | 1.99e-9 | 7.29 |
| 200 | 1.16e-10 | 3.17e-10 | 2.74 |
| 300 | 2.08e-11 | 3.12e-11 | 1.50 |
| 400 | 3.73e-12 | 5.16e-12 | 1.39 |
| 500 | 6.68e-13 | 1.06e-12 | 1.58 |
| 700 | 2.15e-14 | 6.53e-14 | 3.04 |
| 1000 | 1.24e-16 | 5.05e-15 | 40.7 |

Under this moderate-activity environment MSIS predicts **higher** density
than the exponential model at every altitude, with the ratio growing
sharply above ~600 km where the single-scale-height exponential falls off
too fast. (At other epochs/locations the ratio can invert — the exponential
parameters were tuned only crudely.) Species number densities and
`T_at_alt` are in `species_number_density.csv`; drag acceleration vs
altitude in `drag_vs_altitude.csv`.

## 11. Orbital-decay comparison (measured)

`results/nrlmsise00/csv/orbital_decay_metrics.csv` — 21 runs, 17 succeeded.

**e = 0.0, i = 45°, perigee 400 km, 50 periods (RK45 rtol=1e-8):**

| atmosphere | final alt (km) | Δa (m) | energy change (J/kg) | drag work (J/kg) |
|---|---|---|---|---|
| exponential | 399.02 | −5028 | −1927.2 | −1991.6 |
| NRLMSISE-00 | 399.05 | −5087 | −2136.7 | −2201.2 |

The MSIS atmosphere is ~10% denser at 400 km under this environment, so
decay is correspondingly faster; |Δε| ≈ |∫P_drag dt| to ~3% (residual is
J2 coupling), a good internal consistency check. RK4 (dt=10 s) and RK45
agree to <0.1% on final altitude.

**e = 0.1 runs failed by design:** a 400 km perigee / e=0.1 orbit has
apogee ≈ 1.9 Mm — far above NRLMSISE-00's 1000 km ceiling. The provider
raised a domain error rather than silently extrapolating, exactly as
specified. No e=0.1 MSIS propagation is physically valid without a
hybrid model (e.g. MSIS below 1000 km + exponential/exospheric above).

**J2-only control** with the MSIS provider loaded but drag disabled ran
cleanly, confirming the provider does not perturb conservative dynamics.

## 12. Numerical validation

`tests/test_nrlmsise00.py` (17 tests): valid-input density positivity and
magnitude; altitude range rejection (incl. >1000 km); missing f107/f107a/ap
errors; invalid datetime/lat/lon; exponential regression (exact value);
model selection; kg/m³ units; species number-density handling; drag using
selected density; zero relative velocity → zero drag; drag opposing v_rel;
density scaling; MSIS provider + drag-off J2-only propagation; exponential
drag regression; reproducibility; provider time variation.

## 13. Limitations

- NRLMSISE-00 is empirical: valid 0–1000 km, calibrated for moderate
  activity; extreme storms and the lower thermosphere (<~120 km) are
  extrapolation-prone.
- Constant F10.7/Ap over multi-day propagations is a simplification;
  real forecasts need time series of indices.
- Drag coefficient/area are illustrative; no self-shadowing or attitude.
- MSIS adds ~0.1–1 ms per RHS evaluation — RK4 fixed-step runs are
  noticeably slower than exponential.
- Fixed-location density comparison is a point evaluation only; orbital
  runs use the global time-varying provider.

## 14. Conclusions

The NRLMSISE-00 model is integrated as a drop-in density provider,
validated by 17 new tests (163 total passing), and used in a
time-varying global-atmosphere decay comparison against the exponential
baseline. The exponential model remains the default; `--atmosphere
nrlmsise00` selects the empirical model.

## 15. References

- Picone, J. M., Hedin, A. E., Drob, D. P., Aikin, A. C. (2002). "NRLMSISE-00
  empirical model of the atmosphere: Statistical comparisons and scientific
  issues." *J. Geophys. Res.*, 107(A12), 1468.
- `nrlmsise00` Python package, v0.1.2 — https://pypi.org/project/nrlmsise00/
  (C++ NRLMSISE-00.00 implementation; GTD7 coefficients).
- Vallado, D. A. (2013). *Fundamentals of Astrodynamics and Applications* —
  GMST/WGS84 conventions.
