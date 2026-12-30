# Stage 10 — Satellite Observational Validation of Atmospheric Drag and NRLMSISE-00

## 1. Motivation

Stages 5–9 built and validated an NRLMSISE-00 atmospheric-density
provider driven by extended space-weather indices, but every check so
far was *internal* (self-consistency, convergence, energy budgets).
Stage 10 validates the density prediction against **independent
satellite-derived observations**: the ESA Swarm GPS precise-orbit-
determination thermospheric density products (DNSxPOD_2 primary,
DNSxACC_2 secondary).

This is an **uncalibrated baseline**.  No atmospheric parameter, solar-
flux scaling, drag coefficient or satellite area was tuned at any point.

## 2. Observational datasets

### Primary: SW_OPER_DNSxPOD_2_ (Swarm-A/B/C)

- Product family `SW_DNSxPOD_2_`, DOI 10.57780/esa-ef59315.
- Density derived from aerodynamic accelerations estimated by GPS
  precise orbit determination — an **inferred** density product, not a
  direct neutral-density measurement.
- Variables (verified against the product catalogue *and* the HAPI
  `info` metadata): `Timestamp` (UTC), `Latitude_GD`, `Longitude_GD`,
  `Height_GD` (GRS80 geodetic, m), `local_solar_time` (h), `density`
  (kg/m³, instantaneous), `density_orbitmean` (kg/m³, per-orbit mean),
  `validity_flag` (0 nominal / 1 anomalous).  Cadence 30 s.
- Coverage per HAPI `info`: 2014-01-01 → 2026-09-30.
- Documented uncertainty: ~30 % of variance attributable to models;
  errors grow under weak aerodynamic signal — orbit-mean density is the
  recommended fallback there.  This is a *variance* statement, not a
  per-sample σ; it is not used as such anywhere in this stage.

### Secondary: SW_OPER_DNSxACC_2_ (Swarm-A)

- Accelerometer-derived density; 10 s cadence; **no** validity flag and
  **no** orbit-mean variable.  HAPI serves data only for ~2024-01
  onward despite the advertised 2014 start (verified empirically —
  2018–2023 queries return empty payloads; documented limitation).
- Contains CDF/HAPI fill sentinels (`9.99e32`) and non-positive values;
  these are mapped to NaN and counted by QC, never silently kept.

### Acquisition method

The canonical CDF files are distributed via swarm-diss.eo.esa.int,
which requires an ESA Earth Online account (registration-gated).
The **same products** are exposed through the official unauthenticated
VirES-for-Swarm HAPI endpoint (`https://vires.services/hapi`, linked
from the product catalogue as the "HAPI" web service).  All data in
this stage come from HAPI; every raw CSV payload is preserved with
SHA-256 checksums, retrieval timestamps and source URLs in
`results/observational_validation/data/raw/fetch_manifest.json`
(28 payloads, all checksum-verified offline).

**CDF-format limitation:** CDF-level byte inspection was not possible
without an ESA account.  Variable names, units, types and coverage were
verified against (a) the official product-catalogue variable table and
(b) the HAPI `info` JSON (`x_type`, units, cadence, coverage).  The
HAPI `format=csv` output is headerless; the parser maps columns
positionally in the requested parameter order and also accepts a
headered variant.  `cdflib` was installed but is unused — no CDF files
were obtained.

### Sampling strategy

Eight 7-day windows × three satellites for POD (161 280 obs each),
three windows for ACC Swarm-A (181 440 obs), chosen to span:

| Window | Period | Conditions |
|---|---|---|
| w01 | 2017-09-08→15 | Sep 2017 storm, high Ap |
| w02 | 2019-07-15→22 | deep solar minimum, quiet |
| w03 | 2020-06-15→22 | solar minimum, solstice |
| w04 | 2021-11-04→11 | moderate, rising cycle 25 |
| w05 | 2022-12-20→27 | elevated F10.7 (~150) |
| w06 | 2024-05-07→14 | May 2024 "Gannon" storm |
| w07 | 2024-08-15→22 | solar maximum, F10.7 ~ 250 |
| w08 | 2025-06-15→22 | high Ap, recent epoch |
| w09 (ACC only) | 2024-01-15→22 | moderate, fills ACC gap |

All windows lie inside Stage 9 environmental coverage
(2010-01-01 → 2026-12-28); no environmental extrapolation is used.
ACC window w02 (2019-07) returned an empty payload and is preserved as
such — a genuine product gap, not a fetch error.

## 3. Methodology

1. **Environment matching** — for every observation timestamp,
   `SpaceWeatherSeries.values_at(utc)` on the Stage 9 *sim* CSV
   (imputation-flagged working series) returns f107 (previous-day
   convention), f107a, daily Ap and the 7-element Ap history, plus the
   per-day provenance (`data_status`, `f107_status`, `quality_flags`).
   Lookups outside coverage or at NaN values mark the observation
   `env_unavailable` — never extrapolated.
2. **Model evaluation** — `nrlmsise00_state` at the observation's own
   GRS80 geodetic lat/lon/alt and UTC epoch, method `gtd7d`, MSIS flags
   `[0]+[1]*23` with switch 9 = −1 (Ap-history mode) — identical
   configuration to `SpaceWeatherAtmosphereProvider`.  ~665 280 model
   evaluations.
3. **QC** — documented filters (validity flag, finite positive
   density, altitude 100–1000 km, lat/lon range, unique timestamps,
   env availability).  Strict mode additionally requires definitive
   geomagnetic status, definitive/unknown flux status and no
   `f107a_uses_imputed`/`f107a_unavailable` flags.
4. **Metrics** — MBE, MAE, RMSE, MAPE, median |rel|, mean/median/std of
   log error, geometric-mean density ratio; non-positive densities are
   counted (`n_nonpositive`) and excluded from relative/log metrics
   with explicit counts per metric.

## 4. Results — uncalibrated baseline

### Headline (Swarm-A POD, relaxed QC, n = 161 040)

| Metric | Value |
|---|---|
| MBE | +3.46e-13 kg/m³ |
| MAE | 3.61e-13 kg/m³ |
| RMSE | 5.27e-13 kg/m³ |
| MAPE | 69.1 % |
| median \|rel err\| | 51.9 % |
| mean log err | +0.456 |
| **median log err** | **+0.418** |
| std log err | 0.309 |
| **geometric-mean ratio** | **1.578** |

**NRLMSISE-00 overpredicts Swarm-A density by a factor ~1.58 (geometric
mean) at 430–520 km across 2017–2025.**  Swarm-B and C show the same
behaviour (geomean ratios 1.59 / 1.58, median log ≈ +0.42).

### Orbit-mean comparison (Experiment B)

Grouping observations into Keplerian-period bins and averaging the
model over the same arcs: geomean ratio **1.549** (n = 863 orbit bins)
— the bias is not an artefact of sub-orbit fluctuations.

### Stratified findings (Swarm-A POD)

- **Altitude**: bias present at all sampled altitudes; geomean ratio
  1.64 (400–450 km), 1.54 (450–500 km), 1.78 (500–600 km, n = 1 195 —
  small sample, Swarm-B high-altitude passes only).
- **Solar activity**: the bias is strongly activity-dependent —
  F10.7 < 70 (deep minimum): geomean **2.08** (median log +0.70);
  70–100: 1.47; 100–150: 1.44; 150–250: 1.49.  NRLMSISE-00 roughly
  doubles the observed density at solar minimum — a known empirical-
  model behaviour at high altitude / low activity.
- **Geomagnetic activity**: quiet (Ap 0–10) geomean 1.67; Ap 10–30
  1.44; Ap 30–100 1.40; Ap 100–400 1.42 (n = 8 640).  Storm-time
  performance is *better* than quiet-time, consistent with the model's
  stronger response to Ap than the observations show.
- **Latitude**: mild equatorward enhancement of bias — geomean 1.65
  (|lat|<30°) vs 1.51–1.58 at higher latitudes.
- **Local solar time**: weak diurnal structure; geomean 1.44–1.49 for
  06–18 LT vs ~1.6 near midnight/dawn sectors (noon-ish minimum).

### POD vs ACC (Experiment F)

On the 14 overlapping days, ACC-vs-POD *observed* daily-mean densities
agree to geomean ratio **1.017** — the two products are consistent with
each other.  ACC-vs-model metrics differ from POD mainly because the
ACC windows are a different, smaller epoch sample (2024-01/05/08 only);
ACC relaxed geomean ratio 1.30 vs POD 1.58 is a *sampling* difference,
not a product discrepancy.  ACC QC excluded 37 917 non-positive/fill
samples (20.9 %) — kept and counted, not silently dropped.

### Quality-filter sensitivity (Experiment H)

Strict definitive-input subset (140 880 obs) vs relaxed (161 040):
geomean ratio 1.61 vs 1.58 — conclusions are insensitive to the
imputed/non-definitive days; the excluded 12.5 % are concentrated in
the most recent window (nowcast/imputed tail).

### Environmental provenance (Experiment I) and canonical check

The strict subset excludes observations whose f107a window contains
imputed days or whose geomagnetic status is nowcast.  As an independent
check, re-running against the strict canonical CSV (NaN f107a preserved)
leaves 141 120/161 280 obs with valid environment per satellite —
exactly the obs that strict QC keeps, confirming the two provenance
channels agree.

## 5. Orbital drag validation — limitation

The DNS products provide **density only**: no along-track velocity, no
attitude history, no aerodynamic coefficients, and no measured drag
acceleration.  A defensible acceleration comparison would require
Swarm bus mass (~470 kg class), effective area, Cd and gas-surface
interaction assumptions that are not contained in the product and would
have to be taken from external documentation — manufacturing inputs the
spec forbids fabricating.  Density agreement therefore does **not**
validate the propagation/drag chain; that remains an open item for a
dedicated stage with accelerometer-orbit products (e.g. ACCxPOD
accelerations) and published spacecraft parameters.

## 6. Limitations

- Inferred density, not a direct measurement; product documents ~30 %
  model-variance contribution and weak-signal degradation.
- HAPI access instead of raw CDF (account-gated); variable metadata
  cross-verified via catalogue + HAPI info.
- ACC HAPI coverage effectively starts ~2024 despite advertised 2014.
- POD instantaneous density is noisy at 30 s; orbit-mean is the more
  robust product quantity and was analysed separately.
- Altitude coverage is limited to each satellite's actual band
  (~430–520 km); no validation below ~430 km or above ~520 km.
- ~660 k model evaluations; correlated samples within an orbit mean
  effective sample sizes are smaller than n.
- No calibration performed — the ~1.5× high bias is the honest
  uncalibrated baseline and motivates (but does not justify here) a
  separate calibration stage with held-out data.

## 7. Reproduction

```powershell
pip install cdflib            # optional; only needed for CDF files
python scripts/fetch_swarm_observations.py          # network (HAPI)
python scripts/prepare_observational_validation.py  # offline
python -m orbit_sim.experiments.observational_validation_experiments --canonical-check
python -m orbit_sim.visualization.observational_validation_visualization
python scripts/validate_observational_validation.py
python -m pytest -q           # full regression suite
```

Offline reruns need only `data/raw/` payloads + Stage 9 CSVs.

## 8. Files

- `src/orbit_sim/observations/swarm.py` — HAPI client, payload parser,
  observation container, checksums.
- `src/orbit_sim/observations/density_validation.py` — env matching,
  model evaluation, metrics, QC, stratification, orbit-mean.
- `src/orbit_sim/experiments/observational_validation_experiments.py`
  — experiments A–I.
- `src/orbit_sim/visualization/observational_validation_visualization.py`
  — 15 figures.
- `scripts/fetch_swarm_observations.py`,
  `scripts/prepare_observational_validation.py`,
  `scripts/validate_observational_validation.py`.
- `tests/test_observational_validation.py` — 16 tests.
- `results/observational_validation/` — raw payloads + manifest,
  processed CSVs/npz cache, comparison CSVs, metrics, plots, reports.

## 9. Recommended next stage

A dedicated **calibration stage**: fit a small number of physically
interpretable corrections (e.g. F10.7 scaling or a solar-minimum bias
term) on a calibration subset (e.g. Swarm-A 2017–2022) and validate on
held-out Swarm-B/C and 2023–2025 epochs, with explicit bounds and
uncertainty reporting — never calibrating and scoring on the same
observations.
