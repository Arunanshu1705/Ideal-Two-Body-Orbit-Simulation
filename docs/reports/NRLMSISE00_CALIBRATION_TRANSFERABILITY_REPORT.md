# Stage 12 — Calibration Transferability Analysis

**Status:** complete. **Date:** 2027-01-02.
**Question:** does the Stage-11 constant correction C = 0.601
generalize to independent observational periods, or is it
period-specific?

---

## 1. Executive summary

- **New independent data acquired:** six additional 7-day Swarm POD
  windows (2014-12, 2015-09, 2016-03, 2025-09, 2026-03, 2026-08) on all
  three satellites plus one Swarm-C ACC window — **410,691 new
  observations never used in any Stage-11 fitting or selection**.
- **The NRLMSISE-00 bias is strongly time-dependent.** Window-specific
  corrections C_j = exp(−mean e) range from **0.43** (2020 quiet
  minimum) to **1.03** (2016-03, where the model slightly
  *underpredicts*). Day-block bootstrap CIs are narrow and largely
  non-overlapping — the variation is real, not sampling noise.
- **The Stage-11 correction does NOT broadly transfer.** Applied to the
  six new windows it *degrades* RMSLE on four of them (2014-12:
  0.124→0.497; 2016-03: 0.175→0.565; 2026-03: 0.223→0.447;
  2026-08: 0.226→0.406) and helps only where the uncalibrated bias
  happens to be large (2015-09, 2025-09).
- **Cross-satellite transfer is excellent** — but satellites share the
  same time windows, so this demonstrates instrument independence, not
  temporal independence.
- **Classification: period-specific** (with a conditional structure:
  useful only where the uncalibrated bias is large, which cannot be
  identified a priori). **NRLMSISE-00 uncalibrated remains the
  recommended default.**

## 2. Stage-11 findings (recap)

C = 0.601 fitted on Swarm-A POD 2017–2022 improved holdout RMSLE
(0.421→0.249 temporal; 0.428→0.267 cross-satellite) but left a
residual underprediction (geomean ≈ 0.87) and was already suspected to
be period-dependent because the training bias (1.66) exceeded the
holdout bias (1.44).

## 3. Research questions

Is the bias stable across time? Does it track solar/geomagnetic
activity, altitude, or satellite? Does a correction estimated in one
period survive in an independent period?

## 4. Datasets

### 4.1 Existing (Stage 10/11, reused unchanged)

625,808 QC-passing comparison records, 8 windows (w01–w08,
2017-09 → 2025-06), Swarm A/B/C POD + Swarm-A ACC. All previously used
for Stage-11 fitting/selection — treated here as the "known" period.

### 4.2 New independent observations (Stage 12)

Six new 7-day windows from the same official VirES-for-Swarm HAPI
service (`SW_OPER_DNSxPOD_2_`, `SW_OPER_DNSA/CACC_2_`), chosen to lie
outside every Stage-10 window and to sample different mission and
solar-cycle phases:

| Window | Period | Role |
|---|---|---|
| t01_early_2014dec | 2014-12-15→22 | early mission, high activity |
| t02_high_2015sep | 2015-09-15→22 | declining cycle 24 |
| t03_low_2016mar | 2016-03-15→22 | low activity |
| t04_recent_2025sep | 2025-09-15→22 | post-Stage-10 (POD×3 + ACC-C) |
| t05_recent_2026mar | 2026-03-15→22 | recent, rising |
| t06_recent_2026aug | 2026-08-15→22 | latest POD coverage |

**410,691 accepted observations** (360,640 POD + 50,051 ACC-C; ACC-A
returned 0 rows — the documented HAPI ACC coverage gap). Raw payloads,
SHA-256 checksums, retrieval metadata: all 20 files verified
(0 bad). See `results/calibration_transferability/data/raw/`.

### 4.3 Other missions — investigated, not integrated

CHAMP/GRACE/GOCE accelerometer-density products exist but require
different archives (GFZ/NASA), mission-specific density inversions,
spacecraft ballistic parameters, and QC documentation that could not
be established to the required standard within this stage. Per the
spec, no incompatible product was combined; the honest statement is
that **independent-mission validation was not performed**, and the new
Swarm windows provide the genuinely independent periods instead.

## 5. Window-specific correction factors

C_j = exp(−mean e_j) per window (POD, all satellites; min 5 days /
1000 obs enforced; day-block bootstrap 95 % CI, 500 replicates):

| Window | Period | C_j [95 % CI] | geomean | RMSLE |
|---|---|---:|---:|---:|
| t01 2014-12 | new | 0.974 [0.934, 1.015] | 1.03 | 0.124 |
| t02 2015-09 | new | 0.673 [0.648, 0.698] | 1.49 | 0.443 |
| t03 2016-03 | new | 1.029 [1.000, 1.059] | 0.97 | 0.175 |
| w01 2017-09 | old | 0.671 [0.615, 0.729] | 1.49 | 0.477 |
| w02 2019-07 | old | 0.520 [0.493, 0.546] | 1.93 | 0.721 |
| w03 2020-06 | old | 0.427 [0.413, 0.442] | 2.34 | 0.960 |
| w04 2021-11 | old | 0.771 [0.683, 0.885] | 1.29 | 0.363 |
| w05 2022-12 | old | 0.658 [0.616, 0.713] | 1.52 | 0.453 |
| w06 2024-05 | old | 0.593 [0.535, 0.658] | 1.68 | 0.574 |
| w07 2024-08 | old | 0.746 [0.704, 0.801] | 1.34 | 0.326 |
| w08 2025-06 | old | 0.751 [0.720, 0.776] | 1.33 | 0.329 |
| t04 2025-09 | new | 0.725 [0.680, 0.770] | 1.38 | 0.359 |
| t05 2026-03 | new | 0.895 [0.834, 0.999] | 1.11 | 0.223 |
| t06 2026-08 | new | 0.868 [0.824, 0.911] | 1.15 | 0.226 |

The bias peaks at the 2019–2021 solar minimum (C ≈ 0.43–0.52) and is
near zero or negative in 2014-12, 2016-03 and both 2026 windows.
C11 = 0.601 lies inside the bootstrap CI of only ~4 of 14 windows.

## 6. Dependence analysis

Binned over all 1,036,499 records (`metrics/B_dependence_bins.csv`):

- **F10.7:** strongly non-monotonic — C = 0.50 at F10.7 60–80,
  0.87 at 80–100, 0.72–0.82 elsewhere. The activity dependence is
  confounded with period (the lowest-F10.7 bins are dominated by the
  2019–2021 minimum and the 2026 windows).
- **Ap:** mild (C 0.62–0.80; highest bias at Ap < 5).
- **Altitude:** weak (C 0.67–0.86 across 400–560 km).
- **Satellite:** negligible (C 0.716/0.722/0.734 for A/C/B).
- **Product:** POD C = 0.718 vs ACC C = 0.761 — a real ~6 % product
  offset.
- **Window-level correlations** of C_j with mean drivers are weak
  (F10.7 r = +0.20, F10.7a +0.22, Ap −0.13, alt −0.13; n ≈ 14) —
  **no single environmental variable explains the temporal variation**;
  this is an association, not a causal claim.

## 7. Transferability experiments

- **Expanding-window (rolling):** C from all strictly-earlier windows
  improves RMSLE on most stage-10 windows (+20–59 %) but *degrades* the
  recent low-bias windows (t03 −70 %, t05 −45 %, t06 −19 %) — even an
  adaptive correction fails when the bias regime changes.
- **LOWO within stage-10:** C_lowo ≈ 0.61–0.67, stable; improves every
  stage-10 window's RMSLE. But all those windows share the
  training-selected period — stability there does not imply
  transferability.
- **Cross-satellite:** C trained on any one satellite (0.716–0.719)
  matches the eval satellite's oracle C (0.716–0.719) and achieves
  oracle-level RMSLE on every ordered pair. Satellite identity is not a
  confound; **time is**.
- **POD vs ACC:** on day×10 km matched subsets, POD geomean 1.466 vs
  ACC 1.314 — the products carry different bias levels, explaining
  part of Stage-11's weaker ACC improvement.

## 8. Independent transfer test (the decisive experiment)

Applying C11 = 0.601 to every window (`metrics/G_independent_transfer.csv`):

| Window | uncal RMSLE | C11 RMSLE | Δ |
|---|---:|---:|---:|
| t01 2014-12 | 0.124 | 0.497 | **−300 %** |
| t02 2015-09 | 0.443 | 0.226 | +49 % |
| t03 2016-03 | 0.175 | 0.565 | **−224 %** |
| t04 2025-09 | 0.359 | 0.246 | +31 % |
| t05 2026-03 | 0.223 | 0.447 | **−100 %** |
| t06 2026-08 | 0.226 | 0.406 | **−79 %** |

On genuinely independent periods the correction is a net *harm* in 4 of
6 windows — it is only useful where the uncalibrated model already has
a large positive bias.

## 9. Transferability classification

**Period-specific.** Evidence:

1. Window corrections vary by a factor ~2.4 (0.43–1.03) with tight,
   mostly non-overlapping bootstrap CIs.
2. The Stage-11 constant degrades independent-window RMSLE by up to
   3× where the bias is small.
3. No measured covariate (activity, altitude, satellite, product)
   predicts the temporal variation well enough to define a safe
   deployment domain a priori.
4. Cross-satellite transfer is perfect — confirming the residual is a
   *model/climatology* property varying in time, not a spacecraft or
   instrument artefact.

A "conditionally transferable" reading is defensible only if one
accepts "apply when F10.7 is very low" as the domain — but the 2026
windows show low activity does *not* guarantee large bias, so the
condition is not identifiable from the covariates measured here.

## 10. Statistical uncertainty

- Day-block bootstrap (UTC-day resampling, 500 replicates, seed 42);
  never individual observations.
- Window C_j CIs are narrow (±0.02–0.09) — window differences are
  highly significant *as window means*; the caveat is that only ~14
  independent windows exist, so statements about the *distribution* of
  C over time rest on few groups.
- All comparisons use identical observation subsets per window;
  missing-data treatment identical to Stage 10/11 (relaxed QC).

## 11. Scientific interpretation

NRLMSISE-00's thermospheric density at Swarm altitudes carries a
slowly-varying multiplicative bias that was largest during the
2019–2021 solar minimum and smallest in 2014–2016 and 2026. This is
consistent with the model's climatological construction: its solar
flux dependence (F10.7/F10.7a) cannot fully capture the observed
density response across cycle phases, and geophysical drivers beyond
the daily indices (e.g. lower-thermosphere composition, tidal
amplitudes) vary secularly. A constant correction fitted on one epoch
cannot represent this — which is precisely what the independent
windows demonstrate.

## 12. Limitations

- Only ~14 independent 7-day windows; temporal coverage is sparse
  (no continuous record), so C(t) between windows is unknown.
- New windows reuse the same instruments/products — independence is
  *temporal*, not instrumental; no second mission was integrated.
- POD product version is constant (_2_), but processing baselines may
  drift; cannot fully exclude product-side secular changes.
- ACC coverage of new periods is limited to Swarm-C 2025-09.
- Window C_j pools three satellites; per-satellite C within a window
  is in `A_window_corrections.csv` (sat_* rows) and shows the same
  pattern.

## 13. Recommendations

1. **Keep uncalibrated NRLMSISE-00 as the default** — confirmed.
2. Do not deploy `CalibratedDensityProvider` with C = 0.601 outside
   the 2017–2025 training regime; if used at all, restrict to the
   documented domain and report `in_domain` diagnostics.
3. Any future calibration should be **time-aware** (e.g. activity- or
   epoch-dependent) and must be validated on windows from *both* sides
   of the training period — Stage 12 shows one-sided holdouts are
   insufficient.
4. Acquire a second independent mission (CHAMP/GRACE/GOCE or a future
   accelerometer constellation) to separate instrument drift from
   geophysical drift.
5. Densify temporal coverage: monthly rather than episodic windows
   would allow fitting C(t) rather than testing its stability.

## 14. Reproduction

```powershell
python scripts/fetch_transferability_observations.py
python scripts/prepare_transferability_observations.py   # ~10 min
python -m orbit_sim.experiments.calibration_transferability
python -m orbit_sim.visualization.calibration_transferability_visualization
python main.py --transferability
python -m pytest tests/test_calibration_transferability.py -q
python -m pytest tests -q
```

Outputs: `results/calibration_transferability/{data,csv,metrics,
bootstrap,metadata,plots}/`. Stage-10/11 results untouched.
