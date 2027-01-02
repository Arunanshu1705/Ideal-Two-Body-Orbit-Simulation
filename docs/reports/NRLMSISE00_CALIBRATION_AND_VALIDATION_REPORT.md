# Stage 11 — Calibration and Independent Validation of NRLMSISE-00

**Status:** complete. **Date:** 2026-12-30.
**Scope:** fit and independently validate multiplicative density
corrections to NRLMSISE-00 using the Stage-10 Swarm observational
dataset, with strict leakage prevention, grouped uncertainty
quantification, and an optional calibrated atmosphere provider.

---

## 1. Executive summary

- The Stage-10 baseline was reproduced **exactly**: geometric-mean
  model/observed density ratios of 1.578 (Swarm-A POD), 1.593 (B),
  1.575 (C), 1.300 (A ACC).
- A **constant multiplicative correction C = 0.601**
  (ln C = −0.5093, fitted on Swarm-A POD 2017–2022 only) was selected.
  It reduces RMSLE on the temporal holdout from 0.421 → 0.249 and on the
  cross-satellite holdout from 0.428 → 0.267, and MALE from ~0.37 →
  ~0.21 — improvements whose day-block bootstrap 95 % CIs exclude zero.
- **Honest caveat:** the constant correction overcorrects the *bias* on
  holdouts — calibrated geometric-mean ratios are 0.87 (temporal),
  0.87 (cross-satellite), 0.78 (ACC). It removes most of the variance-
  dominated log error but leaves a residual ~13–22 % underprediction.
  This is reported rather than hidden; the uncalibrated model remains
  the recommended default for applications where unbiased density is
  required.
- Solar-activity and multivariable models **failed independent
  validation**: they were mostly out-of-domain on holdouts and did not
  beat the constant correction in leave-one-window-out CV. No evidence
  supported additional complexity.
- The original `NRLMSISE00AtmosphereProvider` /
  `SpaceWeatherAtmosphereProvider` are **unchanged**; calibration is an
  opt-in wrapper (`CalibratedDensityProvider`) that scales mass density
  only.

## 2. Stage-10 baseline findings (reproduced)

`results/calibration/metrics/A_baseline_reproduction.csv` recomputes the
Stage-10 per-set metrics from the same comparison CSVs:

| Set | n | geomean ratio | RMSLE | MALE |
|---|---:|---:|---:|---:|
| a_pod | 161,040 | 1.578 | 0.551 | 0.465 |
| b_pod | 161,195 | 1.593 | 0.584 | 0.484 |
| c_pod | 160,050 | 1.575 | 0.555 | 0.464 |
| a_acc | 143,523 | 1.300 | 0.409 | 0.338 |

These match `OBSERVATIONAL_DRAG_VALIDATION_REPORT.md` within rounding.

## 3. Scientific motivation

NRLMSISE-00 is an empirical climatological model; at Swarm altitudes
(~440–520 km) it systematically overpredicts the observed thermospheric
density. Before applying *any* correction we asked whether the residual
has exploitable structure (activity, altitude, latitude, local time) or
is dominated by a near-constant bias. Fitting a complex model to a
bias-dominated residual would overfit correlated in-orbit samples.

## 4. Dataset and provenance

Unchanged from Stage 10: 625,808 QC-passing comparison records from
`results/observational_validation/csv/` (8 windows × 7 days × Swarm
A/B/C POD at 30 s + Swarm-A ACC at 10 s), each carrying observed and
NRLMSISE-00 densities, geodetic position, local solar time, and daily
F10.7 / F10.7a / Ap with provenance flags. No Stage-10 data or QC rules
were modified.

## 5. Calibration partition design

`assign_partition()` (chronological, satellite-aware):

| Partition | Definition | n |
|---|---|---:|
| `train` | Swarm-A POD, 2017–2022 | 100,560 |
| `temporal_holdout` | Swarm-A POD, 2023–2025 | 60,480 |
| `cross_sat_holdout` | Swarm-B/C POD, 2023–2025 | 120,960 |
| `cross_sat_train_period` | Swarm-B/C POD, 2017–2022 | 200,285 |
| `acc_holdout` | Swarm-A ACC (all windows) | 143,523 |

All Stage-10 windows lie in 2017–2025, so the 2017 lower bound is
automatic. Membership for every record is written to
`predictions/partition_membership.csv`. **Leakage prevention is
structural:** `fit_*` functions receive only the training feature
matrix; model selection uses leave-one-window-out CV *within* the
training partition; final holdouts are touched only at evaluation time.

## 6. Residual analysis

Log residual e = ln(ρ_model/ρ_obs). On the training partition the mean
is +0.509 (geomean 1.664). Binned diagnostics
(`metrics/B_residuals_by_*.csv`, `plots/01–08`):

- **F10.7 is the dominant correlate** (Pearson r = −0.37 with e): the
  overprediction is worst at solar minimum (F10.7 < 70 → geomean ≈ 2.1)
  and shrinks toward ~1.3–1.4 at high activity — consistent with the
  Stage-10 finding.
- Altitude (r = −0.11), latitude (−0.05), LST (−0.13), Ap (−0.31),
  F10.7a (−0.27) show weaker marginal structure; longitude shows no
  usable pattern.
- Distributions by satellite and year are similar within the training
  period; the bias is not a single-satellite or single-year artefact.

## 7. Calibration models

All models predict a multiplicative factor on **mass density only**;
species densities and temperatures remain raw NRLMSISE-00. Fitting
target: ln C(features) ≈ −e_log (so e_cal = e_log + ln C ≈ 0).

- **A — constant:** ln C = −mean(e_log_train) = −0.5093 → C = 0.6009.
- **B — solar:** ln C = b0 + b1·z(F10.7) [+ b2·z(F10.7a)], ridge
  (λ = 1), features standardized on train statistics only.
- **C — multivariable:** ln C = b0 + Σ b_j·z_j over 9 standardized
  predictors (altitude, latitude, LST sin/cos harmonics ×2, F10.7,
  F10.7a, Ap), ridge λ ∈ {1, 10, 100}.

Implementation: `src/orbit_sim/calibration/msis_calibration.py`;
experiments: `src/orbit_sim/experiments/calibration_experiments.py`.

## 8. Training procedure

Each candidate was fitted on the 100,560-record training partition.
LOWO-CV (leave-one-window-out over the 5 training windows) pooled
RMSLE selected the model — **only the constant correction beat the
uncalibrated model**:

| Model | CV geomean | CV RMSLE | CV MALE |
|---|---:|---:|---:|
| uncalibrated | 1.664 | 0.616 | 0.520 |
| **constant** | **1.000** | **0.382** | **0.279** |
| solar_f107 | 1.085 | 0.413 | 0.318 |
| solar_f107+f107a | 1.458 | 0.837 | 0.605 |
| multivar λ=1/10/100 | ~1.46 | ~0.86 | ~0.66 |

The solar/multivariable fits overfit window-level variability and
degrade on unseen windows; the apparent in-sample gains (train RMSLE
0.29 vs 0.35 for constant) did not survive CV. This is exactly the
failure mode the leakage-prevention design was built to catch.

## 9. Validation results (never tuned on holdouts)

`metrics/CDEFG_partition_metrics.csv`:

| Partition | Model | n | geomean | RMSLE | MALE | OOD |
|---|---|---:|---:|---:|---:|---:|
| temporal_holdout | uncal | 60,480 | 1.445 | 0.421 | 0.373 | — |
| temporal_holdout | **constant** | 60,480 | **0.868** | **0.249** | **0.207** | 0 |
| cross_sat_holdout | uncal | 120,960 | 1.440 | 0.428 | 0.372 | — |
| cross_sat_holdout | **constant** | 120,960 | **0.865** | **0.267** | **0.220** | 0 |
| cross_sat_train_period | uncal | 200,285 | 1.679 | 0.641 | 0.535 | — |
| cross_sat_train_period | constant | 200,285 | 1.009 | 0.377 | 0.273 | 0 |
| acc_holdout | uncal | 143,523 | 1.300 | 0.409 | 0.338 | — |
| acc_holdout | constant | 143,523 | 0.781 | 0.399 | 0.318 | 0 |

All non-constant candidates were flagged out-of-domain for large
holdout fractions (e.g. 43,200/60,480 temporal; 98,635/120,960
cross-satellite for multivariable) because their training feature
ranges (F10.7a coverage, LST/latitude corners) do not cover the
holdout windows — predictions were still computed and reported, never
clipped.

**Interpretation.** The constant correction removes ~40 % of RMSLE and
~45 % of MALE on both independent holdouts, with non-overlapping
bootstrap CIs (below). However it shifts the geomean ratio below 1.0:
the training-period bias (1.66) is larger than the holdout-period bias
(1.44), so a single constant fitted on 2017–2022 overcorrects
2023–2025. Improvements in *log-error* metrics are real; improvement
in *bias* is partial and regime-dependent. Per-satellite and
per-activity breakdowns are in the metrics CSVs.

## 10. Statistical uncertainty

Day-block bootstrap (UTC-day resampling, 500 replicates, seed 42 —
never individual observations, which are correlated within orbital
passes):

- temporal_holdout geomean ratio: uncal 1.445 [1.369, 1.542];
  constant 0.868 [0.822, 0.927].
- cross_sat_holdout: uncal 1.437 [1.359, 1.536];
  constant 0.864 [0.817, 0.923].
- Paired differences (constant − uncal): ΔMALE ≈ −0.167
  [−0.256, −0.083] temporal; −0.155 [−0.237, −0.074] cross-satellite;
  ΔRMSLE ≈ −0.175 [−0.258, −0.096] temporal. All exclude zero.
- Constant-factor uncertainty: the correction factor itself is a
  deterministic function of the training mean; day-block resampling of
  *training* days was not needed for selection because LOWO-CV already
  provides window-level generalization evidence.

Limitations: day-blocks still contain intra-day orbital correlation;
windows are few (5 training windows), so CV uncertainty is dominated by
window-to-window variability, not sampling noise.

## 11. Model selection justification

Constant selected because it was the only candidate improving pooled
LOWO-CV RMSLE, and it generalized to *both* holdout types (temporal and
cross-satellite) and to the independent ACC product. Solar/multivariable
models added parameters without CV support and were mostly
out-of-domain at prediction time — rejected per the "no complexity
without demonstrated independent improvement" rule.

## 12. Calibration artifact

`results/calibration/artifacts/*.json` — transparent JSON containing
model type, coefficients, feature names, standardization statistics,
per-feature training domain bounds, training metadata (dates,
satellites, n_obs, QC config, source CSV ids), metrics, version
(`msis-cal-1.0`) and creation timestamp. `CalibrationModel.from_json`
validates type, required standardization stats, and numeric fields;
malformed artifacts raise `ValueError`. All six fitted candidates are
persisted, not just the winner.

## 13. Integration into atmospheric propagation

`CalibratedDensityProvider` wraps any provider exposing
`density(t_s, r_vec)`, `utc_at`, `env_at`/`config`, and
`geodetic_point` (i.e. `SpaceWeatherAtmosphereProvider`). It returns
C·ρ_mass, records `rho_raw_kg_m3` plus calibration diagnostics
(factor, version, in-domain flag, out-of-domain feature count) in
`state_out`, and falls back to the raw density if the correction would
produce a non-finite or non-positive value. It is opt-in: nothing
changes unless a user wraps the provider explicitly. Compatible with
`drag_physics`/`reentry_integrator` through the existing
`atmosphere_fn(t, r)` interface. CLI: `python main.py --calibration`
(`[--skip-orbital]`).

## 14. Orbital decay and lifetime experiments

Experiment J propagated a 400 km, 45° circular orbit (project reference
satellite: 500 kg, Cd = 2.2, A = 2 m² — a density-sensitivity test, **not**
a Swarm spacecraft simulation) with identical integrator (RK45,
rtol = 1e-8), J2, drag, and 100 km re-entry threshold:

| Epoch | Atmosphere | Result | t_event [days] |
|---|---|---|---:|
| 2019-07 quiet | exponential nominal | reentry | 386.2 |
| 2019-07 quiet | NRLMSISE-00 uncalibrated | reentry | 1019.2 |
| 2019-07 quiet | NRLMSISE-00 calibrated (C) | no event within T_max (1096 d) | — |
| 2024-05 storm | exponential nominal | reentry | 386.2 |
| 2024-05 storm | NRLMSISE-00 uncalibrated | reentry | 183.2 |
| 2024-05 storm | NRLMSISE-00 calibrated (C) | reentry | 311.2 |

(Uncalibrated MSIS rows were computed by the same code path after a
lambda-binding bug in the first run was fixed; all rows are in
`J_orbital_lifetimes.csv`. Each MSIS propagation costs ~1–5.5M RHS
evaluations.)

**Interpretation, stated conservatively:** the calibrated model
consistently predicts a *longer* lifetime than uncalibrated NRLMSISE-00
(density ×0.6), and the ordering is physically consistent — the
uncalibrated model's density overprediction shortens predicted decay.
During the storm epoch the effect is dramatic (183 → 311 days, a 70 %
change); during the quiet epoch even the uncalibrated MSIS density is
low enough that decay takes ~2.8 years, and calibration pushes it
beyond the 3-year window. The exponential baseline is not
activity-dependent, so its identical 386-day result in both epochs is
expected, not a coincidence. These runs show the *sensitivity* of
lifetime predictions to the density model — they are **not** trajectory
validation: the Swarm dataset lacks the attitude, ballistic
coefficient, and acceleration data needed to validate decay rates
directly.

## 15. Physical interpretation

The dominant residual is a near-constant multiplicative bias that is
largest at low solar activity — consistent with known NRLMSISE-00
behaviour at Swarm altitudes (the model's thermospheric density at
~480 km is climatological and does not capture the full solar-cycle
amplitude of the observed density). The failure of F10.7-dependent
corrections in CV suggests the residual's activity dependence is not a
simple linear-in-F10.7 log shift; a physically motivated correction
would likely need species/temperature-level changes, which are out of
scope and would violate the "mass density only" constraint.

## 16. Limitations

- Constant correction leaves a residual underprediction on holdouts
  (geomean 0.87/0.78); it is a *variance* improvement more than a
  *bias* fix outside the training period.
- Training bias (1.66) ≠ holdout bias (1.44): the correction is
  period-dependent; applying it to solar-maximum epochs may
overcorrect.
- Only 5 training windows; window-level CV is the limiting factor for
  model complexity.
- ACC holdout shows weaker improvement (RMSLE 0.409→0.399) — the ACC
  product samples different altitude/attitude regimes and has its own
  systematic offsets.
- Orbital-decay comparison is a sensitivity experiment only; no
  independent trajectory truth exists.
- Domain bounds cover the Swarm altitude band (~430–525 km); use outside
  that band is flagged `in_domain=False`.

## 17. Future work

- Time-dependent or activity-regime-stratified corrections fitted on a
  larger training set (requires more observational windows, ideally
  spanning a full solar cycle).
- Species-resolved calibration (N2, O, He) rather than mass-density
  scaling, if validation data support it.
- Dedicated drag-acceleration validation stage using POD/ACC
  accelerometer products with reconstructed ballistic coefficients.
- Re-fit including 2026 data as it accrues; revisit whether a
  two-parameter (bias + activity slope) model beats constant once the
  training set spans more of the solar cycle.

## 18. Reproduction

```powershell
python -m orbit_sim.experiments.calibration_experiments            # A–J (~45 min; J is slow)
python -m orbit_sim.experiments.calibration_experiments --skip-orbital
python -m orbit_sim.visualization.calibration_visualization        # 18 plots
python main.py --calibration                                       # same, via CLI
python -m pytest tests/test_msis_calibration.py -q                 # 21 tests
python -m pytest tests -q                                          # 270 tests
```

Outputs: `results/calibration/{artifacts,metrics,predictions,
bootstrap,metadata,plots}/` plus `metadata/stage11_summary.json`.
Stage-10 results are untouched.
