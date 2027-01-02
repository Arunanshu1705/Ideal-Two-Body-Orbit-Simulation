# Thermosphere Temporal Residual Attribution Report (Stage 13)

**Status:** complete
**Dataset:** 1,036,499 QC-passing NRLMSISE-00 density comparisons —
842,925 POD (Swarm A/B/C, `SW_OPER_DNSxPOD_2_`) + 193,574 ACC
(Swarm-C, `SW_OPER_DNSxACC_2_`), spanning 14 named 7-day windows
(2014-12 … 2026-08) plus one ACC-only window (2024-01-15…21,
labelled `outside` in the Stage-10/11 partitioning).
**Residual:** `e_log = ln(rho_NRLMSISE-00 / rho_observed)` — the
*uncalibrated* model is the primary reference throughout; the Stage-11
C = 0.601 factor is retained only as a historical artifact and was not
used.

---

## 1. Executive summary

The NRLMSISE-00 residual is **strongly time-dependent**: window-level
geometric-mean density ratios range from **0.97 to 2.34** (correction
factors C_j = 0.43–1.03) across 2014–2026. The dominant structure is a
**solar-activity-level dependence**: the bias is worst at low F10.7 /
solar minimum (geomean ≈ 2.0 at F10.7 = 60–80 sfu; ≈ 1.8 in the
2019–2021 minimum) and smallest near solar maximum (≈ 1.24). Lagged
geomagnetic history adds little independent information and is heavily
confounded with the solar cycle (quiet Ap ⟺ solar minimum).

Crucially, **the temporal pattern is not unique to NRLMSISE-00**:
JB2008 evaluated on 84,293 identical (time, position) POD records
reproduces the same epoch structure — worst at 2019–2021 solar minimum
(geomean 1.55 vs NRLMSISE 2.34), near-unity elsewhere — with per-window
residual correlations of 0.37–0.81. This indicates a substantial shared
component (environmental drivers, observational systematics, or
sampling) rather than purely model-specific error.

Within-window covariates (altitude, latitude, LST, season, longitude)
modulate the residual by ~±20–40% but **do not explain the window-level
temporal variation**: matched-condition cells (alt×lat×LST×F10.7)
spanning ≥3 windows retain a median window-to-window spread of 0.41 in
mean log-residual, and every incremental statistical model *degraded*
out-of-window RMSLE relative to an intercept-only baseline under
leave-one-window-out validation. **No measured covariate set predicts
the temporal residual offset.**

## 2. Research questions

Can the observed temporal variation in NRLMSISE-00 residuals be
attributed to (1) solar-cycle variability, (2) geomagnetic activity or
history, (3) environmental-history effects, (4) latitude/LST/seasonal
sampling, (5) observational systematics, or (6) model limitations —
and which explanations are supported without assuming model error or
inferring causation from correlation?

## 3. Previous findings (Stages 10–12)

- Stage 10: NRLMSISE-00 systematically overpredicted Swarm densities.
- Stage 11: constant C = 0.601 improved POD-holdout RMSLE but caused
  underprediction; retained as artifact only.
- Stage 12: window corrections 0.43–1.03 on 6 new windows; C11 failed
  transfer (degraded 4/6 windows); cross-satellite transfer ~perfect;
  no window covariate explained variation (r ≤ 0.22); POD-vs-ACC
  matched-subset bias differed ~15%. Classification: period-specific.

## 4. Data and provenance

All records come from the Stage-10/11 + Stage-12 observational
pipelines; raw payloads are SHA-256-verified in
`results/observational_validation/raw` and
`results/calibration_transferability/raw`. Product versions are
constant (`_2_`) across all windows; cadence POD 30 s / ACC 10 s.
Environmental inputs are the Stage-9 extended space-weather series
(F10.7 observed, F10.7a, daily Ap, 3-hourly Ap history) — no inputs
were invented. JB2008 uses its own official SET index files
(SOLFSMY.TXT: F10.7/S10.7/M10.7/Y10.7 + 81-day averages; DTCFILE.TXT:
Dst-derived dTc) — a **different driver set**, disclosed as a
non-perfectly-controlled comparison.

## 5. Residual definition

`e_log = ln(rho_NRLMSISE-00/rho_obs)`, computed on identical valid
observation subsets for every comparison. Metrics per group: mean,
median, RMSLE, MALE, geomean/median density ratio, percentiles,
n, independent days, orbital-pass proxies, satellite/product
composition, altitude coverage. Independence is at the *day* level;
within-day orbital-pass correlations are acknowledged but not fully
modelled.

## 6. Temporal variability (Experiment A)

Window-level POD geomean ratios (all satellites pooled):

| window | period | geomean | C_j |
|---|---|---|---|
| t03_low_2016mar | old | 0.97 | 1.03 |
| t01_early_2014dec | old | 1.03 | 0.97 |
| w02_quiet_2019jul | old | 1.93 | 0.52 |
| w03_quiet_2020jun | old | 2.34 | 0.43 |
| w04_rising_2021nov | old | 1.29 | 0.77 |
| w01_storm_2017sep | old | 1.49 | 0.67 |
| t02_high_2015sep | old | 1.49 | 0.67 |
| w05_elev_2022dec | old | 1.52 | 0.66 |
| w08_highap_2025jun | old | 1.33 | 0.75 |
| t04_recent_2025sep | new | 1.38 | 0.72 |
| t05_recent_2026mar | new | 1.11 | 0.90 |
| t06_recent_2026aug | new | 1.15 | 0.87 |
| w06_storm_2024may | old | 1.68 | 0.60 |
| w07_solarmax_2024aug | old | 1.34 | 0.75 |

The variation is **episodic, not gradual**: it peaks in the 2019–2021
solar-minimum windows and is modest elsewhere. Monthly/yearly
aggregates are dominated by which windows exist in each epoch —
coverage is too sparse for interpolation, and no curve is drawn
across gaps. The `outside` ACC window (2024-01) behaves like other
2024 windows (geomean ≈ 1.3).

## 7. Solar-cycle analysis (Experiment B)

- **F10.7 bins (POD):** geomean 1.99 at 60–80 sfu → 1.15 at 80–100 →
  ~1.2–1.4 above 100 sfu. **Strong level dependence, worst at low
  activity.**
- **F10.7a:** same pattern (2.13 at 60–80).
- **F10.7 − F10.7a:** weak monotonic trend; the recent-minus-81-day
  difference does not explain the epoch pattern.
- **Approximate cycle phase** (documented, coarse): minimum ≈ 1.80,
  rising25 ≈ 1.50, max24/max25 ≈ 1.24, declining24 ≈ 1.21.
- **Hysteresis check:** at matched F10.7 = 80–120, declining/minimum
  epochs (1.19) vs rising/max (1.13) differ by only ~0.06 — a small
  phase effect at most; at 120–180 the difference reverses sign.
  **Solar-activity *level* dominates; cycle *phase* adds little.**

## 8. Geomagnetic-history analysis (Experiment C)

Trailing Ap means were computed from the 3-hourly Ap record ending at
the observation's containing interval (inclusive; verified no
future-data leakage by mutation test). Correlations with e_log are
weak (Ap: −0.07; Ap_24h: −0.05; Ap_48h: +0.02; Ap_72h: +0.03).
Binned geomeans show a **U-shape**: quietest trailing-72h Ap (<5)
gives geomean 1.86 while mid-range gives ~1.3 — but quiet Ap
coincides with solar minimum, so this is largely the solar-cycle
signal re-expressed. Disturbed periods do **not** show systematically
larger residuals. No defensible independent geomagnetic-history
effect is identified; lag choice cannot be physically inferred from
correlation strength alone.

## 9. Geophysical / orbital geometry (Experiments D, E)

- **Altitude:** mild non-monotonic dependence (geomean 1.17–1.49
  across 400–560 km); the lowest bin (400–430 km, recent low-orbit
  windows) has the *smallest* bias — altitude drift does not drive
  the temporal pattern (window-mean-alt vs window-mean-e Pearson
  ≈ 0.06 pooled; per-satellite 0.07–0.22).
- **Latitude:** equatorial bins slightly worse (1.46) than polar
  (1.34–1.36) — small effect.
- **LST:** night-side bins (0–6 h: 1.45; 18–24 h: 1.42) worse than
  dayside (6–18 h: ~1.35) — modest.
- **Day-of-year:** strongly patterned (1.04 at doy 60–120 vs 1.74 at
  120–180) but **fully confounded with window epoch** — each doy bin
  contains different windows/years; not interpretable as season.
- **Longitude:** essentially flat (1.38–1.41).

## 10. Statistical attribution (Experiment I)

Incremental ridge models on a deterministic POD subsample
(every 4th record, n ≈ 210k), standardized predictors, λ = 10,
**leave-one-window-out** chronological validation (14 folds):

| model | predictors | mean RMSLE |
|---|---|---|
| M0 | intercept only | **0.305** |
| M1 | alt, lat, sin/cos LST, F10.7, F10.7a, Ap | 0.352 |
| M2 | + Ap_24/48/72h | 0.372 |
| M3 | + seasonal harmonics | 0.368 |
| M4 | + year | 0.384 |
| M5 | + satellite dummies | 0.367 |

**Every covariate set made out-of-window prediction worse than
predicting the training mean.** Within-window structure exists, but
no measured predictor generalizes across epochs — the dominant
residual component is an unpredictable window-level offset. This is
the strongest single piece of evidence that the temporal variation
is *not* explained by the measured environmental/geometric
covariates. (Caveat: linear ridge on standardized features; a
nonlinear model might do marginally better, but the failure margin
is large and consistent across all sets.)

## 11. Observational-systematic investigation (Experiment G)

- Product version `SW_OPER_DNSxPOD_2_`/`DNSxACC_2_` constant across
  all 15 windows; no documented processing change within the dataset.
- Cadence constant (POD 30 s, ACC 10 s).
- **Swarm orbit decay is real**: window-mean altitudes drift
  ~488 km (2014) → ~435–470 km (2020s) → ~450–495 km after orbit
  raises. Correlation of window-mean altitude with window-mean
  residual is weak (pooled r ≈ 0.06), so altitude drift alone does
  not explain the bias epochs.
- Processing-centre/product-version *history* beyond the `_2_`
  suffix is not documented in the manifests — recorded as an
  irreducible uncertainty.

## 12. POD vs ACC (Experiment H)

On the three windows with both products (w06, w07, t04), POD and ACC
geomean ratios agree closely: 1.677 vs 1.684, 1.339 vs 1.381,
1.379 vs 1.353; day-matched POD subsets are nearly identical to full
POD. **The ~15% POD–ACC difference reported in Stage 12 is largely a
sampling/coverage effect, not a measurement-methodology offset** —
ACC days cover different orbital/altitude sampling within the same
windows. Neither product is assumed to be absolute truth.

## 13. Independent model comparison (Experiment J)

JB2008 (pyatmos 1.2.7, MIT; official SET SOLFSMY/DTCFILE drivers)
evaluated on 84,293 POD records (every 10th, all windows):

| window | NRLMSISE geo | JB2008 geo | NRLMSISE rmsle | JB2008 rmsle |
|---|---|---|---|---|
| t01_2014dec | 1.03 | 1.03 | 0.124 | 0.126 |
| t02_2015sep | 1.49 | 1.26 | 0.443 | 0.323 |
| t03_2016mar | 0.97 | 1.05 | 0.175 | 0.232 |
| w01_2017sep | 1.49 | 1.03 | 0.477 | 0.308 |
| w02_2019jul | 1.93 | 1.14 | 0.721 | 0.390 |
| w03_2020jun | 2.34 | 1.55 | 0.960 | 0.661 |
| w04_2021nov | 1.29 | 1.07 | 0.363 | 0.264 |
| w05_2022dec | 1.52 | 1.00 | 0.453 | 0.215 |
| w06_2024may | 1.68 | 1.06 | 0.574 | 0.301 |
| w07_2024aug | 1.34 | **0.16** | 0.326 | 1.828 |
| w08_2025jun | 1.33 | 1.07 | 0.329 | 0.182 |
| t04_2025sep | 1.38 | 1.00 | 0.359 | 0.160 |
| t05_2026mar | 1.11 | 1.04 | 0.223 | 0.197 |
| t06_2026aug | 1.15 | 1.09 | 0.226 | 0.206 |

Findings:
- **JB2008 reproduces the epoch pattern**: worst at 2019–2021 solar
  minimum, near-unity in 2014-12/2016-03/2025-09/2022-12. Per-window
  residual correlation 0.37–0.81 (median ≈ 0.63).
- **The temporal variation is therefore not specific to
  NRLMSISE-00** — a shared component (common environmental-driver
  deficiencies, observational systematics, or real thermospheric
  structure both models miss) is implicated.
- JB2008 is systematically *closer* to observations at solar minimum
  (its storm-time Dst driver may matter less at minimum; its solar
  indices differ).
- **w07_2024aug anomaly**: JB2008 geomean 0.16 (severe
  underprediction, RMSLE 1.83) during the August-2024 solar-max
  window — a known JB2008 failure mode under extreme activity /
  possibly Dst-file edge effects; documented, not corrected.
- DTM2020 was **not** integrated: the operational model needs Kp
  (we hold Ap — a documented but approximate conversion would be
  required) and its coefficient data carry a restrictive CNES
  academic licence; the research model needs F30/Hp60 which are not
  in our datasets. Implementing from the paper alone was judged to
  violate the "no undocumented assumptions" constraint.

## 14. Results and uncertainty

- Window correction C_j bootstrap CIs (Stage 12 machinery) remain
  tight and mostly non-overlapping → temporal variation is real, not
  sampling noise.
- Matched-condition analysis: 67 cells spanning ≥3 windows retain
  median spread 0.41 / p90 0.66 in mean e_log → covariate matching
  removes only part of the temporal signal.
- All statistical claims are associations; day-level block
  bootstrap was used for window corrections in Stage 12 and the same
  independence caveat applies here.

## 15. Physical interpretation (hypotheses, not conclusions)

Supported:
- **Solar-activity-level dependence** of the residual is the single
  best-supported association (worst at minimum, better at maximum).
- A **shared cross-model component** exists (JB2008 shows the same
  epoch pattern), arguing against a purely NRLMSISE-00-specific
  defect and toward either common driver deficiencies or
  observational/systematic effects.

Not supported:
- Independent geomagnetic-history (lagged Ap) effects.
- Solar-cycle *phase* (hysteresis) as a major factor.
- Altitude drift, latitude/LST/season/longitude sampling as the
  explanation of window-level variation.
- Any measured-covariate statistical model predicting the temporal
  offset out-of-window.

Unresolved:
- Whether the shared component is (a) a real thermospheric
  response both empirical models miss at low solar activity, (b) a
  common environmental-input deficiency (e.g., EUV proxies beyond
  F10.7), or (c) an observational systematic that varies with solar
  cycle (e.g., accelerometer processing at low density). These are
  not separable with the current data.

## 16. Limitations

- 14 named windows + 1 ACC window: episodic coverage; gaps are not
  interpolated.
- Day-level independence only; intra-day correlated passes.
- Solar-phase classification is coarse and documented as approximate.
- Ap-history uses the containing 3-hourly interval inclusive —
  convention documented; boundary effects negligible.
- JB2008 comparison uses different drivers (disclosed); w07 JB2008
  outlier unresolved.
- POD version constant but upstream processing drift cannot be
  excluded.
- "outside" window is ACC-only; POD/ACC coverage asymmetric.

## 17. Future research

- Acquire Dst and S/M/Y10.7-consistent drivers to extend JB2008
  coverage and test driver-sensitivity directly.
- Investigate accelerometer-derived density systematics vs solar
  activity (e.g., residual-vs-acceleration cross-checks).
- Denser window sampling (monthly) to distinguish gradual vs
  episodic structure.
- Nonlinear attribution models with proper grouped uncertainty, if
  a larger covariate set becomes available.

## 18. Reproduction

```
python -m orbit_sim.experiments.thermosphere_residual_attribution
python -m orbit_sim.visualization.thermosphere_residual_visualization
python main.py --attribution
```

JB2008 index files are cached in
`results/residual_attribution/metadata/jb2008_sw/` (SET official
SOLFSMY.TXT + DTCFILE.TXT). Requires `pip install pyatmos` and
`ENABLE_IERS_LOAD=false` (pyatmos otherwise attempts an IERS
download at import).

## 19. Stage 10–12 preservation

No Stage-10/11/12 results, calibration artifacts, or the C = 0.601
factor were modified. Uncalibrated NRLMSISE-00 remains the default
provider. Stage 13 outputs live under `results/residual_attribution/`.
