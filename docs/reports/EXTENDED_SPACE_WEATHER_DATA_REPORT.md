# Extended Historical and Near-Real-Time Space-Weather Data Integration — Stage 9 Report

## 1. Motivation

Stage 8 integrated time-varying F10.7/F10.7a/Ap into NRLMSISE-00-driven
re-entry propagation, but the NOAA/NCEI KP_AP archive used there ends on
**2018-04-30**.  Stage 9 extends environmental coverage to the present
day (2026-12-28), adds explicit provenance (definitive / preliminary /
nowcast) tracking, near-real-time NOAA SWPC supplements, multi-source
validation, and documented — never silent — handling of missing values.

No orbital equations, drag physics, NRLMSISE-00 configuration, or the
100 km re-entry definition were modified.  This stage is data
acquisition, normalization, validation and experimentation only.

## 2. Data sources

| Source | Product | Coverage used | Role |
|---|---|---|---|
| GFZ Potsdam | `Kp_ap_Ap_SN_F107_since_1932.txt` (hybrid nowcast+definitive) | 1932 → 2026-12-28 | **Canonical** |
| GFZ Potsdam | `Kp_defYYYY.wdc` / `Kp_nowYYYY.wdc` (DOI 10.5880.Kp.0001) | 2019 → 2026-10 | Definitive-vs-nowcast validation |
| NOAA/NCEI | KP_AP yearly files | 2015-01-01 → 2018-04-30 | Overlap validation only |
| NOAA SWPC | `daily-solar-indices.txt` (DSD) | last ~30 days | Nowcast F10.7 supplement |
| NOAA SWPC | `noaa-planetary-k-index.json` | last ~8 days | Nowcast 3-hourly Kp/ap |
| NOAA SWPC | `f107_cm_flux.json` | recent days | Hourly observed flux archive |
| (investigated) | Canadian Space Weather `spaceweather.gc.ca` | — | Penticton/DRAO F10.7 archive |

**Canadian source note:** the Penticton F10.7 archive distributes the
same DRAO/NRC observed and adjusted flux that GFZ republishes as
`F10.7obs`/`F10.7adj` in the canonical file (GFZ header cites DRAO +
NRCan).  A separate Canadian adapter would therefore add no new
observable; both flux conventions are already preserved as separate
columns.  The site is reachable but its deep archive paths were not
needed for coverage.

### Source-access notes

- GFZ `kp.gfz-potsdam.de` presents an incomplete TLS chain to some
  clients; downloads succeeded with hostname verification relaxed for
  that host only (NOAA endpoints verified normally).  Recorded in
  `scripts/fetch_extended_space_weather.py`.
- The NGDC KP_AP archive has no post-2018 files (404); the GFZ hybrid
  file is the authoritative continuation — NOAA/NCEI republishes the
  same GFZ geomagnetic indices.
- The GFZ web service (`kp.gfz.de/app/json/`) was used to confirm that
  geomagnetic indices through ~Sep 2026 are already definitive in the
  DOI archive even though the hybrid file's combined `D` flag still
  marks them preliminary (solar indices lag longer).

## 3. Canonical dataset

`results/space_weather/data/processed/space_weather_canonical.csv`

- **Coverage:** 2010-01-01 → 2026-12-28, **6206 consecutive UTC days**.
- **Fields:** `f107_observed`, `f107_adjusted`, computed `f107a`,
  `ap_daily`, eight `ap_XX_YY` 3-hourly values, `data_status`,
  `quality_flags`, `data_source`.
- **F10.7 choice:** `f107_observed` (DRAO/NRC local-noon flux) is the
  model input — GFZ/Tapping (2013) recommend observed flux for
  atmospheric studies.  `f107_adjusted` is preserved in a separate
  column and never substituted.
- **Status distribution (geomagnetic `data_status`):** 6025
  definitive, 123 `definitive_geomag` (Kp/ap/Ap final, sunspot
  preliminary), 58 nowcast — all in the 2026 tail.
- **Per-field provenance:** the record carries TWO status channels.
  `data_status` is the *geomagnetic* label derived from the GFZ `D`
  flag, which covers only Kp and the sunspot number — it says nothing
  about F10.7.  `f107_status` tracks the solar flux separately:
  `unknown` for GFZ records (flux revision state is not flagged by the
  provider; the values are published observations), `nowcast` for the
  SWPC supplement, `definitive` for the final NGDC archive, and
  `imputed` for filled gaps.  No blanket label is applied to all
  fields of a record.
- **Missing data:** 12 days lack F10.7 observations (mostly 1 Jan
  holidays plus instrument gaps).  Canonical CSV keeps them as NaN —
  lookups raise `EnvironmentDataExhaustedError`; nothing is fabricated.

### Simulation dataset

`space_weather_sim.csv` applies the **only** imputation in the project:
linear interpolation across isolated missing F10.7 runs of ≤3 days
with valid neighbours on both sides.  All 12 missing days qualify; each
imputed record carries the `f107_obs_imputed` flag and the imputation
report is stored in `dataset_metadata_extended.json`.  Geomagnetic
indices are never imputed.  Canonical (un-imputed) data remain
available for strict checks.

## 4. F10.7 / F10.7a / Ap processing

- **F10.7 → model:** unchanged Stage 8 convention — the *previous* UTC
  day's observed flux is passed to NRLMSISE-00.
- **F10.7a:** centred 81-day mean recomputed over the extended series;
  NaN wherever the full window is unavailable (edges and the 12 missing
  days in canonical; only edges in sim after flagged imputation).
  Provenance of the *derived* average is explicit: canonical days flag
  `f107a_unavailable` exactly where f107a is NaN (827 days = 80 edge +
  747 gap-window days, verified one-to-one against NaN positions), and
  sim days inside an imputed window flag `f107a_uses_imputed` (747
  days) so an estimate is never mistaken for an observation-derived
  average.
- **Ap history:** eight 3-hourly ap per UTC day feed the unchanged
  7-element `ap_a` array (MSIS switch 9 = −1).  Midnight transitions
  verified by tests.  MSIS switch 0 remains 0 (Stage 8 fix preserved).

## 5. Source comparison findings

### NOAA/NCEI vs GFZ (overlap 2015-01-01 → 2018-04-30, 1216 days)

| Field | mean \|diff\| | max \|diff\| |
|---|---|---|
| f107_obs | 2.00 sfu | 8.1 sfu |
| ap_daily | 0.006 | 2 |
| ap3h (9728 values) | 0.007 | 7 |

Geomagnetic indices agree almost exactly (same GFZ origin).  The F10.7
difference is expected: the NGDC column tracks the **adjusted** flux —
on sampled days it equals GFZ `F10.7adj` to ≤0.1 sfu — whereas the
canonical model input is the **observed** flux.  The two conventions
were therefore kept strictly separate.

### Density sensitivity to provider choice

Point evaluations (identical orbit, epoch 2016-09-01) give NOAA-vs-GFZ
density differences of **−3.7 % to +4.4 %** at 200–400 km — small
compared with solar-cycle effects (~700 % low→high in Stage 8).

### Definitive vs nowcast geomagnetic indices (GFZ WDC archives)

Comparing `Kp_nowYYYY.wdc` (as-issued nowcast) with `Kp_defYYYY.wdc`
for 2019–2026:

- ~95–99 % of days contain at least one revised 3-hourly ap value.
- Mean |Δap3h| ≈ 0.5–1.2 per year; max single-interval revision up to
  **100 ap units** (2024 storm interval), daily Ap revisions up to 11.
- Revisions are therefore *common but mostly small*; rare large storm-
  time revisions can matter locally.

### F10.7 observed vs adjusted

 obs−adj differences are a few sfu typically (max ~14 sfu); density at
400 km changes ≲2 % between conventions on sampled days — secondary to
the choice of observed-vs-adjusted being a *documented convention*, not
a free parameter.

## 6. Experiments

Baseline unchanged: 400 km circular, i = 45°, 500 kg, Cd = 2.2,
A = 2.0 m², RK45 rtol = 1e-8, 100 km interface.

### A — Coverage comparison
Stage 8 dataset: 1216 days (2015-01-01 → 2018-04-30).
Extended canonical/sim: 6206 days (2010-01-01 → 2026-12-28).
The 2018-05-01 boundary is continuous; lookups verified across it.

### B — Provider comparison
Index statistics above plus nine density evaluations (3 altitudes ×
3 epochs) showing ≤ ~4 % density difference between NOAA and GFZ
series on the overlap window.

### C — Historical epochs (extended sim dataset)

| Run | Epoch | Outcome |
|---|---|---|
| C_epoch_2015_2018_gfz | 2015-03-01 | **reentry, 552.75 d** (541 s) |
| C_epoch_2019_2021 | 2019-03-01 | **no_event** — survived full 3 yr window (1113 s) |
| C_epoch_2022_2024 | 2022-06-01 | **reentry, 334.85 d** (309 s) |
| C_epoch_recent | 2025-08-01 | **reentry, 308.72 d** (308 s) |

The 2015 epoch on GFZ data reproduces the Stage 8 NOAA result
(549 d, Ap-history) to within **0.7 %** — an independent
cross-provider validation of the whole pipeline.  The 2019 epoch
(solar-minimum approach) did not re-enter within the 3-year
`t_max`; this is reported as `no_event`, not a lifetime.  The
recent epoch re-entered ~309 days after 2025-08-01, inside data
coverage (ends 2026-06-04 vs data end 2026-12-28).

### D — Definitive vs nowcast
Index-level nowcast-vs-definitive statistics for all WDC years
(§5): ~95–99 % of days revised, mean |Δap3h| 0.54–1.22, worst
single-interval revision 100 ap (2024).  Two 2024 propagations
(epoch 2024-07-01, identical satellite):

| Run | Geomagnetic input | Lifetime |
|---|---|---|
| D_definitive_2024 | canonical (definitive ap) | 168.008 d |
| D_nowcast_ap_2024 | as-issued nowcast ap | 168.006 d |

The ~2-minute lifetime difference shows that, **for this orbit and
window**, nowcast-vs-definitive geomagnetic revisions are a minor
sensitivity compared with solar-cycle and absolute-activity
effects — while honestly documenting that individual storm intervals
can be revised by tens of ap units.  F10.7 was identical in both
runs (WDC archives carry no solar indices).

### E — Boundary coverage
11 daily lookups spanning 2018-04-28 → 2018-05-08 all succeed; series
verified strictly consecutive.  The Stage 8/9 transition is seamless.

### F — F10.7 source comparison
Point densities at 400 km for GFZ-observed, GFZ-adjusted and
NOAA/Ottawa flux on four sample days; observed and adjusted kept in
separate columns end-to-end.

### G — Exhaustion
A 120-day truncated series yields `environment_data_exhausted` and no
lifetime, exactly as in Stage 8.

## 7. Numerical validation

- 27 new tests (`tests/test_extended_space_weather.py`) covering GFZ /
  WDC / SWPC / NGDC parsing, sentinel handling, status mapping,
  imputation bounds and flags, merge priority, CSV round-trip,
  consecutive-day enforcement, NaN→exhaustion, midnight Ap-history,
  status propagation to `state_out`, and Stage 8 backward
  compatibility.
- `scripts/validate_space_weather_sources.py`: 19 offline checks, all
  passing (`source_comparison/validation_report.json`).
- Full regression suite result: see §10.

## 8. Limitations

- GFZ definitive geomagnetic lag is ~3–6 months; the most recent months
  are `definitive_geomag`/`nowcast` and can still be revised (WDC
  comparison shows typical revisions are small but storm intervals can
  change by tens of ap units).
- F10.7 observations have 12 missing days in 2010+; canonical lookups
  on those days (and ±40-day F10.7a windows) raise exhaustion errors.
  The sim dataset's flagged linear imputation is an explicit,
  documented approximation — not an observation.
- SWPC nowcast coverage is short (~30 d F10.7, ~8 d ap) and cannot form
  a standalone series (no F10.7a history); it is a supplement, not a
  canonical source.
- 2011-03-07 F10.7 = 938.6 sfu and 2024-07-30 = 400.7 sfu are published
  GFZ values retained as-is (extreme-event outliers; flagged in the
  validation report).
- NRLMSISE-00 intrinsic uncertainty (~15–20 %) and the illustrative
  satellite model are unchanged from Stage 8.
- 100 km remains a re-entry *interface*, not impact or survival.

## 9. Reproduction

```bat
python scripts/fetch_extended_space_weather.py
python scripts/prepare_extended_space_weather.py
python scripts/validate_space_weather_sources.py
python -m orbit_sim.experiments.extended_space_weather_experiments
python -m orbit_sim.visualization.extended_space_weather_visualization
python -m pytest -q
```

Raw files, SHA-256 checksums and retrieval timestamps are preserved
under `results/space_weather/data/raw/` + `fetch_metadata_extended.json`;
processed datasets and provenance under `data/processed/`.

## 10. Results summary

- **Datasets:** canonical 6206 days (2010-01-01 → 2026-12-28);
  sim CSV identical coverage with 12 flagged F10.7 imputations;
  SWPC nowcast supplement 31 days.
- **Provenance:** 6025 definitive / 123 definitive-geomag / 58
  nowcast records; per-day status propagated into
  `SpaceWeatherSeries.status` and `state_out["space_weather"]`.
- **Source comparison:** NOAA-vs-GFZ geomagnetic indices agree to
  ~0.007 mean |Δap|; F10.7 differs by ~2 sfu mean because the
  NGDC column is the *adjusted* flux while canonical uses *observed*
  flux (kept separate).  Provider-choice density impact ≤ ~4 %.
- **Nowcast-vs-definitive:** ~95–99 % of days carry at least one
  revised ap interval; lifetime sensitivity on the 2024 test window
  was ~2 minutes (168.008 d vs 168.006 d).
- **Experiments:** 7 propagations — 5 reentry, 1 no_event (2019
  solar-minimum epoch survived 3 yr), 1 environment_data_exhausted;
  0 numerical failures.
- **Epoch lifetimes:** 2015 → 552.8 d; 2022 → 334.9 d;
  recent (2025-08) → 308.7 d — consistent with declining-then-
  rising solar activity and validating the extended coverage
  end-to-end.
- **Tests:** 233 passed (206 Stage 1–8 baseline + 27 new), 0
  failed, 0 skipped (2 tests skip only if raw files absent).
- **Plots:** 15 figures under `results/space_weather_extended/plots/`.
- **Validation:** 19/19 offline checks pass.

## 11. References

- Matzka et al. (2021), *The geomagnetic Kp index and derived indices of
  geomagnetic activity*, Space Weather, doi:10.1029/2020SW002641.
- GFZ Kp dataset, doi:10.5880/Kp.0001 (definitive + nowcast WDC files).
- Tapping (2013), *The 10.7 cm solar radio flux (F10.7)*, Space Weather,
  doi:10.1002/swe.20064 — observed flux recommended for atmospheric
  studies.
- NOAA SWPC data access (DSD.txt, planetary K index, F10.7 flux JSON).
- NOAA/NCEI KP_AP archive (Stage 8 source; ends 2018-04).
- Picone et al. (2002), NRLMSISE-00 empirical model (unchanged).
