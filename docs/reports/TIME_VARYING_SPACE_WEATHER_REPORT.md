# Time-Varying Space Weather and Dynamic Atmospheric Modelling — Stage 8 Report

## 1. Abstract

Stage 8 replaces the constant solar/geomagnetic inputs used in Stages
6–7 with time-indexed F10.7, F10.7a and Ap series and measures how real
space-weather variability changes thermospheric density, aerodynamic
drag and time to the 100 km re-entry interface. Environmental data are
NOAA/NCEI KP_AP observations (GFZ Kp/Ap indices plus Ottawa 10.7-cm flux,
2015–2018). A validated time-series layer supplies previous-day F10.7,
81-day centred F10.7a, daily Ap and the full 7-element Ap history
(MSIS switch 9 = −1) to NRLMSISE-00 at every density evaluation.
Out-of-range or missing data raise `environment_data_exhausted`; no
lifetime is ever fabricated from incomplete environmental coverage.

## 2. Introduction

Stages 5–7 used NRLMSISE-00 with *constant* F10.7/F10.7a/Ap — a
documented constant-space-weather scenario, not a forecast. The
thermosphere responds to solar EUV output (tracked by the 10.7-cm radio
flux) and to geomagnetic storms (tracked by Ap) on timescales of days to
months. This stage asks: how much do orbital decay rates and re-entry
times move when the environment actually varies, and does the answer
differ between daily-index and full Ap-history forcing?

## 3. Solar radio flux and F10.7

The F10.7 index is the daily mean solar radio flux at 10.7 cm
(2800 MHz), measured near 1700 UT and expressed in units of
10⁻²² W m⁻² Hz⁻¹. It is a proxy for solar EUV irradiance that drives
thermospheric heating. In this dataset (NOAA/NCEI KP_AP, Ottawa
observatory) values span 64.6–255.0 over 2015–2018, covering the
declining phase of solar cycle 24.

NRLMSISE-00 requires the F10.7 value **for the previous day** relative
to the evaluation epoch (the model was regressed against flux
observations available with a one-day lag). The provider implements
this convention explicitly.

## 4. F10.7a and solar-cycle representation

F10.7a is the 81-day centred running mean of daily F10.7 and represents
the slowly varying background solar activity that sets the exospheric
temperature baseline. It is computed here from the daily series with a
strict full-window rule: any day whose 81-day window is incomplete or
contains a missing value yields NaN, and lookups at those days fail
honestly rather than silently using a truncated mean.

## 5. Geomagnetic Ap indices

Ap is the daily mean of eight 3-hourly `ap` indices (planetary equivalent
disturbed-day amplitude, dimensionless, range 0–400). Storm-time density
enhancements depend not only on the daily mean but on the recent
3-hourly history: NRLMSISE-00 supports an extended input

```
ap_a = [daily Ap,
        ap(current 3-h interval), ap(−3 h), ap(−6 h), ap(−9 h),
        mean(ap, 12–33 h prior), mean(ap, 36–57 h prior)]
```

activated by model switch 9 = −1. The provider builds this array from
the eight daily 3-hourly values at every evaluation. A
`use_ap_history=False` mode retains the daily-Ap-only formulation used
by all Stage 6/7 constant-input runs, allowing the two forcings to be
compared.

## 6. Environmental data sources

Primary source (authoritative, documented, reproducible):

- NOAA National Centers for Environmental Information (NCEI),
  "KP_AP" yearly index files, GFZ German Research Centre for Geosciences
  Kp/Ap indices plus Ottawa 10.7-cm flux.
- Base URL: `https://www.ngdc.noaa.gov/stp/space-weather/geomagnetic-data/INDICES/KP_AP/`
- Raw yearly files `kp_ap_2015.txt` … `kp_ap_2018.txt` preserved under
  `results/space_weather/data/raw/` (download metadata in
  `data/fetch_metadata.json`).
- Fixed-width format per the published `kp_ap.fmt` specification;
  columns parsed: date, eight 3-hourly ap, daily Ap, F10.7, flux
  qualifier.

Dataset coverage: **2015-01-01 through 2018-04-30** (1216 daily
records; the 2018 file ends 2018-04-30 in the archive). F10.7a-valid
lookup window: 2015-02-10 … 2018-03-22.

Missing-data treatment: flux qualifier "3" (no observation) is stored
as NaN; missing values are never replaced. Ap=0 days (quiet) are valid
data.

User-provided CSVs are supported via `SpaceWeatherSeries.from_csv`
with schema `date_utc, f107, f107a, ap, ap_00_03 … ap_21_24`
(`space_weather.CSV_COLUMNS`).

## 7. Time-series processing

`SpaceWeatherSeries` validates: strictly consecutive UTC days (gaps and
duplicates rejected — the 3-hourly Ap history is stored per day),
physical ranges (0 < F10.7 ≤ 1000, 0 ≤ Ap, ap₃ₕ ≤ 400), finite values
where required, and monotonic ordering. `from_ngdc_kp_ap` parses the
fixed-width records; `from_csv`/`to_csv` round-trip the processed schema;
`from_files` concatenates yearly files.

## 8. Interpolation methodology

Daily F10.7, F10.7a and Ap are *daily or 3-hourly averaged indices*, not
instantaneous measurements. Policy:

- `interp="step"` (default): each day's indices are held constant over
  that UTC day; each 3-hourly ap value is held over its interval. No
  fabricated intra-day variation.
- `interp="linear"`: daily F10.7/F10.7a series are linearly interpolated
  between successive daily timestamps. Ap and the 3-hourly history
  remain stepwise (interval averages cannot be linearly interpolated
  without fabrication).

Boundary policy: `boundary="raise"` (default) raises
`EnvironmentDataExhaustedError` outside coverage — mapped by the
integrators to status `environment_data_exhausted`. `boundary="edge"`
(option) clamps to the nearest day's indices; documented constant
extension for short overshoots only.

## 9. NRLMSISE-00 integration

`SpaceWeatherAtmosphereProvider.density(t_s, r_eci)`:

1. Converts propagation time to UTC (`epoch + t_s`).
2. Looks up F10.7 (previous day), F10.7a, daily Ap and the ap_a history.
3. Converts the ECI position to geodetic latitude/longitude/altitude via
   the existing `earth_frame` chain (GMST + WGS84) — position- and
   time-dependent, never a fixed location.
4. Calls the existing `nrlmsise00_state` (extended with a `flags`
   passthrough) and returns total mass density in kg/m³.

At every density evaluation the environment is re-evaluated; no orbit
segment is computed under one fixed space-weather state. Atmospheric
co-rotation in the drag model is unchanged.

One implementation subtlety was caught and fixed during validation: the
MSIS switch array must have switch 0 = 0 (it selects cm⁻³ output units);
an all-ones array silently inflates densities by 10³. The provider uses
`[0, 1×23]` with switch 9 = −1 for Ap-history mode.

## 10. Experimental configurations

Baseline (identical to Stage 7): 400 km circular orbit, i = 45°,
illustrative satellite (500 kg, C_D = 2.2, A = 2.0 m², β = 113.6 kg/m²),
J2 + drag, RK45 rtol = 1e-8, 100 km geodetic re-entry interface,
3-year cap.

- Experiments A–C,E use epoch **2016-09-01 00:00 UTC**.
- Experiment D uses epoch **2015-03-01 00:00 UTC** so that ~1117 days of
  valid F10.7a coverage remain — long enough for a ~2.5-year lifetime.
  (Verified: with the later epoch the run honestly reports
  `environment_data_exhausted` after ~233 days.)

Constant scenarios are documented index sets, not observations:
low (90/95/5), moderate (140/135/10), high (200/190/30), quiet-Ap (3),
storm-Ap (50), and two solar×geomagnetic combinations.

## 11. Atmospheric density results

Density-vs-altitude scans (`csv/density_vs_altitude.csv`,
`plots/04–06`), evaluated at the epoch sub-satellite point (kg/m³):

| scenario | rho(200 km) | rho(400 km) | rho(500 km) |
|---|---|---|---|
| constant low solar | 2.44e-10 | 1.00e-12 | 1.15e-13 |
| constant moderate | 3.12e-10 | 2.76e-12 | 4.34e-13 |
| constant high solar | 4.13e-10 | 6.79e-12 | 1.39e-12 |
| series 2016-09-01 | 2.58e-10 | 1.25e-12 | 1.53e-13 |
| series 2017-03-01 | 2.89e-10 | 2.11e-12 | 3.16e-13 |
| series 2017-09-08 storm | 3.34e-10 | 2.93e-12 | 4.67e-13 |

Density varies by roughly a factor of ~7 between low and high solar
scenarios at 400 km — far from a uniform percentage shift, and strongly
altitude-dependent (the ratio grows toward lower altitudes where the
thermosphere is more sensitive to heating). The real storm day
(2017-09-08, Ap = 106) produces densities ~2.3× the quiet-time value at
400 km: geomagnetic forcing matters as much as daily mean solar flux
during disturbed periods.

## 12. Drag and orbital decay results

(`plots/07–12` show density, drag acceleration, altitude, semi-major
axis, energy and integrated drag work along the two time-varying
trajectories.)

The time series show the expected structure: drag acceleration tracks
density, which follows the solar-cycle decline of 2015–2018 punctuated
by storm-time spikes (e.g. September 2017). Orbital decay is episodic —
most semi-major-axis loss accrues during high-activity intervals rather
than uniformly, behaviour a constant-input model cannot represent.

## 13. Re-entry lifetime comparison

All runs: 400 km circular, i = 45°, illustrative satellite,
RK45 rtol = 1e-8, 100 km interface. 10 successful re-entries, 1 honest
`environment_data_exhausted` (truncated-dataset control).

**A — solar activity:**

| scenario | F10.7/F10.7a/Ap | lifetime |
|---|---|---|
| low | 90/95/5 | 766.9 d |
| moderate | 140/135/10 | 352.5 d |
| high | 200/190/30 | 170.0 d |

Lifetime is roughly inversely proportional to thermospheric density:
high solar activity shortens the 400 km lifetime by a factor ~4.5
relative to low activity.

**B — geomagnetic activity (F10.7 = 140/135 constant):**

| Ap | lifetime |
|---|---|
| 3 (quiet) | 388.2 d |
| 50 (disturbed) | 282.6 d |

A ~17× increase in daily Ap shortens lifetime ~27% — geomagnetic
forcing is a first-order effect, not a correction.

**C — combined:**

| scenario | lifetime |
|---|---|
| low solar + high Ap | 549.4 d |
| high solar + low Ap | 196.8 d |

Solar and geomagnetic activity compound: the worst combination is
~2.8× shorter-lived than the best.

**D — time-varying vs constant (epoch 2015-03-01, real KP_AP series):**

| forcing | lifetime |
|---|---|
| time-varying, daily-Ap mode | 554.3 d |
| time-varying, Ap-history mode | 548.5 d |
| constant window-mean (F10.7=110.7, F10.7a=111.0, Ap=12.1) | 509.5 d |

The real 2015–2018 series yields a ~9% *longer* lifetime than the
constant window-mean environment: early low-activity years dominate the
secular decay budget, while the constant mean applies storm-level
forcing uniformly throughout. Ap-history mode shortens lifetime ~1%
relative to daily-Ap mode — storm-time enhancements are real but
second-order for this orbit/epoch.

**E — data exhaustion:** a run truncated to ~80 days of coverage
reports `environment_data_exhausted` with no lifetime — verified.

## 14. Numerical validation

24 new tests (`tests/test_space_weather.py`) cover: UTC parsing and
time-zone handling, monotonic/duplicate rejection, invalid F10.7/Ap
rejection, missing-value non-substitution, step and linear
interpolation, boundary and edge policies, lookup reproducibility,
epoch→UTC conversion, time- and position-dependent density evaluation,
finite positive densities, unchanged constant-input NRLMSISE-00 and
exponential behaviour, dynamic drag evaluation, re-entry event
detection under the dynamic provider, Keplerian energy vs integrated
drag work consistency, Ap-history vs daily-Ap density differences, and
`environment_data_exhausted` propagation status.

One numerical finding worth recording: at RK45 rtol = 1e-6 the
non-symplectic secular energy drift (~73 kJ/kg over 10 days at 400 km)
exceeds the drag signal (~4 kJ/kg); energy/work consistency checks
require rtol ≤ 1e-8, consistent with the Stage 7 production tolerance.

Full suite: **206 tests pass** (182 Stage 1–7 + 24 Stage 8).

## 15. Uncertainty and limitations

- KP_AP archive coverage ends 2018-04-30; runs needing later dates
  report `environment_data_exhausted`.
- F10.7 is a proxy for EUV, not a direct measurement; NRLMSISE-00 itself
  carries ~15–20% density uncertainty even with perfect indices.
- Daily/3-hourly indices are interval averages; intra-day structure is
  unresolved by construction (step policy is the honest default).
- Ap-history mode changes the model formulation (switch 9 = −1) in
  addition to supplying time-varying inputs; D1 vs D2 isolates this.
- Satellite parameters remain illustrative; no ablation, fragmentation,
  radiation pressure or impact prediction.
- 100 km remains an interface altitude, not ground impact.

## 16. Conclusions

Time-varying space weather changes both the magnitude and the temporal
structure of orbital decay. For the 400 km / i = 45° baseline:

- Solar activity is the dominant control: lifetime spans 170–767 days
  across documented low-to-high scenarios.
- Geomagnetic activity is a first-order correction (~27% lifetime
  change between Ap = 3 and Ap = 50 at fixed solar flux).
- The real 2015–2018 KP_AP series gives ~9% longer lifetime than its
  own window-mean constant — constant-mean forcing is not neutral; it
  over-weights disturbed intervals.
- The full Ap-history formulation changes lifetime ~1% — worth having,
  but not the dominant uncertainty.
- Environmental-data boundaries are enforced honestly: truncated or
  missing coverage yields `environment_data_exhausted`, never a
  fabricated lifetime.

## 17. References

- Picone, J. M., Hedin, A. E., Drob, D. P., & Aikin, A. C. (2002).
  NRLMSISE-00 empirical model of the atmosphere. *J. Geophys. Res.*,
  107(A12), 1468.
- NOAA/NCEI KP_AP index files (GFZ Kp/Ap; Ottawa 10.7-cm flux),
  `https://www.ngdc.noaa.gov/stp/space-weather/geomagnetic-data/INDICES/KP_AP/`.
- NOAA Space Weather Prediction Center daily solar data (DSD.txt),
  `https://services.swpc.noaa.gov/text/daily-solar-indices.txt`.
- `nrlmsise00` Python/C interface (v0.1.2).
