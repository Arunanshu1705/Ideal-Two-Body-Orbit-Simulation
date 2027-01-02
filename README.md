# Ideal Two-Body Orbit Simulation

A Python-based scientific computing project that simulates a satellite
orbiting Earth using Newtonian gravitational mechanics in two dimensions,
with two numerical integrators, conservation-law analysis, publication-grade
visualizations, and a formal convergence study.

## 1. Project overview

The satellite is treated as a point mass moving under the inverse-square
gravitational attraction of a spherical Earth. The relative two-body
equations of motion are integrated with (a) first-order explicit Euler and
(b) classical fourth-order Runge–Kutta methods, and the results are compared
against each other and against the analytic circular-orbit solution.

## 2. Objectives

- Implement the Newtonian two-body gravitational model in SI units.
- Integrate the orbit with Euler and RK4 and store full trajectories.
- Quantify conservation of energy and angular momentum for each method.
- Validate accuracy against the analytic solution and measure convergence
  order as a function of the time step.
- Produce publication-quality figures and machine-readable CSV outputs.

## 3. Newtonian gravitational model

Assumptions:

- Earth is a spherical body; the satellite is a point mass.
- Only Newtonian gravity acts between them — no drag, oblateness (J2),
  third bodies, or relativistic corrections.
- Motion is confined to a 2-D plane (the orbital plane).

The relative coordinate **r** = **r**_sat − **r**_Earth obeys

```
r_ddot = -mu * r / |r|^3,     mu = G (M + m)
```

Using `mu = G(M+m)` rather than `GM` is the exact two-body treatment: for
this system m/M ≈ 8.4e-23, so `mu ≈ GM` to better than one part in 1e22 —
the distinction is kept for correctness but is physically irrelevant.

## 4. Equations of motion

State vector `y = [x, y, vx, vy]`:

```
dx/dt  = vx
dy/dt  = vy
dvx/dt = -mu * x / r^3
dvy/dt = -mu * y / r^3
r      = sqrt(x^2 + y^2)
```

## 5. Euler integration

First-order explicit (forward) Euler:

```
y_{n+1} = y_n + dt * f(y_n)
```

One derivative evaluation per step; local error O(dt²), global error O(dt).
Being non-symplectic, it injects energy systematically — the dominant error
source in this project.

## 6. RK4 integration

Classical fourth-order Runge–Kutta:

```
k1 = f(y_n)
k2 = f(y_n + dt/2 * k1)
k3 = f(y_n + dt/2 * k2)
k4 = f(y_n + dt   * k3)
y_{n+1} = y_n + dt/6 * (k1 + 2 k2 + 2 k3 + k4)
```

Four derivative evaluations per step; local error O(dt⁵), global error
O(dt⁴). Not symplectic either, so energy is conserved only to O(dt⁴) over
finite times — excellent here, but not exact in the strict long-term sense.

## 7. Energy calculations

Two formulations are computed and distinguished:

- **Specific relative orbital energy** (per unit mass of the relative
  coordinate):

  ```
  epsilon = 0.5 * (vx^2 + vy^2) - mu / r        [J/kg]
  ```

- **Total two-body mechanical energy**, with reduced mass
  `mu_red = M*m/(M+m)`:

  ```
  E = 0.5 * mu_red * v^2 - G*M*m / r = mu_red * epsilon   [J]
  ```

For the circular reference orbit, `epsilon = -mu/(2 r0)`.

## 8. Angular momentum calculations

- Specific angular momentum of the relative coordinate:

  ```
  h = x*vy - y*vx                              [m^2/s]
  ```

- Total orbital angular momentum: `L = mu_red * h`  [kg m²/s]

For the circular orbit, `h = r0 * v0` and `L = mu_red * r0 * v0`.

Conservation metrics reported per integrator: initial/final values, final
relative error `|q(T)-q(0)|/|q(0)|`, and maximum absolute relative error.

## 9. Simulation configuration

| Parameter            | Value                        | Units   |
|----------------------|------------------------------|---------|
| G                    | 6.67430e-11                  | m³ kg⁻¹ s⁻² |
| Earth mass M         | 5.972e24                     | kg      |
| Earth radius         | 6.371e6                      | m       |
| Satellite mass m     | 500.0                        | kg      |
| Initial altitude     | 400e3                        | m       |
| Initial radius r0    | 6.771e6                      | m       |
| Initial position     | (r0, 0)                      | m       |
| Initial velocity     | (0, sqrt(mu/r0)) ≈ 7672.5    | m/s     |
| Time step dt         | 10                           | s       |
| Duration             | 2 orbital periods ≈ 11090    | s       |
| Orbital period T     | ≈ 5544.9 ≈ 92.4 min          | s       |

State: `y = [x, y, vx, vy]`, all internal quantities in SI units.

## 10. Installation

Python 3.10+ required.

```bash
pip install -r requirements.txt
pip install -e .            # optional: installs the orbit_sim package
```

Dependencies: `numpy`, `matplotlib`, `scipy`, `nrlmsise00==0.1.2`, `pytest`.

The package lives under `src/orbit_sim/` (src layout). A root `conftest.py`
puts `src/` on `sys.path` for tests, and the root `main.py` is a thin
launcher, so no manual path setup is needed.

## 11. Execution

```bash
python main.py                    # 2D simulation + analysis + plots
python main.py --convergence      # additionally run the convergence study
python main.py --comparison       # additionally run the integrator benchmark
python main.py --j2               # 3D J2 perturbation experiments
python main.py --drag             # exponential-atmosphere drag experiments
python main.py --drag --atmosphere nrlmsise00   # NRLMSISE-00 atmosphere
python -m orbit_sim.main ...      # equivalent package entry point
pytest tests/                     # run the test suite (163 tests)
```

`python main.py` validates the initial conditions, runs both integrators over
two periods, exports trajectories, computes conservation diagnostics, renders
all figures, and exits non-zero if any validation check fails.

## 12. Repository structure

```
Ideal-Two-Body-Orbit-Simulation/
|-- main.py               Root CLI launcher (forwards to orbit_sim.main)
|-- conftest.py           Puts src/ on sys.path for pytest
|-- pyproject.toml        Package metadata (src layout, pytest config)
|-- requirements.txt      numpy, matplotlib, scipy, nrlmsise00, pytest
|-- README.md             This file
|-- src/orbit_sim/        Installable package
|   |-- __init__.py
|   |-- main.py           Simulation driver: ICs, runs, CSV export, validation, CLI
|   |-- core/             config, physics, integrators, analysis, orbits (2D)
|   |-- three_dimensional/  physics_3d, integrators_3d, orbits_3d, earth_frame
|   |-- perturbations/    j2_analysis, drag_physics, drag_analysis
|   |-- atmospheres/      atmosphere (exponential + NRLMSISE-00 providers)
|   |-- integrators/      integrators_drag, integrator_comparison (RK45)
|   |-- experiments/      convergence, symplectic_stability, j2_experiments,
|   |                     drag_experiments, nrlmsise_experiments
|   `-- visualization/    visualization, j2/drag/nrlmsise/symplectic plots
|-- tests/                163 automated tests (unit + integration)
|-- docs/reports/         Stage research reports (*.md)
|-- data/  scripts/       Reserved / auxiliary directories
`-- results/              Generated outputs (preserved, stage subdirs)
    |-- euler_traj.csv, rk4_traj.csv          trajectories
    |-- energy_analysis.csv, angular_momentum_analysis.csv
    |-- conservation_summary.csv
    |-- plots/                               Stage 1-2 figures
    |-- convergence/                         sweep CSVs + figures
    |-- integrator_comparison/               benchmark CSVs, figures, JSON
    |-- symplectic_stability/                symplectic study outputs
    |-- j2/                                  J2 experiment outputs
    |-- atmospheric_drag/                    drag experiment outputs
    `-- nrlmsise00/                           NRLMSISE-00 outputs
```

## 13. Generated plots and their interpretation

`results/plots/` (from stored trajectories — plotting never re-simulates):

1. **trajectory.png** — Earth (to scale) plus both trajectories in km,
   equal aspect. Both overlay a near-perfect circle; Euler's path visibly
   departs from RK4's over two periods.
2. **energy.png** — specific orbital energy ε(t) [J/kg]. RK4 is flat at
   ε₀ = −μ/2r₀; Euler trends upward ~19%.
3. **relative_energy_error.png** — |ε(t)−ε(0)|/|ε(0)|, log scale.
   RK4 ~1e-10 vs Euler ~0.19.
4. **angular_momentum.png** — specific h(t) = x·vy − y·vx [m²/s].
   RK4 flat; Euler drifts ~11%.
5. **relative_angular_momentum_error.png** — |h(t)−h(0)|/|h(0)|, log scale.

`results/convergence/` (Phase-6 study):

6. **timestep_{energy,L,position}_error.png** — log-log error vs dt.
7. **accuracy_vs_cost.png** — error vs total derivative evaluations.
8. **trajectory_vs_analytical.png** — numerical vs analytic circle.
9. **euler_vs_rk4_error_growth.png** — semilog error growth at dt = 10 s.

## 14. Numerical comparison (headline results)

Conservation over two periods at dt = 10 s (max abs relative error):

| Method | Energy error | Angular-momentum error | Max position error |
|--------|-------------|------------------------|--------------------|
| Euler  | 1.87e-1     | 1.09e-1                | 1.84 (rel. to r0)  |
| RK4    | 6.52e-11    | 3.26e-11               | 5.4e-9             |

Convergence orders measured by log-log fit of final position error vs dt
(dt = 15 … 0.9375 s, one period):

| Method | Observed order | Theoretical |
|--------|---------------|-------------|
| Euler  | 0.95          | 1           |
| RK4    | 4.05          | 4           |

Time-step sweep (max relative energy error): Euler grows roughly linearly
with dt (2.7% at 1 s → 45% at 60 s); RK4 grows as dt⁴ (1e-14 → 5e-7).
At dt = 60 s RK4 still beats Euler at dt = 1 s by ~5 orders of magnitude —
method order dominates step size for this problem.

## 15. Integrator comparison research stage

`integrator_comparison.py` benchmarks three methods — explicit Euler,
classical RK4, and adaptive Dormand–Prince RK45 (`scipy.integrate.solve_ivp`,
method `"RK45"`, fifth-order propagation with embedded fourth-order error
estimate) — on identical initial conditions over two orbital periods.

- **Experiments** (settings in `config.py`, `COMPARISON_*`): fixed steps
  dt ∈ {60, 30, 10, 5, 1} s; RK45 rtol ∈ {1e-6, 1e-8, 1e-10} with
  component-wise `atol_i = rtol·[r0, r0, v0, v0]`; 1 warm-up + 5 timed
  repetitions per config (`time.perf_counter`, integration only).
- **Metrics**: max/RMS/final absolute & relative position/velocity errors
  and phase error vs. the analytic circular orbit; max/RMS/final relative
  energy & angular-momentum errors plus signed energy drift; step counts,
  function evaluations, runtimes (median/mean/std); accuracy-vs-runtime
  threshold table.
- **Headline findings** (details in `INTEGRATOR_COMPARISON_REPORT.md`):
  RK45 rtol=1e-10 reaches ~9e-9 max relative position error in ~33 ms;
  RK4 dt=10 s reaches ~5e-9 in ~37 ms; Euler cannot meet any threshold
  below 100% relative position error. RK45's rejected-step count is not
  exposed by `solve_ivp` and is reported as unavailable.
- **Outputs**: `results/integrator_comparison/{csv,plots,reports}/` —
  7 CSVs, 11 figures, environment + experiment-config JSON.

Run with `python main.py --comparison`.

## 16. 3D J2 perturbation extension (Stage 4)

The 3-D J2 extension (`physics_3d.py`, `orbits_3d.py`, `integrators_3d.py`,
`j2_analysis.py`, `j2_experiments.py`, `j2_visualization.py`) models
three-dimensional inclined circular and elliptical satellite orbits under
Newtonian gravity plus Earth's second zonal harmonic oblateness term
($J_2 = 1.08263 \times 10^{-3}$).

- **Installation:** `pip install -r requirements.txt` (requires `numpy`,
  `scipy>=1.10`, `matplotlib`, `pytest`).
- **Run original 2-D simulation:** `python main.py` (or `python main.py --convergence`,
  `python main.py --comparison`).
- **Run 3-D J2 simulation:** `python main.py --j2` (or `python j2_experiments.py`).
- **Physical model:** 6-D Cartesian state `[x, y, z, vx, vy, vz]` in SI units
  with conservative J2 potential $U(r,z) = -\frac{\mu}{r}[1 - J_2 (R_E/r)^2 P_2(z/r)]$,
  preserving total mechanical energy $\varepsilon$ and axial angular momentum $h_z = x v_y - y v_x$.
- **Generated outputs:** Saved under `results/j2_experiments/{csv,plots,reports}/`
  and documented in `J2_PERTURBATION_REPORT.md` without modifying existing 2-D results.

## 17. Atmospheric drag and coupled orbital decay (Stage 5)

The Stage-5 atmospheric-drag extension (`atmosphere.py`, `drag_physics.py`,
`integrators_drag.py`, `drag_analysis.py`, `drag_experiments.py`,
`drag_visualization.py`) couples Newtonian gravity and Earth's $J_2$
perturbation with altitude-dependent aerodynamic drag relative to a rigidly
co-rotating atmosphere ($\omega_E = 7.2921159 \times 10^{-5}\text{ rad/s}$):

$$\mathbf{a}_{\mathrm{drag}} = -\frac{1}{2}\,\rho(h)\,C_d\,\frac{A}{m}\,|\mathbf{v}_{\mathrm{rel}}|\,\mathbf{v}_{\mathrm{rel}}, \qquad \mathbf{v}_{\mathrm{rel}} = \mathbf{v}_{\mathrm{sat}} - \boldsymbol{\omega}_E \times \mathbf{r}$$

- **Supported atmosphere models:** Configurable single-scale-height exponential
  models (`low`, `nominal`, `high` anchored at $400\text{ km}$) via
  `AtmosphereConfig`, plus an optional `nrlmsise00` empirical interface
  (requires external `nrlmsise00` package and explicit solar/geomagnetic inputs).
- **Satellite parameters:** Configurable via `SatelliteDragConfig` (baseline
  $m = 500\text{ kg}$, illustrative $C_d = 2.2$, $A = 2.0\text{ m}^2$).
- **CLI usage:**
  - `python main.py` — original 2-D simulation
  - `python main.py --j2` — 3-D $J_2$-only simulation
  - `python main.py --drag` — 3-D $J_2$ + atmospheric drag simulation
- **Outputs:** Saved under `results/atmospheric_drag/{csv,trajectories,plots,metadata}/`
  and documented in `ATMOSPHERIC_DRAG_REPORT.md` without overwriting 2-D or
  $J_2$-only results.
- **Limitations:** The baseline exponential atmosphere uses a single constant
  scale height without diurnal/latitudinal bulges, solar-cycle dynamics, or
  neutral winds; ordinary Velocity Verlet is excluded from drag runs because
  drag is velocity-dependent and dissipative.

## 18. Limitations and future improvements

Limitations:

- Strictly 2-D; no inclination or out-of-plane dynamics.
- No perturbations: perfect Keplerian orbit, so conservation tests are
  necessary but the dynamics are integrable.
- Circular reference orbit only; elliptical orbits would exercise the
  integrators more strongly (varying curvature, periapsis passages).
- Fixed-step integration for the baseline runs; the research stage adds
  adaptive RK45 but no symplectic integrator.
- Explicit Euler is included for comparison/education, not production use.

Future improvements:

- Velocity Verlet / leapfrog (symplectic) integrator for genuine long-term
  energy conservation.
- Elliptical-orbit scenarios and initial-condition sweeps.
- Animation or interactive exploration (e.g., `matplotlib.animation`).
- Relativistic or J2 perturbation terms as optional physics modules.

## Acknowledgments

Built as a teaching-grade scientific-computing project. All equations,
constants, and validation tolerances are documented inline in the source.

---

## Stage 6: NRLMSISE-00 Empirical Atmosphere

- `earth_frame.py`: GMST, ECI->ECEF, ECEF->WGS84 geodetic conversion.
- `atmosphere.py`: `NRLMSISE00Config` (explicit epoch, F10.7, F10.7a, Ap �
  no silent defaults), `nrlmsise00_state`, `nrlmsise00_density`,
  `NRLMSISE00AtmosphereProvider` (global time-varying or fixed-location
  mode), `ExponentialAtmosphereProvider`, `get_atmosphere_provider`.
- Drag/integrator/analysis plumbing accepts `atmosphere_fn(t, r_eci)`;
  exponential remains the default.
- `nrlmsise_experiments.py` + `nrlmsise_visualization.py`: density
  comparison (12 altitudes), orbital-decay matrix (e=0/0.1, RK4/RK45,
  10/50 periods), 14 figures -> `results/nrlmsise00/`.
- `python main.py --drag --atmosphere nrlmsise00` selects the empirical
  model; `--drag` alone keeps the exponential atmosphere.
- Report: `NRLMSISE00_ATMOSPHERIC_MODEL_REPORT.md`.

## Stage 7: Re-entry and Orbital Lifetime Prediction

- \integrators/reentry_integrator.py\: event-based propagation —
  solve_ivp terminal events (RK45) and Hermite-interpolant brentq event
  location (RK4); documented exponential-domain boundary guard; honest
  domain_failure status (no silent extrapolation).
- \perturbations/reentry_analysis.py\: osculating elements, energy,
  drag work, angular momentum, revolution count, lifetime summary.
- \experiments/reentry_experiments.py\: experiments A-F (altitude,
  ballistic coefficient, atmosphere, eccentricity, inclination,
  convergence) -> esults/reentry/\.
- \isualization/reentry_visualization.py\: 15 figures.
- \python main.py --reentry\ runs the suite; report in
  \docs/reports/REENTRY_AND_ORBITAL_LIFETIME_REPORT.md\.
- 100 km is a re-entry *interface*, not impact/survival prediction.

## Stage 8: Time-Varying Space Weather and Dynamic Atmospheric Modelling

Stage 8 replaces the constant F10.7/F10.7a/Ap inputs of NRLMSISE-00 with
time-indexed environmental series and quantifies the effect on drag and
time to the 100 km re-entry interface.

### Data

- Source: NOAA/NCEI KP_AP yearly files (GFZ Kp/Ap indices + Ottawa
  10.7-cm solar flux), 2015-2018, downloaded to
  `results/space_weather/data/raw/` (originals preserved).
- Processed daily CSV: `results/space_weather/data/space_weather_daily.csv`
  (columns: date_utc, f107, f107a, ap, ap_00_03 ... ap_21_24).
- Regenerate with `python scripts/prepare_space_weather.py`
  (re-download raw files from the NOAA/NCEI KP_AP index if needed).

### Model conventions (documented, not hidden)

- F10.7: previous-day flux per NRLMSISE-00 convention; step (daily) or
  optional linear interpolation.
- F10.7a: centred 81-day running mean; NaN at series edges.
- Ap: daily mean + full 7-element 3-hourly Ap history via MSIS switch
  9 = -1 (`ap_a`); daily-Ap-only mode available via `use_ap_history=False`.
- Out-of-range lookups raise `environment_data_exhausted` - no silent
  extrapolation and no fabricated lifetimes.

### Run

```
python main.py --reentry --space-weather-csv results/space_weather/data/space_weather_daily.csv
```

Full experiment suite (A: solar, B: geomagnetic, C: combined,
D: time-varying vs constant, E: data exhaustion):

```
python -m orbit_sim.experiments.space_weather_experiments
python -m orbit_sim.visualization.space_weather_visualization
```

Report: `docs/reports/TIME_VARYING_SPACE_WEATHER_REPORT.md`.


## Stage 9: Extended Space-Weather Data (2010 -> present)

Extends the Stage 8 dataset beyond 2018-04-30 using GFZ Potsdam (the
authoritative origin of the Kp/ap/Ap indices and distributor of the
DRAO/NRC F10.7 observed/adjusted product), NOAA SWPC near-real-time
nowcasts, and the GFZ WDC definitive/nowcast archives for
provenance-aware validation.

### Data

- Canonical: GFZ hybrid file ->
  `results/space_weather/data/processed/space_weather_canonical.csv`
  (6206 days, 2010-01-01..2026-12-28, per-day definitive/preliminary/
  nowcast status, NaN preserved for missing F10.7).
- Simulation: `space_weather_sim.csv` - same data plus explicitly
  flagged linear imputation of 12 isolated missing F10.7 days
  (`f107_obs_imputed` flag; geomagnetic indices never imputed).
- Nowcast supplement: `swpc_nowcast.csv` (NOAA SWPC DSD F10.7 +
  planetary-K 3-hourly ap, last ~30/8 days).
- Raw files + SHA-256 + retrieval times under
  `results/space_weather/data/raw/`.

### Commands

```
python scripts/fetch_extended_space_weather.py
python scripts/prepare_extended_space_weather.py
python scripts/validate_space_weather_sources.py
python -m orbit_sim.experiments.extended_space_weather_experiments
python -m orbit_sim.visualization.extended_space_weather_visualization
```

Source comparison (NOAA vs GFZ overlap, WDC nowcast-vs-definitive,
F10.7 obs-vs-adj) is written to
`results/space_weather/source_comparison/`; extended experiment
outputs to `results/space_weather_extended/`.

Report: `docs/reports/EXTENDED_SPACE_WEATHER_DATA_REPORT.md`.

## Stage 10: Satellite Observational Validation of NRLMSISE-00

Stage 10 validates the NRLMSISE-00 density prediction against
independent satellite-derived observations from the ESA Swarm
thermospheric-density products (uncalibrated baseline � no parameter
tuning).

### Data

- Primary: `SW_OPER_DNSxPOD_2_` (Swarm-A/B/C), GPS-POD-derived
  density, 30 s cadence, with `density_orbitmean` and `validity_flag`.
- Secondary: `SW_OPER_DNSAACC_2_` (Swarm-A), accelerometer-derived
  density, 10 s cadence, kept strictly separate.
- Access: official unauthenticated VirES-for-Swarm HAPI endpoint
  (`https://vires.services/hapi`); raw CDF files are account-gated on
  swarm-diss (documented limitation).  Every raw payload is preserved
  with SHA-256 checksums and retrieval metadata.
- Sampling: eight 7-day windows (2017-09 .. 2025-06) spanning storms,
  quiet solar-minimum, rising and solar-maximum conditions, all inside
  Stage 9 environmental coverage.  ~665k observations total.

### Headline result

NRLMSISE-00 overpredicts observed density by a geometric-mean factor
~1.58 at Swarm altitudes (430-520 km), with the bias largest at solar
minimum (geomean ~2.1 for F10.7 < 70) and smallest during storms.
POD and ACC observed densities agree to ~1.7% on overlapping daily
means.  See `docs/reports/OBSERVATIONAL_DRAG_VALIDATION_REPORT.md`.

### Commands

```
python scripts/fetch_swarm_observations.py
python scripts/prepare_observational_validation.py
python -m orbit_sim.experiments.observational_validation_experiments --canonical-check
python -m orbit_sim.visualization.observational_validation_visualization
python scripts/validate_observational_validation.py
```

Outputs: `results/observational_validation/` (raw payloads, processed
CSVs/npz, comparison tables, metrics, 15 plots, validation report).

## Stage 11: NRLMSISE-00 Calibration and Independent Validation

Stage 11 fits and independently validates multiplicative density
corrections to NRLMSISE-00 on the Stage-10 Swarm dataset, with strict
leakage prevention (chronological + satellite-aware partitions),
leave-one-window-out model selection, day-block bootstrap uncertainty,
and an opt-in calibrated atmosphere provider.

### Partition

- Train: Swarm-A POD 2017-2022 (100,560 obs).
- Temporal holdout: Swarm-A POD 2023-2025 (60,480).
- Cross-satellite holdout: Swarm-B/C POD 2023-2025 (120,960).
- ACC holdout: Swarm-A ACC, all windows (143,523).

### Result

A constant correction C = 0.601 (ln C = -0.509) was selected: it is the
only candidate improving leave-one-window-out CV and it generalizes to
both holdouts - RMSLE 0.421 -> 0.249 (temporal) and 0.428 -> 0.267
(cross-satellite), with bootstrap CIs excluding zero.  Solar-activity
and multivariable corrections failed independent validation (mostly
out-of-domain, no CV gain) and were rejected.  Caveat: the constant
correction overcorrects holdout bias (geomean ratio ~0.87), so
NRLMSISE-00 uncalibrated remains the recommended default unless the
log-error improvement is wanted.  Full details:
`docs/reports/NRLMSISE00_CALIBRATION_AND_VALIDATION_REPORT.md`.

### Commands

```
python -m orbit_sim.experiments.calibration_experiments [--skip-orbital]
python -m orbit_sim.visualization.calibration_visualization
python main.py --calibration [--skip-orbital]
python -m pytest tests/test_msis_calibration.py -q
```

Outputs: `results/calibration/` (artifacts, metrics, predictions,
bootstrap, metadata, 18 plots).  The original NRLMSISE-00 provider is
unchanged; calibration is opt-in via `CalibratedDensityProvider`.
## Stage 12: Calibration Transferability Analysis

Stage 12 tests whether the Stage-11 correction (C = 0.601) generalizes
to independent periods, using six NEW Swarm windows (2014-12 ..
2026-08, ~411k observations never used for Stage-11 fitting) plus the
existing dataset.

### Result

The NRLMSISE-00 bias is strongly time-dependent: window corrections
range 0.43-1.03.  The Stage-11 constant degrades RMSLE on 4 of 6 new
windows (up to 3x worse) - it only helps where the uncalibrated bias is
already large.  Cross-satellite transfer is perfect, confirming the
variation is temporal, not instrumental.  Classification: period-
specific.  Uncalibrated NRLMSISE-00 remains the recommended default.
See `docs/reports/NRLMSISE00_CALIBRATION_TRANSFERABILITY_REPORT.md`.

### Commands

```
python scripts/fetch_transferability_observations.py
python scripts/prepare_transferability_observations.py
python -m orbit_sim.experiments.calibration_transferability
python -m orbit_sim.visualization.calibration_transferability_visualization
python main.py --transferability
```

Outputs: `results/calibration_transferability/` (raw payloads +
checksums, comparison CSVs, metrics, bootstrap, metadata, 14 plots).
## Stage 13: Temporal Residual Attribution

Stage 13 investigates *why* the NRLMSISE-00 density residual
(e_log = ln(rho_model/rho_obs), uncalibrated) varies across the
combined Stage-10/11 + Stage-12 observational dataset (1,036,499
records, 14 named 7-day windows 2014-12..2026-08 plus one ACC-only
window). Experiments A-J cover temporal characterisation, solar-cycle
and geomagnetic-history analysis, geophysical/orbital-geometry
attribution, matched-condition comparisons, observational
systematics, POD-vs-ACC, interpretable statistical attribution models
(leave-one-window-out), and an independent JB2008 comparison
(pyatmos/SET drivers, 84k POD records).

Headline findings: the residual is worst at solar minimum (F10.7
60-80 sfu -> geomean ~2.0) and best near maximum (~1.24); lagged Ap
adds little and is confounded with the solar cycle; matched-condition
cells retain a median window spread of 0.41 in mean log-residual; all
incremental covariate models *degrade* out-of-window RMSLE vs an
intercept baseline; JB2008 reproduces the same epoch pattern
(per-window residual correlation 0.37-0.81), so the temporal
variation is not NRLMSISE-00-specific. Classification: a shared
cross-model/observational component plus a solar-activity-level
dependence; no measured covariate predicts the window-level offset.

See docs/reports/THERMOSPHERE_TEMPORAL_RESIDUAL_ATTRIBUTION_REPORT.md.

Reproduce:

\python -m orbit_sim.experiments.thermosphere_residual_attribution
python -m orbit_sim.visualization.thermosphere_residual_visualization
python main.py --attribution
python -m pytest tests/test_thermosphere_residual_attribution.py -q
\
Outputs: results/residual_attribution/ (metrics, metadata, JB2008
index cache, 10 plots). Requires pyatmos for experiment J
(ENABLE_IERS_LOAD=false). Stage 10-12 results and the Stage-11 C=0.601
artifact are unchanged; uncalibrated NRLMSISE-00 remains default.
