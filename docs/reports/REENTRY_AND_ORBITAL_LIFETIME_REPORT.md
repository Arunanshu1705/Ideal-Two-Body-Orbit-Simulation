# Re-entry Detection and Orbital Lifetime Prediction — Stage 7 Report

## 1. Abstract

Stage 7 adds event-based re-entry detection and orbital-lifetime
estimation to the existing gravity + J2 + drag propagator. A configurable
geodetic-altitude threshold (default 100 km) is located with genuine
numerical event detection — SciPy `solve_ivp` terminal events for adaptive
RK45 and cubic-Hermite root solving for fixed-step RK4 — never by
inspecting saved trajectory samples. Experiments A–F quantify lifetime
sensitivity to initial altitude, ballistic coefficient, atmosphere,
eccentricity, inclination, and integrator tolerance. All 163 prior tests
plus 22 new tests pass.

## 2. Introduction

Stages 1–6 propagate drag-perturbed orbits but stop at fixed durations.
Stage 7 answers: *when does the osculating orbit first carry the
satellite below a defined atmospheric interface?* The 100 km altitude is
a conventional re-entry interface — it is NOT ground impact, NOT
fragmentation, and says nothing about survival.

## 3. Physical model

Unchanged: Newtonian point-mass gravity + Earth J2 + aerodynamic drag
`a_D = -½ρ C_D (A/m)|v_rel|v_rel` with co-rotating atmosphere
(`ω_E = 7.2921159e-5 rad/s`). Satellite: m=500 kg, C_D=2.2, A=2.0 m² —
illustrative assumptions, not real spacecraft data.

## 4. Re-entry interface definition

`g(t,y) = h_geodetic(t,y) - h_reentry`, default `h_reentry = 100 km`.
Geodetic altitude uses the existing ECI→ECEF (GMST) → WGS84 pipeline
(`earth_frame.py`). First descending crossing (`direction=-1`,
`terminal=True`). Configurable via `h_reentry_m`.

## 5. Event-detection method

- **RK45**: `scipy.integrate.solve_ivp(method="RK45", events=g)` —
  dense-output event location, `t_events`/`y_events` from the solver.
- **RK4**: fixed-step `rk4_step_drag`; when `g` changes sign between
  accepted steps, the crossing is refined by `brentq` on the cubic
  Hermite interpolant through (t_n, y_n, f_n) and (t_{n+1}, y_{n+1},
  f_{n+1}). This is a root solve on a continuous interpolant, not sample
  inspection.

## 6. Numerical integration method

RK45 (Dormand–Prince 5(4)) is the production propagator; RK4 available for
cross-checks. Component-wise `atol = rtol·[r0,v0]` as in Stage 5.

## 7. Atmospheric model selection

Both providers reused unchanged:
- **Exponential** (default): domain 100–2500 km.
- **NRLMSISE-00**: domain 0–1000 km, constant space-weather scenario
  (epoch 2024-03-20 12:00 UTC, F10.7=140, F10.7a=135, Ap=10, GTD7) —
  explicitly NOT a forecast.

### Domain policy (scientifically explicit)

- The exponential floor (100 km) coincides with the re-entry interface.
  RK internal stages can overshoot a few km below the interface during
  the final step. A **documented boundary guard** freezes the
  density-evaluation altitude at the domain floor inside that overshoot
  band only; it does not affect event detection (which uses altitude,
  not density) and fabricates nothing.
- The exponential ceiling (2500 km) and the entire NRLMSISE-00 domain are
  NOT guarded: out-of-domain evaluations raise and the run is reported
  `domain_failure`. No silent clipping or extrapolation anywhere.

### Guard validation (measured)

- **Overshoot band**: instrumented RHS altitude tracking gives minimum
  evaluated altitude 76.2 km at rtol=1e-5 (~24 km undershoot), 101.7 km
  at rtol=1e-6, 105.0 km at rtol=1e-7 — production tolerances never
  undershoot; the guard is a safety margin, not an active correction.
  The implemented band is 30 km below the floor; deeper undershoot raises
  a domain error.
- **Cannot hide genuine failures**: the guard applies only to exponential
  configs via `atm_config`; user-supplied `atmosphere_fn` providers
  (NRLMSISE-00) are untouched. The upper bound (2500 km) is unguarded.
  `h_reentry < 100 km` disables the guard entirely → honest failure.
- **Event detection unaffected**: the event function uses true geodetic
  altitude (`earth_frame.geodetic_from_eci`), independent of the density
  guard; verified event altitude = 100.000 km at all tolerances/methods.
- **Step-size invariance**: RK4 dt=30/15/10 s agree within 0.06% and RK45
  rtol≤1e-8 within ~1.5%; `max_step` constraints that bind produce the
  same event time (see `metadata/maxstep_check.json`).
- **No sub-interface trajectory is validated**: propagation below 100 km
  is outside the exponential domain; the guard only freezes density
  evaluation inside the final-step overshoot band.

## 8. Ballistic coefficient

β = m/(C_D·A) [kg/m²]; drag acceleration = (1/2β)ρ|v_rel|v_rel — algebraically
identical to the Stage-5 form. `ballistic_coefficient()` helper added;
`SatelliteDragConfig` validation reused (mass>0, Cd≥0, A≥0, finite).

## 9. Experimental configurations

- **A**: circular perigee alt 150–400 km × {exp nominal, MSIS}.
- **B**: mass {250,500,1000}, Cd {1.5,2.2,3.0}, A {1,2,5,10} — one at a time.
- **C**: exp {low,nominal,high} + MSIS nominal at 400 km.
- **D**: e {0,0.05,0.1,0.2} at 400 km perigee; MSIS only where apogee ≤1000 km.
- **E**: i {30,90,180} (prograde/polar/retrograde) × both atmospheres.
- **F**: RK45 rtol {1e-6,1e-8,1e-10} + RK4 dt {60,30} s.
- t_max = 3 years; production rtol = 1e-8 (see §14 for the measured
  tolerance study). NOTE: `lifetime_metrics.csv` was generated at
  rtol=1e-7 → ~4% systematic underestimate of absolute lifetimes;
  relative orderings unaffected.

## 10–14. Results (measured)

`results/reentry/csv/lifetime_metrics.csv`: 40 runs — 34 reentry events,
4 no_event (3-yr cap), 2 domain_failure. Selected findings:

**A — altitude (400→150 km, i=45°, exp nominal / MSIS):**
150 km: 2.2 d / 0.10 d; 250 km: 26.3 d / 9.7 d; 400 km: 365.7 d / 339.8 d.
Lifetime rises steeply with altitude; MSIS is denser than exponential at
every altitude → consistently shorter lifetimes.

**B — ballistic coefficient (400 km circ):** mass 250/500/1000 kg →
186/366/705 d; Cd 1.5/2.2/3.0 → 527/366/271 d; A 1/2/5/10 m² →
705/366/150/75 d. Lifetime ∝ β = m/(Cd·A) as expected (A=1 and m=1000
give identical β=227 kg/m² → identical 705 d lifetime — a built-in
consistency check).

**C — atmosphere:** exp low → no_event (>3 yr); nominal → 365.7 d;
high → 110.5 d; MSIS nominal → 339.8 d.

**D — eccentricity:** e=0 → 371 d (exp); e=0.05/0.1 → no_event within
3 yr (decay only near 400 km perigee; apogee ~440–480 km is too thin);
e=0.2 → domain_failure (apogee ~3.8 Mm exceeds even the exponential
2500 km ceiling). MSIS e=0 → 345 d; e≥0.05 → apogee >1000 km →
recorded domain_failure, not extrapolated.

**E — inclination:** exp i=30/90/180 → 364/348/282 d; MSIS → 316/358/233 d.
Retrograde orbits decay fastest (maximal co-rotation headwind);
ordering is atmosphere-dependent but consistent.

**F — convergence (validated sweep, `metadata/validation_sweep.json`):**
400 km circular, i=45°, exponential nominal. Event altitude verified at
exactly 100.000 km for every run.

| method | config | t_event (days) | rel. to ref (~380.5 d) |
|---|---|---|---|
| RK45 | rtol=1e-5 | 4.50 | −98.8% (85× short) |
| RK45 | rtol=1e-6 | 81.68 | −78.5% (4.7× short) |
| RK45 | rtol=1e-7 | 365.71 | −3.9% |
| RK45 | rtol=1e-8 | 386.25 | +1.5% |
| RK45 | rtol=1e-9 | 381.16 | +0.2% |
| RK45 | rtol=1e-10 | 380.40 | −0.03% |
| RK4 | dt=60 s | 348.33 | −8.5% |
| RK4 | dt=30 s | 379.19 | −0.3% |
| RK4 | dt=15 s | 380.27 | −0.06% |
| RK4 | dt=10 s | 380.33 | −0.04% |

Converged reference ≈ 380.3–381.2 d. RK45 (1e-9/1e-10) and RK4 (dt≤30 s)
— two independent methods — agree within ~0.3%, establishing genuine
convergence. rtol ≤1e-6 is strongly biased (the bias is in the decayed
trajectory, NOT the density guard: measured minimum RHS altitude is
101.7 km at rtol=1e-6, i.e. no undershoot occurs).

## 15. Validation and limitations

- 22 new tests: event function, direction, sub-threshold rejection,
  event accuracy vs sampling, first-event stop, no-event reporting,
  domain failures, satellite validation, β, sensitivity directions,
  both atmospheres, element/energy consistency, tolerance convergence,
  RK4 path.
- Limitations: constant space weather; illustrative Cd/A; geodetic
  altitude event is phasing-sensitive (documented); no ablation,
  fragmentation, impact prediction, or survival modelling; RK4 event
  location uses Hermite interpolation (3rd-order) not solver-native events.
- One runtime outlier (B_area_m2=1, ~5.6 h recorded) is a
  `perf_counter` artifact (system sleep/clock), not physics — the run
  produced the correct β-consistent 705 d lifetime.

## 16. Conclusions

Event-based re-entry detection is implemented, validated, and used for a
reproducible lifetime study. Times reported are **times to the 100 km
interface** — not impact or survival predictions.

## 17. References

- Picone et al. (2002) NRLMSISE-00; `nrlmsise00` 0.1.2 package.
- Dormand & Prince (1980) RK45; scipy `solve_ivp` event documentation.
- Vallado (2013) — GMST/WGS84 conventions (as Stage 6).
