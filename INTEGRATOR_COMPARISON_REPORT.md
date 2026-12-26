# Integrator Comparison Report — Ideal Two-Body Orbit Simulation

Research stage: comparative evaluation of explicit Euler, classical RK4,
and adaptive Dormand–Prince RK45 for Earth–satellite orbit propagation.

## 1. Abstract

Three numerical integrators were compared on the ideal two-body circular
orbit problem (400 km altitude, two orbital periods, SI units). Accuracy
was measured against the analytic circular solution; efficiency was
measured by wall-clock runtime and derivative-evaluation counts over
repeated trials. Adaptive RK45 (SciPy `solve_ivp`, DP5(4)) achieved the
best accuracy-per-cost at tight tolerances, while fixed-step RK4 remained
competitive at moderate accuracy requirements. Explicit Euler showed
secular energy drift of up to 45% and was unable to meet any tested
position-accuracy threshold below 100% relative error. Neither RK4 nor
RK45 is symplectic; both conserve energy only to their truncation-error
order over finite integration spans.

## 2. Introduction and research motivation

Orbit propagation underpins astrodynamics, spacecraft navigation, and
mission design. The choice of integrator trades accuracy against
computational cost, and the trade-off depends on the orbit's dynamical
character (smooth vs. perturbed, circular vs. eccentric). This study
quantifies that trade-off for the project's ideal circular-orbit testbed,
following the comparative methodology of Atallah et al. (2020), who
benchmarked six propagators on perturbed orbits using precision,
efficiency, and Hamiltonian-conservation metrics.

## 3. Literature review

- **Atallah, Woollands, Elgohary & Junkins (2020)**, *Accuracy and
  Efficiency Comparison of Six Numerical Integrators for Propagating
  Perturbed Orbits*, J. Astronautical Sciences 67:511–538.
  DOI: 10.1007/s40295-019-00167-2. Benchmark design (precision vs.
  efficiency vs. conservation) adopted here.
- **Dormand & Prince (1980)**, *A family of embedded Runge-Kutta
  formulae*, J. Comput. Appl. Math. 6(1):19–26.
  DOI: 10.1016/0771-050X(80)90013-3. Source of the RK5(4) embedded pair
  and step-size controller used by SciPy's `RK45`.
- **"The method of nearby problems for estimation of numerical error in
  orbital-mechanics simulations"** (2013), Acta Astronautica.
  DOI: 10.1016/j.actaastro.2013.05.025. Methodological background for
  numerical error estimation in orbit propagation; this study uses the
  analytic circular solution as reference rather than nearby-problem
  estimates, which is exact for the integrable test case.

## 4. Mathematical formulation

State `y = [x, y, vx, vy]`, relative two-body dynamics:

```
dx/dt  = vx
dy/dt  = vy
dvx/dt = -mu x / r^3
dvy/dt = -mu y / r^3
r      = sqrt(x^2 + y^2),   mu = G(M+m) = 3.98589196e14 m^3/s^2
```

Initial state `[r0, 0, 0, v0]` with r0 = 6.771e6 m, v0 = 7672.49 m/s.
Analytic reference (circular orbit, omega = sqrt(mu/r0^3)):

```
x = r0 cos(wt),  y = r0 sin(wt)
vx = -r0 w sin(wt),  vy = r0 w cos(wt)
```

Conserved quantities (specific): energy `eps = v^2/2 - mu/r`,
angular momentum `h = x vy - y vx`.

## 5. Numerical methods

| Method | Type | Step control | Derivative evals/step |
|--------|------|--------------|-----------------------|
| Euler | explicit, order 1 | fixed dt | 1 |
| RK4 | explicit, order 4 | fixed dt | 4 |
| RK45 | Dormand–Prince 5(4) embedded pair | adaptive (rtol/atol) | ~6 (FSAL) |

RK45 details: SciPy `solve_ivp(method="RK45")` propagates the fifth-order
solution; the embedded fourth-order solution yields a local error estimate
that drives PI step-size control. Rejected-step counts are **not exposed**
by `solve_ivp` and are reported as unavailable rather than estimated.
Absolute tolerances are component-wise, `atol_i = rtol * [r0, r0, v0, v0]`,
so rtol controls and atol only regularizes near-zero components.

## 6. Experimental design

- Duration: 2 orbital periods (11,089.9 s); identical ICs for all methods.
- Fixed-step sweep: dt ∈ {60, 30, 10, 5, 1} s (Euler, RK4).
- Adaptive sweep: rtol ∈ {1e-6, 1e-8, 1e-10} (RK45).
- Accuracy: each method evaluated on its own accepted time grid against
  the analytic solution; RK45 additionally supports dense-output sampling
  (its irregular internal steps are never compared directly).
- Metrics: max/RMS/final absolute and relative position and velocity
  errors, final and max wrapped phase error.
- Conservation: max/RMS/final relative energy and angular-momentum
  errors, max absolute signed energy drift.
- Runtime: `time.perf_counter`, one warm-up + 5 timed repetitions per
  configuration; plotting/CSV excluded. Median/mean/std reported.
- Threshold experiment: minimum runtime achieving each relative
  position-error threshold ∈ {1.0, 1e-1, 1e-3, 1e-5, 1e-7}; "unable" where
  no tested configuration qualifies. No extrapolation.

## 7. Results

### 7.1 Accuracy (max relative position error, 2 periods)

| Config | Max rel. pos. err | Median runtime | nfev |
|--------|-------------------|----------------|------|
| Euler dt=1 s | 2.62e-1 | 0.141 s | 11,090 |
| RK4 dt=1 s | 3.32e-13 | 0.398 s | 44,360 |
| RK4 dt=10 s | 5.37e-9 | 0.037 s | 4,436 |
| RK4 dt=60 s | 1.09e-5 | 0.006 s | 740 |
| RK45 rtol=1e-6 | 4.35e-4 | 0.010 s | 284 |
| RK45 rtol=1e-8 | 2.93e-7 | 0.013 s | 686 |
| RK45 rtol=1e-10 | 8.97e-9 | 0.033 s | 1,694 |

RK45 at rtol=1e-6 shows relatively poor position accuracy because the
component-wise atol (~7 m at rtol=1e-6) permits step errors that accumulate
into phase drift; tightening rtol restores the expected scaling.

### 7.2 Convergence / tolerance scaling

- RK4 position error scales ~dt⁴ (verified in Phase 6 and reproduced here).
- RK45 error decreases monotonically with rtol over {1e-6 → 1e-10}
  (4.4e-4 → 9.0e-9 relative position error).
- Euler error decreases only ~linearly and remains >0.26 even at dt=1 s.

### 7.3 Energy conservation (max relative energy error)

| Method/config | Max rel. energy error |
|---------------|-----------------------|
| Euler dt=10 s | 1.87e-1 |
| Euler dt=1 s | 2.70e-2 |
| RK4 dt=10 s | 6.52e-11 |
| RK4 dt=1 s | 1.44e-14 |
| RK45 rtol=1e-6 | 2.56e-5 |
| RK45 rtol=1e-8 | 7.84e-8 |
| RK45 rtol=1e-10 | 1.25e-9 |

Euler's signed drift is systematically positive (energy injection);
RK4/RK45 show bounded oscillatory drift typical of non-symplectic
high-order methods.

### 7.4 Threshold experiment (min runtime meeting threshold)

| Threshold | Euler | RK4 | RK45 |
|-----------|-------|-----|------|
| 1.0 | dt=1 s, 0.141 s | dt=60 s, 0.006 s | rtol=1e-6, 0.010 s |
| 1e-1 | unable | dt=60 s | rtol=1e-6 |
| 1e-3 | unable | dt=60 s | rtol=1e-6 |
| 1e-5 | unable | dt=30 s, 0.013 s | rtol=1e-8, 0.013 s |
| 1e-7 | unable | dt=10 s, 0.037 s | rtol=1e-10, 0.033 s |

At the tightest threshold RK45 is marginally faster than RK4; at loose
thresholds fixed-step RK4 at dt=60 s is cheapest. Results are honest
measurements on this machine — runtimes of ~10 ms carry significant
noise (std ≈ 20–30% of median for the fastest configs).

## 8. Discussion

- **Euler** pays the price of first-order accuracy twice: large local
  error and secular (systematic) energy injection that corrupts the
  orbital period, producing position errors far exceeding its energy
  error. It fails every threshold below 100%.
- **RK4** is extremely efficient for smooth problems: dt=60 s already
  yields 1e-5 relative position error at ~6 ms. Its dt⁴ scaling means
  modest step refinement buys orders of magnitude.
- **RK45** adapts step size to local error; on this smooth circular
  orbit the dynamics are nearly uniform, so adaptivity buys less than on
  eccentric/perturbed orbits — yet it still wins at the tightest
  accuracy requirement because it concentrates evaluations where the
  error estimate demands them. Its main practical advantage here is
  *guaranteed* tolerance control without manual step-size tuning.
- **Conservation caveat**: accuracy ≠ conservation. RK4 and RK45 are not
  symplectic; their excellent energy behavior here reflects small
  truncation error over two periods, not a structural invariant. Over
  much longer arcs a symplectic method would be preferable.
- At ~10 ms runtimes, measurement noise is material; conclusions about
  RK45-vs-RK4 cost at matched accuracy should be treated as indicative,
  not definitive.

## 9. Limitations

- Single ideal circular orbit; no perturbations, eccentricity, or
  close approaches where adaptivity would shine.
- RK45 rejected-step count unavailable from `solve_ivp` (reported as
  such, not estimated).
- Timed region includes each method's own trajectory-construction
  overhead; absolute runtimes are machine-dependent.
- atol rule is a documented choice, not universal; different atol
  policies would shift the RK45 accuracy/cost balance.
- Position-error thresholds are relative to r0; absolute thresholds
  would rank methods differently for other orbit sizes.

## 10. Conclusion

For this smooth circular-orbit benchmark, fixed-step RK4 offers the best
accuracy-per-cost across most of the tested range, while adaptive RK45 is
competitive at the tightest tolerances and removes the need for manual
step-size selection. Explicit Euler is unsuitable for precision orbit
propagation. All methods' energy and angular-momentum behavior is
consistent with their theoretical order and non-symplectic nature.

## 11. References

1. Atallah, A. M., Woollands, R. M., Elgohary, T., and Junkins, J. L.
   (2020). Accuracy and Efficiency Comparison of Six Numerical
   Integrators for Propagating Perturbed Orbits. *Journal of the
   Astronautical Sciences*, 67, 511–538.
   https://doi.org/10.1007/s40295-019-00167-2
2. Dormand, J. R., and Prince, P. J. (1980). A family of embedded
   Runge-Kutta formulae. *Journal of Computational and Applied
   Mathematics*, 6(1), 19–26. https://doi.org/10.1016/0771-050X(80)90013-3
3. "The method of nearby problems for estimation of numerical error in
   orbital-mechanics simulations" (2013). *Acta Astronautica*.
   https://doi.org/10.1016/j.actaastro.2013.05.025

## Reproducibility

All results regenerate via `python main.py --comparison` (or
`integrator_comparison.run_experiment()`). Outputs:
`results/integrator_comparison/{csv,plots,reports}/`. Environment and
experiment configuration are stored as JSON in `reports/`.
