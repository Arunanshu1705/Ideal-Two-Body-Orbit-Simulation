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
```

Dependencies: `numpy`, `matplotlib`, `pytest`, `scipy` — nothing else.

## 11. Execution

```bash
python main.py                    # simulation + analysis + plots
python main.py --convergence      # additionally run the convergence study
python main.py --comparison       # additionally run the integrator benchmark
pytest tests/                     # run the test suite (95 tests)
```

`main.py` validates the initial conditions, runs both integrators over two
periods, exports trajectories, computes conservation diagnostics, renders
all figures, and exits non-zero if any validation check fails.

## 12. Repository structure

```
Ideal-Two-Body-Orbit-Simulation/
|-- main.py               Simulation driver: ICs, runs, CSV export, validation
|-- config.py             Physical constants and simulation parameters (SI)
|-- physics.py            mu, distance, acceleration, v_c, period
|-- integrators.py        euler_step, rk4_step, derivatives
|-- analysis.py           Energy/angular-momentum analysis + CSV outputs
|-- visualization.py      Matplotlib figures (300 DPI PNG)
|-- convergence.py        dt-sweep, error metrics, convergence orders,
|                         accuracy figures
|-- integrator_comparison.py  Research benchmark: Euler vs RK4 vs adaptive
|                         Dormand-Prince RK45 (SciPy solve_ivp)
|-- INTEGRATOR_COMPARISON_REPORT.md  Full research report
|-- requirements.txt      numpy, matplotlib, pytest, scipy
|-- README.md             This file
|-- tests/                95 automated tests across 7 modules
`-- results/              Generated outputs
    |-- euler_traj.csv, rk4_traj.csv          trajectories (time,x,y,vx,vy)
    |-- energy_analysis.csv                  epsilon and E vs time
    |-- angular_momentum_analysis.csv        h and L vs time
    |-- conservation_summary.csv             per-integrator error metrics
    |-- plots/                               5 publication figures
    |-- convergence/                         sweep CSVs + 6 study figures
    `-- integrator_comparison/               benchmark CSVs, 11 figures,
                                             environment/config JSON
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
