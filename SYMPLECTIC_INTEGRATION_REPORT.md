# Symplectic Integration and Long-Term Orbital Stability Report

**Project:** Ideal Two-Body Orbit Simulation  
**Research Stage:** Symplectic Integration (Velocity Verlet) vs. Conventional Numerical Integrators  

---

## 1. Abstract

This study investigates long-term orbital stability, conservation-law behaviour, trajectory accuracy, and computational efficiency across four numerical integrators—explicit Euler (order 1), classical Runge–Kutta RK4 (order 4), adaptive Dormand–Prince RK45 (embedded 5(4)), and symplectic Velocity Verlet (order 2)—on the ideal two-body Earth–satellite problem. Simulations are conducted in SI units from a fixed 400 km perigee altitude across four orbital eccentricities ($e \in \{0.0, 0.2, 0.5, 0.7\}$) and durations of 10, 50, 100, and (for circular orbits) 1000 orbital periods (163 total experiment runs). Experimental results confirm that Velocity Verlet preserves angular momentum to machine precision ($\sim 10^{-14}$–$10^{-13}$) and exhibits bounded, oscillatory energy error over 1000 circular periods ($\max \delta E = 4.121 \times 10^{-9}$ at $\Delta t = 10\text{ s}$, identical at 10, 100, and 1000 periods), whereas RK4 and RK45 exhibit secular energy drift that grows linearly with time. At 1000 circular periods, Velocity Verlet ($\Delta t = 10\text{ s}$) achieves $8\times$ lower maximum energy error than RK4 ($\Delta t = 10\text{ s}$, $3.261 \times 10^{-8}$) despite RK4 achieving far lower short-term and RMS position error ($474.4\text{ m}$ vs. $1.049 \times 10^{6}\text{ m}$). For highly eccentric orbits ($e = 0.7$), fixed-step Velocity Verlet suffers larger perigee-passage energy oscillations ($\max \delta E = 8.971 \times 10^{-5}$ at $\Delta t = 10\text{ s}$), while adaptive RK45 ($\text{rtol} = 10^{-8}$) maintains $\max \delta E = 8.978 \times 10^{-6}$ with $7\times$ fewer derivative evaluations and $12.8\times$ shorter runtime than fixed-step Velocity Verlet.

---

## 2. Introduction

Numerical orbit propagation is fundamental to astrodynamics, mission analysis, and space situational awareness. While short-arc propagation (a few orbital periods) primarily rewards high local truncation order, long-duration orbital propagation (hundreds to thousands of revolutions) exposes qualitative differences between *structure-preserving* (symplectic) and *non-symplectic* integrators. Non-symplectic Runge–Kutta schemes typically introduce secular drift in conserved quantities such as mechanical energy and angular momentum, whereas symplectic integrators preserve a nearby *modified Hamiltonian*, yielding bounded energy oscillations over exponentially long timescales.

This report extends the existing Ideal Two-Body Orbit Simulation—preserving all prior Euler, RK4, RK45, convergence, and comparison modules—by introducing the second-order symplectic Velocity Verlet integrator and evaluating all four methods across circular and elliptical orbits.

---

## 3. Research Motivation

The primary research question is:

> *"Can a symplectic integrator maintain more reliable long-term orbital behaviour than conventional Runge–Kutta methods, even when those methods achieve higher short-term numerical accuracy?"*

Secondary questions addressed experimentally:
1. How does energy drift evolve over 10, 50, 100, and 1000 orbital periods?
2. Does Velocity Verlet exhibit bounded energy oscillations rather than secular drift?
3. How does orbital eccentricity ($e = 0.0$ to $0.7$) affect numerical stability and conservation?
4. How does fixed time-step size ($\Delta t \in \{1, 5, 10, 30, 60\}\text{ s}$) govern symplectic energy error?
5. Does RK45's adaptive step control become more advantageous for eccentric orbits?
6. How do accuracy, runtime, and conservation trade-offs shift over long simulations?

---

## 4. Literature Review

- **Atallah, Woollands, Elgohary, & Junkins (2020)** (*J. Astronautical Sciences*, 67, 511–538, DOI: `10.1007/s40295-019-00167-2`) benchmarked six numerical integrators for perturbed orbit propagation using numerical accuracy, computational efficiency (function evaluations and runtime), and Hamiltonian conservation. Their comparative framework directly informs our joint evaluation of trajectory accuracy, wall-clock cost, and energy/angular-momentum conservation.
- **Somodi & Földváry (2011)** (*Periodica Polytechnica Civil Engineering*, 55(2), 99–106, DOI: `10.3311/pp.ci.2011-2.02`) compared Euler, Runge–Kutta, and other numerical integration techniques for LEO satellite orbit determination, emphasizing computational efficiency and noting the necessity of long-arc integration tests to expose secular error accumulation.
- **Dormand & Prince (1980)** (*J. Comput. Appl. Math.*, 6(1), 19–26, DOI: `10.1016/0771-050X(80)90013-3`) introduced the embedded RK5(4) pair with FSAL property used by SciPy's `solve_ivp(method="RK45")`.
- **Verlet (1967)** (*Physical Review*, 159(1), 98–103, DOI: `10.1103/PhysRev.159.98`) formulated the time-reversible second-order Verlet integration scheme for classical particle dynamics.
- **Yoshida (1990)** (*Physics Letters A*, 150(5–7), 262–268, DOI: `10.1016/0375-9601(90)90092-3`) established the algebraic framework for symplectic integrators and leapfrog/Verlet composition in Hamiltonian mechanics.
- **Hairer, Lubich, & Wanner (2006)** (*Geometric Numerical Integration*, 2nd ed., Springer, DOI: `10.1007/3-540-30666-8`) proved via backward error analysis that symplectic integrators applied to Hamiltonian systems exactly follow a modified Hamiltonian $\tilde{H} = H + \Delta t^2 H_2 + \dots$, explaining bounded long-term energy error without exact conservation of $H$.

---

## 5. Hamiltonian Formulation

In relative coordinates $\mathbf{r} = (x, y)$ with conjugate specific momentum $\mathbf{v} = (v_x, v_y)$, the ideal two-body system is governed by the separable Hamiltonian (specific mechanical energy):

$$H(\mathbf{r}, \mathbf{v}) = T(\mathbf{v}) + V(\mathbf{r}) = \frac{1}{2}(v_x^2 + v_y^2) - \frac{\mu}{|\mathbf{r}|}$$

where $\mu = G(M_{\text{Earth}} + m_{\text{sat}}) = 3.98589196 \times 10^{14}\text{ m}^3/\text{s}^2$. Hamilton's equations yield:

$$\dot{\mathbf{r}} = \frac{\partial H}{\partial \mathbf{v}} = \mathbf{v}, \qquad \dot{\mathbf{v}} = -\frac{\partial H}{\partial \mathbf{r}} = -\frac{\mu\,\mathbf{r}}{|\mathbf{r}|^3}$$

Because $H$ is autonomous and central, both specific energy $\varepsilon = H$ and specific angular momentum $h = x v_y - y v_x$ are exact invariants of the continuous flow. Furthermore, the Hamiltonian flow preserves the canonical symplectic two-form $\omega = dx \wedge dv_x + dy \wedge dv_y$ (and phase-space area by Liouville's theorem).

---

## 6. Mathematical Derivation of Velocity Verlet

Splitting the Hamiltonian into drift $T(\mathbf{v})$ and kick $V(\mathbf{r})$ operators via symmetric Strang (second-order) splitting $\Phi_{\Delta t} = \Phi_{\Delta t/2}^V \circ \Phi_{\Delta t}^T \circ \Phi_{\Delta t/2}^V$ (half-kick, full-drift, half-kick) gives:

$$\mathbf{v}_{n+1/2} = \mathbf{v}_n + \frac{\Delta t}{2}\mathbf{a}_n$$
$$\mathbf{r}_{n+1} = \mathbf{r}_n + \mathbf{v}_{n+1/2}\Delta t = \mathbf{r}_n + \mathbf{v}_n\Delta t + \frac{1}{2}\mathbf{a}_n\Delta t^2$$
$$\mathbf{a}_{n+1} = -\frac{\mu\,\mathbf{r}_{n+1}}{|\mathbf{r}_{n+1}|^3}$$
$$\mathbf{v}_{n+1} = \mathbf{v}_{n+1/2} + \frac{\Delta t}{2}\mathbf{a}_{n+1} = \mathbf{v}_n + \frac{1}{2}(\mathbf{a}_n + \mathbf{a}_{n+1})\Delta t$$

Key mathematical properties:
- **Second-order accuracy:** Local truncation error $\mathcal{O}(\Delta t^3)$, global error $\mathcal{O}(\Delta t^2)$.
- **Time-reversibility:** Replacing $\Delta t \to -\Delta t$ and $\mathbf{v} \to -\mathbf{v}$ exactly inverts the step.
- **Symplecticity:** As a composition of exact Hamiltonian sub-flows ($\Phi^T$ and $\Phi^V$), Velocity Verlet preserves the canonical symplectic structure.
- **Computational cost:** Reusing $\mathbf{a}_{n+1}$ as $\mathbf{a}_n$ for the next step requires only **1 force evaluation per step** (after 1 initial evaluation at $t=0$).
- **Modified Hamiltonian:** Velocity Verlet does *not* conserve $\varepsilon$ exactly at each step; instead, backward error analysis shows it conserves a nearby modified Hamiltonian $\tilde{H} = H + \mathcal{O}(\Delta t^2)$ over exponentially long times, keeping $\varepsilon(t) - \varepsilon(0)$ bounded and oscillatory when $\Delta t$ resolves the fastest orbital timescale.

---

## 7. Experimental Methodology

### 7.1 Orbital Scenarios
All scenarios share $M_{\text{Earth}} = 5.972 \times 10^{24}\text{ kg}$, $R_E = 6.371 \times 10^6\text{ m}$, $G = 6.67430 \times 10^{-11}\text{ SI}$, $m_{\text{sat}} = 500\text{ kg}$, and perigee altitude $400\text{ km}$ ($r_p = 6,771,000\text{ m}$), initialized at perigee $[r_p, 0, 0, v_p]$:

| Scenario | $e$ | $r_p$ (km) | $r_a$ (km) | $a$ (km) | Period $T$ (s) | $v_p$ (m/s) | $\varepsilon_0$ (J/kg) | $h_0$ ($\text{m}^2/\text{s}$) |
|---|---|---|---|---|---|---|---|---|
| `circular` | 0.0 | 6,771.0 | 6,771.0 | 6,771.0 | 5,544.93 | 7,672.49 | $-2.943355 \times 10^7$ | $5.195043 \times 10^{10}$ |
| `e=0.2` | 0.2 | 6,771.0 | 10,156.5 | 8,463.75 | 7,749.28 | 8,404.79 | $-2.354684 \times 10^7$ | $5.690885 \times 10^{10}$ |
| `e=0.5` | 0.5 | 6,771.0 | 20,313.0 | 13,542.0 | 15,683.44 | 9,396.84 | $-1.471678 \times 10^7$ | $6.362603 \times 10^{10}$ |
| `e=0.7` | 0.7 | 6,771.0 | 38,369.0 | 22,570.0 | 33,745.39 | 10,003.70 | $-8.830066 \times 10^6$ | $6.773508 \times 10^{10}$ |

### 7.2 Experimental Matrix and Reference Solution
- **Main matrix:** 4 eccentricities $\times$ 3 durations ($10, 50, 100$ periods) $\times$ (Euler, RK4, Velocity Verlet at $\Delta t \in \{60, 30, 10\}\text{ s}$ + RK45 at $\text{rtol} \in \{10^{-6}, 10^{-8}, 10^{-10}\}$).
- **Fine fixed-step sweep:** $e \in \{0.0, 0.5\}$, $10$ periods, $\Delta t \in \{5, 1\}\text{ s}$.
- **1000-period circular run:** $e = 0.0$, $1000$ periods ($5.545 \times 10^6\text{ s} \approx 64.2\text{ days}$) for Velocity Verlet ($\Delta t = 10, 30\text{ s}$), RK4 ($\Delta t = 10, 30\text{ s}$), RK45 ($\text{rtol} = 10^{-6}, 10^{-8}$), and Euler ($\Delta t = 30\text{ s}$).
- **Analytical reference:** Independent Keplerian solver (`orbits.analytic_keplerian_state`) solving $M = E - e\sin E$ via Newton–Raphson to $< 10^{-14}$ residual. Common-timestamp evaluation uses RK45 dense output and $C^1$ cubic Hermite spline (positions) + cubic spline (velocities) for fixed-step methods.
- **Timing protocol:** `time.perf_counter()` around integration only (1 warm-up + 5 repeats for 10 periods, 3 for 50 periods, 1 for 100/1000 periods), excluding I/O and plotting.
- **Environment:** Python 3.12.10, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2, Windows 11 AMD64 (12-core CPU).

---

## 8. Circular-Orbit Results

Over 10 circular periods ($e = 0.0$), all methods except explicit Euler remain tightly bound to the 400 km orbit (`01_circular_orbit_comparison.png`). At $\Delta t = 10\text{ s}$, RK4 achieves an RMS position error of $0.139\text{ m}$ and $\max \delta E = 3.261 \times 10^{-10}$, outperforming Velocity Verlet in trajectory accuracy ($\text{posRMS} = 1.053 \times 10^{4}\text{ m}$, $\max \delta E = 4.121 \times 10^{-9}$) because RK4 is fourth-order whereas Velocity Verlet is second-order. Explicit Euler spirals outward rapidly, reaching $\max \delta E = 7.165 \times 10^{-1}$ at 100 periods ($\Delta t = 10\text{ s}$).

### 8.1 Radial vs. Tangential Error Decomposition and Phase-Error Scaling
To verify why Velocity Verlet's RMS position error is substantially larger than RK4's despite bounded energy error, we decompose the circular-orbit position error into **radial** ($\Delta r = r_{\text{num}} - r_0$, orbital shape) and **tangential** ($r_0 \Delta\phi$, along-track phase) components relative to the analytical circular frequency $\omega = \sqrt{\mu/r_0^3}$.

**Sign convention:** Throughout this study, orbital phase error is defined as
$$\Delta\phi(t) = \phi_{\text{num}}(t) - \phi_{\text{exact}}(t)$$
where $\phi_{\text{num}}(t) = \operatorname{unwrap}(\operatorname{atan2}(y_{\text{num}}(t), x_{\text{num}}(t)))$ and $\phi_{\text{exact}}(t) = \omega t$ for the counterclockwise circular orbit. A negative value ($\Delta\phi < 0$) indicates that the numerical trajectory **lags behind** the analytical satellite ($\tilde{\omega} < \omega$).

| $\Delta t$ (s) | $N$ (periods) | Total RMS (m) | Tangential RMS (m) | Radial RMS (m) | Final $\Delta\phi$ (rad) | $\Delta\phi / [(\omega\Delta t)^2 \omega T]$ |
|---|---|---|---|---|---|---|
| 60.0 | 10 | 378,460.0 | 378,210.0 | 9,573.3 | $-9.665 \times 10^{-2}$ | $-0.3328$ |
| 30.0 | 10 | 94,747.3 | 94,704.8 | 2,395.0 | $-2.419 \times 10^{-2}$ | $-0.3333$ |
| 10.0 | 10 | 10,532.7 | 10,529.2 | 266.2 | $-2.689 \times 10^{-3}$ | $-0.3333$ |
| 5.0 | 10 | 2,633.2 | 2,632.4 | 66.5 | $-6.723 \times 10^{-4}$ | $-0.3333$ |
| 1.0 | 10 | 105.3 | 105.3 | 2.66 | $-2.689 \times 10^{-5}$ | $-0.3333$ |
| 10.0 | 50 | 52,566.2 | 52,564.9 | 266.2 | $-1.345 \times 10^{-2}$ | $-0.3333$ |
| 10.0 | 100 | 105,122.7 | 105,122.5 | 266.2 | $-2.689 \times 10^{-2}$ | $-0.3333$ |
| 10.0 | 1000 | 1,049,328.5 | 1,051,210.4 | 266.2 | $-2.689 \times 10^{-1}$ | $-0.3333$ |

**Theoretical scaling vs. empirical observation:**
1. **Theoretical derivation (scaling law):** By backward error analysis for a second-order symplectic integrator (Hairer et al., 2006), Velocity Verlet exactly tracks a modified Hamiltonian $\tilde{H} = H + \mathcal{O}(\Delta t^2)$. On a circular orbit, this shifts the effective angular frequency by $\Delta\omega/\omega = (\tilde{\omega} - \omega)/\omega = \mathcal{O}((\omega\Delta t)^2)$, predicting a linear-in-time secular phase drift $\Delta\phi(t) = c\,(\omega\Delta t)^2 \omega t$ while radial and energy errors remain $\mathcal{O}(\Delta t^2)$ and bounded.
2. **Empirical observation (predominantly tangential error & $-1/3$ coefficient):** At 1000 periods ($\Delta t = 10\text{ s}$), the radial RMS error remains **bounded at $266.2\text{ m}$** ($0.0039\%$ of $r_0$), identical across 10, 50, 100, and 1000 periods, whereas the tangential RMS error grows linearly to $1,051.2\text{ km}$ ($>99.99999\%$ of the mean-square position error). Empirically, the measured dimensionless coefficient converges to $c \approx -0.3333 \approx -1/3$ across all tested step sizes and durations (unlike $+1/24$ for a linear 1-D harmonic oscillator, because the nonlinear $1/r$ central potential couples radial and tangential terms in $\tilde{H}$).

### 8.2 Interpolation Error Validation
To confirm that `CubicHermiteSpline` (positions) and `CubicSpline` (velocities) on the 2001-point common evaluation grid do not materially distort trajectory errors, we compared interpolated `t_common` metrics against exact native-node evaluation (zero interpolation) over 100 periods:

| $e$ | Method | $\Delta t$ (s) | Native Pos RMS (m) | Interp Pos RMS (m) | Rel. Diff (Pos) | Rel. Diff (Vel) |
|---|---|---|---|---|---|---|
| 0.0 | Velocity Verlet | 60.0 | 3,691,119.4 | 3,691,446.1 | $8.85 \times 10^{-5}$ | $8.92 \times 10^{-5}$ |
| 0.0 | RK4 | 10.0 | 5.556 | 5.558 | $3.22 \times 10^{-4}$ | $3.22 \times 10^{-4}$ |
| 0.5 | Velocity Verlet | 10.0 | 355,450.6 | 355,699.1 | $6.99 \times 10^{-4}$ | $2.76 \times 10^{-3}$ |
| 0.5 | RK4 | 10.0 | 11.675 | 11.690 | $1.30 \times 10^{-3}$ | $4.16 \times 10^{-3}$ |
| 0.7 | Velocity Verlet | 10.0 | 1,091,441.8 | 1,097,485.7 | $5.54 \times 10^{-3}$ | $6.96 \times 10^{-2}$ |
| 0.7 | RK4 | 10.0 | 37.769 | 38.075 | $8.10 \times 10^{-3}$ | $9.42 \times 10^{-2}$ |

Interpolation introduces $<0.033\%$ difference in position/velocity RMS on circular orbits and $<0.85\%$ difference in position RMS even at $e = 0.7$ (the $7$–$9\%$ velocity RMS difference at $e = 0.7$ reflects coarse uniform sampling of the sharp perigee velocity spike over 100 periods rather than spline inaccuracy). Thus, interpolation error does not materially affect any reported trajectory error.

---

## 9. Elliptical-Orbit Results

Increasing eccentricity ($e = 0.0 \to 0.7$) concentrates orbital curvature and speed at perigee ($v_p$ rises from $7,672\text{ m/s}$ to $10,004\text{ m/s}$). Over 100 periods ($\Delta t = 10\text{ s}$ for fixed-step, $\text{rtol} = 10^{-8}$ for RK45):

| $e$ | Method | `nfev` | $\max \delta E$ | $\max \delta h$ | Apogee Error (m) | RMS Pos Error (m) | Runtime (s) |
|---|---|---|---|---|---|---|---|
| 0.0 | RK4 (`dt=10s`) | 221,796 | $3.261 \times 10^{-9}$ | $1.630 \times 10^{-9}$ | $0.00$ | $5.56$ | 1.682 |
| 0.0 | Velocity Verlet (`dt=10s`) | 55,450 | $4.121 \times 10^{-9}$ | $3.422 \times 10^{-14}$ | $4.35 \times 10^2$ | $1.051 \times 10^5$ | 1.401 |
| 0.0 | RK45 (`rtol=1e-08`) | 33,002 | $3.944 \times 10^{-6}$ | $1.972 \times 10^{-6}$ | $2.68 \times 10^1$ | $5.491 \times 10^3$ | 0.415 |
| 0.5 | RK4 (`dt=10s`) | 627,336 | $3.411 \times 10^{-9}$ | $4.841 \times 10^{-10}$ | $-2.51 \times 10^{-2}$ | $1.17 \times 10^1$ | 4.771 |
| 0.5 | Velocity Verlet (`dt=10s`) | 156,835 | $4.362 \times 10^{-5}$ | $4.365 \times 10^{-14}$ | $1.30 \times 10^3$ | $3.557 \times 10^5$ | 3.837 |
| 0.5 | RK45 (`rtol=1e-08`) | 37,970 | $5.638 \times 10^{-6}$ | $4.343 \times 10^{-7}$ | $1.22 \times 10^0$ | $1.512 \times 10^4$ | 0.475 |
| 0.7 | RK4 (`dt=10s`) | 1,349,816 | $6.719 \times 10^{-9}$ | $4.572 \times 10^{-10}$ | $-5.85 \times 10^{-2}$ | $3.81 \times 10^1$ | 10.033 |
| 0.7 | Velocity Verlet (`dt=10s`) | 337,455 | $8.971 \times 10^{-5}$ | $5.024 \times 10^{-14}$ | $3.99 \times 10^3$ | $1.097 \times 10^6$ | 8.211 |
| 0.7 | RK45 (`rtol=1e-08`) | 47,966 | $8.978 \times 10^{-6}$ | $7.474 \times 10^{-7}$ | $-8.15 \times 10^1$ | $4.013 \times 10^4$ | 0.641 |

Higher eccentricity increases Velocity Verlet's peak energy oscillation amplitude by $\sim 2.2 \times 10^4\times$ between $e=0.0$ and $e=0.7$ at fixed $\Delta t = 10\text{ s}$, because a constant $\Delta t$ samples perigee passage much more coarsely than apogee.

---

## 10. Long-Term Energy Conservation

The 1000-period circular-orbit experiment (`05_energy_error_1000_periods.png`) provides the clearest separation between symplectic and non-symplectic behaviour:

| Method | Config | Steps | `nfev` | $\max \delta E$ (10p) | $\max \delta E$ (100p) | $\max \delta E$ (1000p) | Final $\delta E$ (1000p) |
|---|---|---|---|---|---|---|---|
| Velocity Verlet | `dt=30s` | 184,831 | 184,832 | $3.333 \times 10^{-7}$ | $3.333 \times 10^{-7}$ | $3.333 \times 10^{-7}$ | $3.011 \times 10^{-8}$ |
| Velocity Verlet | `dt=10s` | 554,493 | 554,494 | $4.121 \times 10^{-9}$ | $4.121 \times 10^{-9}$ | $4.121 \times 10^{-9}$ | $5.386 \times 10^{-12}$ |
| RK4 | `dt=30s` | 184,831 | 739,324 | $7.924 \times 10^{-8}$ | $7.925 \times 10^{-7}$ | $7.925 \times 10^{-6}$ | $7.925 \times 10^{-6}$ |
| RK4 | `dt=10s` | 554,493 | 2,217,972 | $3.261 \times 10^{-10}$ | $3.261 \times 10^{-9}$ | $3.261 \times 10^{-8}$ | $3.261 \times 10^{-8}$ |
| RK45 | `rtol=1e-06` | 21,641 | 129,848 | $1.301 \times 10^{-4}$ | $1.334 \times 10^{-3}$ | $1.335 \times 10^{-2}$ | $1.335 \times 10^{-2}$ |
| RK45 | `rtol=1e-08` | 54,964 | 329,786 | $3.941 \times 10^{-7}$ | $3.944 \times 10^{-6}$ | $3.945 \times 10^{-5}$ | $3.945 \times 10^{-5}$ |
| Euler | `dt=30s` | 184,831 | 184,831 | — | — | $9.132 \times 10^{-1}$ | $9.132 \times 10^{-1}$ |

**Key finding:** Velocity Verlet's maximum relative energy error is **invariant** from 10 to 1000 periods ($4.121 \times 10^{-9}$ at $\Delta t = 10\text{ s}$; $3.333 \times 10^{-7}$ at $\Delta t = 30\text{ s}$), oscillating cleanly around zero (`06_signed_energy_drift.png`). By contrast, RK4 and RK45 exhibit strict linear secular drift: RK4's error grows $10\times$ per decade of orbital periods, overtaking Velocity Verlet in energy error between 10 and 100 periods at $\Delta t = 30\text{ s}$ and between 100 and 1000 periods at $\Delta t = 10\text{ s}$.

---

## 11. Angular Momentum Conservation

Because gravitational acceleration is central ($\mathbf{r} \times \mathbf{a} = \mathbf{0}$), exact angular momentum $h = x v_y - y v_x$ is conserved. Remarkably, Velocity Verlet preserves $h$ to **floating-point round-off precision** ($\max \delta h \approx 1.9 \times 10^{-14}$ to $1.05 \times 10^{-13}$) across *all* eccentricities and up to 1000 periods (`07_angular_momentum_error.png`), because:
$$x_{n+1} v_{y,n+1} - y_{n+1} v_{x,n+1} = x_n v_{y,n} - y_n v_{x,n}$$
holds algebraically for any central force $\mathbf{a} \parallel \mathbf{r}$ in Velocity Verlet. In contrast, RK4, RK45, and Euler all exhibit secular angular momentum drift proportional to their energy drift (e.g., $\max \delta h = 1.972 \times 10^{-5}$ for RK45 `rtol=1e-08` and $1.630 \times 10^{-8}$ for RK4 `dt=10s` at 1000 periods).

---

## 12. Computational Efficiency

- **Evaluation count distinction:** Velocity Verlet counts **2-D gravitational acceleration evaluations** (`accel_evals`: 1 per step after initialization), whereas Euler, RK4, and RK45 count **full 4-D ODE derivative evaluations** (`ode_rhs_evals`: 1, 4, and ~6 per step, respectively). Because these counts measure different operations (and RK45 includes adaptive step-rejection and dense-output overhead), **wall-clock runtime (`time.perf_counter()`)** is used as the primary practical comparison of computational work.
- **Fixed-step comparison:** At $\Delta t = 10\text{ s}$ over 1000 circular periods, Velocity Verlet (`554,494 accel_evals`) ran in $13.44\text{ s}$ vs. $16.36\text{ s}$ for RK4 (`2,217,972 ode_rhs_evals`); the modest wall-clock difference reflects Python loop overhead relative to NumPy array allocation.
- **Adaptive efficiency on eccentric orbits:** For $e = 0.7$ over 100 periods, RK45 ($\text{rtol} = 10^{-8}$) required $47,966$ `ode_rhs_evals` ($0.641\text{ s}$) versus $337,455$ `accel_evals` for Velocity Verlet ($8.211\text{ s}$) and $1,349,816$ `ode_rhs_evals` for RK4 ($10.033\text{ s}$)—because RK45 takes large steps near apogee and small steps only near perigee.

---

## 13. Discussion

1. **Why RK4 excels short-term:** Fourth-order local truncation ($\mathcal{O}(\Delta t^5)$) gives RK4 orders-of-magnitude smaller position and phase errors over 10–100 orbits than second-order Velocity Verlet ($\mathcal{O}(\Delta t^3)$ local).
2. **Why RK4 and RK45 drift long-term:** Neither is symplectic; their truncation errors have a non-zero component transverse to the constant-energy manifold, accumulating linearly over thousands of revolutions.
3. **Why Velocity Verlet's energy error is bounded:** Velocity Verlet preserves a modified Hamiltonian $\tilde{H} = H + \mathcal{O}(\Delta t^2)$, preventing secular energy drift on circular and moderately resolved elliptical orbits. However, it still accumulates *in-track orbital phase drift* ($\Delta \phi$) because the modified Hamiltonian has a slightly shifted orbital frequency ($\mathcal{O}(\Delta t^2)$).
4. **Why Velocity Verlet does not always win:** For high-accuracy short/medium-term ephemeris prediction or highly eccentric orbits ($e = 0.7$) where fixed-step perigee resolution is expensive, adaptive RK45 or higher-order RK4 delivers far superior position accuracy per CPU second.

---

## 14. Limitations

- **Idealized two-body model:** No $J_2$ oblateness, atmospheric drag, solar radiation pressure, or third-body perturbations are included.
- **Fixed time step in Velocity Verlet:** Standard symplectic integrators lose their modified-Hamiltonian guarantee under naive adaptive step-size control; thus Velocity Verlet here uses fixed $\Delta t$, penalizing high-eccentricity efficiency.
- **2-D planar motion:** Out-of-plane perturbations and 3-D attitude/orbit coupling are outside this stage's scope.
- **Python loop overhead:** Wall-clock timings reflect interpreted Python loops rather than compiled C/Fortran kernels, though `nfev` provides an implementation-independent cost metric.

---

## 15. Conclusion

Symplectic Velocity Verlet provides qualitatively superior **long-term invariant conservation** compared to explicit Euler, classical RK4, and adaptive RK45: it conserves specific angular momentum to machine precision ($\sim 10^{-14}$–$10^{-13}$) and exhibits strictly bounded, non-drifting energy oscillations over 1000 circular orbits. Conventional Runge–Kutta methods achieve superior short- and medium-term position accuracy (and RK45 offers major efficiency gains on eccentric orbits), but accumulate secular energy and angular-momentum drift over long durations. Consequently, integrator selection must match the mission objective: symplectic methods for multi-thousand-orbit stability and invariant preservation, and high-order/adaptive Runge–Kutta methods for high-precision short-to-medium-arc ephemeris propagation.

---

## 16. References

1. Atallah, A. M., Woollands, R. M., Elgohary, T. A., & Junkins, J. L. (2020). Accuracy and Efficiency Comparison of Six Numerical Integrators for Propagating Perturbed Orbits. *The Journal of the Astronautical Sciences*, 67, 511–538. https://doi.org/10.1007/s40295-019-00167-2
2. Somodi, B., & Földváry, L. (2011). Application of Numerical Integration Techniques for Orbit Determination of State-of-the-Art LEO Satellites. *Periodica Polytechnica Civil Engineering*, 55(2), 99–106. https://doi.org/10.3311/pp.ci.2011-2.02
3. Dormand, J. R., & Prince, P. J. (1980). A family of embedded Runge-Kutta formulae. *Journal of Computational and Applied Mathematics*, 6(1), 19–26. https://doi.org/10.1016/0771-050X(80)90013-3
4. Verlet, L. (1967). Computer "Experiments" on Classical Fluids. I. Thermodynamical Properties of Lennard-Jones Molecules. *Physical Review*, 159(1), 98–103. https://doi.org/10.1103/PhysRev.159.98
5. Yoshida, H. (1990). Construction of higher order symplectic integrators. *Physics Letters A*, 150(5–7), 262–268. https://doi.org/10.1016/0375-9601(90)90092-3
6. Hairer, E., Lubich, C., & Wanner, G. (2006). *Geometric Numerical Integration: Structure-Preserving Algorithms for Ordinary Differential Equations* (2nd ed.). Springer. https://doi.org/10.1007/3-540-30666-8
