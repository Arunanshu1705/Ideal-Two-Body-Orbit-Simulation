# Stage 4 — 3D Satellite Orbit Simulation with Earth's J2 Perturbation Report

**Project:** Ideal Two-Body Orbit Simulation (3-D $J_2$ Extension)  

---

## 1. Abstract

This report documents a three-dimensional extension of the two-body orbital simulator incorporating Earth's oblateness via the second zonal harmonic coefficient ($J_2 = 1.08263 \times 10^{-3}$). Four numerical integrators—explicit Euler (order 1), classical RK4 (order 4), adaptive Dormand–Prince RK45, and 3-D kick-drift-kick Velocity Verlet (order 2, symplectic)—were evaluated across 99 simulation runs spanning eccentricities $e \in \{0.1, 0.3\}$ (plus a circular $e = 0.0$ baseline), inclinations $i \in \{30^\circ, 45^\circ, 63.435^\circ, 90^\circ\}$, and 50 orbital periods. All 99 runs completed successfully. Measured secular nodal ($\dot{\Omega}$) and apsidal ($\dot{\omega}$) precession rates agree closely with first-order analytical $J_2$ theory (within $0.05$–$0.25\%$ for $\dot{\Omega}$ and $0.07$–$0.27\%$ for $\dot{\omega}$ using RK45 at $\text{rtol} = 10^{-8}$), and reproduce near-zero apsidal precession at the critical inclination $i = 63.435^\circ$ ($+0.0020^\circ/\text{day}$ at $e=0.1$, $+0.0005^\circ/\text{day}$ at $e=0.3$). Under the conservative axisymmetric $J_2$ potential, Velocity Verlet conserves axial angular momentum $h_z$ to machine precision ($\sim 10^{-14}$) and maintains bounded total-energy oscillations ($\max \delta\varepsilon \approx 9.99 \times 10^{-6}$ at $\Delta t = 10\text{ s}$), even as the total angular momentum magnitude $|\mathbf{h}|$ varies by $\sim 3.9 \times 10^{-4}$ due to $J_2$ torques.

---

## 2. Introduction

An ideal spherical two-body model predicts fixed orbital planes and stationary lines of apsides. Earth, however, is an oblate spheroid with an equatorial bulge characterized to leading order by the second zonal harmonic $J_2$. This oblateness introduces a non-central, axisymmetric perturbation that causes secular regression of the orbital node ($\Omega$) and rotation of the argument of perigee ($\omega$), while preserving total mechanical energy and the polar ($z$) component of angular momentum.

This Stage-4 extension builds a modular 3-D simulation and $J_2$ validation suite (`physics_3d.py`, `orbits_3d.py`, `integrators_3d.py`, `j2_analysis.py`, `j2_experiments.py`, `j2_visualization.py`) while preserving all 124 existing 2-D tests and prior experimental outputs.

---

## 3. Physical Model

All quantities use SI units:
- $G = 6.67430 \times 10^{-11}\text{ m}^3\text{ kg}^{-1}\text{ s}^{-2}$, $M_{\text{Earth}} = 5.972 \times 10^{24}\text{ kg}$, $m_{\text{sat}} = 500\text{ kg}$.
- Gravitational parameter: $\mu = G(M_{\text{Earth}} + m_{\text{sat}}) = 3.98589196 \times 10^{14}\text{ m}^3/\text{s}^2$ (the $m_{\text{sat}}/M_{\text{Earth}} \approx 8.4 \times 10^{-23}$ mass correction is negligible in practice and preserved for consistency with the 2-D model).
- Earth equatorial radius: $R_E = 6.371 \times 10^6\text{ m}$.
- Second zonal harmonic: $J_2 = 1.08263 \times 10^{-3}$.
- 6-D Cartesian state: $\mathbf{y} = [x, y, z, v_x, v_y, v_z]^T$, $r = \sqrt{x^2 + y^2 + z^2}$.

---

## 4. Mathematical Formulation

### 4.1 Potential and Acceleration
The conservative specific gravitational potential including $J_2$ is:
$$U(r, z) = -\frac{\mu}{r}\left[1 - J_2\left(\frac{R_E}{r}\right)^2 P_2\!\left(\frac{z}{r}\right)\right], \qquad P_2(u) = \frac{1}{2}(3u^2 - 1)$$
Total specific mechanical energy is $\varepsilon = \frac{1}{2}(v_x^2 + v_y^2 + v_z^2) + U(r, z)$. Defining $q = (R_E / r)^2$ and $s = z^2 / r^2$, taking $\mathbf{a}_{\text{total}} = -\nabla U(r, z)$ yields:
$$a_x = -\frac{\mu x}{r^3}\left[1 - \frac{3}{2} J_2 q (5s - 1)\right], \quad a_y = -\frac{\mu y}{r^3}\left[1 - \frac{3}{2} J_2 q (5s - 1)\right], \quad a_z = -\frac{\mu z}{r^3}\left[1 - \frac{3}{2} J_2 q (5s - 3)\right]$$

### 4.2 First-Order Secular $J_2$ Precession
For mean motion $n = \sqrt{\mu / a^3}$ and semilatus rectum $p = a(1 - e^2)$, first-order averaging gives:
$$\dot{\Omega} = -\frac{3}{2} n J_2 \left(\frac{R_E}{p}\right)^2 \cos(i), \qquad \dot{\omega} = \frac{3}{4} n J_2 \left(\frac{R_E}{p}\right)^2 \left[5\cos^2(i) - 1\right]$$

- **Why $J_2$ causes nodal precession:** Earth's equatorial bulge exerts an out-of-plane torque toward the equator whenever $z \neq 0$, rotating the angular momentum vector $\mathbf{h}$ about the $z$-axis (gyroscopic precession of the orbital plane).
- **Why $J_2$ causes apsidal precession:** The radial $1/r^4$ perturbation alters the radial epicyclic frequency relative to the azimuthal frequency, causing the orbit ellipse to precess within its plane.
- **Why critical inclination ($i \approx 63.435^\circ$) matters:** At $\cos^2(i) = 1/5$ ($i = \arccos(1/\sqrt{5}) \approx 63.435^\circ$), $5\cos^2(i) - 1 = 0$, eliminating first-order secular apsidal drift (used by Molniya orbits).
- **Why $h_z$ is conserved while $\mathbf{h}$ is not:** $U(r, z)$ is axisymmetric ($\partial U / \partial \phi = 0$), so the $z$-component of torque $(\mathbf{r} \times \mathbf{a})_z = 0$ and $h_z = x v_y - y v_x$ is an exact invariant, whereas $x$- and $y$-torques vary $\mathbf{h}$ in direction and magnitude.

---

## 5. Numerical Methods

| Method | Order | Symplectic | Step Control | Cost Metric |
|---|---|---|---|---|
| Explicit Euler (`euler_step_3d`) | 1 | No | Fixed $\Delta t$ | 1 `ode_rhs_evals`/step |
| Classical RK4 (`rk4_step_3d`) | 4 | No | Fixed $\Delta t$ | 4 `ode_rhs_evals`/step |
| Adaptive RK45 (`simulate_rk45_3d`) | 5(4) | No | Adaptive (`rtol`, `atol`) | ~6 `ode_rhs_evals`/step |
| Velocity Verlet (`velocity_verlet_step_3d`) | 2 | **Yes** (kick-drift-kick) | Fixed $\Delta t$ | 1 `accel_evals`/step |

Wall-clock runtime (`time.perf_counter()`) is used as the primary practical comparison of computational work because `accel_evals` and `ode_rhs_evals` count different operations.

---

## 6. Initial Conditions

All eccentric scenarios use perigee altitude $400\text{ km}$ ($r_p = 6,771,000\text{ m}$), $a = r_p/(1-e)$, initial $\Omega_0 = 25^\circ$, $\omega_0 = 40^\circ$, $\nu_0 = 0^\circ$, rotated from perifocal to inertial coordinates via $R = R_3(\Omega) R_1(i) R_3(\omega)$. Singular cases in `cartesian_to_classical_elements` (equatorial $i \approx 0^\circ, 180^\circ$ for $\Omega$; circular $e \approx 0$ for $\omega, \nu$) are flagged and returned as `NaN`.

---

## 7. Experimental Design

- **Primary matrix:** $e \in \{0.1, 0.3\} \times i \in \{30^\circ, 45^\circ, 63.435^\circ, 90^\circ\} \times$ (Euler, RK4, Velocity Verlet at $\Delta t \in \{30, 10, 5\}\text{ s}$ + RK45 at $\text{rtol} \in \{10^{-6}, 10^{-8}, 10^{-10}\}$), integrated for **50 orbital periods** (96 runs).
- **Baseline runs:** Circular inclined ($e = 0.0, i = 45^\circ$, Velocity Verlet $\Delta t = 10\text{ s}$) and Newtonian-only ($J_2 = 0$, $e = 0.1, i = 45^\circ$, Velocity Verlet $\Delta t = 10\text{ s}$ and RK45 $\text{rtol} = 10^{-8}$), bringing the total to **99 runs**.

---

## 8. Validation Methodology

1. Finite-difference gradient check verifying $\mathbf{a}_{\text{total}} = -\nabla U(r, z)$ to $< 10^{-8}$ relative tolerance.
2. Round-trip classical-element $\leftrightarrow$ Cartesian conversion ($< 10^{-12}$ relative error) and singularity flagging.
3. 3-D $J_2=0$ equatorial baseline matching the 2-D Keplerian solution.
4. Order verification: Velocity Verlet $\mathcal{O}(\Delta t^2)$ and RK4 $\mathcal{O}(\Delta t^4)$ in 3-D with $J_2$.
5. Secular rate extraction: osculating elements unwrapped (`np.unwrap`) and fitted via linear regression (`np.polyfit`) to separate secular drift from short-period $J_2$ oscillations.

---

## 9. Results

### 9.1 Analytical vs. Numerical Secular Precession Rates (50 Periods)

| $e$ | $i$ (deg) | Method | $\dot{\Omega}_{\text{pred}}$ ($^\circ$/d) | $\dot{\Omega}_{\text{num}}$ ($^\circ$/d) | $\dot{\Omega}$ Rel. Err | $\dot{\omega}_{\text{pred}}$ ($^\circ$/d) | $\dot{\omega}_{\text{num}}$ ($^\circ$/d) | $\dot{\omega}$ Rel. Err |
|---|---|---|---|---|---|---|---|---|
| 0.1 | 30.0 | Velocity Verlet (`dt=10s`) | $-4.9284$ | $-4.9403$ | $0.24\%$ | $+7.8250$ | $+7.7281$ | $1.24\%$ |
| 0.1 | 30.0 | RK45 (`rtol=1e-08`) | $-4.9284$ | $-4.9408$ | $0.25\%$ | $+7.8250$ | $+7.8459$ | $0.27\%$ |
| 0.1 | 45.0 | Velocity Verlet (`dt=10s`) | $-4.0241$ | $-4.0304$ | $0.16\%$ | $+4.2682$ | $+4.1600$ | $2.53\%$ |
| 0.1 | 45.0 | RK45 (`rtol=1e-08`) | $-4.0241$ | $-4.0307$ | $0.17\%$ | $+4.2682$ | $+4.2769$ | $0.20\%$ |
| 0.1 | 63.435 | Velocity Verlet (`dt=10s`) | $-2.5450$ | $-2.5465$ | $0.06\%$ | $-0.0000$ | $-0.1135$ | — (near 0) |
| 0.1 | 63.435 | RK45 (`rtol=1e-08`) | $-2.5450$ | $-2.5467$ | $0.07\%$ | $-0.0000$ | $+0.0020$ | — (near 0) |
| 0.1 | 90.0 | RK45 (`rtol=1e-08`) | $0.0000$ | $+0.0000$ | — (polar) | $-2.8454$ | $-2.8422$ | $0.12\%$ |
| 0.3 | 30.0 | RK45 (`rtol=1e-08`) | $-2.4204$ | $-2.4262$ | $0.24\%$ | $+3.8429$ | $+3.8535$ | $0.27\%$ |
| 0.3 | 45.0 | RK45 (`rtol=1e-08`) | $-1.9763$ | $-1.9792$ | $0.15\%$ | $+2.0962$ | $+2.1003$ | $0.20\%$ |
| 0.3 | 63.435 | RK45 (`rtol=1e-08`) | $-1.2499$ | $-1.2505$ | $0.05\%$ | $-0.0000$ | $+0.0005$ | — (near 0) |
| 0.3 | 90.0 | RK45 (`rtol=1e-08`) | $0.0000$ | $+0.0000$ | — (polar) | $-1.3974$ | $-1.3964$ | $0.07\%$ |

### 9.2 Conservation & Integrator Performance ($e = 0.1, i = 45^\circ$, 50 Periods)

| Method | Config | Evaluations | $\max \delta\varepsilon$ | $\max \delta h_z$ | $\dot{\Omega}$ Err ($^\circ$/d) | $\dot{\omega}$ Err ($^\circ$/d) | Runtime (s) |
|---|---|---|---|---|---|---|---|
| Euler | `dt=10s` | 32,472 `ode_rhs` | $6.391 \times 10^{-1}$ | $6.338 \times 10^{-1}$ | $+3.6613$ | $-3.9716$ | 1.151 |
| RK4 | `dt=10s` | 129,888 `ode_rhs` | $1.077 \times 10^{-9}$ | $4.564 \times 10^{-10}$ | $-0.0066$ | $+0.0082$ | 3.975 |
| Velocity Verlet | `dt=10s` | 32,473 `accel` | $9.991 \times 10^{-6}$ | **$1.069 \times 10^{-14}$** | $-0.0063$ | $-0.1081$ | 1.269 |
| Velocity Verlet | `dt=5s` | 64,944 `accel` | $2.498 \times 10^{-6}$ | **$2.317 \times 10^{-14}$** | $-0.0066$ | $-0.0208$ | 2.414 |
| RK45 | `rtol=1e-08` | 16,286 `ode_rhs` | $1.839 \times 10^{-6}$ | $9.735 \times 10^{-7}$ | $-0.0067$ | $+0.0087$ | 0.568 |

---

## 10. Discussion

1. **Secular precession validation (osculating vs. mean elements):** First-order $J_2$ theory predicts *mean-element* secular rates, whereas our numerical trajectories yield *osculating* elements containing short-period $J_2$ oscillations. Comparing linear regression on unwrapped osculating elements against orbit-averaged (mean) elements over 50 integer periods ($e=0.1, i=45^\circ$, RK45 `rtol=1e-08`) gives $\dot{\Omega}_{\text{osc}} = -4.03073^\circ/\text{d}$ vs. $\dot{\Omega}_{\text{mean}} = -4.03093^\circ/\text{d}$ and $\dot{\omega}_{\text{osc}} = +4.27685^\circ/\text{d}$ vs. $\dot{\omega}_{\text{mean}} = +4.27881^\circ/\text{d}$ (analytical: $-4.02406^\circ/\text{d}$ and $+4.26816^\circ/\text{d}$). Thus, short-period oscillation bias over 50 integer orbits is $<0.05\%$, and the remaining $\sim 0.17$–$0.25\%$ difference reflects $\mathcal{O}(J_2^2)$ terms and osculating-vs-mean initial element offsets.
2. **Critical inclination precision:** While the 99-run grid used $63.435^\circ$ ($\dot{\omega}_{\text{pred}} = -1.017 \times 10^{-5\circ}/\text{d}$), unit-testing the exact critical inclination $i = \arccos(1/\sqrt{5}) \approx 63.4349488^\circ$ yields $\dot{\omega}_{\text{pred}} = +4.553 \times 10^{-9\circ}/\text{d}$.
3. **Long-term $J_2$ energy and $h_z$ conservation:** Extending the $e=0.1, i=45^\circ, \Delta t = 10\text{ s}$ integration to 200 and 500 orbits confirms that Velocity Verlet's total-energy error remains **strictly bounded** ($\max\delta\varepsilon = 9.9914 \times 10^{-6}$ at 50p, $9.9983 \times 10^{-6}$ at 200p, and $9.9983 \times 10^{-6}$ at 500p), whereas RK4's energy error grows linearly ($1.077 \times 10^{-9}$ at 50p $\to 1.016 \times 10^{-8}$ at 500p). Velocity Verlet also preserves $h_z$ to $\sim 10^{-14}$ across all non-polar runs while $|\mathbf{h}|$ oscillates by $\sim 3.9 \times 10^{-4}$.
4. **Polar orbit ($i = 90^\circ$) absolute $h_z$ error:** Because $h_z(0) \approx 3.82 \times 10^{-6}\text{ m}^2/\text{s}$ is near zero at $i = 90^\circ$, relative $h_z$ error is ill-conditioned; absolute $h_z$ errors are `4.930e-04` (Velocity Verlet `dt=10s`), `2.165e-04` (RK4 `dt=10s`), and `7.629e-05` $\text{m}^2/\text{s}$ (RK45 `rtol=1e-08`)—all $\sim 10^{-14}$ relative to $|\mathbf{h}|$.
5. **Artificial apsidal drift at coarse $\Delta t$:** Velocity Verlet's $\mathcal{O}(\Delta t^2)$ modified Hamiltonian introduces a small artificial apsidal precession ($-1.038^\circ/\text{d}$ at $\Delta t = 30\text{ s}$, $-0.108^\circ/\text{d}$ at $\Delta t = 10\text{ s}$, $-0.021^\circ/\text{d}$ at $\Delta t = 5\text{ s}$), converging at second order as $\Delta t \to 0$.

---

## 11. Limitations

- **First-order $J_2$ only:** Higher zonal harmonics ($J_3, J_4$), tesseral harmonics, atmospheric drag, solar radiation pressure, and third-body gravity are excluded.
- **Polar relative $h_z$:** At $i = 90^\circ$, $h_z(0) \approx 0$, making relative $h_z$ error ill-conditioned; absolute $h_z$ drift should be used for polar orbits.
- **Linear regression over 50 orbits:** Incomplete short-period oscillation cycles introduce minor regression bias in secular rate estimates.

---

## 12. Conclusion

The 3-D $J_2$ extension accurately reproduces Earth's nodal and apsidal secular precession across circular, inclined, critical-inclination, and polar orbits while confirming the complementary strengths of symplectic Velocity Verlet (machine-precision $h_z$ and bounded energy oscillations) and adaptive RK45 / classical RK4 (high trajectory and apsidal-rate accuracy).

---

## 13. References

1. Vallado, D. A. (2013). *Fundamentals of Astrodynamics and Applications* (4th ed.). Microcosm Press.
2. Curtis, H. D. (2020). *Orbital Mechanics for Engineering Students* (4th ed.). Butterworth-Heinemann.
3. Hairer, E., Lubich, C., & Wanner, G. (2006). *Geometric Numerical Integration* (2nd ed.). Springer. https://doi.org/10.1007/3-540-30666-8
4. Atallah, A. M., Woollands, R. M., Elgohary, T. A., & Junkins, J. L. (2020). Accuracy and Efficiency Comparison of Six Numerical Integrators for Propagating Perturbed Orbits. *The Journal of the Astronautical Sciences*, 67, 511–538. https://doi.org/10.1007/s40295-019-00167-2
