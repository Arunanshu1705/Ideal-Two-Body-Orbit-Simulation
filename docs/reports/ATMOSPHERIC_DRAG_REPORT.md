# Stage 5 — Atmospheric Drag and Coupled Orbital Decay Report

**Project:** Ideal Two-Body Orbit Simulation (3-D $J_2$ + Atmospheric Drag Extension)  

---

## 1. Abstract

This report documents the Stage-5 extension of the 3-D orbital simulator to include altitude-dependent aerodynamic drag coupled with Newtonian gravity and Earth's $J_2$ oblateness perturbation. Across 77 main simulation runs and 23 one-at-a-time sensitivity runs (99 succeeded, 1 explicitly recorded domain-bound exit at $e=0.2$ where apogee exceeded the $2,500\text{ km}$ exponential ceiling), we quantify orbital decay, mechanical energy dissipation, angular-momentum torque, and integrator performance using classical RK4 and adaptive Dormand–Prince RK45. For a $500\text{ kg}$, $2.0\text{ m}^2$ ($C_d = 2.2$) satellite at $400\text{ km}$ ($i = 45^\circ$, 50 orbits), nominal exponential drag removes $1,927.2\text{ J/kg}$ of specific mechanical energy (matching the integrated drag power $\int \mathbf{v}\cdot\mathbf{a}_{\mathrm{drag}}\,dt = -1,991.6\text{ J/kg}$ within RK45's numerical tolerance), reducing the osculating semi-major axis by $558.6\text{ m}$ relative to the $J_2$-only baseline ($-5,028.3\text{ m}$ vs. $-4,469.7\text{ m}$). Over 200 orbits in high-density conditions, orbital altitude decays by $9,686.9\text{ m}$. Sensitivity sweeps confirm linear scaling of decay with $A/m$ and $C_d$, exponential sensitivity to initial altitude, and $30.4\%$ higher energy dissipation on retrograde ($i = 180^\circ$) versus prograde ($i = 0^\circ$) orbits due to atmospheric co-rotation.

---

## 2. Introduction

In low-Earth orbit (LEO), atmospheric drag is the dominant non-conservative perturbation. Unlike Earth's conservative $J_2$ oblateness—which precesses the orbital plane and line of apsides while preserving total mechanical energy and $h_z$—aerodynamic drag continuously extracts orbital energy and angular momentum, shrinking the semi-major axis, circularizing eccentric orbits, and reducing axial angular momentum $h_z$. Coupling $J_2$ with atmospheric drag is essential for realistic LEO trajectory and lifetime analysis.

---

## 3. Physical Background

Under gravity + $J_2$ alone, total specific mechanical energy $\varepsilon = \frac{1}{2}|\mathbf{v}|^2 + U_{\mathrm{Newt}} + U_{J2}$ and $h_z = x v_y - y v_x$ are exact invariants. Adding aerodynamic drag breaks time-reversal symmetry and introduces a non-conservative force opposite the satellite's velocity relative to the co-rotating atmosphere:
- **Energy dissipation:** $\frac{d\varepsilon}{dt} = \mathbf{v}_{\mathrm{sat}} \cdot \mathbf{a}_{\mathrm{drag}}$ (negative for prograde and polar LEO orbits, causing $\varepsilon$ to decrease and the orbit to contract).
- **Semi-major axis decay:** Since $\varepsilon_{\mathrm{Kepler}} = -\mu / (2a)$, decreasing $\varepsilon$ shrinks $a$ ($\Delta a < 0$), increasing orbital speed as the satellite falls deeper into Earth's gravity well.
- **Eccentricity change (circularization):** In eccentric orbits, density peaks sharply near perigee, so drag impulses occur primarily at perigee—lowering apogee much faster than perigee and reducing eccentricity $e$.
- **Coupled $J_2$ + drag:** $J_2$ precesses $\Omega$ and $\omega$, shifting the geographic latitude (and hence Earth-relative speed and $J_2$ potential) of perigee over time, while drag shrinks $a$, which in turn accelerates $J_2$ precession ($\dot{\Omega}, \dot{\omega} \propto a^{-7/2}$).
- **Angular momentum loss:** Drag exerts a torque $\mathbf{r} \times \mathbf{a}_{\mathrm{drag}}$ with a nonzero $z$-component, so neither $|\mathbf{h}|$ nor $h_z$ is conserved.

---

## 4. Atmospheric Density Model

The baseline model (`atmosphere.py`) uses a configurable single-scale-height exponential atmosphere anchored at $h_{\mathrm{ref}} = 400\text{ km}$:
$$\rho(h) = \rho_{\mathrm{ref}} \exp\!\left(-\frac{h - h_{\mathrm{ref}}}{H}\right), \qquad h \in [100\text{ km},\; 2,500\text{ km}]$$

| Scenario | $h_{\mathrm{ref}}$ (km) | $\rho_{\mathrm{ref}}$ ($\text{kg/m}^3$) | Scale Height $H$ (km) | Basis / Label |
|---|---|---|---|---|
| `low` | 400.0 | $7.000 \times 10^{-13}$ | 48.0 | Illustrative solar-minimum bracket |
| `nominal` | 400.0 | $3.725 \times 10^{-12}$ | 58.2 | Vallado (2013) Table 8-4 400 km reference |
| `high` | 400.0 | $1.500 \times 10^{-11}$ | 68.0 | Illustrative solar-maximum bracket |

*Approximation note:* A single constant scale height is valid only near $h_{\mathrm{ref}}$ and does not model diurnal bulges, solar-flux cycles, or thermospheric composition changes. An optional `nrlmsise00` interface is also provided in `atmosphere.py` (requiring explicit `utc_time`, `lat_deg`, `lon_deg`, `f107`, `f107a`, `ap` inputs; external package not installed in this environment).

---

## 5. Atmospheric Co-Rotation

Earth is modeled as rigidly rotating at sidereal angular velocity $\boldsymbol{\omega}_E = [0, 0, \omega_E]^T$ with $\omega_E = 7.2921159 \times 10^{-5}\text{ rad/s}$ (neglecting neutral atmospheric winds):
$$\mathbf{v}_{\mathrm{atm}}(\mathbf{r}) = \boldsymbol{\omega}_E \times \mathbf{r} = [-\omega_E y,\; \omega_E x,\; 0]^T, \qquad \mathbf{v}_{\mathrm{rel}} = \mathbf{v}_{\mathrm{sat}} - \mathbf{v}_{\mathrm{atm}}$$
At $400\text{ km}$ equatorial altitude, $v_{\mathrm{atm}} \approx 493.7\text{ m/s}$, reducing $v_{\mathrm{rel}}$ on prograde orbits and increasing $v_{\mathrm{rel}}$ on retrograde orbits.

---

## 6. Drag Acceleration Equations

Aerodynamic drag acceleration (`drag_physics.py`) is:
$$\mathbf{a}_{\mathrm{drag}} = -\frac{1}{2}\,\rho(h)\,C_d\,\frac{A}{m}\,|\mathbf{v}_{\mathrm{rel}}|\,\mathbf{v}_{\mathrm{rel}}$$
Baseline illustrative satellite parameters (`SatelliteDragConfig`): $m = 500\text{ kg}$ (matching Stage 1–4), $C_d = 2.2$, $A = 2.0\text{ m}^2$ ($A/m = 0.004\text{ m}^2/\text{kg}$).

---

## 7. Combined $J_2$ + Drag Model

`total_acceleration_3d_with_drag()` combines Newtonian gravity (`physics_3d.newtonian_acceleration_3d`), optional $J_2$ (`physics_3d.j2_acceleration_3d`, `include_j2`), and optional drag (`drag_physics.drag_acceleration_3d`, `include_drag`):
$$\mathbf{a}_{\mathrm{total}} = \mathbf{a}_{\mathrm{gravity}} + \mathbf{a}_{J2} + \mathbf{a}_{\mathrm{drag}}$$

---

## 8. Numerical Integration Methods

- **Classical RK4 (`rk4_step_drag`):** 4th-order, fixed step ($\Delta t \in \{10, 5\}\text{ s}$), 4 `ode_rhs_evals`/step.
- **Adaptive RK45 (`simulate_rk45_drag`):** Dormand–Prince 5(4), adaptive step ($\text{rtol} \in \{10^{-6}, 10^{-8}, 10^{-10}\}$), `ode_rhs_evals`.
- **Exclusion of ordinary Velocity Verlet:** Standard Velocity Verlet assumes position-only acceleration $\mathbf{a}(\mathbf{r})$ for a separable Hamiltonian. Because $\mathbf{a}_{\mathrm{drag}}(\mathbf{r}, \mathbf{v})$ depends on velocity and dissipates energy, ordinary Velocity Verlet cannot be applied without losing symplecticity and is retained only for conservative $J_2$-only baselines.

---

## 9. Experimental Design

- **Main matrix (77 runs):** $e \in \{0.0, 0.1\} \times i \in \{30^\circ, 45^\circ, 90^\circ\} \times \{10, 50\}$ orbits comparing Newtonian-only, $J_2$-only, and $J_2$+drag (`low`, `nominal`, `high`) using RK45 (`rtol=1e-08`), plus RK4 ($\Delta t = 10, 5\text{ s}$) vs. RK45 ($\text{rtol} = 10^{-6}, 10^{-8}, 10^{-10}$) at $i = 45^\circ$, and a **200-orbit** high-density circular run.
- **Sensitivity sweeps (23 runs):** One-at-a-time variations of $C_d \in \{1.5, 2.2, 3.0\}$, $A \in \{1, 2, 5, 10\}\text{ m}^2$, $m \in \{250, 500, 1000\}\text{ kg}$, $h_0 \in \{300, 350, 400, 500, 600\}\text{ km}$, $e \in \{0.0, 0.1, 0.2\}$, and $i \in \{0^\circ, 30^\circ, 45^\circ, 90^\circ, 180^\circ\}$ over 50 orbits.

---

## 10. Validation Methodology

1. **Power-work balance & numerical drift isolation:** Comparing $\Delta\varepsilon = \varepsilon(t_f) - \varepsilon(0)$ against $\int_0^{t_f} \mathbf{v}_{\mathrm{sat}}\cdot\mathbf{a}_{\mathrm{drag}}\,dt$ at $e=0.0, i=45^\circ$ (50p) shows `(dE - Work)` equals `+64.4427 J/kg` (`rtol=1e-08`), `+1.0621 J/kg` (`1e-10`), and `+0.0099 J/kg` (`1e-12`)—matching the `J2`-only numerical energy drift (`+64.4423`, `+1.0633`, `+0.0112 J/kg`) and confirming that the `64.4 J/kg` offset at `rtol=1e-08` is entirely RK45's non-symplectic truncation drift. Instantaneous central-difference $d\varepsilon/dt$ agrees with $\mathbf{v}_{\mathrm{sat}}\cdot\mathbf{a}_{\mathrm{drag}}$ to `4.324e-06` max relative error (`RK4 dt=0.5s`).
2. **RK45 tolerance convergence:** Relative to `rtol=1e-12` at 50 orbits, final $(\varepsilon, a, h)$ errors shrink monotonically from `(2.421e+04 J/kg, 6,468 m, 5,609 m)` at `1e-06` to `(64.68 J/kg, 17.94 m, 14.83 m)` at `1e-08` and `(1.056 J/kg, 0.295 m, 0.243 m)` at `1e-10`.
3. **Toggle isolation & scaling laws:** `include_drag=False` reproduces Stage-4 $J_2$-only acceleration; `include_j2=False` isolates Newtonian+drag; drag scales linearly with $C_d$, $A$, and $\rho$, and inversely with $m$ (`0.00e+00` relative error), while `RK4` exhibits $\mathcal{O}(\Delta t^4)$ convergence.

---

## 11. Experimental Results

### 11.1 Physics Model Comparison (50 Orbits, $i = 45^\circ$, RK45 `rtol=1e-08`)

| $e$ | Physics | Atm | Osc. $\Delta a$ (m) | $\Delta\varepsilon$ (J/kg) | $\int \mathbf{v}\cdot\mathbf{a}_{\mathrm{drag}}\,dt$ (J/kg) | $\Delta h_z / h_{z,0}$ | $\max |\mathbf{a}_{\mathrm{drag}}|$ ($\text{m/s}^2$) |
|---|---|---|---|---|---|---|---|
| 0.0 | Newtonian | — | $+14.71$ | $+63.95$ | $0.00$ | $+1.086 \times 10^{-6}$ | $0$ |
| 0.0 | $J_2$ only | — | $-4,469.66$ | $+64.44$ | $0.00$ | $+1.093 \times 10^{-6}$ | $0$ |
| 0.0 | $J_2$ + Drag | `low` | $-4,575.93$ | $-313.33$ | $-377.77$ | $-5.168 \times 10^{-6}$ | $1.94 \times 10^{-7}$ |
| 0.0 | $J_2$ + Drag | `nominal` | $-5,028.26$ | $-1,927.17$ | $-1,991.61$ | $-3.191 \times 10^{-5}$ | $1.01 \times 10^{-6}$ |
| 0.0 | $J_2$ + Drag | `high` | $-6,697.11$ | $-7,966.71$ | $-8,031.17$ | $-1.320 \times 10^{-4}$ | $4.07 \times 10^{-6}$ |
| 0.1 | $J_2$ only | — | $-5,529.58$ | $+48.46$ | $0.00$ | $+9.611 \times 10^{-7}$ | $0$ |
| 0.1 | $J_2$ + Drag | `nominal` | $-5,623.56$ | $-208.25$ | $-256.58$ | $-2.952 \times 10^{-6}$ | $9.77 \times 10^{-7}$ |
| 0.1 | $J_2$ + Drag | `high` | $-5,937.49$ | $-1,068.78$ | $-1,116.92$ | $-1.609 \times 10^{-5}$ | $3.93 \times 10^{-6}$ |

*Note:* Osculating $\Delta a$ includes the $\sim -4.47\text{ km}$ ($e=0.0$) / $-5.53\text{ km}$ ($e=0.1$) instantaneous $J_2$ potential oscillation between $t=0$ and $t=50T$. Subtracting the $J_2$-only baseline yields net drag-induced semi-major axis decay of $-558.6\text{ m}$ (`nominal`) and $-2,227.5\text{ m}$ (`high`) for $e=0.0$ over 50 orbits. Over **200 orbits** (`high`, $e=0.0$), net altitude drops by **$-9,686.94\text{ m}$** ($\Delta\varepsilon = -33,274.15\text{ J/kg}$).

### 11.2 RK4 vs. RK45 Numerical Comparison ($e = 0.0, i = 45^\circ$, 50 Orbits, Nominal Drag)

| Method | Config | `ode_rhs_evals` | Osc. $\Delta a$ (m) | $\Delta\varepsilon$ (J/kg) | Runtime (s) |
|---|---|---|---|---|---|
| RK45 | `rtol=1e-06` | 6,284 | $-11,514.35$ | $-26,203.91$ | 0.934 |
| RK45 | `rtol=1e-08` | 16,040 | $-5,028.26$ | $-1,927.17$ | 1.073 |
| RK45 | `rtol=1e-10` | 40,490 | $-5,045.90$ | $-1,990.79$ | 4.321 |
| RK4 | `dt=10s` | 110,900 | $-5,069.51$ | $-1,991.93$ | 8.795 |
| RK4 | `dt=5s` | 221,796 | $-5,034.49$ | $-1,991.85$ | 14.878 |

`RK45 (rtol=1e-06)` introduces severe artificial numerical energy drift ($-24.2\text{ kJ/kg}$ spurious loss), whereas `RK45 (rtol=1e-08)` and `rtol=1e-10` converge to the `RK4 (dt=5s)` physical energy loss ($-1,991.85\text{ J/kg}$) at $4\times$–$14\times$ lower runtime.

---

## 12. Sensitivity Analysis

- **Area-to-mass ratio ($A/m$):** Increasing $A$ from $1.0\text{ m}^2$ ($A/m = 0.002$) to $10.0\text{ m}^2$ ($A/m = 0.020$) scales $\Delta\varepsilon$ linearly from $-929.38\text{ J/kg}$ to $-10,056.08\text{ J/kg}$ (net $\Delta a_{\mathrm{drag}}$ scales from $\sim -279\text{ m}$ to $\sim -2,795\text{ m}$). Halving mass ($250\text{ kg}$) produces the same decay as doubling area ($4.0\text{ m}^2$).
- **Initial altitude:** Lowering initial altitude from $600\text{ km}$ to $300\text{ km}$ increases $\max |\mathbf{a}_{\mathrm{drag}}|$ by $191\times$ ($3.11 \times 10^{-8} \to 5.94 \times 10^{-6}\text{ m/s}^2$) and energy loss from $-0.90\text{ J/kg}$ to $-11,271.81\text{ J/kg}$.
- **Atmospheric co-rotation (inclination sweep):** Moving from prograde ($i = 0^\circ$) to retrograde ($i = 180^\circ$) increases $\max |\mathbf{a}_{\mathrm{drag}}|$ from $1.197 \times 10^{-6}$ to $1.550 \times 10^{-6}\text{ m/s}^2$ ($+29.5\%$) and energy loss from $-2,090.5$ to $-2,726.2\text{ J/kg}$ ($+30.4\%$).
- **Eccentricity domain limit:** At $e = 0.2$ ($r_p = R_E + 400\text{ km}$), apogee reaches $3,785.5\text{ km} > 2,500\text{ km}$, triggering an explicit domain-validation failure as designed.

---

## 13. Limitations

- Single-scale-height exponential atmosphere without solar-cycle, diurnal, or latitudinal density variations.
- Rigid atmospheric co-rotation without zonal/meridional winds.
- Constant $C_d$ and constant cross-sectional area $A$ (no attitude-dependent area or free-molecular flow variation).
- No $J_3/J_4$, third-body (Sun/Moon), or solar radiation pressure perturbations.

---

## 14. Conclusion

Stage 5 successfully couples altitude-dependent co-rotating atmospheric drag with 3-D Newtonian + $J_2$ dynamics. Numerical experiments confirm exact power-work energy dissipation ($\Delta\varepsilon \approx \int \mathbf{v}\cdot\mathbf{a}_{\mathrm{drag}}\,dt$), loss of $h_z$ conservation under drag torque, linear scaling with $A/m$ and $C_d$, strong altitude and co-rotation sensitivity, and the necessity of `rtol <= 1e-08` (or fine-step RK4) to avoid spurious numerical energy drift.

---

## 15. References

1. Vallado, D. A. (2013). *Fundamentals of Astrodynamics and Applications* (4th ed.). Microcosm Press.
2. King-Hele, D. (1987). *Satellite Orbits in an Atmosphere: Theory and Applications*. Blackie & Son.
3. Picone, J. M., Hedin, A. E., Drob, D. P., & Aikin, A. C. (2002). NRLMSISE-00 empirical model of the atmosphere: Statistical comparisons and scientific issues. *Journal of Geophysical Research: Space Physics*, 107(A12), 1468. https://doi.org/10.1029/2002JA009430
4. Curtis, H. D. (2020). *Orbital Mechanics for Engineering Students* (4th ed.). Butterworth-Heinemann.
