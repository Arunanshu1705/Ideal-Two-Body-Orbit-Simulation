"""Physical constants and simulation parameters.

All quantities are in SI units:
    - masses in kilograms (kg)
    - distances in meters (m)
    - times in seconds (s)
    - velocities in meters per second (m/s)
"""

# --- Physical constants (SI) ---
G = 6.67430e-11            # gravitational constant, m^3 kg^-1 s^-2
EARTH_MASS = 5.972e24      # kg
EARTH_RADIUS = 6.371e6     # m
SATELLITE_MASS = 500.0     # kg

# --- Simulation parameters (SI) ---
INITIAL_ALTITUDE = 400e3   # m above Earth's surface
INITIAL_RADIUS = EARTH_RADIUS + INITIAL_ALTITUDE  # m, geocentric distance

# --- Integrator-comparison experiment settings (research stage) ---
# Fixed-step sweep for explicit Euler and classical RK4 (seconds).
COMPARISON_FIXED_STEP_DTS = [60.0, 30.0, 10.0, 5.0, 1.0]
# Relative tolerances for adaptive Dormand-Prince RK45.
COMPARISON_RK45_RTOLS = [1e-6, 1e-8, 1e-10]
# Timing repetitions per configuration (plus one warm-up run).
COMPARISON_N_REPEATS = 5
# Baseline simulated duration in orbital periods.
COMPARISON_PERIODS = 2.0
# Position-error thresholds (relative to r0) for the
# accuracy-vs-runtime threshold experiment.
COMPARISON_ERROR_THRESHOLDS = [1.0, 1e-1, 1e-3, 1e-5, 1e-7]
