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
