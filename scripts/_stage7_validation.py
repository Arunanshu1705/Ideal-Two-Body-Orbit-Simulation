"""Stage-7 focused validation sweep (not part of experiment matrix).

Computes RK45 event times at rtol 1e-5..1e-9 and RK4 at dt 60/30/15/10 s
for the representative case: 400 km circular, i=45 deg, exponential
nominal, J2+drag, h_reentry=100 km. Writes JSON to
results/reentry/metadata/validation_sweep.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orbit_sim.atmospheres import atmosphere as atm
from orbit_sim.core.config import EARTH_RADIUS
from orbit_sim.integrators import reentry_integrator as ri
from orbit_sim.perturbations import drag_physics as dp
from orbit_sim.three_dimensional import orbits_3d, physics_3d as p3d

OUT = Path(__file__).resolve().parents[1] / "results" / "reentry" / "metadata" / "validation_sweep.json"

st = orbits_3d.classical_elements_to_cartesian(
    EARTH_RADIUS + 400e3, 0.0, np.radians(45.0), 0.7, 0.0, 0.0, mu=p3d.MU)
SAT = dp.SatelliteDragConfig()
AC = atm.get_atmosphere_config("nominal")
T_MAX = 3 * 365.25 * 86400.0

rows = []
for rt in (1e-5, 1e-6, 1e-7, 1e-8, 1e-9):
    t0 = time.perf_counter()
    r = ri.propagate_rk45_reentry(st, T_MAX, rtol=rt, atm_config=AC,
                                  sat_config=SAT)
    alt_ev = (ri.geodetic_altitude_m(r.t_event, r.y_event[:3])
              if np.isfinite(r.t_event) else float("nan"))
    rows.append(dict(method="rk45", config=f"rtol={rt:g}", status=r.status,
                     t_event_s=r.t_event, t_event_days=r.t_event / 86400.0,
                     event_alt_m=alt_ev, nfev=r.nfev,
                     runtime_s=r.runtime_s))
    print("rk45", rt, r.status,
          round(r.t_event / 86400, 4) if np.isfinite(r.t_event) else "-",
          "nfev", r.nfev, flush=True)

for dt in (60.0, 30.0, 15.0, 10.0):
    t0 = time.perf_counter()
    r = ri.propagate_rk4_reentry(st, dt, T_MAX, atm_config=AC, sat_config=SAT)
    alt_ev = (ri.geodetic_altitude_m(r.t_event, r.y_event[:3])
              if np.isfinite(r.t_event) else float("nan"))
    rows.append(dict(method="rk4", config=f"dt={dt:g}s", status=r.status,
                     t_event_s=r.t_event, t_event_days=r.t_event / 86400.0,
                     event_alt_m=alt_ev, nfev=0,
                     runtime_s=r.runtime_s))
    print("rk4", dt, r.status,
          round(r.t_event / 86400, 4) if np.isfinite(r.t_event) else "-",
          flush=True)

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(rows, indent=2))
print("wrote", OUT)
