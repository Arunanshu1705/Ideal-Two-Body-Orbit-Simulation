"""Publication-quality scientific visualization for the orbit simulation.

All plotting functions accept ``SimulationResult`` objects (or the analysis
dicts produced by ``analysis.analyze_trajectory``) — they never re-run the
simulation. Figures are saved as PNG at 300 DPI under ``results/plots/``.

Display conventions:
    - trajectory axes in kilometres (km)
    - time axes in hours (h); raw data remain in SI seconds
    - energy is the *specific* relative orbital energy epsilon [J/kg]
    - angular momentum is the *specific* value h = x*vy - y*vx [m^2/s]
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend; safe for CLI/CI

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from orbit_sim.core import analysis
from orbit_sim.core.config import EARTH_RADIUS

RESULTS_DIR = Path(__file__).resolve().parents[3] / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

M_TO_KM = 1.0e-3
S_TO_H = 1.0 / 3600.0

EULER_KW = dict(color="#d62728", label="Euler", linewidth=1.2, alpha=0.9)
RK4_KW = dict(color="#1f77b4", label="RK4", linewidth=1.2, alpha=0.9)


def _time_hours(result):
    return result.time * S_TO_H


def _xy_km(result):
    return result.positions[:, 0] * M_TO_KM, result.positions[:, 1] * M_TO_KM


def save_figure(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def new_fig():
    fig, ax = plt.subplots(figsize=(7.0, 5.5))
    return fig, ax


def plot_trajectory(euler_result, rk4_result, path=None):
    """Graph 1: Earth + both trajectories, equal aspect, km units."""
    path = Path(path) if path else PLOTS_DIR / "trajectory.png"
    fig, ax = new_fig()

    earth = Circle((0.0, 0.0), EARTH_RADIUS * M_TO_KM,
                   color="#1a5276", alpha=0.95, zorder=3)
    ax.add_patch(earth)
    ax.plot(0.0, 0.0, marker="o", color="#0b2b3d", markersize=3, zorder=4)

    for res, kw in ((euler_result, EULER_KW), (rk4_result, RK4_KW)):
        x, y = _xy_km(res)
        ax.plot(x, y, **kw)
        ax.plot(x[0], y[0], marker="s", markersize=5,
                color=kw["color"], zorder=4)

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_title("Satellite orbital trajectories (400 km circular orbit)")
    ax.legend(loc="upper right")
    ax.grid(True, linestyle=":", alpha=0.6)
    return save_figure(fig, path)


def _series(result):
    """Return (time_h, epsilon, h) arrays for one result."""
    a = analysis.analyze_trajectory(result)
    return _time_hours(result), a["epsilon"], a["h"]


def plot_energy(euler_result, rk4_result, path=None):
    """Graph 2: specific orbital energy epsilon(t) [J/kg]."""
    path = Path(path) if path else PLOTS_DIR / "energy.png"
    fig, ax = new_fig()
    for res, kw in ((euler_result, EULER_KW), (rk4_result, RK4_KW)):
        t, eps, _ = _series(res)
        ax.plot(t, eps, **kw)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Specific orbital energy  $\\epsilon$  (J/kg)")
    ax.set_title("Specific orbital energy vs. time")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    return save_figure(fig, path)


def plot_relative_energy_error(euler_result, rk4_result, path=None):
    """Graph 3: |epsilon(t)-epsilon(0)| / |epsilon(0)|."""
    path = Path(path) if path else PLOTS_DIR / "relative_energy_error.png"
    fig, ax = new_fig()
    for res, kw in ((euler_result, EULER_KW), (rk4_result, RK4_KW)):
        t, eps, _ = _series(res)
        rel = np.abs(eps - eps[0]) / abs(eps[0])
        ax.plot(t, rel, **kw)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Relative energy error  $|\\epsilon(t)-\\epsilon(0)|/|\\epsilon(0)|$")
    ax.set_title("Relative specific-energy error vs. time")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.set_yscale("log")
    return save_figure(fig, path)


def plot_angular_momentum(euler_result, rk4_result, path=None):
    """Graph 4: specific angular momentum h(t) = x*vy - y*vx [m^2/s]."""
    path = Path(path) if path else PLOTS_DIR / "angular_momentum.png"
    fig, ax = new_fig()
    for res, kw in ((euler_result, EULER_KW), (rk4_result, RK4_KW)):
        t, _, h = _series(res)
        ax.plot(t, h, **kw)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Specific angular momentum  $h = x v_y - y v_x$  (m$^2$/s)")
    ax.set_title("Specific angular momentum vs. time")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    return save_figure(fig, path)


def plot_relative_angular_momentum_error(euler_result, rk4_result, path=None):
    """Graph 5: |h(t)-h(0)| / |h(0)|."""
    path = (Path(path) if path
            else PLOTS_DIR / "relative_angular_momentum_error.png")
    fig, ax = new_fig()
    for res, kw in ((euler_result, EULER_KW), (rk4_result, RK4_KW)):
        t, _, h = _series(res)
        rel = np.abs(h - h[0]) / abs(h[0])
        ax.plot(t, rel, **kw)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Relative angular-momentum error  "
                  "$|h(t)-h(0)|/|h(0)|$")
    ax.set_title("Relative specific-angular-momentum error vs. time")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.set_yscale("log")
    return save_figure(fig, path)


def plot_all(euler_result, rk4_result, out_dir=None):
    """Generate all five figures; return dict of name -> path."""
    out_dir = Path(out_dir) if out_dir else PLOTS_DIR
    return {
        "trajectory": plot_trajectory(euler_result, rk4_result,
                                      out_dir / "trajectory.png"),
        "energy": plot_energy(euler_result, rk4_result,
                              out_dir / "energy.png"),
        "relative_energy_error": plot_relative_energy_error(
            euler_result, rk4_result,
            out_dir / "relative_energy_error.png"),
        "angular_momentum": plot_angular_momentum(
            euler_result, rk4_result,
            out_dir / "angular_momentum.png"),
        "relative_angular_momentum_error":
            plot_relative_angular_momentum_error(
                euler_result, rk4_result,
                out_dir / "relative_angular_momentum_error.png"),
    }
