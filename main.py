"""Repository-root launcher preserving the Stage 1-6 CLI.

Usage (from repo root):
    python main.py            # 2D circular-orbit simulation
    python main.py --j2       # 3D J2 experiments
    python main.py --drag     # exponential-atmosphere drag experiments
    python main.py --drag --atmosphere nrlmsise00
    python main.py --convergence
    python main.py --comparison

Equivalent package invocation (after `pip install -e .`):
    python -m orbit_sim.main ...
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

if __name__ == "__main__":
    runpy.run_module("orbit_sim.main", run_name="__main__")
