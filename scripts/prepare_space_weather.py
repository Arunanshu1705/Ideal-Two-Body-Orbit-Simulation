"""Build the processed space-weather CSV from raw NOAA/NCEI KP_AP files.

Reads ``results/space_weather/data/raw/kp_ap_YYYY.txt`` (downloaded by
``scripts/fetch_space_weather.py`` or manually from
https://www.ngdc.noaa.gov/stp/space-weather/geomagnetic-data/INDICES/KP_AP/)
and writes ``results/space_weather/data/space_weather_daily.csv`` plus
``dataset_metadata.json``.

Run:  python scripts/prepare_space_weather.py
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orbit_sim.atmospheres.space_weather import SpaceWeatherSeries

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "space_weather" / "data"
RAW = DATA / "raw"
OUT_CSV = DATA / "space_weather_daily.csv"


def main():
    files = sorted(RAW.glob("kp_ap_*.txt"))
    if not files:
        raise SystemExit(f"no raw KP_AP files in {RAW}")
    series = SpaceWeatherSeries.from_files(files)
    series.to_csv(OUT_CSV)

    meta = {
        "dataset": "NOAA/NCEI KP_AP (GFZ Kp/Ap indices + Ottawa 10.7-cm flux)",
        "source_base": ("https://www.ngdc.noaa.gov/stp/space-weather/"
                        "geomagnetic-data/INDICES/KP_AP/"),
        "raw_files": [f.name for f in files],
        "processed_csv": str(OUT_CSV.relative_to(ROOT)),
        "prepared_utc": datetime.now(timezone.utc).isoformat(),
        "coverage_start": series.start_utc.isoformat(),
        "coverage_end_exclusive": series.end_utc.isoformat(),
        "n_days": int(series.dates.size),
        "units": {
            "f107": "10^-22 W m^-2 Hz^-1 (daily, measured ~1700 UT)",
            "f107a": "81-day centred mean of f107",
            "ap": "dimensionless daily Ap index",
            "ap3h": "dimensionless 3-hourly ap values",
        },
        "notes": [
            "F10.7 flux qualifier '3' (no observation) stored as NaN.",
            "F10.7a recomputed as centred 81-day mean; NaN at edges.",
            "MSIS uses previous-day F10.7 and the 7-element Ap history "
            "(switch 9 = -1).",
        ],
        "summary": series.summary(),
    }
    (DATA / "dataset_metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in
                      ("coverage_start", "coverage_end_exclusive", "n_days")},
                     indent=2))
    print("f107 mean/min/max:",
          series.summary()["f107_mean"], series.summary()["f107_min"],
          series.summary()["f107_max"])
    print("ap mean/max:", series.summary()["ap_mean"],
          series.summary()["ap_max"])
    print(f"wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
