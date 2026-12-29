"""Download NOAA/NCEI KP_AP yearly files into results/space_weather/data/raw/.

Source: https://www.ngdc.noaa.gov/stp/space-weather/geomagnetic-data/INDICES/KP_AP/
(GFZ Kp/Ap indices + Ottawa 10.7-cm solar flux, fixed-width format).

Run:  python scripts/fetch_space_weather.py
Then: python scripts/prepare_space_weather.py
"""

import datetime
import json
import pathlib
import urllib.request

BASE = ("https://www.ngdc.noaa.gov/stp/space-weather/geomagnetic-data/"
        "INDICES/KP_AP/")
YEARS = ["2015", "2016", "2017", "2018"]
OUT = pathlib.Path(__file__).resolve().parents[1] / \
    "results" / "space_weather" / "data" / "raw"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"source": BASE,
            "retrieved_utc": datetime.datetime.now(
                datetime.timezone.utc).isoformat(),
            "files": {}}
    for y in YEARS:
        data = urllib.request.urlopen(BASE + y, timeout=30).read()
        (OUT / f"kp_ap_{y}.txt").write_bytes(data)
        meta["files"][y] = {"bytes": len(data),
                            "lines": len(data.decode(
                                errors="replace").splitlines())}
        print(y, len(data), "bytes")
    (OUT.parent / "fetch_metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
