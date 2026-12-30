"""Stage 9: fetch extended space-weather raw datasets (reproducible).

Downloads authoritative raw files into ``results/space_weather/data/raw/``
with SHA-256 checksums and retrieval timestamps.  Existing files are NOT
overwritten unless ``--force`` is given; pass ``--only NAME`` to fetch a
single file.  Works offline if all files already exist (reports SKIP).

Sources
-------
GFZ Potsdam (geomagnetic indices authoritative origin):
  * Kp_ap_Ap_SN_F107_since_1932.txt  hybrid nowcast+definitive daily file
  * Kp_ap_Ap_SN_F107_nowcast.txt     last ~30 days (same hybrid values)
  * Kp_ap_nowcast.txt                3-hourly Kp/ap nowcast, last ~30 days
NOAA SWPC (near-real-time nowcast):
  * daily-solar-indices.txt          DSD.txt, last ~30 days, observed F10.7
  * noaa-planetary-k-index.json      3-hourly Kp/ap nowcast, last ~8 days
  * f107_cm_flux.json                hourly observed F10.7, recent days
NOAA/NCEI (historical archive, ends 2018-04 — kept for overlap checks):
  * KP_AP/{year}                     yearly fixed-width files 2015-2018

Usage:
    python scripts/fetch_extended_space_weather.py [--force] [--only NAME]
"""

import argparse
import hashlib
import json
import ssl
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "space_weather" / "data" / "raw"
META = ROOT / "results" / "space_weather" / "data" / "fetch_metadata_extended.json"

GFZ_BASE = "https://kp.gfz-potsdam.de/fileadmin/files_for_gfz_cms/"
SWPC = "https://services.swpc.noaa.gov"
NGDC = ("https://www.ngdc.noaa.gov/stp/space-weather/geomagnetic-data/"
        "INDICES/KP_AP/{year}")

SOURCES = {
    "gfz_since_1932": GFZ_BASE + "Kp_ap_Ap_SN_F107_since_1932.txt",
    "gfz_nowcast_30d": GFZ_BASE + "Kp_ap_Ap_SN_F107_nowcast.txt",
    "gfz_kp_ap_nowcast_3h": GFZ_BASE + "Kp_ap_nowcast.txt",
    "swpc_dsd": SWPC + "/text/daily-solar-indices.txt",
    "swpc_planetary_k": SWPC + "/products/noaa-planetary-k-index.json",
    "swpc_f107_flux": SWPC + "/json/f107_cm_flux.json",
}
for y in range(2015, 2019):
    SOURCES[f"ngdc_kp_ap_{y}"] = NGDC.format(year=y)

GFZ_DOI = ("https://datapub.gfz.de/download/10.5880.Kp.0001/"
           "{sub}/{fname}")
for y in range(2019, 2027):
    SOURCES[f"gfz_wdc_def_{y}"] = GFZ_DOI.format(
        sub="Kp_definitive", fname=f"Kp_def{y}.wdc")
    SOURCES[f"gfz_wdc_now_{y}"] = GFZ_DOI.format(
        sub="Kp_nowcast", fname=f"Kp_now{y}.wdc")


def _ctx():
    # GFZ's certificate chain is incomplete for some clients; NOAA is
    # unaffected.  We keep verification ON for NOAA and use an unverified
    # context only for the GFZ host (documented limitation).
    return ssl.create_default_context()


def _ctx_gfz():
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def fetch(name, url):
    ctx = _ctx_gfz() if "gfz-potsdam" in url else _ctx()
    req = urllib.request.Request(url, headers={"User-Agent": "orbit-sim/9"})
    with urllib.request.urlopen(req, timeout=120, context=ctx) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true",
                    help="re-download even if the file exists")
    ap.add_argument("--only", default=None, help="fetch a single source")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    meta = {}
    if META.exists():
        meta = json.loads(META.read_text())
    results = {}
    for name, url in SOURCES.items():
        if args.only and name != args.only:
            continue
        fname = {
            "gfz_since_1932": "gfz_kp_ap_Ap_SN_F107_since_1932.txt",
            "gfz_nowcast_30d": "gfz_kp_ap_Ap_SN_F107_nowcast.txt",
            "gfz_kp_ap_nowcast_3h": "gfz_kp_ap_nowcast.txt",
            "swpc_dsd": "swpc_daily_solar_indices.txt",
            "swpc_planetary_k": "swpc_planetary_k_index.json",
            "swpc_f107_flux": "swpc_f107_cm_flux.json",
            "gfz_wdc_def_2019": "Kp_def2019.wdc",
        }.get(name, name + ".txt")
        if name.startswith("gfz_wdc_def_"):
            fname = f"Kp_def{name.rsplit('_', 1)[1]}.wdc"
        elif name.startswith("gfz_wdc_now_"):
            fname = f"Kp_now{name.rsplit('_', 1)[1]}.wdc"
        path = RAW / fname
        if path.exists() and not args.force:
            results[name] = {"file": fname, "status": "skipped_exists",
                             "bytes": path.stat().st_size}
            print(f"SKIP {name} -> {fname} (exists)")
            continue
        try:
            data = fetch(name, url)
        except Exception as exc:  # report, never fabricate
            results[name] = {"file": fname, "status": "error",
                             "error": str(exc)}
            print(f"ERR  {name}: {exc}")
            continue
        path.write_bytes(data)
        sha = hashlib.sha256(data).hexdigest()
        meta[fname] = {
            "url": url,
            "retrieved_utc": datetime.now(timezone.utc).isoformat(),
            "sha256": sha, "bytes": len(data),
        }
        results[name] = {"file": fname, "status": "downloaded",
                         "bytes": len(data), "sha256": sha}
        print(f"OK   {name} -> {fname} ({len(data)} bytes)")
    META.write_text(json.dumps(meta, indent=2))
    summary = ROOT / "results" / "space_weather" / "data" / "fetch_report.json"
    summary.write_text(json.dumps(
        {"fetched_utc": datetime.now(timezone.utc).isoformat(),
         "results": results}, indent=2))
    n_err = sum(1 for r in results.values() if r["status"] == "error")
    print(f"\n{len(results)} sources, {n_err} errors -> {summary}")
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
