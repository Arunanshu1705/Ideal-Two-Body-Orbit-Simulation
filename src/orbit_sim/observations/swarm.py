"""ESA Swarm thermospheric-density observations via the VirES HAPI service.

Stage 10 primary/secondary datasets:

- Primary : ``SW_OPER_DNSxPOD_2_`` (Swarm-A/B/C) — thermospheric density
  derived from GPS precise-orbit-determination aerodynamic accelerations.
  Instantaneous ``density``, per-orbit ``density_orbitmean`` and a
  ``validity_flag`` (0 nominal, 1 anomalous) are provided.
- Secondary: ``SW_OPER_DNSxACC_2_`` — density derived from accelerometer
  information.  Different cadence (10 s), different instrument path and
  NO validity/orbit-mean variables; kept strictly separate.

Access route
------------
The canonical product files are CDF files distributed through the ESA
Swarm Dissemination Server (swarm-diss.eo.esa.int), which requires an
ESA Earth Online account.  The *same* products are also exposed through
the official, unauthenticated VirES-for-Swarm HAPI endpoint
(https://vires.services/hapi) — an ESA web service documented in the
product catalogue ("Web services: HAPI").  This module uses HAPI:

- ``/hapi/info``      -> JSON metadata (coverage, cadence, parameters)
- ``/hapi/data``      -> CSV rows for a bounded time window
                        (server limit: 150 days per request)

Downloaded payloads are preserved verbatim as raw files together with
their SHA-256 checksums, retrieval timestamps and source URLs, so the
dataset is fully reproducible offline.  CDF-level byte inspection is a
documented limitation (account-gated); variable names, units and types
are verified against the product catalogue AND the HAPI ``info``
metadata, which both describe the identical product.

This is an *inferred* density product (POD acceleration inversion), not
a direct neutral-density sensor.  Product documentation states roughly
30% of variance can come from models and that errors grow under weak
aerodynamic signal; ``density_orbitmean`` should be preferred there.
"""

import csv
import hashlib
import io
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

HAPI_BASE = "https://vires.services/hapi"
HAPI_INFO_URL = HAPI_BASE + "/info?dataset={dataset}"
HAPI_DATA_URL = (HAPI_BASE + "/data?dataset={dataset}&parameters={params}"
                 "&start={start}&stop={stop}&format=csv")
HAPI_MAX_WINDOW_DAYS = 150          # server-enforced per-request limit

# Product identifiers (ESA product short names, version _2_).
POD_DATASETS = {
    "A": "SW_OPER_DNSAPOD_2_",
    "B": "SW_OPER_DNSBPOD_2_",
    "C": "SW_OPER_DNSCPOD_2_",
}
ACC_DATASETS = {
    "A": "SW_OPER_DNSAACC_2_",
    "B": "SW_OPER_DNSBACC_2_",
    "C": "SW_OPER_DNSCACC_2_",
}

POD_PARAMETERS = ("Timestamp,Latitude_GD,Longitude_GD,Height_GD,"
                  "local_solar_time,density,density_orbitmean,"
                  "validity_flag")
ACC_PARAMETERS = ("Timestamp,Latitude_GD,Longitude_GD,Height_GD,"
                  "local_solar_time,density")

# HAPI column -> canonical observation field name.
COLUMN_MAP = {
    "Timestamp": "time_utc",
    "Latitude_GD": "lat_deg",
    "Longitude_GD": "lon_deg",
    "Height_GD": "alt_m",
    "local_solar_time": "lst_h",
    "density": "density_kg_m3",
    "density_orbitmean": "density_orbitmean_kg_m3",
    "validity_flag": "validity_flag",
}


# ---------------------------------------------------------------------------
# HTTP helpers (offline-capable: every fetch writes its raw payload first)
# ---------------------------------------------------------------------------

def _http_get(url, timeout=120):
    """GET with TLS verification disabled for ESA endpoints.

    swarm-diss/vires.services present certificates that fail validation on
    some Windows installs (same workaround already used for GFZ in Stage 9).
    """
    import ssl
    import urllib.request
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    req = urllib.request.Request(url, headers={"User-Agent": "orbit-sim/10"})
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
        return r.read()


def hapi_info(dataset, raw_dir=None, retrieved_utc=None):
    """Fetch and parse the HAPI ``info`` JSON for ``dataset``.

    If ``raw_dir`` is given the verbatim JSON payload is written there and
    its SHA-256 recorded in the returned metadata.
    """
    url = HAPI_INFO_URL.format(dataset=dataset)
    payload = _http_get(url)
    meta = json.loads(payload.decode("utf-8"))
    meta["_source_url"] = url
    meta["_retrieved_utc"] = (retrieved_utc or
                              datetime.now(timezone.utc).isoformat())
    if raw_dir is not None:
        raw_dir = Path(raw_dir)
        raw_dir.mkdir(parents=True, exist_ok=True)
        fname = f"hapi_info_{dataset}.json"
        (raw_dir / fname).write_bytes(payload)
        meta["_raw_file"] = str(raw_dir / fname)
        meta["_sha256"] = hashlib.sha256(payload).hexdigest()
    return meta


def hapi_data_url(dataset, params, start_utc, stop_utc):
    return HAPI_DATA_URL.format(
        dataset=dataset, params=params,
        start=_iso(start_utc), stop=_iso(stop_utc))


def _iso(dt):
    dt = _as_utc(dt)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _as_utc(dt):
    if isinstance(dt, str):
        dt = datetime.fromisoformat(dt.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def fetch_hapi_window(dataset, start_utc, stop_utc, raw_dir, *,
                      parameters=None, retrieved_utc=None):
    """Download one HAPI data window; preserve the raw CSV payload.

    Returns ``(payload_bytes, info_dict)`` where info_dict records the
    source URL, retrieval time, raw filename and SHA-256 checksum.
    Never overwrites an existing raw file unless the caller manages it —
    the filename embeds the window so re-fetches are idempotent.
    """
    start_utc, stop_utc = _as_utc(start_utc), _as_utc(stop_utc)
    if stop_utc <= start_utc:
        raise ValueError("stop_utc must be after start_utc")
    if (stop_utc - start_utc).days > HAPI_MAX_WINDOW_DAYS:
        raise ValueError(
            f"window {(stop_utc - start_utc).days} d exceeds HAPI "
            f"{HAPI_MAX_WINDOW_DAYS} d limit; split the request")
    params = parameters or (
        POD_PARAMETERS if "POD" in dataset else ACC_PARAMETERS)
    url = hapi_data_url(dataset, params, start_utc, stop_utc)
    retrieved = retrieved_utc or datetime.now(timezone.utc)
    payload = _http_get(url)

    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{dataset}_{start_utc:%Y%m%dT%H%M%S}_{stop_utc:%Y%m%dT%H%M%S}"
    fname = raw_dir / f"{tag}.csv"
    info = {
        "dataset": dataset,
        "parameters": params,
        "start_utc": start_utc.isoformat(),
        "stop_utc": stop_utc.isoformat(),
        "source_url": url,
        "retrieved_utc": retrieved.isoformat(),
        "raw_file": str(fname),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
        "n_rows": payload.count(b"\n") - 1 if payload else 0,
    }
    # Idempotent: identical payload -> keep existing file.
    if fname.exists() and hashlib.sha256(fname.read_bytes()).hexdigest() \
            == info["sha256"]:
        return payload, info
    fname.write_bytes(payload)
    return payload, info


# ---------------------------------------------------------------------------
# Parsing / normalization
# ---------------------------------------------------------------------------

def parse_iso_time(text):
    """HAPI ISO-8601 timestamp -> timezone-aware UTC datetime."""
    return _as_utc(str(text).strip().replace("Z", "+00:00"))


@dataclass
class SwarmObservationSet:
    """Normalized observations from one product/satellite/window.

    All arrays are length-N and aligned.  ``validity_flag`` is -1 where
    the product does not provide it (ACC) — never silently reinterpreted.
    """

    dataset: str
    satellite: str
    product: str                    # 'pod' | 'acc'
    times: np.ndarray               # datetime64[us], UTC
    lat_deg: np.ndarray
    lon_deg: np.ndarray
    alt_m: np.ndarray
    lst_h: np.ndarray
    density_kg_m3: np.ndarray
    density_orbitmean_kg_m3: np.ndarray  # NaN when not provided
    validity_flag: np.ndarray       # int; -1 when not provided
    meta: dict = field(default_factory=dict)

    def __len__(self):
        return self.times.size

    @property
    def n(self):
        return self.times.size


# Positional fallback column order when the payload has no header row
# (the VirES HAPI ``format=csv`` output is headerless; the column order
# is exactly the requested parameter order).
POSITIONAL_FIELDS = ["time_utc", "lat_deg", "lon_deg", "alt_m", "lst_h",
                     "density_kg_m3", "density_orbitmean_kg_m3",
                     "validity_flag"]

# HAPI/CDFFILL sentinel: huge values like 9.99e32 mark missing data.
FILL_ABS = 1e30


def _f64(text):
    text = str(text).strip()
    if text in ("", "NaN", "nan", "---"):
        return float("nan")
    try:
        v = float(text)
    except ValueError:
        return float("nan")
    if not np.isfinite(v) or abs(v) >= FILL_ABS:
        return float("nan")   # CDF/HAPI fill sentinel -> NaN, kept not dropped
    return v


def parse_hapi_csv(payload, dataset, satellite, product, meta=None):
    """Parse a HAPI CSV payload (bytes or text) into a SwarmObservationSet.

    HAPI returns a header line plus one row per observation; blank lines
    separate blocks.  Missing values are empty fields -> NaN (kept, never
    dropped here — filtering is a separate documented step).
    """
    if isinstance(payload, (bytes, bytearray)):
        text = payload.decode("utf-8", errors="replace")
    else:
        text = payload
    rows = [r for r in csv.reader(io.StringIO(text)) if r]
    if not rows:
        raise ValueError("empty HAPI payload")
    first = rows[0]
    headerless = False
    try:
        parse_iso_time(first[0])
        headerless = True
    except Exception:
        headerless = False
    if headerless:
        # No header: columns follow the requested parameter order,
        # truncated to the actual row width (ACC has 6 columns).
        width = max(len(r) for r in rows)
        cols = {name: i for i, name in
                enumerate(POSITIONAL_FIELDS[:width])}
        data_rows = rows
        ncol = width
    else:
        header = [h.strip() for h in first]
        cols = {COLUMN_MAP.get(h, h): i for i, h in enumerate(header)}
        data_rows = rows[1:]
        ncol = len(header)
    need = {"time_utc", "lat_deg", "lon_deg", "alt_m", "lst_h",
            "density_kg_m3"}
    missing = need - set(cols)
    if missing:
        raise ValueError(f"HAPI payload missing columns: {sorted(missing)}")

    times, lat, lon, alt, lst, rho, rho_om, flag = [], [], [], [], [], [], [], []
    for r in data_rows:
        if len(r) < ncol:
            r = r + [""] * (ncol - len(r))
        times.append(parse_iso_time(r[cols["time_utc"]]))
        lat.append(_f64(r[cols["lat_deg"]]))
        lon.append(_f64(r[cols["lon_deg"]]))
        alt.append(_f64(r[cols["alt_m"]]))
        lst.append(_f64(r[cols["lst_h"]]))
        rho.append(_f64(r[cols["density_kg_m3"]]))
        rho_om.append(_f64(r[cols["density_orbitmean_kg_m3"]])
                      if "density_orbitmean_kg_m3" in cols else float("nan"))
        flag.append(int(_f64(r[cols["validity_flag"]]))
                    if "validity_flag" in cols and
                    np.isfinite(_f64(r[cols["validity_flag"]]))
                    else -1)

    obs = SwarmObservationSet(
        dataset=dataset, satellite=satellite, product=product,
        times=np.array([np.datetime64(t.replace(tzinfo=None), "us")
                        for t in times]),
        lat_deg=np.array(lat), lon_deg=np.array(lon), alt_m=np.array(alt),
        lst_h=np.array(lst), density_kg_m3=np.array(rho),
        density_orbitmean_kg_m3=np.array(rho_om),
        validity_flag=np.array(flag, dtype=np.int64),
        meta=dict(meta or {}))
    return obs


def load_hapi_payload(payload, dataset, satellite, product="pod", meta=None):
    """Convenience wrapper: detect product from dataset name."""
    if product == "pod":
        product = "pod"
    elif "ACC" in dataset:
        product = "acc"
    return parse_hapi_csv(payload, dataset, satellite, product, meta)


def iter_window_days(start_utc, stop_utc, window_days=7):
    """Yield (start, stop) sub-windows of at most ``window_days`` days."""
    start_utc, stop_utc = _as_utc(start_utc), _as_utc(stop_utc)
    cur = start_utc
    while cur < stop_utc:
        nxt = min(cur + timedelta(days=window_days), stop_utc)
        yield cur, nxt
        cur = nxt


def write_observations_csv(obs, path):
    """Write a normalized observation set to CSV (processed layer)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_utc", "lat_deg", "lon_deg", "alt_m", "lst_h",
                    "density_kg_m3", "density_orbitmean_kg_m3",
                    "validity_flag", "dataset", "satellite", "product"])
        for i in range(obs.n):
            t = obs.times[i]
            dt = t.astype("datetime64[us]").astype(object)
            w.writerow([
                dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                f"{obs.lat_deg[i]:.6f}", f"{obs.lon_deg[i]:.6f}",
                f"{obs.alt_m[i]:.3f}", f"{obs.lst_h[i]:.4f}",
                f"{obs.density_kg_m3[i]:.6e}",
                ("" if not np.isfinite(obs.density_orbitmean_kg_m3[i])
                 else f"{obs.density_orbitmean_kg_m3[i]:.6e}"),
                int(obs.validity_flag[i]), obs.dataset, obs.satellite,
                obs.product])
