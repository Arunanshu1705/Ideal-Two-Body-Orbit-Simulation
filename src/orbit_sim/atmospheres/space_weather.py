"""Time-varying space-weather (F10.7 / F10.7a / Ap) data handling — Stage 8.

Provides:

- ``SpaceWeatherSeries``: validated daily time series of solar radio flux
  (F10.7), its 81-day centred mean (F10.7a), daily Ap and the eight
  3-hourly Ap values needed by the NRLMSISE-00 Ap-history mode.
- Parsers for the NOAA/NCEI KP_AP fixed-width yearly files (GFZ Kp/Ap
  indices plus Ottawa 10.7-cm flux) and for the project's processed CSV
  schema (see ``CSV_COLUMNS``).
- ``values_at(utc)``: documented piecewise-constant (or optional linear)
  lookup returning exactly the indices NRLMSISE-00 expects, including the
  7-element ``ap_a`` history array and MSIS's previous-day F10.7
  convention.
- ``SpaceWeatherAtmosphereProvider``: ``density(t_s, r_eci)`` provider
  compatible with ``drag_physics``/``reentry_integrator``.

Interpolation policy (documented, not hidden)
---------------------------------------------
F10.7, F10.7a and Ap are *daily or 3-hourly averaged indices*, not
continuously measured quantities. The default ``interp="step"`` policy
holds each day's values constant over that UTC day and each 3-hourly Ap
value constant over its 3-hour interval — no fabricated intra-day
variation. ``interp="linear"`` linearly interpolates the *daily* F10.7
and F10.7a series between successive daily timestamps; Ap and the 3-hourly
history always remain stepwise because they are interval averages.

Boundary policy
---------------
``boundary="raise"`` (default): any lookup outside the series coverage
raises ``EnvironmentDataExhaustedError`` — the integrator reports status
``environment_data_exhausted`` and NO lifetime is fabricated.
``boundary="edge"``: explicitly clamps to the first/last available day's
indices (documented constant-extension; use only for short overshoots).

Missing data are never replaced by arbitrary values: a NaN field needed
by a lookup raises ``EnvironmentDataExhaustedError``.
"""

import csv
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np

from orbit_sim.three_dimensional import earth_frame as ef
from orbit_sim.atmospheres import atmosphere as atm


class EnvironmentDataExhaustedError(RuntimeError):
    """Raised when a simulation requests environmental data outside the
    available series (or at a missing value). Carries the status string
    the re-entry integrators map to ``environment_data_exhausted``."""

    orbit_sim_status = "environment_data_exhausted"


# Processed CSV schema (one row per UTC day).
CSV_COLUMNS = (
    ["date_utc", "f107", "f107a", "ap"]
    + [f"ap_{h:02d}_{h + 3:02d}" for h in range(0, 24, 3)]
)

F107A_WINDOW_DAYS = 81          # centred 81-day mean (MSIS convention)
AP_HISTORY_INTERVALS = 8        # 3-hourly values per day


# ---------------------------------------------------------------------------
# Series container
# ---------------------------------------------------------------------------

def _as_day64(dt):
    """UTC datetime -> np.datetime64[D] (truncates to the UTC day)."""
    dt = ef._as_utc(dt)
    return np.datetime64(dt.date())


def _parse_float(text, name):
    text = str(text).strip()
    if text in ("", "---", "-", "nan", "NaN"):
        return float("nan")
    try:
        v = float(text)
    except ValueError as exc:
        raise ValueError(f"invalid {name} value {text!r}") from exc
    return v


def compute_f107a(f107, window=F107A_WINDOW_DAYS):
    """Centred ``window``-day running mean of daily F10.7.

    Returns an array with NaN wherever the full window is not available
    (edges). Missing (NaN) inputs propagate NaN — never interpolated over.
    """
    f = np.asarray(f107, dtype=float)
    n = f.size
    half = window // 2
    out = np.full(n, np.nan)
    csum = np.concatenate([[0.0], np.cumsum(np.nan_to_num(f, nan=0.0))])
    cnt = np.concatenate([[0], np.cumsum(np.isfinite(f).astype(int))])
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        if hi - lo != window or cnt[hi] - cnt[lo] != window:
            continue  # incomplete window or missing days -> NaN (honest)
        out[i] = (csum[hi] - csum[lo]) / window
    return out


@dataclass
class SpaceWeatherSeries:
    """Validated daily space-weather series.

    dates : (n,) datetime64[D] — strictly consecutive UTC days.
    f107  : (n,) daily 10.7-cm flux [solar flux units, 1e-22 W/m^2/Hz].
    f107a : (n,) 81-day centred mean of f107 (may contain NaN at edges).
    ap    : (n,) daily Ap index (mean of the day's eight 3-hourly ap).
    ap3h  : (n, 8) 3-hourly ap values for intervals
            00-03, 03-06, ..., 21-24 UT.
    """

    dates: np.ndarray
    f107: np.ndarray
    f107a: np.ndarray
    ap: np.ndarray
    ap3h: np.ndarray
    source: str = ""
    interp: str = "step"          # 'step' | 'linear' (daily series only)
    boundary: str = "raise"       # 'raise' | 'edge'
    # Stage 9: optional per-day provenance labels ('definitive',
    # 'preliminary', 'nowcast', 'unknown', 'imputed') and free-form
    # metadata dict (retrieval time, source URLs, imputation report).
    status: object = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.dates = np.asarray(self.dates, dtype="datetime64[D]")
        self.f107 = np.asarray(self.f107, dtype=float)
        self.f107a = np.asarray(self.f107a, dtype=float)
        self.ap = np.asarray(self.ap, dtype=float)
        self.ap3h = np.asarray(self.ap3h, dtype=float)
        if self.ap3h.ndim == 1:
            self.ap3h = self.ap3h.reshape(-1, 1)
        n = self.dates.size
        if not (self.f107.shape == self.f107a.shape == self.ap.shape == (n,)
                and self.ap3h.shape == (n, AP_HISTORY_INTERVALS)):
            raise ValueError(
                "dates, f107, f107a, ap must be length-n and ap3h (n,8)")
        if n < 30:
            raise ValueError("series too short (<30 days) for F10.7a history")
        if self.interp not in ("step", "linear"):
            raise ValueError("interp must be 'step' or 'linear'")
        if self.boundary not in ("raise", "edge"):
            raise ValueError("boundary must be 'raise' or 'edge'")
        # Monotonic, unique, consecutive days (3-hourly history is stored
        # per day, so gaps would silently misalign ap_a).
        if np.any(np.diff(self.dates).astype(int) != 1):
            raise ValueError(
                "dates must be strictly consecutive UTC days "
                "(no gaps, no duplicates)")
        for name, arr, lo, hi, strict_lo in (
            ("f107", self.f107, 0.0, 1000.0, True),
            ("f107a", self.f107a, 0.0, 1000.0, True),
            ("ap", self.ap, 0.0, 400.0, False),
            ("ap3h", self.ap3h, 0.0, 400.0, False),
        ):
            finite = np.isfinite(arr)
            bad = arr[finite] > hi
            bad |= arr[finite] < lo if not strict_lo else arr[finite] <= lo
            if np.any(bad):
                raise ValueError(
                    f"{name} outside physical range "
                    f"({'(' if strict_lo else '['}{lo}, {hi}]")
        if self.status is not None:
            self.status = np.asarray(self.status)
            if self.status.shape != (n,):
                raise ValueError("status must have one label per day")
        if self.meta is None:
            self.meta = {}

    # -- construction -------------------------------------------------
    @classmethod
    def from_arrays(cls, dates, f107, f107a=None, ap=None, ap3h=None,
                    source="", interp="step", boundary="raise",
                    status=None, meta=None):
        """Build a series; f107a/ap3h are derived when not supplied."""
        dates = np.atleast_1d(np.asarray(dates, dtype="datetime64[D]"))
        f107 = np.asarray(f107, dtype=float)
        if f107a is None:
            f107a = compute_f107a(f107)
        else:
            f107a = np.asarray(f107a, dtype=float)
        if ap is None:
            raise ValueError("daily Ap values are required")
        ap = np.asarray(ap, dtype=float)
        if ap3h is None:
            ap3h = np.repeat(ap[:, None] / 8.0, AP_HISTORY_INTERVALS, axis=1)
        return cls(dates=dates, f107=f107, f107a=f107a, ap=ap, ap3h=ap3h,
                   source=source, interp=interp, boundary=boundary,
                   status=status, meta=meta or {})

    @classmethod
    def from_ngdc_kp_ap(cls, text, source="NGDC KP_AP", interp="step",
                        boundary="raise"):
        """Parse NOAA/NCEI KP_AP fixed-width yearly file content.

        Format per ``kp_ap.fmt`` (GFZ Kp/Ap + Ottawa F10.7):
        cols 1-6 date, 32-55 eight 3-hourly ap, 56-58 daily Ap,
        66-70 daily F10.7 (previous-day flux convention handled at
        lookup time), col 71 flux qualifier ('3' = no observation).
        """
        dates, f107, ap, ap3h = [], [], [], []
        for line in text.splitlines():
            line = line.rstrip("\n")
            if len(line) < 71 or not line[:6].strip().isdigit():
                continue
            try:
                y, m, d = int(line[0:2]), int(line[2:4]), int(line[4:6])
                day = datetime(y + 2000 if y < 50 else y, m, d)
            except ValueError:
                continue
            qual = line[70:71].strip()
            f_val = _parse_float(line[65:70], "f107")
            if qual == "3":
                f_val = float("nan")     # no observation; never fabricated
            ap3 = [_parse_float(line[31 + 3 * j:34 + 3 * j], "ap3h")
                   for j in range(AP_HISTORY_INTERVALS)]
            ap_d = _parse_float(line[55:58], "ap")
            dates.append(np.datetime64(day.date()))
            f107.append(f_val)
            ap.append(ap_d)
            ap3h.append(ap3)
        if not dates:
            raise ValueError("no valid records found in KP_AP text")
        series = cls.from_arrays(
            np.array(dates), np.array(f107), ap=np.array(ap),
            ap3h=np.array(ap3h), source=source, interp=interp,
            boundary=boundary)
        return series

    @classmethod
    def from_files(cls, paths, **kw):
        """Concatenate several KP_AP year files (raw or processed)."""
        dates, f107, ap, ap3h = [], [], [], []
        for p in paths:
            text = open(p, "r", encoding="utf-8", errors="replace").read()
            if "date_utc" in text.splitlines()[0]:
                sub = cls.from_csv(p, **{k: v for k, v in kw.items()
                                         if k in ("interp", "boundary")})
                dates.append(sub.dates); f107.append(sub.f107)
                ap.append(sub.ap); ap3h.append(sub.ap3h)
            else:
                sub = cls.from_ngdc_kp_ap(text, **{k: v for k, v in kw.items()
                                                  if k in ("interp",
                                                           "boundary")})
                dates.append(sub.dates); f107.append(sub.f107)
                ap.append(sub.ap); ap3h.append(sub.ap3h)
        dates = np.concatenate(dates); f107 = np.concatenate(f107)
        ap = np.concatenate(ap); ap3h = np.concatenate(ap3h)
        order = np.argsort(dates)
        return cls.from_arrays(dates[order], f107[order],
                               f107a=np.concatenate(
                                   [compute_f107a(f107[order])]),
                               ap=ap[order], ap3h=ap3h[order],
                               source="+".join(str(p) for p in paths), **kw)

    @classmethod
    def from_csv(cls, path, interp="step", boundary="raise"):
        """Load the processed CSV schema (``CSV_COLUMNS``)."""
        dates, f107, f107a, ap, ap3h = [], [], [], [], []
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            missing = [c for c in CSV_COLUMNS if c not in (reader.fieldnames or [])]
            if missing:
                raise ValueError(f"CSV missing columns: {missing}")
            for row in reader:
                dates.append(np.datetime64(row["date_utc"].strip()[:10]))
                f107.append(_parse_float(row["f107"], "f107"))
                f107a.append(_parse_float(row["f107a"], "f107a"))
                ap.append(_parse_float(row["ap"], "ap"))
                ap3h.append([_parse_float(row[c], c) for c in CSV_COLUMNS[4:]])
        arr = lambda x: np.asarray(x, dtype=float)
        return cls.from_arrays(np.array(dates), arr(f107),
                               f107a=arr(f107a) if any(
                                   str(v).strip() not in ("", "nan")
                                   for v in f107a) else None,
                               ap=arr(ap), ap3h=arr(ap3h),
                               source=str(path), interp=interp,
                               boundary=boundary)

    def to_csv(self, path):
        """Write the processed CSV schema."""
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(CSV_COLUMNS)
            for i in range(len(self.dates)):
                row = [str(self.dates[i]),
                       f"{self.f107[i]:.1f}",
                       ("" if not np.isfinite(self.f107a[i])
                        else f"{self.f107a[i]:.2f}"),
                       f"{self.ap[i]:.0f}"]
                row += [f"{v:.0f}" for v in self.ap3h[i]]
                w.writerow(row)

    # -- lookup ---------------------------------------------------------
    def _day_to_utc(self, day64):
        d = day64.astype("datetime64[D]").astype(object)  # datetime.date
        return datetime(d.year, d.month, d.day, tzinfo=timezone.utc)

    @property
    def start_utc(self):
        return self._day_to_utc(self.dates[0])

    @property
    def end_utc(self):
        """Exclusive end: 00:00 UTC of the day after the last record."""
        return self._day_to_utc(self.dates[-1]) + timedelta(days=1)

    def _day_index(self, utc):
        """Index of the UTC day containing ``utc``; boundary policy applied."""
        utc = ef._as_utc(utc)
        day = _as_day64(utc)
        i = int(np.searchsorted(self.dates, day))
        n = self.dates.size
        first, last = self.dates[0], self.dates[-1]
        if day < first or day > last:
            if self.boundary == "edge":
                i = 0 if day < first else n - 1
            else:
                raise EnvironmentDataExhaustedError(
                    f"requested UTC {utc.isoformat()} outside series "
                    f"[{self.start_utc.date()}, {self.end_utc.date()})")
        elif i >= n:
            if self.boundary == "edge":
                i = n - 1
            else:
                raise EnvironmentDataExhaustedError(
                    f"requested UTC {utc.isoformat()} beyond last record")
        return i, utc

    def _daily_value(self, arr, i, frac, name):
        """Step or linear lookup of a daily series at fractional index."""
        if self.interp == "linear":
            i0 = int(np.clip(math.floor(frac), 0, arr.size - 2))
            w = frac - i0
            v = arr[i0] * (1 - w) + arr[i0 + 1] * w
        else:
            v = arr[i]
        if not np.isfinite(v):
            raise EnvironmentDataExhaustedError(
                f"missing {name} value at index {i} (no substitution)")
        return float(v)

    def values_at(self, utc):
        """Return the NRLMSISE-00 environmental inputs for ``utc``.

        Returns dict with keys:
            f107   : daily F10.7 for the PREVIOUS UTC day (MSIS convention)
            f107a  : 81-day centred mean centred on the current day
            ap     : daily Ap for the current UTC day
            ap_a   : 7-element Ap history array (MSIS flags[9]=-1 format):
                     [daily Ap, current 3-hr ap, -3h, -6h, -9h,
                      mean(ap, 12-33h prior), mean(ap, 36-57h prior)]
            utc    : timezone-aware UTC datetime
            day_index : integer index into the series
        """
        i, utc = self._day_index(utc)
        day0 = self.dates[i].astype("datetime64[s]").astype(np.int64)
        utc_s = int((utc - datetime(1970, 1, 1, tzinfo=timezone.utc)
                     ).total_seconds())
        frac = (utc_s - day0) / 86400.0 + i  # fractional day index

        # f107: previous-day flux (NRLMSISE-00 convention).
        if i == 0 and self.boundary != "edge":
            raise EnvironmentDataExhaustedError(
                "insufficient history: F10.7 requires the previous day")
        i_f107 = max(0, i - 1)
        # For linear interp, shift the fractional position back one day.
        frac_f107 = frac - 1.0 if self.interp == "linear" else None

        f107 = self._daily_value(self.f107, i_f107,
                                 frac_f107 if frac_f107 is not None else i_f107,
                                 "f107")
        f107a = self._daily_value(self.f107a, i, frac, "f107a")
        ap = self._daily_value(self.ap, i, frac, "ap")

        # 3-hourly Ap history (always stepwise — interval averages).
        k = min(7, max(0, (utc.hour * 60 + utc.minute) // 180))
        flat = self.ap3h.reshape(-1)
        j_now = i * AP_HISTORY_INTERVALS + k
        need = j_now - (2 * AP_HISTORY_INTERVALS + 3)  # down to -57h-3h
        if need < 0:
            if self.boundary == "edge":
                j_now = need + AP_HISTORY_INTERVALS * 4  # pad by clamping below
            else:
                raise EnvironmentDataExhaustedError(
                    "insufficient 3-hourly Ap history at series start")
        j0 = max(0, j_now)
        hist = flat[max(0, j_now - 20):j_now + 1]
        if hist.size < 21:
            if self.boundary != "edge":
                raise EnvironmentDataExhaustedError(
                    "insufficient 3-hourly Ap history")
            hist = np.pad(hist, (21 - hist.size, 0), mode="edge")
        h = hist[-21:]  # slots j_now-20 .. j_now
        ap_a = [
            ap,
            float(h[20]),
            float(h[19]),
            float(h[18]),
            float(h[17]),
            float(np.mean(h[13:21])),   # 12-33 h prior (8 intervals)
            float(np.mean(h[5:13])),    # 36-57 h prior (8 intervals)
        ]
        if not all(np.isfinite(ap_a)):
            raise EnvironmentDataExhaustedError(
                "missing Ap history values (no substitution)")
        out = {"f107": f107, "f107a": f107a, "ap": ap,
               "ap_a": ap_a, "utc": utc, "day_index": i}
        if self.status is not None:
            out["status"] = str(self.status[i])
        return out

    def summary(self):
        s = {
            "source": self.source,
            "coverage_start": self.start_utc.isoformat(),
            "coverage_end": self.end_utc.isoformat(),
            "n_days": int(self.dates.size),
            "f107_mean": float(np.nanmean(self.f107)),
            "f107_min": float(np.nanmin(self.f107)),
            "f107_max": float(np.nanmax(self.f107)),
            "f107a_mean": float(np.nanmean(self.f107a)),
            "ap_mean": float(np.nanmean(self.ap)),
            "ap_max": float(np.nanmax(self.ap)),
            "interp": self.interp,
            "boundary": self.boundary,
        }
        if self.status is not None:
            vals, counts = np.unique(self.status, return_counts=True)
            s["status_counts"] = {str(v): int(c)
                                  for v, c in zip(vals, counts)}
        return s


# ---------------------------------------------------------------------------
# Dynamic atmosphere provider
# ---------------------------------------------------------------------------

class SpaceWeatherAtmosphereProvider:
    """NRLMSISE-00 density provider driven by a SpaceWeatherSeries.

    ``density(t_s, r_eci)`` evaluates the model at the *current*
    sub-satellite geodetic point and the UTC epoch ``epoch + t_s`` with
    time-varying F10.7/F10.7a/Ap (including the 7-element Ap history via
    MSIS switch 9 = -1). Atmospheric co-rotation is handled by the drag
    model exactly as for the constant-input provider.

    Unlike ``NRLMSISE00AtmosphereProvider`` there is no fixed-location
    mode: the whole point is position- and time-dependent evaluation.
    """

    def __init__(self, series, epoch, *, method="gtd7d",
                 use_ap_history=True):
        if not isinstance(series, SpaceWeatherSeries):
            raise TypeError("series must be a SpaceWeatherSeries")
        self.series = series
        self.epoch = ef._as_utc(epoch)
        if self.epoch < series.start_utc or self.epoch >= series.end_utc:
            raise EnvironmentDataExhaustedError(
                f"epoch {self.epoch.isoformat()} outside series coverage "
                f"[{series.start_utc.date()}, {series.end_utc.date()})")
        if method not in ("gtd7", "gtd7d"):
            raise ValueError("method must be 'gtd7' or 'gtd7d'")
        self.method = method
        self.use_ap_history = bool(use_ap_history)
        # MSIS switch array: switch 0 MUST be 0 (it selects cm-3 output —
        # a documented NRLMSISE-00 gotcha), switches 1-23 standard-on,
        # switch 9 = -1 selects the ap_a history array instead of the
        # daily-ap approximation.
        self._flags = [0] + [1] * 23
        self._flags[9] = -1

    @property
    def name(self):
        return f"nrlmsise00:space-weather({self.series.interp})"

    def utc_at(self, t_s):
        return self.epoch + timedelta(seconds=float(t_s))

    def env_at(self, t_s):
        """Environmental indices at propagation time t_s (seconds)."""
        return self.series.values_at(self.utc_at(t_s))

    def geodetic_point(self, t_s, r_eci):
        return ef.geodetic_from_eci(r_eci, self.epoch, float(t_s))

    def density(self, t_s, r_vec, state_out=None):
        """Total mass density rho [kg/m^3] at (t_s, r_vec)."""
        t_s = float(t_s)
        env = self.env_at(t_s)
        lat, lon, alt = self.geodetic_point(t_s, r_vec)
        state = atm.nrlmsise00_state(
            env["utc"], alt, lat, lon,
            f107=env["f107"], f107a=env["f107a"], ap=env["ap"],
            ap_a=env["ap_a"] if self.use_ap_history else None,
            flags=self._flags if self.use_ap_history else None,
            method=self.method,
        )
        if state_out is not None:
            state_out.update(state)
            state_out["space_weather"] = {
                "f107": env["f107"], "f107a": env["f107a"],
                "ap": env["ap"], "ap_a": env["ap_a"],
                "status": env.get("status"),
            }
        return state["rho_kg_m3"]
