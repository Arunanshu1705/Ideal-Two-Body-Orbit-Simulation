"""Stage 9 figures: extended space-weather dataset and experiments.

Reads ``results/space_weather/data/processed/*.csv``, the source
comparison JSONs, and ``results/space_weather_extended/`` outputs.
All times UTC; F10.7 in solar flux units; Ap/ap dimensionless;
densities kg/m^3; lifetimes days to the 100 km interface.
"""

import csv
import json
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from orbit_sim.atmospheres import space_weather_sources as src

ROOT = Path(__file__).resolve().parents[3]
SW8 = ROOT / "results" / "space_weather"
OUT = ROOT / "results" / "space_weather_extended"
PROC = SW8 / "data" / "processed"
RAW = SW8 / "data" / "raw"
PLOTS = OUT / "plots"
CSV8 = SW8 / "csv"
TRAJ8 = SW8 / "trajectories"

EPOCH_WINDOWS = [
    ("2015-2018", date(2015, 1, 1), date(2018, 12, 31)),
    ("2019-2021", date(2019, 1, 1), date(2021, 12, 31)),
    ("2022-2024", date(2022, 1, 1), date(2024, 12, 31)),
    ("recent", date(2025, 1, 1), date(2026, 12, 31)),
]


def _records(name="space_weather_sim.csv"):
    return src.read_extended_csv(PROC / name)


def _arr(recs, field):
    return np.array([getattr(r, field) for r in recs], dtype=float)


def _dates(recs):
    return [r.date for r in recs]


def _save(fig, name):
    PLOTS.mkdir(parents=True, exist_ok=True)
    p = PLOTS / name
    fig.tight_layout()
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def _xlabels(ax, recs, step=365):
    xs = [str(d)[:10] for d in _dates(recs)]
    idx = list(range(0, len(xs), step))
    ax.set_xticks(idx)
    ax.set_xticklabels([xs[i] for i in idx], rotation=30, ha="right",
                       fontsize=8)


# 1. Extended daily F10.7 -------------------------------------------------
def plot_01_f107():
    recs = _records("space_weather_canonical.csv")
    f = _arr(recs, "f107_obs")
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(range(len(f)), f, ".", ms=1.5, color="tab:blue",
            label="F10.7 observed (GFZ/DRAO)")
    miss = np.where(~np.isfinite(f))[0]
    if len(miss):
        ax.plot(miss, np.full(len(miss), np.nanmin(f[::10])), "rx",
                ms=5, label="missing (NaN preserved)")
    ax.set_ylabel("F10.7 [sfu]")
    ax.set_xlabel("day index from 2010-01-01 (UTC)")
    ax.set_title("Extended daily observed F10.7 — GFZ Potsdam canonical")
    ax.legend(); ax.grid(alpha=0.3); _xlabels(ax, recs, 730)
    return _save(fig, "01_extended_f107.png")


# 2. F10.7a ----------------------------------------------------------------
def plot_02_f107a():
    recs = _records("space_weather_sim.csv")
    # recompute f107a via arrays for consistency with series
    a = src.records_to_arrays(recs)
    order = np.argsort(a["dates"])
    f107a = a["f107a"][order]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(f107a, lw=1.0, color="tab:green")
    ax.set_ylabel("F10.7a [sfu]")
    ax.set_xlabel("day index from 2010-01-01 (UTC)")
    ax.set_title("81-day centred mean F10.7 (valid only with full window)")
    ax.grid(alpha=0.3); _xlabels(ax, recs, 730)
    return _save(fig, "02_extended_f107a.png")


# 3. Daily Ap ---------------------------------------------------------------
def plot_03_ap():
    recs = _records()
    ap = _arr(recs, "ap_daily")
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.step(range(len(ap)), ap, where="post", lw=0.8, color="tab:red")
    ax.set_ylabel("Ap")
    ax.set_xlabel("day index from 2010-01-01 (UTC)")
    ax.set_title("Daily Ap — GFZ Potsdam (definitive + provisional tail)")
    ax.grid(alpha=0.3); _xlabels(ax, recs, 730)
    return _save(fig, "03_extended_ap_daily.png")


# 4. Three-hourly ap heatmap (recent 2 years) -------------------------------
def plot_04_ap3h():
    recs = _records()
    recent = [r for r in recs if r.date >= date(2025, 1, 1)]
    mat = np.array([list(r.ap3h) for r in recent])
    fig, ax = plt.subplots(figsize=(12, 4))
    im = ax.imshow(mat.T, aspect="auto", origin="lower", cmap="viridis",
                   extent=[0, len(recent), 0, 8])
    ax.set_yticks(range(9)); ax.set_yticklabels(
        [f"{h:02d}-{h+3:02d}" for h in range(0, 24, 3)] + ["24"])
    ax.set_xlabel("day index from 2025-01-01 (UTC)")
    ax.set_title("Three-hourly ap history (8 intervals per UTC day)")
    fig.colorbar(im, ax=ax, label="ap")
    _xlabels(ax, recent, 90)
    return _save(fig, "04_ap3h_heatmap.png")


# 5-6. Epoch activity panels ------------------------------------------------
def _epoch_bars(recs, field, ylabel, title, fname):
    d = _dates(recs)
    v = _arr(recs, field)
    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=False)
    for ax, (name, d0, d1) in zip(axes, EPOCH_WINDOWS):
        m = np.array([(x >= d0) & (x <= d1) for x in d])
        idx = np.where(m)[0]
        ax.plot(idx, v[m], lw=0.7)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{name} epoch", fontsize=10)
        ax.grid(alpha=0.3)
        ax.set_xlim(idx[0], idx[-1])
    fig.suptitle(title)
    fig.tight_layout()
    return _save(fig, fname)


def plot_05_solar_epochs():
    recs = _records()
    a = src.records_to_arrays(recs)
    order = np.argsort(a["dates"])
    f107a = a["f107a"][order]
    f107 = a["f107"][order]
    d = [recs[i].date for i in order]
    fig, axes = plt.subplots(4, 1, figsize=(11, 9))
    for ax, (name, d0, d1) in zip(axes, EPOCH_WINDOWS):
        m = np.array([(x >= d0) & (x <= d1) for x in d])
        idx = np.where(m)[0]
        ax.plot(idx, f107[m], ".", ms=1.5, label="F10.7 obs")
        ax.plot(idx, f107a[m], "-", lw=1.0, label="F10.7a")
        ax.set_ylabel("F10.7 [sfu]"); ax.set_title(name, fontsize=10)
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
        ax.set_xlim(idx[0], idx[-1])
    fig.suptitle("Solar activity across historical epochs (UTC)")
    fig.tight_layout()
    return _save(fig, "05_solar_epochs.png")


def plot_06_geomag_epochs():
    recs = _records()
    return _epoch_bars(recs, "ap_daily", "Ap",
                      "Geomagnetic activity (daily Ap) across epochs",
                      "06_geomag_epochs.png")


# 7. NOAA vs GFZ -------------------------------------------------------------
def plot_07_noaa_vs_gfz():
    path = SW8 / "source_comparison" / "ngdc_vs_gfz_overlap.json"
    if not path.exists():
        return None
    cmp_ = json.loads(path.read_text())
    # index-level bar of mean abs diffs
    fields = list(cmp_["fields"].keys())
    means = [cmp_["fields"][f]["mean_abs_diff"] for f in fields]
    maxs = [cmp_["fields"][f]["max_abs_diff"] for f in fields]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(fields))
    ax.bar(x - 0.2, means, 0.4, label="mean |diff|")
    ax.bar(x + 0.2, maxs, 0.4, label="max |diff|")
    ax.set_xticks(x); ax.set_xticklabels(fields, rotation=15)
    ax.set_ylabel("absolute difference")
    ax.set_title("NOAA/NCEI KP_AP vs GFZ Potsdam — 2015-01-01..2018-04-30 "
                 "overlap (n=%d days)" % cmp_["n_overlap"])
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    return _save(fig, "07_noaa_vs_gfz.png")


# 8. Observed vs adjusted F10.7 ---------------------------------------------
def plot_08_obs_vs_adj():
    recs = [r for r in _records("space_weather_canonical.csv")
            if np.isfinite(r.f107_obs) and np.isfinite(r.f107_adj)]
    obs = _arr(recs, "f107_obs"); adj = _arr(recs, "f107_adj")
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    axes[0].plot(obs, ".", ms=1, label="F10.7 observed")
    axes[0].plot(adj, ".", ms=1, label="F10.7 adjusted")
    axes[0].set_ylabel("F10.7 [sfu]"); axes[0].legend()
    axes[0].set_title("Observed vs adjusted F10.7 (kept separate)")
    axes[0].grid(alpha=0.3)
    diff = obs - adj
    axes[1].plot(diff, lw=0.6, color="tab:purple")
    axes[1].axhline(0, color="k", lw=0.5)
    axes[1].set_ylabel("obs - adj [sfu]")
    axes[1].set_xlabel("day index from 2010-01-01 (UTC)")
    axes[1].grid(alpha=0.3)
    _xlabels(axes[1], recs, 730)
    return _save(fig, "08_f107_obs_vs_adj.png")


# 9. Definitive vs provisional ------------------------------------------------
def plot_09_definitive_vs_provisional():
    path = SW8 / "source_comparison" / "wdc_nowcast_vs_definitive_full.json"
    if not path.exists():
        return None
    cmp_ = json.loads(path.read_text())
    years = sorted(int(y) for y in cmp_)
    mean_d = [cmp_[str(y)]["ap3h"]["mean_abs_diff"] for y in years]
    max_d = [cmp_[str(y)]["ap3h"]["max_abs_diff"] for y in years]
    chg = [cmp_[str(y)]["n_days_changed"] for y in years]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    axes[0].bar(years, mean_d, label="mean |ap3h diff|")
    axes[0].bar(years, max_d, alpha=0.5, label="max |ap3h diff|")
    axes[0].set_ylabel("ap difference"); axes[0].legend()
    axes[0].set_title("GFZ nowcast-as-issued vs definitive (WDC archives)")
    axes[0].grid(alpha=0.3, axis="y")
    axes[1].bar(years, chg, color="tab:orange")
    axes[1].set_ylabel("days changed"); axes[1].set_xlabel("year")
    axes[1].set_ylim(0, 370); axes[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    return _save(fig, "09_definitive_vs_provisional.png")


# 10. Missing-data coverage ---------------------------------------------------
def plot_10_missing():
    recs = _records("space_weather_canonical.csv")
    d = _dates(recs)
    miss = np.array([not np.isfinite(r.f107_obs) for r in recs])
    status = np.array([r.status for r in recs])
    fig, ax = plt.subplots(figsize=(12, 3.4))
    colors = {"definitive": 0.85, "definitive_geomag": 0.65,
              "preliminary": 0.45, "nowcast": 0.25, "unknown": 0.1}
    y = np.array([colors.get(s, 0.5) for s in status])
    ax.fill_between(range(len(d)), 0, y, step="post", color="tab:blue",
                    alpha=0.5, label="record status (dark=definitive)")
    if miss.any():
        ax.plot(np.where(miss)[0], np.full(miss.sum(), 1.02), "r|",
                ms=8, label="missing F10.7")
    ax.set_ylim(0, 1.15); ax.set_ylabel("provenance")
    ax.set_xlabel("day index from 2010-01-01 (UTC)")
    ax.set_title("Data-quality coverage: status and missing F10.7 days")
    ax.legend(loc="upper right", fontsize=8); ax.grid(alpha=0.3)
    _xlabels(ax, recs, 730)
    return _save(fig, "10_missing_data_coverage.png")


# 11. Source coverage timeline --------------------------------------------------
def plot_11_coverage_timeline():
    spans = [
        ("NOAA/NCEI KP_AP (Stage 8)", date(2015, 1, 1), date(2018, 4, 30),
         "tab:gray"),
        ("GFZ canonical (Kp/ap/Ap/F10.7)", date(2010, 1, 1),
         date(2026, 12, 28), "tab:blue"),
        ("GFZ definitive geomag (D=2)", date(2010, 1, 1),
         date(2026, 6, 30), "tab:green"),
        ("SWPC nowcast (DSD+K idx)", date(2026, 11, 29),
         date(2026, 12, 29), "tab:red"),
        ("GFZ WDC nowcast archive", date(2019, 1, 1),
         date(2026, 10, 31), "tab:orange"),
    ]
    fig, ax = plt.subplots(figsize=(12, 3.5))
    for i, (name, d0, d1, c) in enumerate(spans):
        ax.barh(i, (d1 - d0).days, left=d0.toordinal(), height=0.6,
                color=c, alpha=0.8)
        ax.text(d0.toordinal(), i, " " + name, va="center", fontsize=8)
    ax.set_yticks([])
    ax.set_xlabel("UTC date")
    ax.set_title("Dataset source coverage timeline")
    import datetime as _dt
    ticks = [_dt.date(2010, 1, 1), _dt.date(2012, 1, 1),
             _dt.date(2014, 1, 1), _dt.date(2016, 1, 1),
             _dt.date(2018, 1, 1), _dt.date(2020, 1, 1),
             _dt.date(2022, 1, 1), _dt.date(2024, 1, 1),
             _dt.date(2026, 1, 1)]
    ax.set_xticks([t.toordinal() for t in ticks])
    ax.set_xticklabels([str(t)[:4] for t in ticks])
    ax.grid(alpha=0.3, axis="x")
    return _save(fig, "11_source_coverage_timeline.png")


# 12. Lifetime comparison across epochs ----------------------------------------
def plot_12_lifetimes():
    path = OUT / "csv" / "extended_lifetime_metrics.csv"
    if not path.exists():
        return None
    rows = list(csv.DictReader(open(path, newline="")))
    s8rows = list(csv.DictReader(open(CSV8 / "lifetime_metrics.csv",
                                      newline="")))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    tags = [r["tag"] for r in rows]
    vals = [float(r["t_event_days"]) if r["t_event_days"] != "nan"
            else np.nan for r in rows]
    statuses = [r["status"] for r in rows]
    colors = ["tab:green" if s == "reentry" else "tab:red"
              for s in statuses]
    ax.bar(tags, vals, color=colors)
    for i, (t, s) in enumerate(zip(tags, statuses)):
        ax.text(i, (vals[i] if np.isfinite(vals[i]) else 0) + 8,
                s.replace("environment_data_", "env_"), ha="center",
                fontsize=7, rotation=0)
    # Stage 8 D reference (NOAA series, same physics)
    ref = [r for r in s8rows if r["tag"] == "D_tvarying_aphistory"]
    if ref:
        ax.axhline(float(ref[0]["t_event_days"]), ls="--", color="k",
                   label=f"Stage 8 NOAA run ({float(ref[0]['t_event_days']):.0f} d)")
        ax.legend(fontsize=8)
    ax.set_ylabel("time to 100 km [days]")
    ax.set_title("Re-entry lifetimes across historical epochs "
                 "(red = not reentered / exhausted)")
    ax.grid(alpha=0.3, axis="y")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=8)
    return _save(fig, "12_lifetime_epochs.png")


# 13. Density comparison --------------------------------------------------------
def plot_13_density():
    p1 = OUT / "csv" / "provider_density_comparison.csv"
    p2 = OUT / "csv" / "f107_source_density.csv"
    if not (p1.exists() and p2.exists()):
        return None
    rows = list(csv.DictReader(open(p1, newline="")))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for alt in sorted({float(r["alt_km"]) for r in rows}):
        sub = [r for r in rows if float(r["alt_km"]) == alt]
        t = [float(r["t_days"]) for r in sub]
        rd = [float(r["rel_diff"]) * 100 for r in sub]
        axes[0].plot(t, rd, "-o", ms=4, label=f"{alt:.0f} km")
    axes[0].axhline(0, color="k", lw=0.5)
    axes[0].set_xlabel("days since epoch"); axes[0].set_ylabel("rel. diff [%]")
    axes[0].set_title("GFZ vs NOAA/NCEI density (same orbit)")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

    rows2 = list(csv.DictReader(open(p2, newline="")))
    dates = sorted({r["date"] for r in rows2})
    variants = ["gfz_observed", "gfz_adjusted", "noaa_ottawa"]
    x = np.arange(len(dates))
    for v in variants:
        vals = []
        for d in dates:
            m = [r for r in rows2 if r["date"] == d and r["variant"] == v]
            vals.append(float(m[0]["rho_400km"]) if m else np.nan)
        axes[1].plot(x, np.array(vals) * 1e12, "-o", ms=4, label=v)
    axes[1].set_xticks(x); axes[1].set_xticklabels(dates, rotation=30,
                                                 ha="right", fontsize=7)
    axes[1].set_ylabel("rho at 400 km [1e-12 kg/m^3]")
    axes[1].set_title("F10.7 product choice -> density (constant Ap)")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, "13_density_comparison.png")


# 14. Orbital altitude decay -----------------------------------------------------
def _load_traj_any(name):
    for d in (OUT / "trajectories", TRAJ8):
        p = d / f"{name}.csv"
        if p.exists():
            rows = list(csv.DictReader(open(p, newline="")))
            return {k: np.array([float(r[k]) for r in rows])
                    for k in rows[0]}
    return None


def plot_14_decay():
    trajs = {}
    for name in ("C_epoch_recent", "C_epoch_2022_2024",
                 "D_tvarying_aphistory"):
        t = _load_traj_any(name)
        if t is not None:
            trajs[name] = t
    if not trajs:
        return None
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for name, t in trajs.items():
        days = t["time_s"] / 86400.0
        ax.plot(days, t["altitude_m"] / 1e3, lw=0.8, label=name)
    ax.axhline(100, color="r", ls="--", lw=0.8, label="100 km interface")
    ax.set_xlabel("days since epoch"); ax.set_ylabel("altitude [km]")
    ax.set_title("Orbital altitude decay — extended dataset runs")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    return _save(fig, "14_altitude_decay.png")


# 15. Data-quality summary ---------------------------------------------------------
def plot_15_quality():
    recs = _records("space_weather_canonical.csv")
    status = [r.status for r in recs]
    counts = {}
    for s in status:
        counts[s] = counts.get(s, 0) + 1
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(list(counts), list(counts.values()),
                color=["tab:green", "tab:olive", "tab:orange", "tab:red",
                       "tab:gray"][:len(counts)])
    axes[0].set_ylabel("days"); axes[0].set_title("Record status counts")
    axes[0].tick_params(axis="x", rotation=20, labelsize=8)
    axes[0].grid(alpha=0.3, axis="y")
    # flag counts
    flagc = {}
    for r in recs:
        for fl in r.quality_flags:
            flagc[fl] = flagc.get(fl, 0) + 1
    if flagc:
        axes[1].bar(list(flagc), list(flagc.values()), color="tab:purple")
        axes[1].set_ylabel("days"); axes[1].set_title("Quality flags")
        axes[1].tick_params(axis="x", rotation=20, labelsize=8)
        axes[1].grid(alpha=0.3, axis="y")
    fig.suptitle("Extended dataset data-quality summary "
                 "(2010-01-01 .. 2026-12-28)")
    fig.tight_layout()
    return _save(fig, "15_data_quality_summary.png")


def run_all():
    made = []
    for fn in (plot_01_f107, plot_02_f107a, plot_03_ap, plot_04_ap3h,
               plot_05_solar_epochs, plot_06_geomag_epochs,
               plot_07_noaa_vs_gfz, plot_08_obs_vs_adj,
               plot_09_definitive_vs_provisional, plot_10_missing,
               plot_11_coverage_timeline, plot_12_lifetimes,
               plot_13_density, plot_14_decay, plot_15_quality):
        p = fn()
        if p:
            made.append(p.name)
            print("wrote", p.name, flush=True)
        else:
            print("skipped (missing input)", fn.__name__, flush=True)
    return made


if __name__ == "__main__":
    run_all()
