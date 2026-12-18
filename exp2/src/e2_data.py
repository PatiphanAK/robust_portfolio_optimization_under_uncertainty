"""Exp 2 data: Kenneth French industry portfolios (daily, value-weighted) -> weekly log returns.

Rules (same spirit as exp1/src/data.py):
  * the downloaded zip is stored unchanged with its sha256 and download time;
  * the FIRST table of the file (Average Value Weighted Returns -- Daily) is used;
  * missing codes (-99.99, -999) are NaN, and any NaN inside the sample is an error (no filling);
  * daily simple returns are compounded within each W-FRI week: r_week = sum log(1 + r_day);
    a week without any trading day is dropped and reported; labels after `end` are dropped,
    so the last (partial) week of 2003 is not used;
  * the Exp 1 Yahoo universe is loaded with the Exp 1 loader itself (replication only).
"""
from __future__ import annotations
import datetime as dt
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import e2_paths
import data as D                                  # Exp 1 data module (unchanged)
from config import CFG as EXP1_CFG               # Exp 1 universe (unchanged)
from e2_config import Config2, FRENCH_FILES

DATA_DIR = e2_paths.EXP2 / "data" / "french"
FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{name}_CSV.zip"
DataError = D.DataError


# ---------------------------------------------------------------- download / cache
def download_french(name: str, dest: Path | None = None, timeout: int = 60) -> Path:
    dest = dest or DATA_DIR
    dest.mkdir(parents=True, exist_ok=True)
    url = FRENCH_URL.format(name=name)
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib (research script)"})
    raw = urllib.request.urlopen(req, timeout=timeout).read()
    zipfile.ZipFile(io.BytesIO(raw)).testzip()            # raises on a broken archive
    path = dest / f"{name}_CSV.zip"
    D._atomic_write_text(path.with_suffix(".meta.json"), json.dumps({
        "url": url, "downloaded_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}, indent=2))
    tmp = path.with_suffix(".zip.tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)
    return path


def parse_french_daily(src) -> pd.DataFrame:
    """Daily simple returns (decimals) of the first (value-weighted) table of a French CSV zip.

    `src` is a path to the zip, raw zip bytes, or the CSV text itself.
    """
    if isinstance(src, (str, Path)) and str(src).endswith(".zip"):
        src = Path(src).read_bytes()
    if isinstance(src, bytes):
        zf = zipfile.ZipFile(io.BytesIO(src))
        names = [n for n in zf.namelist() if n.lower().endswith((".csv", ".txt"))] or zf.namelist()
        text = zf.read(names[0]).decode("latin-1")
    else:
        text = str(src)
    lines = text.splitlines()
    try:
        title = next(i for i, l in enumerate(lines) if "value weighted" in l.lower())
    except StopIteration:
        title = -1                                      # no title: first header line is used
    h = next(i for i, l in enumerate(lines) if i > title and l.strip().startswith(","))
    cols = [c.strip() for c in lines[h].split(",")[1:]]
    dates, vals = [], []
    for l in lines[h + 1:]:
        parts = [p.strip() for p in l.split(",")]
        if not parts[0].isdigit() or len(parts[0]) != 8:
            break                                       # end of the first table
        if len(parts) - 1 != len(cols):
            raise DataError(f"row {parts[0]}: {len(parts) - 1} values for {len(cols)} columns")
        dates.append(parts[0]); vals.append(parts[1:])
    if not dates:
        raise DataError("no daily rows found in the French file")
    df = pd.DataFrame(np.array(vals, dtype=float), columns=cols,
                      index=pd.to_datetime(dates, format="%Y%m%d"))
    df.index.name = "Date"
    df = df.mask(df.isin([-99.99, -999.0]))           # French missing codes
    if not df.index.is_monotonic_increasing or df.index.duplicated().any():
        raise DataError("daily dates are not strictly increasing")
    return df / 100.0


def french_weekly_log_returns(daily: pd.DataFrame, start: str, end: str, week_rule="W-FRI",
                              min_weeks: int | None = None, verbose=True) -> pd.DataFrame:
    """Compound daily simple returns into weekly log returns (W-FRI labels, inclusive end)."""
    x = daily.loc[start:end]
    if x.empty:
        raise DataError(f"no daily data in {start} .. {end}")
    if x.isna().any().any():
        bad = x.isna().sum()
        raise DataError(f"missing daily returns inside the sample (refusing to fill): "
                        f"{bad[bad > 0].to_dict()}")
    if (x <= -1).any().any():
        raise DataError("daily return <= -100%")
    lg = np.log1p(x)
    g = lg.resample(week_rule)
    wk, n = g.sum(), g.count().min(axis=1)
    empty = n == 0
    if empty.any() and verbose:
        print(f"  note: {int(empty.sum())} week(s) without trading dropped: "
              f"{[str(d.date()) for d in wk.index[empty]]}", flush=True)
    wk = wk[~empty]
    wk = wk.loc[: pd.Timestamp(end)]                    # drop a trailing partial week after `end`
    if not np.isfinite(wk.values).all():
        raise DataError("non-finite weekly returns")
    if min_weeks is not None and len(wk) < min_weeks:
        raise DataError(f"only {len(wk)} weekly returns, need {min_weeks}")
    return wk


def french_check(daily: pd.DataFrame, R: pd.DataFrame) -> dict:
    """Loader report only (shape, dates, NaNs, trading days per week). No model is fitted."""
    lg = np.log1p(daily.loc[R.index[0] - pd.Timedelta(days=7): R.index[-1]])
    days = lg.iloc[:, 0].resample("W-FRI").count()
    days = days[days > 0]
    return {"daily_shape": list(daily.shape), "daily_first": str(daily.index[0].date()),
            "daily_last": str(daily.index[-1].date()), "daily_nan_total": int(daily.isna().sum().sum()),
            "columns": list(daily.columns),
            "weekly_shape": list(R.shape), "weekly_first": str(R.index[0].date()),
            "weekly_last": str(R.index[-1].date()), "weekly_nan": int(R.isna().sum().sum()),
            "trading_days_per_week": {int(k): int(v) for k, v in days.value_counts().sort_index().items()},
            "weekly_logret_mean_pct": (100 * R.mean()).round(3).to_dict(),
            "weekly_logret_std_pct": (100 * R.std()).round(3).to_dict(),
            "weekly_min_pct": round(100 * float(R.min().min()), 2),
            "weekly_max_pct": round(100 * float(R.max().max()), 2)}


# ---------------------------------------------------------------- entry point
def load_returns(cfg2: Config2, refresh: bool = False, synthetic_weeks: int = 600,
                 synthetic_d: int = 12, synthetic_seed: int = 1):
    """Weekly log returns R (T x d) and a metadata dict for the configured source."""
    src = cfg2.source
    if src == "synthetic":
        tick = [f"S{j:02d}" for j in range(synthetic_d)]
        R = D.synthetic_returns(cfg2.base_cfg(tick), n_weeks=synthetic_weeks, seed=synthetic_seed)
        return R, {"source": "SYNTHETIC - pipeline test only, never report",
                   "weeks": synthetic_weeks, "d": synthetic_d, "seed": synthetic_seed}
    if src == "yahoo":
        base = cfg2.base_cfg(EXP1_CFG.tickers)               # the Exp 1 universe
        px = D.ensure_prices(base, refresh=refresh)
        R = D.weekly_log_returns(px, base)
        mp = D.DATA_DIR / "prices_daily.meta.json"
        meta = json.loads(mp.read_text()) if mp.exists() else {}
        meta = {"source": "Yahoo (Exp 1 sample) - REPLICATION ONLY, not confirmatory",
                "downloaded_utc": meta.get("downloaded_utc"), "first": meta.get("first"),
                "last": meta.get("last")}
        return R, meta
    if src not in FRENCH_FILES:
        raise ValueError(f"unknown source {src!r}")
    name = FRENCH_FILES[src]
    path = DATA_DIR / f"{name}_CSV.zip"
    if refresh or not path.exists():
        download_french(name)
    daily = parse_french_daily(path)
    R = french_weekly_log_returns(daily, cfg2.french_start, cfg2.french_end, cfg2.week_rule,
                                  min_weeks=cfg2.train_window + 1)
    mp = path.with_suffix(".meta.json")
    meta = json.loads(mp.read_text()) if mp.exists() else {}
    meta.update({"source": f"Kenneth French Data Library: {name} (value-weighted, daily -> W-FRI)",
                 "file": str(path.relative_to(e2_paths.ROOT))})
    return R, meta


def data_hash(R: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(R.values, dtype=np.float64).tobytes())
    h.update("|".join(map(str, R.columns)).encode())
    h.update("|".join(str(d.date()) for d in R.index).encode())
    return h.hexdigest()[:10]
