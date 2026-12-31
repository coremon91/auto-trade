"""Binance USDT-M public data: monthly/daily archives for backtests, REST for paper trading. No API key."""
from __future__ import annotations

import io
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

ARCHIVE = "https://data.binance.vision/data/futures/um"
REST = "https://fapi.binance.com"
COLS = ["ts", "o", "h", "l", "c", "v"]


_local = threading.local()


def http_get(url: str, **kw) -> requests.Response:
    """requests.get with one kept-alive connection per thread, retried when the connection drops."""
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    for a in range(5):
        try:
            return _local.s.get(url, timeout=30, **kw)
        except requests.ConnectionError:
            if a == 4:
                raise
            time.sleep(2 ** a)


def _zip(url: str) -> pd.DataFrame | None:
    for a in range(5):
        try:
            r = http_get(url)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                raw = z.read(z.namelist()[0]).decode()
            return pd.read_csv(io.StringIO(raw), header=None if raw[0].isdigit() else 0)
        except (requests.RequestException, zipfile.BadZipFile):
            if a == 4:
                raise
            time.sleep(2 ** a)


def _months(a: date, z: date) -> list[date]:
    out, d = [], a.replace(day=1)
    while d <= z:
        out.append(d)
        d = (d + timedelta(days=32)).replace(day=1)
    return out


def _ms(s: pd.Series) -> pd.Series:
    s = s.astype("int64")
    return s.where(s < 10**14, s // 1000)


def archive_klines(sym: str, itv: str, start: date, end: date) -> pd.DataFrame:
    def month(m: date):
        df = _zip(f"{ARCHIVE}/monthly/klines/{sym}/{itv}/{sym}-{itv}-{m:%Y-%m}.zip")
        if df is not None:
            return [df]
        last = min(end, (m + timedelta(days=32)).replace(day=1) - timedelta(days=1))
        days = [m + timedelta(days=k) for k in range((last - m).days + 1)]
        return [_zip(f"{ARCHIVE}/daily/klines/{sym}/{itv}/{sym}-{itv}-{d:%Y-%m-%d}.zip") for d in days]

    with ThreadPoolExecutor(8) as ex:
        parts = [x.iloc[:, :6].set_axis(COLS, axis=1) for ps in ex.map(month, _months(start, end)) for x in ps if x is not None]
    df = pd.concat(parts, ignore_index=True)
    df["ts"] = _ms(df["ts"])
    return df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def archive_funding(sym: str, start: date, end: date) -> pd.DataFrame:
    with ThreadPoolExecutor(8) as ex:
        parts = [x for x in ex.map(lambda m: _zip(f"{ARCHIVE}/monthly/fundingRate/{sym}/{sym}-fundingRate-{m:%Y-%m}.zip"),
                                   _months(start, end)) if x is not None]
    df = pd.concat([x.iloc[:, [0, -1]].set_axis(["ts", "rate"], axis=1) for x in parts], ignore_index=True)
    df["ts"] = _ms(df["ts"])
    return df


def funding_map(df: pd.DataFrame) -> dict[int, float]:
    """Keyed by the 15m bar that opens at the funding time (stamps can be a few ms late)."""
    return {int(t) // 900_000 * 900_000: float(r) for t, r in zip(df["ts"], df["rate"])}


def load(root: str, start: date, end: date, fetch: bool = True):
    """(BTCUSDT 15m, BTCDOMUSDT 1h, funding) as DataFrames, cached under root."""
    out = []
    for name, get in {
        "btc_15m": lambda: archive_klines("BTCUSDT", "15m", start, end),
        "dom_1h": lambda: archive_klines("BTCDOMUSDT", "1h", start, end),
        "funding": lambda: archive_funding("BTCUSDT", start, end),
    }.items():
        p = Path(root) / f"{name}_{start}_{end}.csv.gz"
        if not p.exists():
            if not fetch:
                raise FileNotFoundError(p)
            p.parent.mkdir(parents=True, exist_ok=True)
            get().to_csv(p, index=False)
        out.append(pd.read_csv(p))
    return out


def rest_klines(sym: str, itv: str, start_ms: int) -> pd.DataFrame:
    """Closed bars from start_ms until now."""
    rows, cur = [], start_ms
    while True:
        r = requests.get(f"{REST}/fapi/v1/klines", timeout=15,
                         params={"symbol": sym, "interval": itv, "startTime": cur, "limit": 1500})
        r.raise_for_status()
        got = r.json()
        rows += got
        if len(got) < 1500:
            break
        cur = got[-1][0] + 1
    now = int(time.time() * 1000)
    return pd.DataFrame([x[:6] for x in rows if x[6] < now], columns=COLS).astype({"ts": "int64"} | {k: float for k in "ohlcv"})


def rest_funding(sym: str, start_ms: int) -> pd.DataFrame:
    rows, cur = [], start_ms
    while True:
        r = requests.get(f"{REST}/fapi/v1/fundingRate", timeout=15, params={"symbol": sym, "startTime": cur, "limit": 1000})
        r.raise_for_status()
        got = r.json()
        rows += got
        if len(got) < 1000:
            break
        cur = got[-1]["fundingTime"] + 1
    return pd.DataFrame([(x["fundingTime"], float(x["fundingRate"])) for x in rows], columns=["ts", "rate"])
