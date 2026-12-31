"""4h bars and funding for every Binance USDT-M perpetual, delisted ones included, as aligned panels.

python -m btcbot.universe --data data/universe
"""
from __future__ import annotations

import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .data import _months, _ms, _zip, ARCHIVE, http_get
from .features import H4

LIST = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
NOT_COINS = {"BTCDOMUSDT", "DEFIUSDT", "FOOTBALLUSDT", "BLUEBIRDUSDT", "USDCUSDT", "BUSDUSDT", "TUSDUSDT", "FDUSDUSDT"}


def _list(prefix: str, tag: str) -> list[str]:
    out, marker = [], ""
    while True:
        r = http_get(LIST, params={"delimiter": "/", "prefix": prefix, "marker": marker})
        r.raise_for_status()
        got = re.findall(rf"<{tag}>({re.escape(prefix)}[^<]+)</{tag}>", r.text)
        out += got
        if "<IsTruncated>true" not in r.text or not got:
            return out
        marker = got[-1]


def symbols() -> list[str]:
    s = [x.rstrip("/").rsplit("/", 1)[1] for x in _list("data/futures/um/monthly/klines/", "Prefix")]
    return sorted(x for x in s if re.fullmatch(r"[A-Z0-9]+USDT", x) and x not in NOT_COINS)


def fetch(sym: str, start: date, end: date, root: Path):
    p = root / "raw" / f"{sym}.npz"
    if p.exists():
        return
    want = {f"{m:%Y-%m}" for m in _months(start, end)}
    keys = _list(f"data/futures/um/monthly/klines/{sym}/4h/", "Key")
    ms = sorted({m for k in keys if k.endswith(".zip") and (m := k[-11:-4]) in want})
    k = [x.iloc[:, [0, 1, 2, 3, 4, 7]].to_numpy(float) for m in ms
         if (x := _zip(f"{ARCHIVE}/monthly/klines/{sym}/4h/{sym}-4h-{m}.zip")) is not None]
    f = [x.iloc[:, [0, -1]].to_numpy(float) for m in ms
         if (x := _zip(f"{ARCHIVE}/monthly/fundingRate/{sym}/{sym}-fundingRate-{m}.zip")) is not None]
    tmp = p.with_suffix(".part")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, k=np.concatenate(k) if k else np.zeros((0, 6)), f=np.concatenate(f) if f else np.zeros((0, 2)))
    tmp.replace(p)


def build(root: Path, start: date, end: date):
    """Panels (time x symbol): o h l c, quote volume q, and funding paid during each bar."""
    lo = int(pd.Timestamp(start).timestamp() * 1000)
    hi = int((pd.Timestamp(end) + pd.Timedelta(days=1)).timestamp() * 1000)
    ts = np.arange(lo, hi, H4)
    files = [p for p in sorted((root / "raw").glob("*.npz")) if len(np.load(p)["k"])]
    a = {x: np.full((len(ts), len(files)), np.nan) for x in "ohlcq"}
    a["f"] = np.zeros((len(ts), len(files)))
    for j, p in enumerate(files):
        z = np.load(p)
        k = z["k"]
        i = ((_ms(pd.Series(k[:, 0])).to_numpy() - lo) // H4).astype(int)
        ok = (i >= 0) & (i < len(ts)) & (k[:, 5] > 0)  # halted or settled contracts print flat, volume-less bars
        for n, x in enumerate("ohlcq"):
            a[x][i[ok], j] = k[ok, n + 1]
        if len(z["f"]):
            i = ((_ms(pd.Series(z["f"][:, 0])).to_numpy() - lo) // H4).astype(int)
            ok = (i >= 0) & (i < len(ts))
            np.add.at(a["f"], (i[ok], j), z["f"][ok, 1])
    np.savez(root / "panel.npz", ts=ts, syms=np.array([p.stem for p in files]), **a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/universe")
    ap.add_argument("--start", default="2021-06-01")
    ap.add_argument("--end", default="2026-11-30")
    a = ap.parse_args()
    root, s, e = Path(a.data), date.fromisoformat(a.start), date.fromisoformat(a.end)
    (root / "raw").mkdir(parents=True, exist_ok=True)
    syms = symbols()
    print(len(syms), "symbols", flush=True)
    with ThreadPoolExecutor(48) as ex:
        for n, _ in enumerate(ex.map(lambda x: fetch(x, s, e, root), syms), 1):
            if n % 50 == 0:
                print(n, flush=True)
    build(root, s, e)


if __name__ == "__main__":
    main()
