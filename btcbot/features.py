"""Indicators and multi-timeframe alignment.

Everything is derived from 15m bars. For 15m bar i, `k1[i]` / `k4[i]` / `kd[i]` point at the last 1h / 4h /
dominance bar that had already closed when bar i closed, so nothing here can see the future.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

M15 = 900_000
H1 = 3_600_000
H4 = 4 * H1
DAY = 24 * H1
WEEK = 7 * DAY


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def wilder(x, n):
    return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def sma(x, n):
    return pd.Series(x).rolling(n).mean().to_numpy()


def roll_max(x, n):
    return pd.Series(x).rolling(n).max().to_numpy()


def roll_min(x, n):
    return pd.Series(x).rolling(n).min().to_numpy()


def prev(x, k=1):
    """x shifted k bars into the past, NaN-padded."""
    out = np.full(len(x), np.nan)
    if len(x) > k:
        out[k:] = x[:-k]
    return out


def rsi(c, n=14):
    d = np.diff(c, prepend=c[0])
    up, dn = wilder(np.maximum(d, 0), n), wilder(np.maximum(-d, 0), n)
    return 100 * up / np.maximum(up + dn, 1e-12)


def true_range(h, l, c):
    pc = np.r_[c[0], c[:-1]]
    return np.maximum(h, pc) - np.minimum(l, pc)


def atr(h, l, c, n=14):
    return wilder(true_range(h, l, c), n)


def adx(h, l, c, n=14):
    up, dn = np.diff(h, prepend=h[0]), -np.diff(l, prepend=l[0])
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = np.maximum(atr(h, l, c, n), 1e-12)
    p, m = wilder(pdm, n) / a, wilder(mdm, n) / a
    return 100 * wilder(np.abs(p - m) / np.maximum(p + m, 1e-12), n)


@dataclass
class Bars:
    ts: np.ndarray  # open time, ms
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    v: np.ndarray
    step: int

    def __len__(self):
        return len(self.ts)

    @property
    def end(self):
        return self.ts + self.step

    @classmethod
    def from_df(cls, df: pd.DataFrame, step: int) -> "Bars":
        d = df.drop_duplicates("ts").sort_values("ts")
        return cls(d["ts"].to_numpy("int64"), *(d[k].to_numpy(float) for k in "ohlcv"), step)

    def resample(self, step: int) -> "Bars":
        """Complete higher-timeframe bars only (all sub-bars present)."""
        d = pd.DataFrame({"g": self.ts // step * step, "o": self.o, "h": self.h, "l": self.l, "c": self.c, "v": self.v})
        a = d.groupby("g").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), v=("v", "sum"), n=("o", "size"))
        a = a[a["n"] == step // self.step]
        return Bars(a.index.to_numpy("int64"), *(a[k].to_numpy(float) for k in "ohlcv"), step)

    def mirror(self) -> "Bars":
        """Prices negated: a short on the real chart is a long on the mirrored one."""
        return Bars(self.ts, -self.o, -self.l, -self.h, -self.c, self.v, self.step)


def last_closed(ends: np.ndarray, at: np.ndarray) -> np.ndarray:
    return np.searchsorted(ends, at, "right") - 1


class Dominance:
    """BTCDOMUSDT perpetual (BTC against a basket of alts) as a proxy for BTC.D, from 1h bars.

    The index moves like D/(1-D), so around D=55% a 1%p move in BTC.D is about 4% here and 0.3%p about 1.2%.
    """

    SHOCK_24H = 0.04
    SHOCK_1H = 0.012
    MAX_AGE = 6 * H1

    def __init__(self, bars: Bars, at: np.ndarray):
        e = ema(bars.c, 20)
        k = last_closed(bars.end, at)
        ok = k >= 24
        kk = np.maximum(k, 0)
        self.known = ok & (at - bars.end[kk] <= self.MAX_AGE)
        self.up = (e > prev(e, 3))[kk]
        self.shock24 = np.abs(bars.c / prev(bars.c, 24) - 1)[kk] >= self.SHOCK_24H
        self.shock1 = np.abs(bars.c / prev(bars.c, 1) - 1)[kk] >= self.SHOCK_1H


class Frame:
    """All features for one direction (real chart for longs, mirrored chart for shorts)."""

    def __init__(self, b15: Bars):
        self.b = b = b15
        self.b1, self.b4 = b1, b4 = b.resample(H1), b.resample(H4)
        self.k1, self.k4 = last_closed(b1.end, b.end), last_closed(b4.end, b.end)
        # 15m
        self.vavg = prev(sma(b.v, 20))
        self.hh10 = prev(roll_max(b.h, 10))
        # 1h
        self.ema21_1, self.ema50_1 = ema(b1.c, 21), ema(b1.c, 50)
        self.rsi1, self.atr1 = rsi(b1.c), atr(b1.h, b1.l, b1.c)
        self.vavg1 = prev(sma(b1.v, 20))
        obv = np.cumsum(np.sign(np.diff(b1.c, prepend=b1.c[0])) * b1.v)
        self.obv_high1 = obv >= roll_max(obv, 20)
        # 4h
        self.ema50_4, self.ema200_4 = ema(b4.c, 50), ema(b4.c, 200)
        self.up4 = self.ema50_4 > prev(self.ema50_4, 3)
        self.adx4, self.atr4 = adx(b4.h, b4.l, b4.c), atr(b4.h, b4.l, b4.c)
        width = 4 * pd.Series(b4.c).rolling(20).std(ddof=0) / sma(np.abs(b4.c), 20)
        self.bbpct4 = width.rolling(120).rank(pct=True).to_numpy()
        self.hh20_4, self.ll20_4 = roll_max(b4.h, 20), roll_min(b4.l, 20)
        self.hh30_4 = prev(roll_max(b4.h, 30))
