"""Entry rules, written for longs only; shorts run the same code on the mirrored chart.

Signals depend on market data alone, never on open positions, so backtest and paper trading share them.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .features import DAY, H1, WEEK, Bars, Dominance, Frame, prev

MIN_WARMUP_4H = 250


@dataclass(frozen=True)
class Params:
    dom_filter: bool = True
    # A: trend pullback
    a_adx: float = 20
    a_vol: float = 1.5
    a_exit: str = "half_ema"  # half at 3R then 1h EMA21 close | "full": everything at 3R
    # B: squeeze breakout
    b_pct: float = 0.20
    b_vol: float = 2.0
    b_retest: bool = True
    # C: sweep reversal
    c_vol: float = 2.0
    c_profile: bool = True
    # D: 4h trend following (reference strategy)
    d_adx: float = 0
    d_atr: float = 2.0
    d_half: bool = True


@dataclass
class Signal:
    i: int  # decided at the close of 15m bar i, filled at the open of bar i+1
    ts: int  # close time of bar i
    strategy: str
    side: int  # +1 long, -1 short
    sl: float
    setup: tuple
    size: float = 1.0
    tp: float | None = None  # absolute target; None means tp_r
    tp_r: float = 3.0
    tp_frac: float = 1.0
    trail: str | None = None  # "ema21" (after the first target) or "atr" (from the start)
    trail_dist: float = 0.0
    time_stop: int | None = None  # ms after which a trade that never reached 1R is closed


def dom_size(f: Frame, dom: Dominance | None, i: int, p: Params) -> float:
    """Position-size multiplier from the BTC price x dominance table (0 = no trade)."""
    if not p.dom_filter:
        return 1.0
    if dom is None or not dom.known[i] or dom.shock24[i]:
        return 0.0
    with_trend, up = f.up4[f.k4[i]], dom.up[i]
    if with_trend:
        return 1.0 if up else 0.5
    return 0.0 if up else 0.5


def strat_a(f: Frame, dom, p: Params):
    b, b1, b4, k1, k4 = f.b, f.b1, f.b4, f.k1, f.k4
    trend = (b4.c > f.ema50_4) & (f.ema50_4 > f.ema200_4) & (f.adx4 > p.a_adx)
    setup1 = (b1.l <= f.ema21_1) & (b1.c >= f.ema50_1) & (f.rsi1 >= 40) & (f.rsi1 <= 50) & (b1.v <= f.vavg1)
    last_setup = np.maximum.accumulate(np.where(setup1, np.arange(len(b1)), -1))
    trig = (b.c > f.hh10) & (b.v > p.a_vol * f.vavg)
    for i in np.flatnonzero(trig & (k4 >= MIN_WARMUP_4H)):
        k = k1[i]
        s = last_setup[k]
        if not trend[k4[i]] or s < 0 or k - s > 12 or f.rsi1[k] < f.rsi1[s]:
            continue
        low = b.l[max(0, i - 47): i + 1].min()
        full = p.a_exit == "full"
        yield Signal(i, 0, "A", 1, low - 0.3 * f.atr1[k], ("A", int(b1.ts[s])),
                     tp_frac=1.0 if full else 0.5, trail=None if full else "ema21")


def strat_b(f: Frame, dom, p: Params):
    b, b1, k1 = f.b, f.b1, f.k1
    k4_1 = np.searchsorted(f.b4.end, b1.end - H1, "right") - 1  # 4h state before the breakout hour
    kk = np.maximum(k4_1, 0)
    top, bottom = f.hh20_4[kk], f.ll20_4[kk]
    brk = (k4_1 >= MIN_WARMUP_4H) & (f.bbpct4[kk] <= p.b_pct) & (b1.c > top) & (prev(b1.c) <= top) \
        & (b1.v > p.b_vol * f.vavg1) & f.obv_high1
    for j in np.flatnonzero(brk):
        lvl, a = top[j], f.atr1[j]
        first = int(np.searchsorted(b.ts, b1.end[j]))
        if not p.b_retest:
            first -= 1  # the 15m bar that closed the breakout hour
        for i in range(first, min(first + (24 if p.b_retest else 1), len(b))):
            if p.b_retest and not (b.l[i] <= lvl + 0.25 * a and b.c[i] > lvl and b.c[i] > b.o[i]):
                continue
            if p.dom_filter and dom is not None and dom.shock1[i]:
                break
            yield Signal(i, 0, "B", 1, lvl - a, ("B", int(b1.ts[j])), tp=lvl + (lvl - bottom[j]), time_stop=DAY)
            break


def _swings(x: np.ndarray, n: int = 2) -> np.ndarray:
    """Index of local maxima with n lower bars on each side; only usable n bars later."""
    ok = np.zeros(len(x), bool)
    if len(x) > 2 * n:
        m = x[n:-n]
        ok[n:-n] = np.all([m > x[n - d: len(x) - n - d] for d in range(1, n + 1)]
                          + [m >= x[n + d: len(x) - n + d] for d in range(1, n + 1)], axis=0)
    return np.flatnonzero(ok)


def _profile(b: Bars, lo: int, hi: int, bins: int = 60):
    """(VAL, POC, VAH) of a 70% value area over 15m bars lo..hi-1."""
    px, v = (b.h[lo:hi] + b.l[lo:hi] + b.c[lo:hi]) / 3, b.v[lo:hi]
    hist, edge = np.histogram(px, bins, weights=v)
    a = z = int(hist.argmax())
    got, need = hist[a], 0.7 * hist.sum()
    while got < need:
        left, right = hist[a - 1] if a else -1, hist[z + 1] if z < bins - 1 else -1
        if left >= right:
            a -= 1
            got += left
        else:
            z += 1
            got += right
    mid = int(hist.argmax())
    return edge[a], (edge[mid] + edge[mid + 1]) / 2, edge[z + 1]


def strat_c(f: Frame, dom, p: Params):
    b, b1, b4 = f.b, f.b1, f.b4
    lows4, highs4, highs15 = _swings(-b4.l), _swings(b4.h), _swings(b.h)
    day = b.resample(DAY)
    for j in np.flatnonzero(b1.v > p.c_vol * f.vavg1):
        t0, t1 = b1.ts[j], b1.end[j]
        k4 = int(np.searchsorted(b4.end, t0, "right")) - 1
        if k4 < MIN_WARMUP_4H:
            continue
        if f.adx4[k4] > 35 and not f.up4[k4]:
            continue  # strong trend against the reversal
        i0 = int(np.searchsorted(b.ts, t0))
        lo, hi = b1.l[j], b1.c[j]
        if hi <= lo:
            continue
        usable = lambda s: s[(s + 2 <= k4) & (b4.ts[s] >= t0 - WEEK)]
        levels = list(b4.l[usable(lows4)])
        d = int(np.searchsorted(day.end, t0, "right")) - 1
        if d >= 0:
            levels.append(day.l[d])
        monday = (t0 - 4 * DAY) // WEEK * WEEK + 4 * DAY  # weeks start on Monday 00:00 UTC
        wk = (day.ts >= monday - WEEK) & (day.ts < monday)
        if wk.sum() == 7:
            levels.append(day.l[wk].min())
        targets = list(b4.h[usable(highs4)][-1:])
        if p.c_profile and i0 >= 672:
            val, poc, vah = _profile(b, i0 - 672, i0)
            levels.append(val)
            targets += [poc, vah]
        if not any(lo < x < hi for x in levels):
            continue
        sw = highs15[(highs15 + 2 < np.searchsorted(b.ts, t1)) & (highs15 >= i0 - 32)]
        if not len(sw):
            continue
        pivot = b.h[sw[-1]]
        first = int(np.searchsorted(b.ts, t1))
        for i in range(first, min(first + 16, len(b))):
            if b.c[i] <= pivot:
                continue
            if p.dom_filter and dom is not None and dom.shock1[i]:
                break
            sl = b.l[i0: i + 1].min() - 0.2 * f.atr1[j]
            good = [t for t in targets if t - b.c[i] >= 3 * max(b.c[i] - sl, 0.006 * abs(b.c[i]))]
            if good:
                yield Signal(i, 0, "C", 1, sl, ("C", int(t0)), tp=float(min(good)))
            break


def strat_d(f: Frame, dom, p: Params):
    b, b4 = f.b, f.b4
    brk = (b4.c > f.hh30_4) & (f.ema50_4 > f.ema200_4) & (f.adx4 > p.d_adx)
    for j in np.flatnonzero(brk):
        if j < MIN_WARMUP_4H:
            continue
        i = int(np.searchsorted(b.end, b4.end[j]))
        k = f.k1[i]
        if b.c[i] <= f.ema50_1[k]:
            continue
        dist = p.d_atr * f.atr4[j]
        yield Signal(i, 0, "D", 1, b.c[i] - dist, ("D", int(b4.ts[j])), tp_frac=0.5 if p.d_half else 0.0,
                     trail="atr", trail_dist=1.5 * dist)


STRATEGIES = {"A": strat_a, "B": strat_b, "C": strat_c, "D": strat_d}


class Market:
    """Prepared data for one 15m history; build once, generate signals for many parameter sets."""

    def __init__(self, b15: Bars, dom1h: Bars | None):
        self.b = b15
        self.frames = {1: Frame(b15), -1: Frame(b15.mirror())}
        self.dom = Dominance(dom1h, b15.end) if dom1h is not None and len(dom1h) > 25 else None

    def signals(self, names, p: Params = Params()) -> list[Signal]:
        out = []
        for name in names:
            for side, f in self.frames.items():
                for s in STRATEGIES[name](f, self.dom, p):
                    size = dom_size(f, self.dom, s.i, p)
                    if size > 0:
                        out.append(replace(s, ts=int(self.b.end[s.i]), side=side, size=size, sl=side * s.sl,
                                           tp=None if s.tp is None else side * s.tp, setup=(*s.setup, side)))
        order = {n: k for k, n in enumerate(names)}
        return sorted(out, key=lambda s: (s.i, order[s.strategy], -s.side))
