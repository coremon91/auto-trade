"""Position handling shared by the backtest and the paper trader. One position at a time."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .features import DAY
from .strategies import Market, Signal


@dataclass(frozen=True)
class Risk:
    equity: float = 10_000.0
    risk: float = 0.01  # of equity per trade
    leverage: float = 5.0  # cap on notional / equity
    fee: float = 0.0005  # taker, per side
    slip: float = 0.0002  # per side
    min_sl: float = 0.006  # stops tighter than this are widened
    max_sl: float = 0.10  # stops wider than this are skipped (5x liquidation is ~19% away)
    min_rr: float = 3.0
    daily_loss: float = 0.03  # no new entries for the rest of the UTC day after losing this much
    max_dd: float = 0.25  # no new entries at all after this drawdown (0 disables)


@dataclass
class Trade:
    strategy: str
    side: int
    entry_ts: int
    entry: float
    sl: float
    tp: float | None
    qty: float
    risk_usd: float
    exit_ts: int = 0
    exit: float = 0.0
    reason: str = ""
    gross: float = 0.0
    fees: float = 0.0
    funding: float = 0.0
    r: float = 0.0
    r_gross: float = 0.0


@dataclass
class _Open:
    t: Trade
    sig: Signal
    left: float
    stop: float
    best: float
    hit_tp: bool = False
    reached_1r: bool = False
    close_next: str = ""


@dataclass
class Result:
    trades: list[Trade] = field(default_factory=list)
    equity: float = 0.0
    curve: list[tuple[int, float]] = field(default_factory=list)  # (ts, realised equity) per closed trade
    open: _Open | None = None
    halted: bool = False


def run(m: Market, signals: list[Signal], cfg: Risk = Risk(), funding: dict[int, float] | None = None,
        start: int = 0, end: int | None = None) -> Result:
    """Replay 15m bars. Signals fill at the next open; if stop and target share a bar, the stop is assumed."""
    b, f = m.b, m.frames[1]
    funding = funding or {}
    by_bar: dict[int, list[Signal]] = {}
    for s in signals:
        by_bar.setdefault(s.i + 1, []).append(s)
    res = Result(equity=cfg.equity)
    used, pos, peak = set(), None, cfg.equity
    day, day_start = -1, cfg.equity
    lo = int(np.searchsorted(b.ts, start))
    hi = len(b) if end is None else int(np.searchsorted(b.ts, end))

    def fill(p: _Open, qty: float, px: float, ts: int, reason: str):
        t = p.t
        px -= t.side * px * cfg.slip
        g, fee = t.side * (px - t.entry) * qty, px * qty * cfg.fee
        t.gross += g
        t.fees += fee
        p.left -= qty
        res.equity += g - fee
        if p.left <= t.qty * 1e-9:
            t.exit_ts, t.exit, t.reason = ts, px, reason
            # r_gross still includes slippage; fees and funding are taken off for r
            t.r_gross, t.r = t.gross / t.risk_usd, (t.gross - t.fees - t.funding) / t.risk_usd
            res.trades.append(t)
            res.curve.append((ts, res.equity))
            return None
        return p

    for i in range(lo, hi):
        ts, o, h, l, c = int(b.ts[i]), b.o[i], b.h[i], b.l[i], b.c[i]
        if ts // DAY != day:
            day, day_start = ts // DAY, res.equity
        if pos and ts in funding:
            cost = pos.t.side * funding[ts] * o * pos.left
            pos.t.funding += cost
            res.equity -= cost
        if pos and pos.close_next:
            pos = fill(pos, pos.left, o, ts, pos.close_next)
        peak = max(peak, res.equity)
        if cfg.max_dd and res.equity <= peak * (1 - cfg.max_dd):
            res.halted = True
        blocked = res.halted or res.equity <= 0 or res.equity <= day_start * (1 - cfg.daily_loss)
        contiguous = i > 0 and b.ts[i - 1] == ts - b.step
        for s in by_bar.get(i, ()):
            if pos or blocked or not contiguous or s.setup in used:
                continue
            e = o * (1 + s.side * cfg.slip)
            dist = s.side * (e - s.sl)
            if dist <= 0:
                continue
            dist = max(dist, cfg.min_sl * e)
            if dist > cfg.max_sl * e:
                continue
            tp = s.tp if s.tp is not None else (e + s.side * s.tp_r * dist if s.tp_frac > 0 else None)
            if s.tp is not None and s.side * (tp - e) < cfg.min_rr * dist:
                continue
            qty = min(res.equity * cfg.risk * s.size / dist, res.equity * cfg.leverage / e)
            fee = e * qty * cfg.fee
            res.equity -= fee
            t = Trade(s.strategy, s.side, ts, e, e - s.side * dist, tp, qty, qty * dist, fees=fee)
            pos = _Open(t, s, qty, t.sl, e)
            used.add(s.setup)
        if not pos:
            continue
        t, sd = pos.t, pos.t.side
        worst, best = (l, h) if sd > 0 else (h, l)
        if sd * (worst - pos.stop) <= 0:
            px = o if sd * (o - pos.stop) <= 0 else pos.stop
            pos = fill(pos, pos.left, px, ts + b.step, "trail" if pos.stop != t.sl else "sl")
            continue
        if t.tp is not None and not pos.hit_tp and sd * (best - t.tp) >= 0:
            pos.hit_tp = True
            px = o if sd * (o - t.tp) >= 0 else t.tp
            pos = fill(pos, min(pos.left, t.qty * pos.sig.tp_frac), px, ts + b.step, "tp")
            if pos is None:
                continue
        pos.best = max(pos.best, best) if sd > 0 else min(pos.best, best)
        risk_dist = abs(t.entry - t.sl)
        pos.reached_1r |= sd * (pos.best - t.entry) >= risk_dist
        s = pos.sig
        if s.trail == "atr":
            new = pos.best - sd * s.trail_dist
            if sd * (new - pos.stop) > 0:
                pos.stop = new
        elif s.trail == "ema21" and pos.hit_tp:
            k = f.k1[i]
            if f.b1.end[k] == b.end[i] and sd * (c - f.ema21_1[k]) < 0:
                pos.close_next = "ema21"
        if s.time_stop and not pos.reached_1r and b.end[i] - t.entry_ts >= s.time_stop:
            pos.close_next = "time"
    res.open = pos
    return res
