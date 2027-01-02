"""Stress tests for the one family that passed, 14-day relative strength on the 30 most traded coins.

python -m btcbot.robust     Nothing is selected here; every row is reported.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .portfolio import BARS_DAY, FROM, NOT_CRYPTO, SPLIT, Panel, lag, perf, rebalance

_p = None
_path = None


def _init(path):
    global _p
    _p = Panel(path, NOT_CRYPTO)


def one(job):
    name, days, topn, skip, kw = job
    p, t0 = _p, _p.at(FROM)
    score = lag(p.c, skip) / lag(p.c, skip + days * BARS_DAY) - 1
    curve, _ = rebalance(p, score, topn, t0, **kw)
    end = str(p.time[-1].date())
    r = {k: perf(p, curve, [], t0, *s) for k, s in {"dev": (FROM, SPLIT), "val": (SPLIT, end), "full": (FROM, end)}.items()}
    r["years"] = {y: perf(p, curve, [], t0, max(FROM, f"{y}-01-01"), min(end, f"{y + 1}-01-01"))["cagr"] for y in range(2021, 2027)}
    return name, r


def sleeve(job):
    days, off, stop = job
    p, t0 = _p, _p.at(FROM)
    curve, _ = rebalance(p, p.c / lag(p.c, days * BARS_DAY) - 1, 30, t0, offset=off, stop=stop, max_stop=0.5)
    return job, np.r_[0, curve[1:] / curve[:-1] - 1]


def blends(ex):
    """The version one could actually trade: a seventh of the account rebalanced every day at 00:00 UTC."""
    p = Panel(_path, NOT_CRYPTO)
    t0, end = p.at(FROM), str(p.time[-1].date())
    got = dict(ex.map(sleeve, [(d, o, s) for d in (7, 14, 21, 30) for o in range(0, 42, 6) for s in (0.0, 4.0)]))
    for name, days, stop in (("14d", (14,), 0.0), ("14d_stop4", (14,), 4.0), ("7-30d", (7, 14, 21, 30), 0.0), ("7-30d_stop4", (7, 14, 21, 30), 4.0)):
        r = np.mean([x for (d, _, s), x in got.items() if d in days and s == stop], 0)
        curve = np.cumprod(1 + r)
        yield "blend_" + name, {k: perf(p, curve, [], t0, *s) for k, s in {"dev": (FROM, SPLIT), "val": (SPLIT, end), "full": (FROM, end)}.items()} \
            | {"years": {y: perf(p, curve, [], t0, max(FROM, f"{y}-01-01"), min(end, f"{y + 1}-01-01"))["cagr"] for y in range(2021, 2027)}}


def jobs():
    b = lambda n, days=14, topn=30, skip=0, **kw: (n, days, topn, skip, kw)
    yield b("base")
    for o in range(0, 42, 3):
        yield b(f"offset_{o}", offset=o)
    for c in (0.002, 0.003):
        yield b(f"cost_{c}", cost=c)
    yield b("one_bar_late", skip=1)
    yield b("one_day_late", skip=6)
    yield b("long_only_leg", sides=(1, 0))
    yield b("short_only_leg", sides=(0, 1))
    for d in (10, 12, 17, 21, 25):
        yield b(f"days_{d}", days=d)
    for n in (20, 40, 50):
        yield b(f"top_{n}", topn=n)
    for s in (0.1, 0.3):
        yield b(f"share_{s}", share=s)
    for s in (1.5, 2.5, 4):
        yield b(f"stop_{s}", stop=s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/universe")
    ap.add_argument("--out", default="btcbot/results/robust.json")
    a = ap.parse_args()
    global _path
    _path = Path(a.data) / "panel.npz"
    with ProcessPoolExecutor(3, initializer=_init, initargs=(_path,)) as ex:
        got = dict(ex.map(one, list(jobs())))
        got |= dict(blends(ex))
    for n, r in got.items():
        print(f"{n:16}", *(f"{k}: sh {r[k]['sharpe']:5.2f} cagr {r[k]['cagr']:6.1%} mdd {r[k]['mdd']:5.1%} |" for k in ("dev", "val", "full")), r["years"])
    off = [r for n, r in got.items() if n.startswith("offset_")]
    print("offsets: median/min/max Sharpe", {k: [round(float(f([r[k]["sharpe"] for r in off])), 2) for f in (np.median, np.min, np.max)] for k in ("dev", "val", "full")})
    Path(a.out).write_text(json.dumps(got, indent=1) + "\n")


if __name__ == "__main__":
    main()
