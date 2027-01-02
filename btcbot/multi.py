"""Robustness check: strategy D exactly as frozen on BTC, applied to other coins that were already large in mid-2021.

python -m btcbot.multi

No tuning here. The dominance table is about BTC itself, so it is switched off for the other coins.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from .backtest import ms
from .engine import Risk, run
from .features import M15, Bars
from .strategies import Market, Params

COINS = ["ETHUSDT", "BNBUSDT", "XRPUSDT", "SOLUSDT", "DOGEUSDT", "ADAUSDT", "DOTUSDT", "LTCUSDT", "LINKUSDT", "BCHUSDT", "MATICUSDT", "AVAXUSDT"]
VARIANTS = {"base": Params(dom_filter=False), "adx25": Params(dom_filter=False, d_adx=25)}
CFG = Risk(max_dd=0, daily_loss=1)


def one(job):
    sym, root, start, end, frm = job
    paths = [Path(root) / f"{sym}_{k}_{start}_{end}.csv.gz" for k in ("15m", "funding")]
    if not all(p.exists() for p in paths):
        paths[0].parent.mkdir(parents=True, exist_ok=True)
        data.archive_klines(sym, "15m", date.fromisoformat(start), date.fromisoformat(end)).to_csv(paths[0], index=False)
        data.archive_funding(sym, date.fromisoformat(start), date.fromisoformat(end)).to_csv(paths[1], index=False)
    m = Market(Bars.from_df(pd.read_csv(paths[0]), M15), None)
    fm = data.funding_map(pd.read_csv(paths[1]))
    return sym, len(m.b), {v: [(t.entry_ts, t.r) for t in run(m, m.signals(["D"], p), CFG, fm, ms(frm)).trades] for v, p in VARIANTS.items()}


def summary(rows):
    """Coins move together, so the interval resamples whole months instead of single trades."""
    ts, r = np.array([x[0] for x in rows]), np.array([x[1] for x in rows])
    mon = pd.to_datetime(ts, unit="ms").strftime("%Y-%m")
    g = pd.DataFrame({"m": mon, "r": r}).groupby("m")["r"].agg(["sum", "size"]).to_numpy()
    pick = np.random.default_rng(0).integers(0, len(g), (4000, len(g)))
    boot = g[pick, 0].sum(1) / g[pick, 1].sum(1)
    return {"n": len(r), "win": round(float((r > 0).mean()), 3), "avgR": round(float(r.mean()), 3),
            "ci95_month_block": [round(float(np.quantile(boot, q)), 3) for q in (0.025, 0.975)],
            "pf": round(float(r[r > 0].sum() / max(-r[r <= 0].sum(), 1e-9)), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2021-06-01")
    ap.add_argument("--from", dest="frm", default="2021-09-01")
    ap.add_argument("--split", default="2025-01-01")
    ap.add_argument("--end", default="2026-12-29")
    ap.add_argument("--data", default="data/multi")
    ap.add_argument("--out", default="btcbot/results")
    a = ap.parse_args()
    with ProcessPoolExecutor(4) as ex:
        got = list(ex.map(one, [(s, a.data, a.start, a.end, a.frm) for s in COINS]))
    out = {"args": vars(a), "bars": {s: n for s, n, _ in got}, "variants": {}}
    for v in VARIANTS:
        rows = [x for _, _, t in got for x in t[v]]
        year = lambda t: datetime.fromtimestamp(t / 1000, timezone.utc).year
        out["variants"][v] = {
            "dev": summary([x for x in rows if x[0] < ms(a.split)]), "val": summary([x for x in rows if x[0] >= ms(a.split)]),
            "full": summary(rows),
            "by_year": {y: [len(q), round(float(np.mean(q)), 2)] for y in range(2021, 2027) if (q := [r for t, r in rows if year(t) == y])},
            "by_coin_dev_val": {s: [[len(q), round(float(np.mean(q)), 2)] if q else [0, None] for q in
                                    ([r for x, r in t[v] if x < ms(a.split)], [r for x, r in t[v] if x >= ms(a.split)])] for s, _, t in got}}
    print(json.dumps(out, indent=1))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "multi.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
