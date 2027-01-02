"""python -m btcbot.backtest --start 2021-06-01 --from 2021-09-01 --split 2025-01-01 --end 2026-12-29

Rules are fixed up front. Variants change one thing each, the best one is picked on the development period
(before --split) only, and the validation period (from --split) shows whether that choice held up.
"""
from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from . import data
from .engine import Risk, run
from .features import H1, M15, Bars
from .strategies import Market, Params

VARIANTS = {
    "A": {"base": {}, "no_dom": {"dom_filter": False}, "adx25": {"a_adx": 25}, "vol2": {"a_vol": 2.0}, "full_3R": {"a_exit": "full"}},
    "B": {"base": {}, "no_dom": {"dom_filter": False}, "pct35": {"b_pct": 0.35}, "vol1.5": {"b_vol": 1.5}, "no_retest": {"b_retest": False}},
    "C": {"base": {}, "no_dom": {"dom_filter": False}, "vol1.5": {"c_vol": 1.5}, "no_profile": {"c_profile": False}},
    "D": {"base": {}, "no_dom": {"dom_filter": False}, "adx25": {"d_adx": 25}, "atr3": {"d_atr": 3.0}, "trail_only": {"d_half": False}},
}


def ms(s: str) -> int:
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp() * 1000)


def stats(res, cfg: Risk, months: float) -> dict:
    r = np.array([t.r for t in res.trades])
    if not len(r):
        return {"n": 0}
    win, loss = r[r > 0], r[r <= 0]
    streak = best = 0
    for x in r:
        streak = streak + 1 if x <= 0 else 0
        best = max(best, streak)
    eq = np.array([cfg.equity] + [e for _, e in res.curve])
    boot = np.random.default_rng(0).choice(r, (4000, len(r))).mean(1)
    years: dict[int, list] = {}
    for t in res.trades:
        years.setdefault(datetime.fromtimestamp(t.entry_ts / 1000, timezone.utc).year, []).append(t.r)
    rd = lambda x, k=3: round(float(x), k)
    return {
        "n": len(r), "per_month": rd(len(r) / months, 1), "win": rd((r > 0).mean()),
        "avg_win": rd(win.mean(), 2) if len(win) else None, "avg_loss": rd(loss.mean(), 2) if len(loss) else None,
        "avgR": rd(r.mean()), "avgR_before_fees": rd(np.mean([t.r_gross for t in res.trades])),
        "ci95": [rd(np.quantile(boot, q)) for q in (0.025, 0.975)],
        "pf": rd(win.sum() / max(-loss.sum(), 1e-9), 2), "return": rd(eq[-1] / cfg.equity - 1),
        "mdd": rd((1 - eq / np.maximum.accumulate(eq)).max()), "lose_streak": best,
        "by_year": {y: [len(v), rd(np.mean(v), 2)] for y, v in sorted(years.items())},
        "longs": [int(sum(t.side > 0 for t in res.trades)), rd(np.mean([t.r for t in res.trades if t.side > 0] or [0]), 2)],
        "shorts": [int(sum(t.side < 0 for t in res.trades)), rd(np.mean([t.r for t in res.trades if t.side < 0] or [0]), 2)],
    }


def verdict(dev: dict, val: dict, full: dict) -> str:
    if min(dev["n"], val["n"]) < 20:
        return "too_few_trades"
    if dev["avgR"] <= 0 or val["avgR"] <= 0:
        return "fail"
    # validation must show a real edge, not just break even, and the whole period must be clearly above zero
    return "pass" if val["avgR"] >= 0.1 and full["ci95"][0] > 0 else "unproven"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2021-06-01", help="first day of data (warm-up)")
    ap.add_argument("--from", dest="frm", default="2021-09-01", help="first day traded")
    ap.add_argument("--split", default="2025-01-01")
    ap.add_argument("--end", default="2026-12-29", help="last day of data, inclusive")
    ap.add_argument("--data", default="data/btc")
    ap.add_argument("--out", default="btcbot/results")
    a = ap.parse_args(argv)
    btc, dom, fund = data.load(a.data, date.fromisoformat(a.start), date.fromisoformat(a.end))
    b, d = Bars.from_df(btc, M15), Bars.from_df(dom, H1)
    iso = lambda t: datetime.fromtimestamp(t / 1000, timezone.utc).isoformat()
    f0, sp, end = ms(a.frm), ms(a.split), int(b.end[-1])
    info = {"btc_bars": len(b), "btc_missing": int((b.end[-1] - b.ts[0]) // M15 - len(b)), "btc": [iso(b.ts[0]), iso(b.end[-1])],
            "dom_bars": len(d), "dom_missing": int((d.end[-1] - d.ts[0]) // H1 - len(d)), "dom": [iso(d.ts[0]), iso(d.end[-1])],
            "funding": [len(fund), iso(int(fund["ts"].min())), iso(int(fund["ts"].max())), float(fund["rate"].mean())],
            "btc_price": [float(b.c[0]), float(b.c[-1])]}
    print(json.dumps(info), flush=True)
    m, fm = Market(b, d), data.funding_map(fund)
    cfg = Risk(max_dd=0, daily_loss=1)  # measure the raw strategy, without the account-level brakes
    mon = lambda x, y: (y - x) / (30.44 * 86_400_000)

    def evaluate(names, p):
        sig = m.signals(names, p)
        periods = {"dev": (f0, sp), "val": (sp, end), "full": (f0, end)}
        return {k: stats(run(m, sig, cfg, fm, x, y), cfg, mon(x, y)) for k, (x, y) in periods.items()}

    out = {"args": vars(a), "data": info, "strategies": {}}
    for name, vs in VARIANTS.items():
        rows = {}
        for v, kw in vs.items():
            rows[v] = evaluate([name], Params(**kw))
            rows[v]["verdict"] = verdict(rows[v]["dev"], rows[v]["val"], rows[v]["full"]) if rows[v]["dev"]["n"] and rows[v]["val"]["n"] else "too_few_trades"
            print(name, v, json.dumps(rows[v]), flush=True)
        ok = [v for v in rows if rows[v]["dev"]["n"] >= 30]
        out["strategies"][name] = {"variants": rows, "picked_on_dev": max(ok, key=lambda v: rows[v]["dev"]["avgR"]) if ok else None}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "summary.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
