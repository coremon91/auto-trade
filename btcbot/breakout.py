"""Forward paper test: buy strong large altcoins when Bitcoin closes above its range. Long only, no orders.

python -m btcbot.breakout --dir /mnt/project-files/paper-breakout

Rules (frozen in account.json when the account is created), decided on Bitcoin's daily close and filled at the next open:
  - first signal: BTC closes above `trigger`. Later ones: BTC closes above its previous 26-day high for the first time in
    more than 26 days, while nothing is held
  - buy up to 3 of the 30 most traded altcoins, the most traded first, that closed within 5% of their own 26-day high and
    beat BTC over 14 days
  - stop 3 daily ATR below the entry (at most 25%), target three times that, out after 60 days
  - lose 2% of the account at each stop; a coin whose order would be below the exchange minimum is skipped
  - sell everything when BTC closes below `exit` (for later signals: the middle of its 26-day range)
  - if BTC ever trades below `floor` the premise is wrong: sell everything and never buy again

Prices are stored the same way as in `forward`, and the whole account is replayed from them on every run.
`monthly` in account.json may be "none", "reset" (top up or withdraw to the starting amount) or "add" (pay in the starting
amount), applied on the first of each month from `monthly_from` (YYYY-MM) on.
"""
from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .forward import collect, day_ms, looks_like_stock, panel, write
from .portfolio import BARS_DAY, NOT_CRYPTO, REUSED, Panel
from .universe import symbols

PARAMS = {"trigger": 51740.0, "exit": 46300.0, "floor": 40797.1, "look": 26, "days": 14, "topn": 30, "near": 0.95,
          "max_pos": 3, "atr": 3.0, "max_stop": 0.25, "reward": 3.0, "max_days": 60, "risk": 0.02, "max_lev": 5.0, "cost": 0.001,
          "min_order": {"BTCUSDT": 50, "ETHUSDT": 20, "LINKUSDT": 20, "LTCUSDT": 20}, "min_order_other": 5}


def daily(p: Panel) -> dict:
    """Daily bars plus what the rules need, indexed by day."""
    day = p.time.normalize()
    g = {k: pd.DataFrame(getattr(p, k), index=day, columns=p.syms).groupby(level=0) for k in "hlc"}
    h, l, c = g["h"].max(), g["l"].min(), g["c"].last()
    pc = c.shift(1)
    tr = np.fmax(h, pc) - np.fmin(l, pc)
    last = pd.DataFrame(p.liq, index=day, columns=p.syms).groupby(level=0).tail(1)
    return {"h": h, "l": l, "c": c, "atr": tr.rolling(14, min_periods=14).mean(), "liq": last}


def candidates(d: dict, i: int, a: dict) -> list[str]:
    liq = d["liq"].iloc[i].drop("BTCUSDT").dropna().sort_values(ascending=False, kind="stable").index[: a["topn"]]
    c, old = d["c"].iloc[i], d["c"].iloc[i - a["days"]]
    top = d["h"].iloc[i - a["look"] + 1: i + 1].max()
    ret = c / old - 1
    return [s for s in liq if c[s] >= a["near"] * top[s] and ret[s] > ret["BTCUSDT"] and d["atr"].iloc[i][s] > 0]


def replay(p: Panel, st: dict):
    """dict with the equity per 4h bar, events, open positions, payments and the state after the last bar"""
    a, d = st["params"], daily(p)
    t0 = int(np.searchsorted(p.ts, day_ms(date.fromisoformat(st["start"]))))
    if t0 >= len(p.ts):
        return None
    col = {s: j for j, s in enumerate(p.syms)}
    b = col["BTCUSDT"]
    bh, bl, bc = (d[k]["BTCUSDT"].to_numpy() for k in "hlc")
    dayno = {x: i for i, x in enumerate(d["c"].index)}
    cash, pos, todo, sell = float(st["equity"]), {}, [], None
    dead, line, seen, paid = False, a["exit"], None, 0.0
    curve, events = [], []

    def close(s, px, t, why):
        nonlocal cash
        x = pos.pop(s)
        fee = x["qty"] * px * a["cost"]
        cash += x["qty"] * (px - x["entry"]) - fee
        x["pnl"] += x["qty"] * (px - x["entry"]) - fee
        events.append((p.time[t], why, s, x["qty"] * px, px, np.nan, np.nan, x["pnl"]))

    def value(t, k):
        for s, x in pos.items():
            if not np.isnan(v := getattr(p, k)[t, col[s]]):
                x["last"] = v
        return cash + sum(x["qty"] * (x["last"] - x["entry"]) for x in pos.values())

    for t in range(t0, len(p.ts)):
        now = p.time[t]
        eq = value(t, "o")
        if t > t0 and now.day == 1 and now.hour == 0 and st["monthly"] != "none" and f"{now:%Y-%m}" >= st["monthly_from"]:
            f = st["equity"] - eq if st["monthly"] == "reset" else st["equity"]
            cash, paid, eq = cash + f, paid + f, eq + f
            events.append((now, "deposit", "", f, np.nan, np.nan, np.nan, np.nan))
        if sell:
            for s in list(pos):
                close(s, pos[s]["last"], t, sell)
            sell = None
        gross = sum(x["qty"] * x["last"] for x in pos.values())
        for s, atr in todo:
            px = p.o[t, col[s]]
            if len(pos) >= a["max_pos"] or np.isnan(px):
                continue
            stop = min(a["atr"] * atr / px, a["max_stop"])
            size = min(eq * a["risk"] / stop, eq * a["max_lev"] - gross)
            if size < a["min_order"].get(s, a["min_order_other"]):
                continue
            gross += size
            cash -= size * a["cost"]
            pos[s] = {"qty": size / px, "entry": px, "last": px, "stop": px * (1 - stop), "target": px * (1 + a["reward"] * stop),
                      "born": t, "pnl": -size * a["cost"]}
            events.append((now, "buy", s, size, px, pos[s]["stop"], pos[s]["target"], np.nan))
        todo = []
        for s in list(pos):
            x, j = pos[s], col[s]
            o, h, l = p.o[t, j], p.h[t, j], p.l[t, j]
            if np.isnan(o):
                if t - x["born"] > BARS_DAY and np.isnan(p.c[t - BARS_DAY: t, j]).all():
                    close(s, x["last"], t, "delisted")
                continue
            pay = p.f[t, j] * x["qty"] * o
            cash -= pay
            x["pnl"] -= pay
            if t - x["born"] >= a["max_days"] * BARS_DAY:
                close(s, o, t, "time")
            elif l <= x["stop"]:  # a bar that touches both counts as a stop
                close(s, min(o, x["stop"]), t, "stop")
            elif h >= x["target"]:
                close(s, max(o, x["target"]), t, "target")
        curve.append(value(t, "c"))
        if not dead and p.l[t, b] < a["floor"]:
            dead, sell = True, "floor"
            events.append((now, "premise broken", "BTCUSDT", np.nan, a["floor"], np.nan, np.nan, np.nan))
        if now.hour != 20 or dead:
            continue
        i = dayno[now.normalize()]
        ph, pl = bh[i - a["look"]: i].max(), bl[i - a["look"]: i].min()
        if pos and bc[i] < line:
            sell = "btc exit"
        up = bc[i] > (a["trigger"] if seen is None else ph)
        if up and not pos and (seen is None or i - seen > a["look"]):
            picks = candidates(d, i, a)
            line = a["exit"] if seen is None else (ph + pl) / 2
            todo = [(s, d["atr"].iloc[i][s]) for s in picks]
            events.append((now, "signal", " ".join(picks), np.nan, bc[i], np.nan, np.nan, np.nan))
        if up:
            seen = i
    ev = pd.DataFrame(events, columns=["time", "event", "sym", "usdt", "price", "stop", "target", "pnl"])
    return {"curve": pd.DataFrame({"time": p.time[t0:], "equity": curve}), "events": ev, "pos": pos, "paid": paid, "dead": dead,
            "waiting": seen is None, "line": line, "btc": bc[-1], "daily": d}


def report(root: Path, st: dict, notes: list[str]) -> str:
    p = panel(root, st)
    if quiet := looks_like_stock(p):
        notes.append("주식 토큰으로 의심되는 종목 (주말에 거의 안 움직임): " + " ".join(quiet))
    r = replay(p, st)
    if r is None:
        return "\n".join([f"모의 거래 시작일 {st['start']}의 시세를 기다리는 중입니다.", *notes])
    curve, ev, a = r["curve"], r["events"], st["params"]
    write(root / "equity.csv", curve)
    write(root / "events.csv", ev)
    won = lambda x: f"{x * st['krw']:,.0f}원"
    e, put = curve["equity"].iloc[-1], st["equity"] + r["paid"]
    out = [f"{curve['time'].iloc[-1]:%Y-%m-%d} 마감: 평가액 {won(e)} ({e:.2f} USDT), 넣은 돈 {won(put)}, 손익 {won(e - put)}"]
    if r["dead"]:
        out.append(f"비트코인이 {a['floor']:,.0f}달러 아래로 내려가 바닥 가정이 깨졌습니다. 새로 사지 않습니다.")
    elif r["waiting"]:
        out.append(f"대기 중: 비트코인 {r['btc']:,.0f}달러, 일봉 마감이 {a['trigger']:,.0f}달러를 넘으면 매수 ({a['trigger'] / r['btc'] - 1:+.1%})")
        out.append("  지금 조건에 맞는 코인: " + (" ".join(candidates(r["daily"], len(r["daily"]["c"]) - 1, a)) or "없음"))
    else:
        out.append(f"비트코인 {r['btc']:,.0f}달러, 일봉 마감이 {r['line']:,.0f}달러 아래면 전부 정리")
    out += [f"  롱 {s} {x['qty'] * x['last']:.2f} USDT, 진입 {x['entry']:.6g}, 현재 {x['last']:.6g}, 손절 {x['stop']:.6g}, 익절 {x['target']:.6g}"
            for s, x in r["pos"].items()]
    today = ev[ev["time"] >= curve["time"].iloc[-1].normalize()]
    out += [f"  당일 {x.event}: {x.sym}" for x in today.itertuples()]
    return "\n".join(out + notes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--start", help="first day, UTC; only used to create the account")
    ap.add_argument("--won", type=float, default=100_000, help="starting amount in won")
    ap.add_argument("--krw", type=float, help="won per USDT; fixed when the account is created")
    ap.add_argument("--monthly", choices=["none", "reset", "add"], help="what happens on the first of each month, from next month on")
    ap.add_argument("--until", help="last day to use (for tests)")
    ap.add_argument("--coin", nargs="*", default=[], help="accept new symbols as coins, tradable from tomorrow")
    ap.add_argument("--not-coin", nargs="*", default=[], help="mark new symbols as stocks, commodities and so on")
    a = ap.parse_args()
    root, today = Path(a.dir), datetime.now(timezone.utc).date()
    acc = root / "account.json"
    if acc.exists():
        st = json.loads(acc.read_text())
    else:
        if not (a.start and a.krw):
            ap.error("--start and --krw are needed to create the account")
        skip = NOT_CRYPTO | set(REUSED)
        st = {"start": a.start, "equity": round(a.won / a.krw, 4), "krw": a.krw, "monthly": "none", "monthly_from": "", "params": PARAMS,
              "coins": {s: 0 for s in symbols() if s not in skip}, "other": []}
    if a.monthly and a.monthly != st["monthly"]:
        if st["monthly"] != "none" and st["monthly_from"] <= f"{today:%Y-%m}":
            ap.error("monthly payments already ran; changing the mode would rewrite the record")
        st["monthly"], st["monthly_from"] = a.monthly, f"{today.replace(day=1) + timedelta(days=32):%Y-%m}"
    st["coins"] |= {s: day_ms(today + timedelta(days=1)) for s in a.coin if s not in st["coins"]}
    st["other"] = sorted(set(st["other"]) | set(a.not_coin))
    write(acc, json.dumps(st, indent=1))
    last = date.fromisoformat(a.until) if a.until else today - timedelta(days=1)
    print(report(root, st, collect(root, st, last)))


if __name__ == "__main__":
    main()
