"""Forward paper test: once a week buy the altcoins that the Kronos model expects to rise most. Long only, no orders.

python -m btcbot.kronos --dir /mnt/project-files/paper-kronos

Rules (frozen in account.json when the account is created):
  - every 7th daily close, counted from `first_signal`: forecast the next 30 days of the 30 most traded altcoins
  - buy at the next open, into the free ones of 3 slots, the coins with the highest average forecast, if it is above zero
  - stop 3 daily ATR below the entry (at most 25%), target three times that, out after 30 days
  - lose 2% of the account at each stop; a coin whose order would be below the exchange minimum is skipped
  - on the first of each month the account is set back to the starting amount, as in `breakout`

A forecast is stored in picks/ when it is made and never made again; the account is replayed from prices and forecasts.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .breakout import daily
from .data import ARCHIVE, _months, _ms, _zip
from .forward import collect, day_ms, looks_like_stock, panel, write
from .portfolio import BARS_DAY, NOT_CRYPTO, REUSED, Panel
from .universe import symbols

PARAMS = {"every": 7, "topn": 30, "history": 180, "min_history": 60, "horizon": 30, "paths": 16, "max_pos": 3, "atr": 3.0,
          "max_stop": 0.25, "reward": 3.0, "max_days": 30, "risk": 0.02, "max_lev": 5.0, "cost": 0.001,
          "min_order": {"BTCUSDT": 50, "ETHUSDT": 20, "LINKUSDT": 20, "LTCUSDT": 20}, "min_order_other": 5}


def signal_days(st: dict, last: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(st["first_signal"], last, freq=f"{st['params']['every']}D")


def older(sym: str, start: date, end: date) -> pd.DataFrame:
    """Daily candles from the monthly files, for the time before the account's own price store begins."""
    x = [z.iloc[:, [0, 1, 2, 3, 4, 7]].set_axis(["ts", *"ohlcq"], axis=1) for m in _months(start, end)
         if (z := _zip(f"{ARCHIVE}/monthly/klines/{sym}/1d/{sym}-1d-{m:%Y-%m}.zip")) is not None]
    if not x:
        return pd.DataFrame(columns=list("ohlcq"), index=pd.DatetimeIndex([]), dtype=float)
    d = pd.concat(x)
    return d.set_index(pd.to_datetime(_ms(d["ts"]), unit="ms"))[list("ohlcq")]


def history(p: Panel, syms: list[str], day: pd.Timestamp, bars: int) -> dict[str, pd.DataFrame]:
    """Up to `bars` unbroken daily candles per coin, the last one being `day`."""
    t = p.time.normalize()
    own = {k: getattr(pd.DataFrame(getattr(p, k), index=t, columns=p.syms)[syms].groupby(level=0), f)()
           for k, f in {"o": "first", "h": "max", "l": "min", "c": "last", "q": "sum"}.items()}
    first, days = t[0], pd.date_range(end=day, periods=bars)
    with ThreadPoolExecutor(16) as ex:
        old = list(ex.map(lambda s: older(s, days[0].date(), (first - pd.Timedelta(days=1)).date()), syms))
    out = {}
    for s, x in zip(syms, old):
        x = pd.concat([x[x.index < first], pd.DataFrame({k: own[k][s] for k in "ohlcq"})]).reindex(days)
        x = x.where(x["q"] > 0)
        gap = np.flatnonzero(x.isna().any(axis=1))
        out[s] = x.iloc[gap[-1] + 1:] if len(gap) else x
    return out


def forecast(hist: dict[str, pd.DataFrame], day: pd.Timestamp, a: dict) -> pd.DataFrame:
    """Average forecast return over the horizon and the share of paths that end higher, per coin."""
    from . import kronos_model as K

    tok, model = K.load()
    future, groups, rows = pd.date_range(day + pd.Timedelta(days=1), periods=a["horizon"]), {}, []
    for s, x in hist.items():
        if len(x) >= a["min_history"]:
            groups.setdefault(len(x), []).append(s)
    for g in [g[i:i + 8] for g in groups.values() for i in range(0, len(g), 8)]:  # all 30 at once would need 8 GB
        x = np.stack([np.column_stack([hist[s][list("ohlc")], hist[s]["q"] / hist[s]["c"], hist[s]["q"]]) for s in g]).astype(float)
        end = K.paths(tok, model, x, hist[g[0]].index, future, a["paths"], seed=day.toordinal())[:, :, -1, 3] / x[:, -1:, 3] - 1
        rows += [(s, e.mean(), (e > 0).mean()) for s, e in zip(g, end)]
    return pd.DataFrame(rows, columns=["sym", "forecast", "up"]).sort_values("forecast", ascending=False)


def update_picks(root: Path, st: dict, p: Panel, make=forecast):
    """Make the forecasts that are due and not stored yet. The day's ATR is stored too, for the stop."""
    a, d, full = st["params"], daily(p), p.time[-1]
    last = full.normalize() if full.hour == 20 else full.normalize() - pd.Timedelta(days=1)
    for day in signal_days(st, last):
        f = root / "picks" / f"{day:%Y-%m-%d}.csv"
        if f.exists():
            continue
        top = d["liq"].loc[day].drop("BTCUSDT").dropna().sort_values(ascending=False, kind="stable").index[: a["topn"]]
        x = make(history(p, list(top), day, a["history"]), day, a)
        write(f, x.assign(atr=d["atr"].loc[day].reindex(x["sym"]).to_numpy(), close=d["c"].loc[day].reindex(x["sym"]).to_numpy()))


def read_picks(root: Path) -> dict[pd.Timestamp, pd.DataFrame]:
    return {pd.Timestamp(f.stem): pd.read_csv(f) for f in sorted((root / "picks").glob("[0-9]*.csv"))}


def replay(p: Panel, st: dict, picks: dict[pd.Timestamp, pd.DataFrame]):
    """dict with the equity per 4h bar, events, open positions and money paid in"""
    a, t0 = st["params"], int(np.searchsorted(p.ts, day_ms(date.fromisoformat(st["start"]))))
    if t0 >= len(p.ts):
        return None
    col = {s: j for j, s in enumerate(p.syms)}
    cash, paid, pos, curve, events = float(st["equity"]), 0.0, {}, [], []

    def close(s, px, t, why):
        nonlocal cash
        x = pos.pop(s)
        g = x["qty"] * (px - x["entry"]) - x["qty"] * px * a["cost"]
        cash += g
        events.append((p.time[t], why, s, x["qty"] * px, px, np.nan, np.nan, x["pnl"] + g))

    def value(t, k):
        for s, x in pos.items():
            if not np.isnan(v := getattr(p, k)[t, col[s]]):
                x["last"] = v
        return cash + sum(x["qty"] * (x["last"] - x["entry"]) for x in pos.values())

    for t in range(t0, len(p.ts)):
        now, eq = p.time[t], value(t, "o")
        if t > t0 and now.day == 1 and now.hour == 0 and st["monthly"] == "reset":
            f = st["equity"] - eq
            cash, paid, eq = cash + f, paid + f, eq + f
            events.append((now, "deposit", "", f, np.nan, np.nan, np.nan, np.nan))
        for s in [s for s, x in pos.items() if t - x["born"] >= a["max_days"] * BARS_DAY]:
            if not np.isnan(p.o[t, col[s]]):
                close(s, p.o[t, col[s]], t, "time")
        if now.hour == 0 and (x := picks.get(now - pd.Timedelta(days=1))) is not None:
            gross = sum(y["qty"] * y["last"] for y in pos.values())
            for r in x.sort_values("forecast", ascending=False).itertuples():
                if len(pos) >= a["max_pos"] or r.forecast <= 0:
                    break
                if r.sym in pos or r.sym not in col or np.isnan(px := p.o[t, col[r.sym]]) or not r.atr > 0:
                    continue
                stop = min(a["atr"] * r.atr / px, a["max_stop"])
                size = min(eq * a["risk"] / stop, eq * a["max_lev"] - gross)
                if size < a["min_order"].get(r.sym, a["min_order_other"]):
                    continue
                gross += size
                cash -= size * a["cost"]
                pos[r.sym] = {"qty": size / px, "entry": px, "last": px, "stop": px * (1 - stop),
                              "target": px * (1 + a["reward"] * stop), "born": t, "pnl": -size * a["cost"]}
                events.append((now, "buy", r.sym, size, px, pos[r.sym]["stop"], pos[r.sym]["target"], np.nan))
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
            if l <= x["stop"]:  # a bar that touches both counts as a stop
                close(s, min(o, x["stop"]), t, "stop")
            elif h >= x["target"]:
                close(s, max(o, x["target"]), t, "target")
        curve.append(value(t, "c"))
    ev = pd.DataFrame(events, columns=["time", "event", "sym", "usdt", "price", "stop", "target", "pnl"])
    return {"curve": pd.DataFrame({"time": p.time[t0:], "equity": curve}), "events": ev, "pos": pos, "paid": paid}


def report(root: Path, st: dict, notes: list[str], make=forecast) -> str:
    p = panel(root, st)
    if quiet := looks_like_stock(p):
        notes.append("주식 토큰으로 의심되는 종목 (주말에 거의 안 움직임): " + " ".join(quiet))
    update_picks(root, st, p, make)
    picks = read_picks(root)
    out = []
    if picks:
        day, x = list(picks.items())[-1]
        show = lambda z: ", ".join(f"{r.sym} {r.forecast:+.1%}" for r in z.itertuples())
        out.append(f"{day:%Y-%m-%d} 마감 기준 30일 예측: 상승 {int((x['forecast'] > 0).sum())}개 / {len(x)}개. 상위 {show(x.head(5))}")
    r = replay(p, st, picks)
    if r is None:
        return "\n".join([f"모의 거래 시작일 {st['start']}의 시세를 기다리는 중입니다.", *out, *notes])
    curve, ev = r["curve"], r["events"]
    write(root / "equity.csv", curve)
    write(root / "events.csv", ev)
    won = lambda v: f"{v * st['krw']:,.0f}원"
    e, put = curve["equity"].iloc[-1], st["equity"] + r["paid"]
    done = ev[ev["pnl"].notna()]
    head = [f"{curve['time'].iloc[-1]:%Y-%m-%d} 마감: 평가액 {won(e)} ({e:.2f} USDT), 넣은 돈 {won(put)}, 손익 {won(e - put)}, "
            f"끝난 거래 {len(done)}건 중 이익 {int((done['pnl'] > 0).sum())}건"]
    head += [f"  롱 {s} {x['qty'] * x['last']:.2f} USDT, 진입 {x['entry']:.6g}, 현재 {x['last']:.6g}, 손절 {x['stop']:.6g}, 익절 {x['target']:.6g}"
             for s, x in r["pos"].items()]
    today = ev[ev["time"] >= curve["time"].iloc[-1].normalize()]
    head += [f"  당일 {x.event}: {x.sym}" for x in today.itertuples()]
    return "\n".join(head + out + notes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--start", help="first day that may hold a trade, UTC; only used to create the account")
    ap.add_argument("--won", type=float, default=100_000, help="starting amount in won")
    ap.add_argument("--krw", type=float, help="won per USDT; fixed when the account is created")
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
        st = {"start": a.start, "first_signal": str(date.fromisoformat(a.start) - timedelta(days=1)), "equity": round(a.won / a.krw, 4),
              "krw": a.krw, "monthly": "reset", "params": PARAMS, "coins": {s: 0 for s in symbols() if s not in skip}, "other": []}
    st["coins"] |= {s: day_ms(today + timedelta(days=1)) for s in a.coin if s not in st["coins"]}
    st["other"] = sorted(set(st["other"]) | set(a.not_coin))
    write(acc, json.dumps(st, indent=1))
    last = date.fromisoformat(a.until) if a.until else today - timedelta(days=1)
    print(report(root, st, collect(root, st, last)))


if __name__ == "__main__":
    main()
