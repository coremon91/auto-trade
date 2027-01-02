"""Forward paper test of 14-day relative strength, one update a day from Binance's public daily files. No orders.

python -m btcbot.forward --dir /mnt/project-files/paper-rs

Rules (frozen in account.json when the account is created): the 30 most traded coins, long the top fifth and short the
bottom fifth by 14-day return, inverse-volatility sizes, 15% volatility target, stop at 4 daily standard deviations
but never further than 50% from the entry.
The account is split in seven; one seventh is rebalanced each day at 00:00 UTC, so it takes a week to be fully invested.

A day is stored once and never downloaded again, and the whole account is replayed from those files, so the record
cannot drift. The only thing that may change later is funding, which Binance publishes once a month.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ARCHIVE, _ms, _zip
from .features import H4
from .portfolio import BARS_DAY, NOT_CRYPTO, REUSED, Panel, lag, rebalance
from .universe import symbols

WARMUP = 45  # days before the start: 30 days of volume and volatility, plus margin
PARAMS = {"days": 14, "topn": 30, "share": 0.2, "target": 0.15, "stop": 4.0, "max_stop": 0.5, "cost": 0.001}
COLS = ["sym", "ts", "o", "h", "l", "c", "q"]
SLEEVES = 7


def day_ms(d: date) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp() * 1000)


def write(path: Path, text_or_df):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("tmp-" + path.name)
    if isinstance(text_or_df, str):
        tmp.write_text(text_or_df)
    else:
        text_or_df.to_csv(tmp, index=False)
    tmp.replace(path)


def fetch_day(d: date, syms: list[str]) -> pd.DataFrame:
    def one(s):
        x = _zip(f"{ARCHIVE}/daily/klines/{s}/4h/{s}-4h-{d}.zip")
        if x is None:
            return None
        x = x.iloc[:, [0, 1, 2, 3, 4, 7]].set_axis(COLS[1:], axis=1)
        x["ts"] = _ms(x["ts"])
        x.insert(0, "sym", s)
        return x

    with ThreadPoolExecutor(48) as ex:
        got = [x for x in ex.map(one, syms) if x is not None]
    return pd.concat(got, ignore_index=True) if got else pd.DataFrame(columns=COLS)


def fetch_funding(month: str, syms: list[str]) -> pd.DataFrame | None:
    get = lambda s: _zip(f"{ARCHIVE}/monthly/fundingRate/{s}/{s}-fundingRate-{month}.zip")
    if get("BTCUSDT") is None:
        return None
    with ThreadPoolExecutor(48) as ex:
        rows = [x.iloc[:, [0, -1]].set_axis(["ts", "rate"], axis=1).assign(sym=s) for s, x in zip(syms, ex.map(get, syms)) if x is not None]
    df = pd.concat(rows, ignore_index=True)
    df["ts"] = _ms(df["ts"])
    return df


def collect(root: Path, st: dict, last: date) -> list[str]:
    """Store every finished day up to `last` that is published. Returns notes for the report."""
    notes = []
    listed = [s for s in symbols() if s not in NOT_CRYPTO and s not in REUSED and s not in st["other"]]
    new = [s for s in listed if s not in st["coins"]]
    if new:
        notes.append("검토 필요한 새 종목 (코인인지 확인 전까지 거래 대상에서 제외): " + " ".join(new))
    coins = [s for s in listed if s in st["coins"]]
    start = date.fromisoformat(st["start"])
    d, before = start - timedelta(days=WARMUP), None
    while d <= last:
        p = root / "days" / f"{d}.csv.gz"
        if not p.exists():
            x = fetch_day(d, coins)
            n = x["sym"].nunique()
            before = before or (pd.read_csv(q)["sym"].nunique() if (q := root / "days" / f"{d - timedelta(days=1)}.csv.gz").exists() else None)
            late = (last - d).days >= 3
            if "BTCUSDT" not in set(x["sym"]) or (before and n < 0.95 * before and not late):
                notes.append(f"{d} 시세가 아직 다 올라오지 않아 다음 실행에서 반영합니다.")
                break
            write(p, x)
            before = n
        d += timedelta(days=1)
    m = start.replace(day=1)
    while m <= last:
        p = root / "funding" / f"{m:%Y-%m}.csv.gz"
        if not p.exists() and (x := fetch_funding(f"{m:%Y-%m}", coins)) is not None:
            write(p, x)
        m = (m + timedelta(days=32)).replace(day=1)
    return notes


def panel(root: Path, st: dict) -> Panel:
    k = pd.concat([pd.read_csv(p) for p in sorted((root / "days").glob("[0-9]*.csv.gz"))], ignore_index=True)
    k = k[k["q"] > 0]
    ts = np.arange(k["ts"].min(), k["ts"].max() + 1, H4)
    z = {"ts": ts}
    for x in "ohlcq":
        w = k.pivot(index="ts", columns="sym", values=x).reindex(ts)
        z[x] = w.to_numpy(float)
    z["syms"] = w.columns.to_numpy(str)
    f = np.zeros(z["c"].shape)
    col = {s: j for j, s in enumerate(z["syms"])}
    for p in sorted((root / "funding").glob("[0-9]*.csv.gz")):
        x = pd.read_csv(p)
        x = x[x["sym"].isin(col)]
        i = ((x["ts"] - ts[0]) // H4).to_numpy()
        ok = (i >= 0) & (i < len(ts))
        np.add.at(f, (i[ok], x["sym"].map(col).to_numpy()[ok]), x["rate"].to_numpy()[ok])
    z["f"] = f
    return Panel(z, NOT_CRYPTO | set(st["other"]), {s: t for s, t in st["coins"].items() if t})


def replay(p: Panel, st: dict):
    """(equity per 4h bar, events, open positions as shares of the account)"""
    a, t0 = st["params"], int(np.searchsorted(p.ts, day_ms(date.fromisoformat(st["start"]))))
    if t0 >= len(p.ts) - 1:
        return None
    score = p.c / lag(p.c, a["days"] * BARS_DAY) - 1
    rets, events, now = [], [], np.zeros(len(p.syms))
    levels: dict[int, list] = {}
    for k in range(SLEEVES):
        log: list = []
        cv, _ = rebalance(p, score, a["topn"], t0, share=a["share"], target=a["target"], offset=k * BARS_DAY,
                          cost=a["cost"], stop=a["stop"], max_stop=a["max_stop"], log=log)
        rets.append(np.r_[cv[0] - 1, cv[1:] / cv[:-1] - 1])
        for t, what, w, ent, lvl in log:
            for j in np.flatnonzero(w):
                if what == "end":
                    now[j] += w[j] / SLEEVES
                    levels.setdefault(int(j), []).append(lvl[j])
                else:
                    events.append((pd.Timestamp(p.ts[t], unit="ms"), what, k, p.syms[j], round(w[j] / SLEEVES, 5), ent[j], lvl[j]))
    # a sleeve's return at bar t is earned from that bar's open to the next one
    eq = st["equity"] * np.cumprod(1 + np.mean(rets, 0))
    ev = pd.DataFrame(events, columns=["time", "event", "sleeve", "sym", "weight", "entry", "stop"]).sort_values(["time", "sleeve"])
    pos = [(p.syms[j], now[j], levels[int(j)]) for j in np.argsort(-now) if abs(now[j]) > 1e-9]
    return pd.DataFrame({"time": p.time[t0:], "equity": eq}), ev, pos


def looks_like_stock(p: Panel, limit: float = 0.45) -> list[str]:
    """Coins move at weekends, stock contracts hardly do. In December 2026 the 25 lowest ratios were all stocks; BTC is at 0.63."""
    sun = p.time.dayofweek == 6
    wk = np.asarray((p.time.dayofweek == 5) | (sun & (p.time.hour < 20)))
    a = pd.DataFrame(np.abs(p.ret), columns=p.syms)
    a = a.loc[:, a.iloc[-30 * BARS_DAY:].notna().sum() >= 14 * BARS_DAY].iloc[-30 * BARS_DAY:]
    wk = wk[-30 * BARS_DAY:]
    r = a[wk].median() / a[~wk].median()
    near, _ = p.top(80)  # the rest cannot be picked soon, and sleepy old coins live there
    return sorted(s for s in r[r < limit].index if near[-1, list(p.syms).index(s)])


def report(root: Path, st: dict, notes: list[str]) -> str:
    p = panel(root, st)
    if quiet := looks_like_stock(p):
        notes.append("주식 토큰으로 의심되는 종목 (주말에 거의 안 움직임): " + " ".join(quiet))
    got = replay(p, st)
    if got is None:
        return "\n".join([f"모의 거래 시작일 {st['start']}의 시세를 기다리는 중입니다.", *notes])
    curve, ev, pos = got
    old = root / "equity.csv"
    if old.exists():
        o = pd.read_csv(old, parse_dates=["time"]).iloc[:-1].merge(curve, on="time")
        diff = (o["equity_y"] / o["equity_x"] - 1).abs().max() if len(o) else 0
        if diff > 1e-9:
            notes.append(f"과거 기록이 최대 {diff:.3%} 바뀌었습니다 (월간 펀딩비가 새로 반영된 경우 정상).")
    write(old, curve)
    write(root / "events.csv", ev)
    e = curve["equity"].to_numpy()
    dd = 1 - e[-1] / max(st["equity"], e.max())
    day = curve.set_index("time")["equity"].resample("1D").last()
    prev = day.iloc[-2] if len(day) > 1 else st["equity"]
    lng, sht = sum(w for _, w, _ in pos if w > 0), -sum(w for _, w, _ in pos if w < 0)
    out = [f"{curve['time'].iloc[-1]:%Y-%m-%d} 마감: {e[-1]:,.2f} USDT, 누적 {e[-1] / st['equity'] - 1:+.2%}, 당일 {e[-1] / prev - 1:+.2%}, 고점 대비 -{dd:.2%}",
           f"롱 {lng:.1%} / 숏 {sht:.1%} (계좌 대비), 누적 손절 {int((ev['event'] == 'stop').sum())}건"]
    out += [f"  {'롱' if w > 0 else '숏'} {s} {abs(w):.2%} 가장 가까운 손절 {(max if w > 0 else min)(lv):.6g}" for s, w, lv in pos]
    today = ev[ev["time"] >= curve["time"].iloc[-1].normalize()]
    out += [f"  당일 손절: {r.sym}" for r in today[today["event"] == "stop"].itertuples()]
    return "\n".join(out + notes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--start", help="first day, UTC; only used to create the account")
    ap.add_argument("--equity", type=float, default=10_000)
    ap.add_argument("--until", help="last day to use (for tests)")
    ap.add_argument("--coin", nargs="*", default=[], help="accept new symbols as coins, tradable from today")
    ap.add_argument("--not-coin", nargs="*", default=[], help="mark new symbols as stocks, commodities and so on")
    a = ap.parse_args()
    root = Path(a.dir)
    acc = root / "account.json"
    if acc.exists():
        st = json.loads(acc.read_text())
    else:
        if not a.start:
            ap.error("--start is needed to create the account")
        st = {"start": a.start, "equity": a.equity, "params": PARAMS, "coins": {s: 0 for s in symbols() if s not in NOT_CRYPTO}, "other": []}
    today = datetime.now(timezone.utc).date()
    st["coins"] |= {s: day_ms(today + timedelta(days=1)) for s in a.coin if s not in st["coins"]}
    st["other"] = sorted(set(st["other"]) | set(a.not_coin))
    write(acc, json.dumps(st, indent=1))
    last = date.fromisoformat(a.until) if a.until else today - timedelta(days=1)
    print(report(root, st, collect(root, st, last)))


if __name__ == "__main__":
    main()
