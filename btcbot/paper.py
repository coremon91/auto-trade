"""Paper trading on live Binance prices. Uses public market data only: there is no API key and no order code here.

  python -m btcbot.paper            # keep running, acts after every 15m close
  python -m btcbot.paper --once     # one update, then exit (for cron)
  python -m btcbot.paper --reset    # forget the paper account and start again from now

Every update replays the account from its start time through the same engine as the backtest, so a crash or a
restart cannot corrupt it. If the program was off for a while, it fills in what the rules would have done meanwhile.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

from . import data
from .engine import Risk, run
from .features import DAY, H1, M15, Bars
from .strategies import STRATEGIES, Market, Params

WARMUP = 150 * DAY


def _update(path: Path, get, sym: str, itv: str, start: int) -> pd.DataFrame:
    old = pd.read_csv(path, float_precision="round_trip") if path.exists() else None
    new = get(sym, itv, int(old["ts"].iloc[-1]) + 1 if old is not None and len(old) else start)
    df = new if old is None else pd.concat([old, new], ignore_index=True) if len(new) else old
    df = df.drop_duplicates("ts").sort_values("ts")
    if len(new):
        tmp = path.with_suffix(".tmp")
        df.to_csv(tmp, index=False)
        tmp.replace(path)
    return df


def load_state(root: Path, strategies: str, equity: float, now: int) -> dict:
    p = root / "account.json"
    if p.exists():
        return json.loads(p.read_text())
    root.mkdir(parents=True, exist_ok=True)
    st = {"start": now // M15 * M15, "strategies": strategies, "params": asdict(Params()), "risk": asdict(Risk(equity=equity))}
    p.write_text(json.dumps(st, indent=1))
    return st


def update(root: Path, st: dict, klines=data.rest_klines, funding=data.rest_funding):
    b = Bars.from_df(_update(root / "btc_15m.csv", klines, "BTCUSDT", "15m", st["start"] - WARMUP), M15)
    d = Bars.from_df(_update(root / "dom_1h.csv", klines, "BTCDOMUSDT", "1h", st["start"] - WARMUP), H1)
    m = Market(b, d)
    res = run(m, m.signals(st["strategies"], Params(**st["params"])), Risk(**st["risk"]),
              data.funding_map(funding("BTCUSDT", st["start"])), start=st["start"])
    pd.DataFrame([asdict(t) for t in res.trades]).to_csv(root / "trades.csv", index=False)
    return m, res


def report(m: Market, res, st: dict) -> str:
    px = float(m.b.c[-1])
    when = datetime.fromtimestamp(m.b.end[-1] / 1000).strftime("%m-%d %H:%M")
    wins = sum(t.r > 0 for t in res.trades)
    out = [f"[{when}] BTC {px:,.1f} | 모의 계좌 {res.equity:,.2f} USDT ({res.equity / st['risk']['equity'] - 1:+.2%}) | 종료 {len(res.trades)}건, 수익 {wins}건"]
    if res.open:
        t = res.open.t
        pnl = t.side * (px - t.entry) * res.open.left
        tp = f"{t.tp:,.1f}" if t.tp and not res.open.hit_tp else "-"
        out.append(f"  보유: {'롱' if t.side > 0 else '숏'} {res.open.left:.4f} BTC @ {t.entry:,.1f} | 손절 {res.open.stop:,.1f} | 익절 {tp} | 평가손익 {pnl:+,.2f}")
    if res.halted:
        out.append("  최대 손실 한도에 도달해 신규 진입을 멈춘 상태입니다.")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/paper")
    ap.add_argument("--strategies", default="D", help="e.g. D or AD, only read when the account is created")
    ap.add_argument("--equity", type=float, default=10_000)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--reset", action="store_true")
    a = ap.parse_args(argv)
    if set(a.strategies) - set(STRATEGIES):
        ap.error(f"unknown strategy, choose from {''.join(STRATEGIES)}")
    root = Path(a.dir)
    if a.reset:
        for n in ("account.json", "btc_15m.csv", "dom_1h.csv", "trades.csv"):
            (root / n).unlink(missing_ok=True)
    st = load_state(root, a.strategies, a.equity, int(time.time() * 1000))
    while True:
        try:
            m, res = update(root, st)
            print(report(m, res, st), flush=True)
        except requests.RequestException as e:
            if getattr(e.response, "status_code", None) in (403, 451):
                raise SystemExit("바이낸스가 이 지역이나 네트워크의 접속을 허용하지 않습니다. 재시도하지 않고 종료합니다.")
            if a.once:
                raise
            print(f"시세를 받지 못했습니다. 1분 뒤 다시 시도합니다: {e}", flush=True)
            time.sleep(60)
            continue
        if a.once:
            return
        time.sleep(M15 / 1000 - time.time() % (M15 / 1000) + 5)


if __name__ == "__main__":
    main()
