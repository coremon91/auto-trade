import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("numba")
from btcbot import breakout as B
from btcbot import forward as F

H4 = 4 * 3_600_000
T0 = F.day_ms(F.date(2026, 1, 1))
START = "2026-02-20"
BREAK = 52  # day number of the breakout, 2026-02-22


def market(after, btc_after):
    """Flat for 51 days, BTC leaves its range on day 52, then everything drifts by `after` / `btc_after` a day."""
    days, names = 90, ["BTCUSDT", "ETHUSDT", "AUSDT", "BUSDT", "CUSDT", "DUSDT", "WEAKUSDT"]
    n = len(names)
    c = np.full((days * 6, n), 100.0)
    k = BREAK * 6
    c[k + 5:] = [104, 110, 110, 110, 110, 110, 90]
    step = np.arange(1, len(c) - k - 5)[:, None] / 6
    c[k + 6:] *= (1 + np.array([btc_after] + [after] * (n - 1))) ** step
    o = np.vstack([np.full((1, n), 100.0), c[:-1]])
    vol = np.array([900, 800, 700, 600, 500, 400, 1000.0])
    return names, o, c, vol


def run(tmp_path, monkeypatch, after=0.0, btc_after=0.0, until=F.date(2026, 3, 10), **acc):
    names, o, c, vol = market(after, btc_after)

    def fetch_day(d, syms):
        t = np.arange(6) + (F.day_ms(d) - T0) // H4
        return pd.concat([pd.DataFrame({"sym": s, "ts": T0 + t * H4, "o": o[t, j], "h": np.maximum(o, c)[t, j] * 1.01,
                                        "l": np.minimum(o, c)[t, j] * 0.99, "c": c[t, j], "q": vol[j]}) for j, s in enumerate(names) if s in syms])

    monkeypatch.setattr(F, "fetch_day", fetch_day)
    monkeypatch.setattr(F, "fetch_funding", lambda m, s: None)
    monkeypatch.setattr(F, "symbols", lambda: names)
    st = {"start": START, "equity": 75.0, "krw": 1300.0, "monthly": "none", "monthly_from": "", "other": [], "coins": {s: 0 for s in names},
          "params": B.PARAMS | {"trigger": 102.0, "exit": 96.0, "floor": 90.0, "min_order": {"ETHUSDT": 30}}} | acc
    text = B.report(tmp_path, st, F.collect(tmp_path, st, until))
    return text, pd.read_csv(tmp_path / "events.csv"), pd.read_csv(tmp_path / "equity.csv"), st


def test_waits_until_the_breakout(tmp_path, monkeypatch):
    text, ev, eq, _ = run(tmp_path, monkeypatch, until=F.date(2026, 2, 21))
    assert "대기 중" in text and ev.empty and (eq.equity == 75).all()


def test_buys_three_most_traded_strong_coins_and_loses_two_percent_at_the_stop(tmp_path, monkeypatch):
    _, ev, _, _ = run(tmp_path, monkeypatch, after=-0.05)
    buy, stop = ev[ev.event == "buy"], ev[ev.event == "stop"]
    assert buy.sym.tolist() == ["AUSDT", "BUSDT", "CUSDT"]  # ETH's minimum order is too big, WEAK lags Bitcoin
    assert (buy.time == "2026-02-22 00:00:00").sum() == 0 and buy.time.nunique() == 1
    assert pd.Timestamp(buy.time.iloc[0]) == pd.Timestamp(START) + pd.Timedelta(days=BREAK - 50 + 1)
    assert len(stop) == 3 and np.allclose(buy.usdt * (1 - buy.stop / buy.price), 1.5)
    assert np.allclose(stop.pnl, -1.5, atol=0.05)


def test_target_pays_three_times_the_risk(tmp_path, monkeypatch):
    _, ev, eq, _ = run(tmp_path, monkeypatch, after=0.08)
    assert np.allclose(ev[ev.event == "target"].pnl, 4.5, atol=0.05) and eq.equity.iloc[-1] > 88


def test_bitcoin_falling_back_sells_all_and_a_broken_floor_stops_buying(tmp_path, monkeypatch):
    text, ev, _, _ = run(tmp_path, monkeypatch, btc_after=-0.02)
    assert (ev.event == "btc exit").sum() == 3 and (ev.event == "premise broken").sum() == 1 and "깨졌습니다" in text


@pytest.mark.parametrize("mode,deposit", [("reset", None), ("add", 75.0)])
def test_monthly_money_is_not_counted_as_profit(tmp_path, monkeypatch, mode, deposit):
    _, ev, eq, _ = run(tmp_path, monkeypatch, after=-0.05, until=F.date(2026, 3, 2), monthly=mode, monthly_from="2026-03")
    d = ev[ev.event == "deposit"]
    before = eq.equity[eq.time < "2026-03-01"].iloc[-1]
    assert len(d) == 1 and d.usdt.iloc[0] == pytest.approx(deposit or 75 - before)


def test_account_survives_a_round_trip(tmp_path, monkeypatch):
    a = run(tmp_path, monkeypatch, after=0.03, until=F.date(2026, 3, 1))
    b = run(tmp_path, monkeypatch, after=0.03)
    pd.testing.assert_frame_equal(a[2], b[2].iloc[: len(a[2])])
    json.dumps(a[3])
