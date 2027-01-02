import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("numba")
from btcbot import forward as F

H4 = 4 * 3_600_000
T0 = F.day_ms(F.date(2026, 1, 1))


@pytest.fixture
def account(tmp_path, monkeypatch):
    g = np.random.default_rng(1)
    days, n = 80, 40
    names = ["BTCUSDT"] + [f"C{i}USDT" for i in range(n - 1)]
    c = 100 * np.exp(g.normal(0, 0.02, (days * 6, n)).cumsum(0))
    o = np.vstack([np.full((1, n), 100.0), c[:-1]])
    vol = np.linspace(500, 100, n)

    def fetch_day(d, syms):
        t = np.arange(6) + (F.day_ms(d) - T0) // H4
        if t[0] >= len(c):
            return pd.DataFrame(columns=F.COLS)
        return pd.concat([pd.DataFrame({"sym": s, "ts": T0 + t * H4, "o": o[t, j], "h": np.maximum(o, c)[t, j] * 1.003,
                                        "l": np.minimum(o, c)[t, j] * 0.997, "c": c[t, j], "q": vol[j]}) for j, s in enumerate(names) if s in syms])

    monkeypatch.setattr(F, "fetch_day", fetch_day)
    monkeypatch.setattr(F, "fetch_funding", lambda m, s: None)
    monkeypatch.setattr(F, "symbols", lambda: names + ["NEWUSDT"])
    return tmp_path, {"start": "2026-02-20", "equity": 1000.0, "params": F.PARAMS, "coins": {s: 0 for s in names}, "other": []}


def test_daily_updates_equal_one_update(account):
    root, st = account
    for sub, stops in {"daily": range(20, 28), "once": [27]}.items():
        (root / sub).mkdir()
        for d in stops:
            text = F.report(root / sub, st, F.collect(root / sub, st, F.date(2026, 2, d)))
        assert "NEWUSDT" in text and "바뀌었습니다" not in text and "마감" in text
    a, b = (pd.read_csv(root / s / "equity.csv") for s in ("daily", "once"))
    pd.testing.assert_frame_equal(a, b)
    ev = pd.read_csv(root / "once" / "events.csv")
    assert ev[ev.event == "rebalance"].groupby("sleeve").size().tolist() == [24] + [12] * 6  # 6 long + 6 short, 8 days
    assert ((ev.stop / ev.entry - 1).abs() <= 0.5 + 1e-9).all() and not ev.sym.eq("NEWUSDT").any()


def test_unpublished_day_waits(account):
    root, st = account
    notes = F.collect(root, st, F.date(2026, 3, 25))
    assert any("다음 실행" in x for x in notes) and not (root / "days" / "2026-03-25.csv.gz").exists()


def test_coin_is_not_tradable_before_it_was_reviewed(account):
    root, st = account
    F.collect(root, st, F.date(2026, 2, 25))
    st["coins"]["C0USDT"] = F.day_ms(F.date(2026, 2, 23))
    p = F.panel(root, st)
    j = list(p.syms).index("C0USDT")
    m, _ = p.top(30)
    assert not m[p.ts < st["coins"]["C0USDT"], j].any() and m[-1, j]
    json.dumps(st)


def test_weekend_quiet_contract_is_reported():
    t = pd.date_range("2026-01-01", periods=400, freq="4h")
    g = np.random.default_rng(0).normal(0, 0.01, (400, 2))
    g[t.dayofweek >= 5, 1] *= 0.1
    c = 100 * np.exp(g.cumsum(0))
    z = {k: c.copy() for k in "ohlcq"} | {"f": c * 0, "ts": t.as_unit("ms").asi8, "syms": np.array(["BTCUSDT", "STOCKUSDT"])}
    z["q"] = np.full_like(c, 5.0)
    assert F.looks_like_stock(F.Panel(z)) == ["STOCKUSDT"]
