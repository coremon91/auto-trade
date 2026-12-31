import numpy as np
import pytest

from btcbot.engine import Risk, run
from btcbot.features import DAY, H1, M15, Bars
from btcbot.strategies import STRATEGIES, Market, Params, Signal

T0 = 1_640_995_200_000  # 2022-01-01
FREE = Risk(fee=0, slip=0, max_dd=0, daily_loss=1)


def walk(n, seed=0, step=M15, vol=0.004):
    g = np.random.default_rng(seed)
    regime = np.repeat(g.normal(0, 0.0006, n // 400 + 1), 400)[:n]
    amp = vol * np.repeat(g.choice([0.3, 1, 1.8], n // 150 + 1), 150)[:n]
    c = 40_000 * np.exp(np.cumsum(regime + g.normal(0, 1, n) * amp))
    o = np.r_[40_000, c[:-1]]
    wick = np.abs(g.normal(0, 1, (2, n))) * amp * 0.6
    return Bars(T0 + np.arange(n) * step, o, np.maximum(o, c) * (1 + wick[0]), np.minimum(o, c) * (1 - wick[1]), c,
                g.lognormal(0, 0.6, n) * (1 + 60 * np.abs(c / o - 1)), step)


@pytest.fixture(scope="module")
def data():
    n = 30_000
    return walk(n, 1), walk(n // 4, 2, H1, 0.002)


LOOSE = Params(a_vol=1.0, a_adx=10, b_pct=0.6, b_vol=1.1, c_vol=1.1)


def cut(b, k):
    return Bars(b.ts[:k], b.o[:k], b.h[:k], b.l[:k], b.c[:k], b.v[:k], b.step)


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_signals_never_look_ahead(data, name):
    b, d = data
    full = Market(b, d).signals([name], LOOSE)
    assert len(full) > 5
    for s in full[:: max(1, len(full) // 6)]:
        k = s.i + 1  # only what was known when the signal bar closed
        got = Market(cut(b, k), cut(d, int(np.searchsorted(d.end, b.end[s.i], "right")))).signals([name], LOOSE)
        assert got == [x for x in full if x.i <= s.i]


def flat(prices):
    """1 warm-up bar then bars given as (o, h, l, c)."""
    p = np.array([(100, 100, 100, 100)] + prices, float)
    n = 80
    p = np.vstack([p, np.repeat([[p[-1, 3]] * 4], n - len(p), 0)])
    return Market(Bars(T0 + np.arange(n) * M15, *p.T, np.ones(n), M15), None)


def sig(**k):
    return Signal(**({"i": 0, "ts": 0, "strategy": "X", "side": 1, "sl": 98.0, "setup": (1,)} | k))


def test_stop_assumed_first_and_gap_fills_at_open():
    r = run(flat([(100, 110, 97, 100)]), [sig()], FREE)
    assert r.trades[0].reason == "sl" and r.trades[0].r == pytest.approx(-1)
    r = run(flat([(100, 101, 99, 100), (95, 96, 94, 95)]), [sig()], FREE)
    assert r.trades[0].exit == 95 and r.trades[0].r == pytest.approx(-2.5)


def test_target_long_and_short():
    r = run(flat([(100, 101, 99, 100), (100, 107, 99, 106)]), [sig()], FREE)
    assert r.trades[0].r == pytest.approx(3) and r.equity == pytest.approx(10_300)
    r = run(flat([(100, 101, 99, 100), (100, 101, 93, 94)]), [sig(side=-1, sl=102.0)], FREE)
    assert r.trades[0].r == pytest.approx(3)


def test_size_leverage_cap_and_min_stop():
    t = run(flat([(100, 101, 97, 98)]), [sig()], FREE).trades[0]
    assert t.risk_usd == pytest.approx(100)
    t = run(flat([(100, 101, 97, 98)]), [sig(sl=99.9)], FREE).trades[0]
    assert t.sl == pytest.approx(99.4)  # widened to 0.6%
    t = run(flat([(100, 101, 97, 98)]), [sig(sl=99.4)], Risk(fee=0, slip=0, risk=0.05)).trades[0]
    assert t.qty * t.entry == pytest.approx(50_000)
    assert not run(flat([(100, 101, 80, 98)]), [sig(sl=85.0)], FREE).trades


def test_costs_and_funding():
    m = flat([(100, 101, 99, 100), (100, 107, 99, 106)])
    t = run(m, [sig()], Risk(slip=0), {int(m.b.ts[2]): 0.001}).trades[0]
    assert t.qty == pytest.approx(50)
    assert t.fees == pytest.approx(50 * 206 * 0.0005) and t.funding == pytest.approx(5)
    assert t.r == pytest.approx((300 - t.fees - 5) / 100)


def test_partial_target_time_stop_and_one_entry_per_setup():
    r = run(flat([(100, 101, 99, 100), (100, 107, 99, 106), (106, 106, 90, 91)]), [sig(tp_frac=0.5)], FREE)
    assert r.trades[0].r == pytest.approx(0.5 * 3 - 0.5)
    r = run(flat([(100, 101, 99, 100)]), [sig(time_stop=5 * H1)], FREE)
    assert r.trades[0].reason == "time" and r.trades[0].exit_ts - r.trades[0].entry_ts == 5 * H1
    r = run(flat([(100, 101, 97, 100)]), [sig(), sig(i=3)], FREE)
    assert len(r.trades) == 1


def test_daily_loss_and_drawdown_brakes():
    bars = [(100, 100, 97, 100)] * 6
    many = [sig(i=i, setup=(i,)) for i in range(6)]
    assert len(run(flat(bars), many, Risk(fee=0, slip=0, max_dd=0, daily_loss=0.03)).trades) == 4
    r = run(flat(bars), many, Risk(fee=0, slip=0, max_dd=0.015, daily_loss=1))
    assert r.halted and len(r.trades) == 2


def test_equity_matches_trades(data):
    m = Market(*data)
    r = run(m, m.signals("ABCD", LOOSE), Risk(max_dd=0))
    assert len(r.trades) > 30
    if r.open is None:
        assert r.equity == pytest.approx(10_000 + sum(t.gross - t.fees - t.funding for t in r.trades))
    assert all(a.exit_ts <= b.entry_ts + M15 for a, b in zip(r.trades, r.trades[1:]))
    assert DAY == 96 * M15
