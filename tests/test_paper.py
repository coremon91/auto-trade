import pandas as pd

from btcbot import paper
from btcbot.features import DAY, H1, M15
from tests.test_btcbot import T0, walk


def test_incremental_updates_match_one_replay(tmp_path):
    b, d = walk(24_000, 5), walk(6_000, 6, H1, 0.002)
    clock = {"now": 0}

    def klines(sym, itv, start):
        x = b if itv == "15m" else d
        ok = (x.ts >= start) & (x.end <= clock["now"])
        return pd.DataFrame({k: getattr(x, k)[ok] for k in ["ts", *"ohlcv"]})

    funding = lambda sym, start: pd.DataFrame([(T0 + k * 8 * H1, 1e-4) for k in range(800)], columns=["ts", "rate"])
    start, end = T0 + 160 * DAY, int(b.end[-1])
    results = []
    for name, stops in {"steps": [start + k * 389 * M15 for k in range(1, 20)] + [end], "once": [end]}.items():
        root = tmp_path / name
        st = paper.load_state(root, "D", 10_000, start)
        for clock["now"] in stops:
            m, res = paper.update(root, st, klines, funding)
        results.append((res.trades, res.equity))
        assert "모의 계좌" in paper.report(m, res, st)
    assert len(results[0][0]) > 2
    assert results[0] == results[1]
    assert paper.load_state(tmp_path / "once", "A", 1, end)["strategies"] == "D"  # an existing account is kept
