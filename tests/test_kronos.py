import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("numba")
from btcbot import forward as F
from btcbot import kronos as K

H4 = 4 * 3_600_000
T0 = F.day_ms(F.date(2026, 1, 1))
NAMES = ["BTCUSDT", "ETHUSDT", "AUSDT", "BUSDT", "CUSDT", "DUSDT", "EUSDT"]
VIEW = {"ETHUSDT": 0.5, "AUSDT": 0.1, "BUSDT": 0.4, "CUSDT": 0.3, "DUSDT": 0.2, "EUSDT": -0.1}


def run(tmp_path, monkeypatch, drift=0.0, until=F.date(2026, 2, 25), view=VIEW, **acc):
    """Flat prices with a 2% daily range, drifting by `drift` a day from 2026-02-20 on."""
    n, k = 120 * 6, (F.day_ms(F.date(2026, 2, 20)) - T0) // H4
    c = 100 * (1 + drift) ** (np.maximum(np.arange(n) - k + 1, 0) / 6)
    o = np.r_[100.0, c[:-1]]
    made = []

    def fetch_day(d, syms):
        t = np.arange(6) + (F.day_ms(d) - T0) // H4
        return pd.concat([pd.DataFrame({"sym": s, "ts": T0 + t * H4, "o": o[t], "h": np.maximum(o, c)[t] * 1.01,
                                        "l": np.minimum(o, c)[t] * 0.99, "c": c[t], "q": 900.0 - j}) for j, s in enumerate(NAMES) if s in syms])

    def make(hist, day, a):
        made.append(day)
        assert all(x.index[-1] == day and not x.isna().any().any() for x in hist.values())
        return pd.DataFrame([(s, view[s], 0.5) for s in hist], columns=["sym", "forecast", "up"])

    monkeypatch.setattr(F, "fetch_day", fetch_day)
    monkeypatch.setattr(F, "fetch_funding", lambda m, s: None)
    monkeypatch.setattr(F, "symbols", lambda: NAMES)
    monkeypatch.setattr(K, "older", lambda s, a, b: pd.DataFrame(columns=list("ohlcq"), index=pd.DatetimeIndex([]), dtype=float))
    st = {"start": "2026-02-20", "first_signal": "2026-02-19", "equity": 75.0, "krw": 1300.0, "monthly": "reset", "other": [],
          "coins": {s: 0 for s in NAMES}, "params": K.PARAMS | {"min_order": {"ETHUSDT": 30}}} | acc
    text = K.report(tmp_path, st, F.collect(tmp_path, st, until), make)
    return text, pd.read_csv(tmp_path / "events.csv"), pd.read_csv(tmp_path / "equity.csv"), made


def test_buys_the_three_highest_forecasts_at_the_next_open(tmp_path, monkeypatch):
    _, ev, _, _ = run(tmp_path, monkeypatch)
    assert ev.event.tolist() == ["buy"] * 3 and ev.sym.tolist() == ["BUSDT", "CUSDT", "DUSDT"]  # ETH's minimum order is too big
    assert set(ev.time.str[:10]) == {"2026-02-20"} and np.allclose(ev.usdt * (1 - ev.stop / ev.price), 1.5)


def test_nothing_is_bought_when_every_forecast_is_down(tmp_path, monkeypatch):
    text, ev, eq, _ = run(tmp_path, monkeypatch, view={s: -0.1 for s in VIEW})
    assert ev.empty and (eq.equity == 75).all() and "상승 0개" in text


def test_stop_costs_two_percent_and_the_slot_is_refilled_at_the_next_weekly_signal(tmp_path, monkeypatch):
    _, ev, _, _ = run(tmp_path, monkeypatch, drift=-0.03, until=F.date(2026, 2, 27))
    stop = ev[ev.event == "stop"]
    assert len(stop) == 3 and np.allclose(stop.pnl, -1.5, atol=0.05)
    assert ev[ev.event == "buy"].time.str[:10].unique().tolist() == ["2026-02-20", "2026-02-27"]


def test_target_and_time_exit(tmp_path, monkeypatch):
    _, ev, _, _ = run(tmp_path, monkeypatch, drift=0.05, until=F.date(2026, 2, 26))
    assert np.allclose(ev[ev.event == "target"].pnl, 4.5, atol=0.08)
    _, ev, _, _ = run(tmp_path / "b", monkeypatch, until=F.date(2026, 3, 22))
    assert ev[ev.event == "time"].time.str[:10].unique().tolist() == ["2026-03-22"]


def test_forecasts_are_made_once_and_the_past_does_not_change(tmp_path, monkeypatch):
    _, _, a, one = run(tmp_path, monkeypatch, drift=0.01, until=F.date(2026, 2, 24))
    _, _, b, two = run(tmp_path, monkeypatch, drift=0.01, until=F.date(2026, 2, 27), view={s: -1 for s in VIEW})
    assert len(one) == 1 and two == [pd.Timestamp("2026-02-26")]
    pd.testing.assert_frame_equal(a, b.iloc[: len(a)])


def test_month_start_sets_the_account_back(tmp_path, monkeypatch):
    _, ev, eq, _ = run(tmp_path, monkeypatch, drift=-0.03, until=F.date(2026, 3, 1))
    d = ev[ev.event == "deposit"]
    assert len(d) == 1 and d.time.iloc[0][:10] == "2026-03-01" and d.usdt.iloc[0] > 4


def test_cached_sampling_matches_the_published_code():
    torch = pytest.importorskip("torch")
    from btcbot import kronos_model as M

    try:
        tok, m = M.load()
    except Exception as e:  # no network
        pytest.skip(str(e))
    r = np.random.default_rng(0)
    L, H = 70, 3
    c = 100 * np.exp(np.cumsum(r.normal(0, 0.03, (2, L)), 1))
    x = np.stack([c, c * 1.02, c * 0.98, c, c * 0 + 5, c * 5], 2)
    t = pd.date_range("2026-01-01", periods=L + H)
    f = [torch.tensor(r.integers(0, 1024, (2, H))) for _ in range(2)]
    got = M.paths(tok, m, x, t[:L], t[L:], 1, force=f)
    with torch.inference_mode():
        z = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-5)
        a, b = tok.encode(torch.tensor(np.clip(z, -5, 5), dtype=torch.float32), half=True)
        st = torch.tensor(M._stamps(t), dtype=torch.float32)[None].expand(2, -1, -1)
        for i in range(H):
            l1, ctx = m.decode_s1(a, b, st[:, : L + i])
            l2 = m.decode_s2(ctx, f[0][:, i: i + 1])
            assert torch.allclose(l1[:, -1], got[i][0], atol=1e-3) and torch.allclose(l2[:, -1], got[i][1], atol=1e-3)
            a, b = torch.cat([a, f[0][:, i: i + 1]], 1), torch.cat([b, f[1][:, i: i + 1]], 1)
    y = M.paths(tok, m, x, t[:L], t[L:], 2, seed=1)
    assert y.shape == (2, 2, H, 6) and np.array_equal(y, M.paths(tok, m, x, t[:L], t[L:], 2, seed=1))
