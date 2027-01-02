import numpy as np
import pytest

pytest.importorskip("numba")
from btcbot.portfolio import FAMILIES, Panel, simulate

H4 = 4 * 3_600_000


def one(bars, **k):
    """Single coin: signal on bar 0, stop distance 2, zero cost unless given."""
    a = np.array(bars, float)[:, None, :]
    T = len(a)
    yes = np.zeros((T, 1), bool)
    yes[0] = True
    no = np.zeros((T, 1), bool)
    side = k.pop("side", 1)
    arg = dict(tp_r=3.0, tp_frac=1.0, max_hold=99, risk=0.01, max_pos=1, max_lev=5.0, cost=0.0, min_sl=0.006, max_sl=0.25) | k
    f = arg.pop("f", np.zeros((T, 1)))
    trail = arg.pop("trail", 0.0)
    return simulate(a[..., 0], a[..., 1], a[..., 2], a[..., 3], f, yes if side > 0 else no, no if side > 0 else yes,
                    np.full((T, 1), 2.0), trail, np.zeros((T, 1), np.int64), 1, T, *arg.values())


F = (100, 100, 100, 100)
NAN = (np.nan,) * 4


def test_stop_first_target_gap_and_delisting():
    assert one([F, (100, 120, 97, 100)])[1][0][4] == pytest.approx(-1)
    curve, tr = one([F, (100, 101, 99, 100), (100, 107, 99, 106)])
    assert tr[0][4] == pytest.approx(3) and curve[-1] == pytest.approx(1.03)
    assert one([F, F, (95, 96, 94, 95)])[1][0][4] == pytest.approx(-2.5)
    assert one([F, F, (100, 101, 93, 94)], side=-1)[1][0][4] == pytest.approx(3)
    assert one([F, (100, 101, 99, 99), NAN])[1][0][4] == pytest.approx(-0.5)


def test_costs_funding_trail_and_leverage():
    f = np.zeros((3, 1))
    f[1] = 0.001
    curve, tr = one([F, F, (100, 107, 99, 106)], cost=0.001, f=f)
    assert tr[0][4] == pytest.approx(3 - (0.1 + 0.106 + 0.1) / 2) and curve[-1] == pytest.approx(1 + tr[0][4] * 0.01)
    assert one([F, (100, 104, 99.5, 104), (104, 104, 101, 102)], tp_frac=0.0, trail=1.0)[1][0][4] == pytest.approx(1)
    assert one([F, (100, 100, 97, 98)], risk=0.5)[0][-1] == pytest.approx(1 - 5 * 0.02)


def make(tmp, cut=None, T=900, N=12):
    g = np.random.default_rng(3)
    r = g.normal(0, 0.012, (T, N)) + np.repeat(g.normal(0, 0.002, (T // 90, N)), 90, 0)
    c = 100 * np.exp(r.cumsum(0))
    o = np.vstack([np.full((1, N), 100.0), c[:-1]])
    z = dict(o=o, h=np.maximum(o, c) * 1.004, l=np.minimum(o, c) * 0.996, c=c, q=g.lognormal(3, 0.8, (T, N)), f=g.normal(0, 1e-4, (T, N)))
    z["c"][700:, 5] = np.nan  # delisted
    T = cut or T
    np.savez(tmp / "p.npz", ts=np.arange(T) * H4, syms=np.array(["BTCUSDT"] + [f"C{i}USDT" for i in range(N - 1)]), **{k: v[:cut] for k, v in z.items()})
    return Panel(tmp / "p.npz")


@pytest.mark.parametrize("fam", list(FAMILIES))
def test_past_results_do_not_change_when_the_future_is_removed(tmp_path, fam):
    full = [(n, c) for n, c, _ in FAMILIES[fam](make(tmp_path), 300)][::7]
    cut = [(n, c) for n, c, _ in FAMILIES[fam](make(tmp_path, 760), 300)][::7]
    for (n, a), (_, b) in zip(full, cut):
        np.testing.assert_allclose(a[: len(b) - 2], b[:-2], err_msg=n)
