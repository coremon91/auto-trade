"""Search for a strategy across the whole Binance USDT-M market.

python -m btcbot.portfolio --data data/universe

Protocol, fixed before the first run:
  - the universe at every bar is the N coins with the highest volume over the previous 30 days, delisted coins included
  - in each family the variant with the best Sharpe before 2025-01-01 is picked, and only that one is judged
  - it passes if, from 2025 on, Sharpe >= 0.5 and the mean trade is positive, the family's median variant also makes
    money from 2025 on (so the pick is not a lucky corner), and the 95% interval of the whole-period mean month is above 0
  - signals use closed 4h bars and fill at the next open; if stop and target share a bar the stop is assumed
"""
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

BARS_DAY = 6
SPLIT, FROM = "2025-01-01", "2021-09-01"
COST = 0.0010  # per side: 0.05% taker fee + 0.05% slippage, wider than for BTC


@njit(cache=True)
def simulate(o, h, l, c, f, long, short, dist, trail, prio, t0, t1, tp_r, tp_frac, max_hold, risk, max_pos, max_lev, cost, min_sl, max_sl):
    """One account, at most max_pos coins, `risk` of equity lost at each initial stop. trail=0 keeps the stop fixed."""
    n = o.shape[1]
    side, qty, q0 = np.zeros(n), np.zeros(n), np.zeros(n)
    ent, stop, tp, best, d0, tr = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    pnl, born, last = np.zeros(n), np.zeros(n, np.int64), np.zeros(n)
    cash, npos = 1.0, 0
    curve = np.ones(t1 - t0)
    out = []
    for t in range(t0, t1):
        eq, gross = cash, 0.0
        for j in range(n):
            if side[j] != 0:
                eq += side[j] * qty[j] * (last[j] - ent[j])
                gross += qty[j] * last[j]
        # entries decided on the previous bar
        if eq > 0:
            for j in prio[t - 1]:
                if j < 0 or npos >= max_pos:
                    break
                s = 1.0 if long[t - 1, j] else (-1.0 if short[t - 1, j] else 0.0)
                if s == 0 or side[j] != 0 or np.isnan(o[t, j]) or np.isnan(dist[t - 1, j]):
                    continue
                d = max(dist[t - 1, j], min_sl * o[t, j])
                if d > max_sl * o[t, j]:
                    continue
                q = min(eq * risk / d, max(0.0, eq * max_lev - gross) / o[t, j])
                if q * d < 0.2 * eq * risk:
                    continue
                side[j], qty[j], q0[j], ent[j], d0[j] = s, q, q, o[t, j], d
                stop[j], best[j], tr[j], born[j], last[j] = o[t, j] - s * d, o[t, j], trail * d, t, o[t, j]
                tp[j] = o[t, j] + s * tp_r * d if tp_frac > 0 else np.nan
                fee = q * o[t, j] * cost
                cash -= fee
                pnl[j] = -fee
                gross += q * o[t, j]
                npos += 1
        for j in range(n):
            s = side[j]
            if s == 0:
                continue
            px = np.nan
            if np.isnan(c[t, j]):
                px = last[j]  # delisted or halted
            else:
                pay = s * f[t, j] * qty[j] * o[t, j]
                cash -= pay
                pnl[j] -= pay
                if t - born[j] >= max_hold:
                    px = o[t, j]
                elif s * ((l[t, j] if s > 0 else h[t, j]) - stop[j]) <= 0:
                    px = o[t, j] if s * (o[t, j] - stop[j]) <= 0 else stop[j]
                elif not np.isnan(tp[j]) and s * ((h[t, j] if s > 0 else l[t, j]) - tp[j]) >= 0:
                    p = o[t, j] if s * (o[t, j] - tp[j]) >= 0 else tp[j]
                    q = qty[j] * tp_frac
                    g = s * q * (p - ent[j]) - q * p * cost
                    cash += g
                    pnl[j] += g
                    qty[j] -= q
                    tp[j] = np.nan
                    if tp_frac >= 1:
                        out.append((born[j], t, j, s, pnl[j] / (q0[j] * d0[j])))
                        side[j] = 0
                        npos -= 1
                        continue
            if not np.isnan(px):
                g = s * qty[j] * (px - ent[j]) - qty[j] * px * cost
                cash += g
                out.append((born[j], t, j, s, (pnl[j] + g) / (q0[j] * d0[j])))
                side[j] = 0
                npos -= 1
                continue
            last[j] = c[t, j]
            best[j] = max(best[j], h[t, j]) if s > 0 else min(best[j], l[t, j])
            if tr[j] > 0:
                x = best[j] - s * tr[j]
                if s * (x - stop[j]) > 0:
                    stop[j] = x
        eq = cash
        for j in range(n):
            if side[j] != 0:
                eq += side[j] * qty[j] * (last[j] - ent[j])
        curve[t - t0] = eq
    return curve, out


class Panel:
    def __init__(self, z, drop=(), since=None):
        """z: panel.npz or a dict of the same arrays. since: {symbol: ms} before which a coin may not be picked."""
        z = np.load(z) if isinstance(z, (str, Path)) else z
        keep = ~np.isin(z["syms"], list(drop))
        self.ts, self.syms = z["ts"], z["syms"][keep]
        self.o, self.h, self.l, self.c, self.q, self.f = (z[k][:, keep] for k in "ohlcqf")
        self.time = pd.to_datetime(self.ts, unit="ms")
        for j, x in enumerate(self.syms):
            if x in REUSED:
                i = int(np.searchsorted(self.time, pd.Timestamp(REUSED[x])))
                for a in (self.o, self.h, self.l, self.c, self.q):
                    a[i:, j] = np.nan
        d = lambda x: pd.DataFrame(x)
        cc = d(self.c)
        self.ret = (cc / cc.shift(1) - 1).to_numpy()
        pc = cc.shift(1).to_numpy()
        tr = np.fmax(self.h, pc) - np.fmin(self.l, pc)
        atr = d(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14, ignore_na=True).mean().to_numpy()
        self.atr = np.where(np.isnan(self.c), np.nan, atr)
        self.liq = d(self.q).rolling(30 * BARS_DAY, min_periods=30 * BARS_DAY).mean().to_numpy(copy=True)  # also means >= 30 days listed
        for j, x in enumerate(self.syms):
            if since and x in since:
                self.liq[self.ts < since[x], j] = np.nan
        x = np.where(np.isnan(self.liq), -1.0, self.liq)
        self.order = np.argsort(-x, axis=1, kind="stable")
        b = pd.Series(self.c[:, list(self.syms).index("BTCUSDT")])
        self.btc_up = (b > b.rolling(20 * BARS_DAY).mean()).to_numpy()

    def top(self, n):
        """(mask of the n most traded coins, their column numbers by rank, -1 padded)"""
        pr = self.order[:, :n].astype(np.int64).copy()
        ok = ~np.isnan(np.take_along_axis(self.liq, pr, 1))
        pr[~ok] = -1
        m = np.zeros(self.c.shape, bool)
        r, k = np.nonzero(ok)
        m[r, pr[r, k]] = True
        return m, pr

    def at(self, day):
        return int(np.searchsorted(self.time, pd.Timestamp(day)))


def roll(x, n, how):
    return getattr(pd.DataFrame(x).rolling(n, min_periods=n), how)().to_numpy()


def lag(x, n):
    return pd.DataFrame(x).shift(n).to_numpy()


# ---------------------------------------------------------------- families: each yields (name, daily equity curve, trades)


def run_events(p, long, short, dist, prio, t0, trail=0.0, tp_r=3.0, tp_frac=0.0, max_hold=10**9, risk=0.005, max_pos=10):
    curve, tr = simulate(p.o, p.h, p.l, p.c, p.f, long, short, dist, trail, prio, t0, len(p.ts), tp_r, tp_frac, max_hold,
                         risk, max_pos, 5.0, COST, 0.006, 0.25)
    return curve, tr


def trend(p, t0):
    """Donchian breakout in the direction of the 4h EMA50/EMA200 trend, ATR stop and chandelier trail."""
    e = lambda n: pd.DataFrame(p.c).ewm(span=n, adjust=False, min_periods=min(n, 180)).mean().to_numpy()
    up, dn = (x := e(50)) > (y := e(200)), x < y
    vol = p.q > 1.5 * lag(roll(p.q, 20, "mean"), 1)
    for look in (30, 60, 120, 240):
        hi, lo = lag(roll(p.h, look, "max"), 1), lag(roll(p.l, look, "min"), 1)
        L, S = (p.c > hi) & up, (p.c < lo) & dn
        for (sl, tr), topn, regime, vc, half in product([(2, 1.5), (3, 5 / 3)], (10, 30), (0, 1), (0, 1), (0, 1)):
            m, pr = p.top(topn)
            a, b = L & m, S & m
            if vc:
                a, b = a & vol, b & vol
            if regime:
                a, b = a & p.btc_up[:, None], b & ~p.btc_up[:, None]
            yield (f"look{look}_sl{sl}_top{topn}" + "_btc" * regime + "_vol" * vc + "_half3R" * half,
                   *run_events(p, a, b, sl * p.atr, pr, t0, trail=tr, tp_frac=0.5 * half))


def bleed(p, t0):
    """After a 7-day fall of 15%+ near the lows, a volume spike with a flat price, then a breakout. Long only."""
    v2 = roll(p.q, 2, "sum")
    watch = (p.c / lag(p.c, 42) - 1 <= -0.15) & (p.c <= 1.08 * roll(p.l, 84, "min")) \
        & (v2 >= 3 * roll(p.q, 42, "mean") * 2) & (np.abs(p.c / lag(p.c, 2) - 1) <= 0.03)
    recent = roll(watch.astype(float), 6, "max") > 0
    brk = (p.c > lag(roll(p.h, 6, "max"), 1)) & (p.q >= 1.5 * lag(roll(p.q, 20, "mean"), 1))
    dist = np.clip(p.c - roll(p.l, 6, "min"), 0.03 * p.c, 0.08 * p.c)
    no = np.zeros(p.c.shape, bool)
    for topn, regime in product((100, 1000), (0, 1)):
        m, pr = p.top(min(topn, p.c.shape[1]))
        a = recent & brk & m
        if regime:
            a = a & p.btc_up[:, None]
        yield f"top{topn}" + "_btc" * regime, *run_events(p, a, no, dist, pr, t0, tp_frac=1.0, max_hold=18)


def rebalance(p, score, topn, t0, every=7 * BARS_DAY, share=0.2, target=0.15, offset=0, cost=COST,
              sides=(1, 1), stop=0.0, max_stop=np.inf, log=None):
    """Long the best and short the worst `share` of the universe, sized by inverse volatility, rebalanced weekly.

    `stop` closes a position until the next rebalance once it is that many daily standard deviations against its entry
    (at most `max_stop` of the entry price).
    `log` collects (bar, "rebalance" | "stop" | "end", weights, entry prices, stop prices).
    """
    m, _ = p.top(topn)
    vol = roll(p.ret, 30 * BARS_DAY, "std") * np.sqrt(365 * BARS_DAY)
    T, N = p.c.shape
    w, cash, curve = np.zeros(N), 1.0, np.ones(T - t0)
    nxt = np.vstack([p.o[1:], np.full((1, N), np.nan)])
    fwd = np.nan_to_num(nxt / p.o - 1)  # open to open
    ent, lim = np.full(N, np.nan), np.zeros(N)
    for t in range(t0, T - 1):
        if (t - t0) % every == offset:
            s = np.where(m[t - 1] & ~np.isnan(p.o[t]) & (vol[t - 1] > 0), score[t - 1], np.nan)
            ok = np.flatnonzero(~np.isnan(s))
            new = np.zeros(N)
            if len(ok) >= 10:
                k = max(2, int(len(ok) * share))
                r = ok[np.argsort(s[ok])]
                for grp, sd in ((r[-k:], sides[0]), (r[:k], -sides[1])):
                    iv = 1 / vol[t - 1, grp]
                    new[grp] = sd * iv / iv.sum()
                sigma = np.nan_to_num(p.ret[max(0, t - 180): t]) @ new
                new *= min(2.5, target / max(sigma.std() * np.sqrt(365 * BARS_DAY), 1e-6))
            cash *= 1 - np.abs(new - w).sum() * cost
            w = new
            ent, lim = p.o[t].copy(), np.minimum(stop * vol[t - 1] / np.sqrt(365), max_stop)
            if log is not None:
                log.append((t, "rebalance", w.copy(), ent, ent * (1 - np.sign(w) * lim)))
        move = fwd[t]
        if stop:
            sd = np.sign(w)
            lvl = ent * (1 - sd * lim)
            hit = (w != 0) & (np.where(sd > 0, p.l[t] - lvl, lvl - p.h[t]) <= 0)
            px = np.where(sd > 0, np.minimum(lvl, p.o[t]), np.maximum(lvl, p.o[t]))
            move = np.where(hit, px / p.o[t] - 1, move)
        r = (w * move).sum() - (w * p.f[t]).sum()
        if stop:
            r -= np.abs(w[hit]).sum() * cost
        cash *= 1 + r
        w = w * (1 + move) / (1 + r)
        if stop:
            if log is not None and hit.any():
                log.append((t, "stop", np.where(hit, w, 0), ent, lvl))
            w[hit] = 0
        curve[t - t0] = cash
    curve[-1] = cash
    if log is not None:
        log.append((T - 1, "end", w.copy(), ent, ent * (1 - np.sign(w) * lim)))
    return curve, []


def relative_strength(p, t0):
    for days, topn in product((7, 14, 30, 60), (30, 60)):
        yield f"{days}d_top{topn}", *rebalance(p, p.c / lag(p.c, days * BARS_DAY) - 1, topn, t0)


def funding_carry(p, t0):
    """Perp-only carry: long the coins with the lowest funding, short the highest."""
    for days, topn in product((3, 7, 30), (30, 60)):
        yield f"{days}d_top{topn}", *rebalance(p, -roll(p.f, days * BARS_DAY, "mean"), topn, t0)


FAMILIES = {"trend": trend, "bleed_volume": bleed, "relative_strength": relative_strength, "funding_carry": funding_carry}

# ---------------------------------------------------------------- evaluation


def perf(p, curve, trades, t0, a, b):
    x = pd.Series(curve, p.time[t0:]).resample("1D").last()
    prev = x.shift(1).fillna(1.0)
    r = (x / prev - 1)[pd.Timestamp(a): pd.Timestamp(b) - pd.Timedelta(days=1)]
    eq = np.r_[1.0, (1 + r).cumprod()]
    mon = ((1 + r).resample("MS").prod() - 1).to_numpy()
    R = np.array([z[4] for z in trades if pd.Timestamp(a) <= p.time[z[0]] < pd.Timestamp(b)])
    boot = np.random.default_rng(0).choice(mon, (4000, len(mon))).mean(1)
    d = {"sharpe": r.mean() / max(r.std(), 1e-12) * np.sqrt(365), "cagr": eq[-1] ** (365 / len(r)) - 1,
         "mdd": (1 - eq / np.maximum.accumulate(eq)).max(), "month_lo": np.quantile(boot, 0.025), "month_mean": mon.mean()}
    if trades:
        d |= {"n": len(R), "win": (R > 0).mean() if len(R) else 0, "avgR": R.mean() if len(R) else 0,
              "payoff": R[R > 0].mean() / -R[R <= 0].mean() if (R > 0).any() and (R <= 0).any() else 0}
    return {k: round(float(v), 4) for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/universe")
    ap.add_argument("--out", default="btcbot/results/portfolio.json")
    a = ap.parse_args()
    p = Panel(Path(a.data) / "panel.npz", NOT_CRYPTO)
    t0, end = p.at(FROM), str((p.time[-1] + pd.Timedelta(hours=4)).date())
    spans = {"dev": (FROM, SPLIT), "val": (SPLIT, end), "full": (FROM, end)}
    out = {"coins": len(p.syms), "spans": spans, "families": {}}
    for fam, gen in FAMILIES.items():
        rows = {n: {k: perf(p, cv, tr, t0, *s) for k, s in spans.items()} for n, cv, tr in gen(p, t0)}
        pick = max(rows, key=lambda n: rows[n]["dev"]["sharpe"])
        v, med = rows[pick], float(np.median([x["val"]["sharpe"] for x in rows.values()]))
        checks = {"val_sharpe": v["val"]["sharpe"] >= 0.5, "val_trades": v["val"].get("avgR", v["val"]["cagr"]) > 0,
                  "family_median": med > 0, "full_ci": v["full"]["month_lo"] > 0}
        corr = pd.DataFrame({k: [x[k]["sharpe"] for x in rows.values()] for k in ("dev", "val")}).rank().corr().iloc[0, 1]
        out["families"][fam] = {"picked": pick, "pass": all(checks.values()), "checks": checks, "median_val_sharpe": round(med, 3),
                                "median_dev_sharpe": round(float(np.median([x["dev"]["sharpe"] for x in rows.values()])), 3),
                                "dev_val_rank_corr": round(float(corr), 2), "variants": rows}
        print(fam, len(rows), "picked", pick, checks, "median dev/val", out["families"][fam]["median_dev_sharpe"], round(med, 3), "corr", round(corr, 2))
        for k in spans:
            print("  ", k, v[k], flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


# tokenised stocks, funds, commodities and currencies, checked against a list of Binance TradFi perpetuals (vozeso.com, 2026-10-12)
# and, for later listings, by how little they move at weekends
NOT_CRYPTO = {x + "USDT" for x in """
    AAOI AAPL ABBV ACN ADBE AGPU AKAM ALAB AMAT AMC AMD AMDL AMGN AMZN ANET ANTHROPIC APLD APP ARM ARTY ASML ASTS
    AVGO AXTI BABA BAC BBX BE BIDU BITO BMNR BNC BOT BRKB BSP BWET BX BYD BZ CAT CBRS CCJ CEG CIEN CL COHR COIN
    COPPER COST CRCL CRDO CRM CRML CRWD CRWV CSCO CSOPSAMSUNG2L CSOPSKHYNIX2L CVNA CXMT CYPH DDOG DELL DIS DJT
    DKNG DRAM EBAY EIDO EQT ETN EWJ EWT EWY EWZ EWZS FLEX FLNC FRHC FUTU FWDI GDX GEV GIGADEV GLW GME GOOGL GPRO
    GS GTLB HANMI HD HIMS HK0625 HK0700 HK0992 HK1810 HK1888 HOOD HPE HUT HYUNDAI IBIT IBKR IBM IGV INTC INTW IONQ
    IREN IWM JNJ JPM KLAC KO KODEX200 KORU KSTR KUAISHOU LGELECTRONICS LITE LLY LRCX LYTE MARA MCD MDB MEITUAN
    MELI META MINIMAX MOONSHOT MP MRK MRNA MRVL MSFT MSTR MSTU MU MUU MVLL NATGAS NAVER NBIS NET NFLX NIO NKE NOK
    NOW NVDA NVDL NVO OKLO ONDS OPENAI ORCL OURA OXY PANW PATH PAXG PAYP PDD PENG PFE PLTR POPMART PYPL QCOM QNTX
    QQQ RAM RDDT RDW RIVN RKLB RUM SAMSUNG SAMSUNGEM SECZ SHAZ SHOP SKDD SKHY SKHYNIX SKUU SMCI SMH SMR SNDK SNOW
    SNPS SNXX SOFI SONY SOXL SOXS SOXX SPCX SPY SQQQ STM STRC STXX TBT TEAM TEM TENCENT TER TMF TQQQ TSLA TSLL TSM
    TTWO TWST TXN TZA UBER UNH UNITREE URNM USAR USDBRL USDEX UVXY V VKTX VRT VST WDC WEN WMT XAG XAU XAUT XBI
    XIAOMI XLE XOM XPD XPT ZCSH ZHIPU ZHONGJI ZM ZS
""".split()}
# names of old coins that Binance later reused for a stock contract: bars from that day on are dropped
REUSED = {"ANTUSDT": "2026-11-17", "NUUSDT": "2026-11-12", "MDTUSDT": "2026-10-21"}

if __name__ == "__main__":
    main()
