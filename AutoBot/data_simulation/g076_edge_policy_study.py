# -*- coding: utf-8 -*-
"""g076: Edge AI entry x split-exit policy study (research only: no order, no model publish).

Question (user 2026-12-31): can entries learned with VWAP / breadth features, and exits (split take profit + trailing, split stop) chosen
from data instead of by hand, earn +0.5 ~ +1 % a day on 20M KRW of buys?

build   per day: every code of the g013 universe (funds out), one candidate every 3 minutes 09:06~14:50 (no fixed trigger), features known
        at the END of bar i, entry at the open of bar i+1. Every policy of the grid is walked bar by bar to 15:15 -> net % per policy.
        Output runtime/data/sim/edge_policy_20261231/day_<D>.npz
eval    walk-forward by date: fit on the past only, buy cut and policy chosen on the last fit days, applied to the next days. A day's
        account = at most 20 buys of 1M KRW (20M turnover), one position per code, `max_open` at a time, first come first served.
Fills   (cost 0.23 % is in all three) best = market orders at the seen price; normal = 1 tick worse on every market order;
        worst = 2 ticks worse. A take-profit is a resting limit order: at its price, only when the bar traded THROUGH it.
        Inside one bar the stop is checked before the take profit; a trailing stop uses the peak of the bars before it.

Update log (append only):
- [2026-12-31] type=feat owner=claude
    summary: new (user 2026-12-31 edge-paper-dual-policy-20261231)
    impact: none (research)
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "live_trading"))
sys.path.insert(0, str(HERE))
import r001_define_config as cfg  # noqa: E402

DATA_ROOT = Path(cfg.RUNTIME_DATA_DIR)
OUT = DATA_ROOT / "sim" / "edge_policy_20261231_v2"
N = 380                      # minutes 09:00 .. 15:19 (bar i covers minute i)
FORCE = 375                  # 15:15
FIRST, LAST, STEP = 5, 350, 3   # candidate bars
FEE, TAX = 0.00015, 0.0020
ETFS = {"kospi": "069500", "kosdaq": "229200"}

FEATURES = [
    "ret1", "ret3", "ret5", "ret10", "ret30", "ret60", "body", "up_wick", "lo_wick", "atr30", "atr10_30", "vol5_30", "vol1_30", "turn30",
    "bb_z", "bb_w", "bb_slope", "rsi14", "macd_h", "macd_h_d3", "ma5_20", "ma20_60", "ma5_slope", "hi60", "lo60", "day_hi", "day_lo",
    "vw_gap", "vw_z", "vw_slope10", "vw_slope30", "vw_above", "vw_cross_age", "vw_touch", "vw_gap_atr", "vw_gap_d5",
    "m3_ma5_20", "m3_rsi", "m3_slope", "rise_prev", "rise_open", "gap_open", "minute", "log_price", "tick_pct",
    "d_ret5", "d_ret20", "d_ma20", "d_ma20_60", "d_atr", "d_turn", "d_hi60",
    "br_above_vw", "br_up", "br_ret30", "br_open", "br_disp", "br_above_d15", "rs30", "rs_open",
    "kospi_ret5", "kospi_ret30", "kospi_open", "kospi_vw", "kosdaq_ret5", "kosdaq_ret30", "kosdaq_open", "kosdaq_vw", "mkt_gap",
]


# ---- policies ------------------------------------------------------------------------------------------------------------
# (scale, sl1, f_sl1, sl2, tp1, f1, tp2, f2, arm, give, be, hold): pct numbers; scale 1 = multiples of u (30-min volatility, 0.6~3 %)
def policies():
    """[2026-12-31] (review) 12 policies fixed in advance (was 66: choosing among them on a few days only fitted noise)"""
    names, rows = [], []

    def add(name, *v):
        names.append(name)
        rows.append(v)
    #    unit sl1 frac sl2 tp1 frac tp2 frac arm give even hold
    add("fix_tp1_sl1_60m", 0, 1, 1, 1, 1, 1, 1, 0, 99, 99, 0, 60)
    add("fix_tp1.5_sl1.5_120m", 0, 1.5, 1, 1.5, 1.5, 1, 1.5, 0, 99, 99, 0, 120)
    add("fix_tp5_sl2.5_30m", 0, 2.5, 1, 2.5, 5, 1, 5, 0, 99, 99, 0, 30)
    add("hold_day_sl5", 0, 5, 1, 5, 99, 0, 99, 0, 99, 99, 0, 400)
    for s1, s2 in ((0.8, 1.6), (1.2, 2.4)):
        for t1, t2 in ((1.2, 2.5), (2.0, 4.0)):
            for hold in (60, 400):
                add(f"vol_sl{s1}/{s2}_tp{t1}/{t2}_{hold}", 1, s1, 0.5, s2, t1, 0.4, t2, 0.3, 1.2, 0.6, 1, hold)
    return names, np.array(rows, float)


POL_NAMES, POL = policies()

try:
    from numba import njit
except ImportError:  # tests on a host without numba still import the module
    def njit(*a, **k):
        return a[0] if a and callable(a[0]) else (lambda f: f)


@njit(cache=True)
def tick(p):
    if p < 2000:
        return 1.0
    if p < 5000:
        return 5.0
    if p < 20000:
        return 10.0
    if p < 50000:
        return 50.0
    if p < 200000:
        return 100.0
    if p < 500000:
        return 500.0
    return 1000.0


@njit(cache=True)
def step_down(p, n):
    """price on the tick grid at or under p, then n ticks lower (each tick of the price band it leaves)"""
    t = tick(p)
    p = np.floor(p / t + 1e-9) * t
    for _ in range(n):
        p -= tick(p - 0.5)
    return p


@njit(cache=True)
def grid_up(p):
    t = tick(p)
    return np.ceil(p / t - 1e-9) * t


@njit(cache=True)
def walk(o, h, l, c, tr, i, u, pol, slip, passive):
    """One buy decided after bar i. Returns (net pct, exit bar); nan = not bought. tr = a trade happened in the bar: nothing is
    bought or sold in a bar without one.
    passive 1: a limit buy one tick under the close of bar i, good for 3 bars, filled only when a bar trades through it."""
    e = -1
    lim = step_down(c[i], 1)
    for j in range(i + 1, min(i + 4, FORCE)):
        if tr[j] and (not passive or l[j] < lim):
            e = j
            break
    if e < 0:
        return np.nan, -1
    entry = lim if passive else o[e] + slip * tick(o[e])
    k = u if pol[0] == 1 else 1.0
    sl1, sl2 = entry * (1 - pol[1] * k / 100), entry * (1 - pol[3] * k / 100)
    if pol[0] == 1:
        sl2 = max(sl2, entry * 0.95)          # r044 SL2_CAP_PCT
    tp1, tp2 = grid_up(entry * (1 + pol[4] * k / 100)), grid_up(entry * (1 + pol[6] * k / 100))
    arm, give = pol[8] * k / 100, pol[9] * k / 100
    even = grid_up(entry * (1 + FEE) / (1 - FEE - TAX)) + slip * tick(entry)   # the rest sold here (after slippage) loses nothing
    left, got, peak = 1.0, 0.0, entry
    s1 = t1 = t2 = 0
    end = min(FORCE, e + int(pol[11]))
    last = e
    for j in range(e, N):
        if not tr[j]:
            continue
        last = j
        first = j == e
        op = entry if first else o[j]
        if j > end:                          # the time exit waited for a trade
            break
        stop = sl2 if s1 else sl1            # the stop in force during this bar (peak of the earlier bars)
        full = s1 == 1 or pol[2] >= 1
        if pol[10] and t1 and even > stop:
            stop, full = even, True
        if peak >= entry * (1 + arm) and peak * (1 - give) > stop:
            stop, full = peak * (1 - give), True
        if op <= stop or l[j] <= stop:
            q = left if full else left * pol[2]
            got += q * step_down(min(op, stop), slip) * (1 - FEE - TAX)
            left -= q
            if not full:
                s1 = 1
                if l[j] <= sl2:             # the same bar went on to the second stop
                    got += left * step_down(min(op, sl2), slip) * (1 - FEE - TAX)
                    left = 0.0
            if left <= 1e-9:
                return (got / (entry * (1 + FEE)) - 1) * 100, j
            continue                        # the high of a stop bar may lie before the stop: it does not count
        if not (passive and first):
            if not t1 and pol[5] > 0 and h[j] > tp1:
                got += min(left, pol[5]) * max(tp1, op) * (1 - FEE - TAX)
                left -= min(left, pol[5])
                t1 = 1
            if t1 and not t2 and pol[7] > 0 and h[j] > tp2:
                got += min(left, pol[7]) * max(tp2, op) * (1 - FEE - TAX)
                left -= min(left, pol[7])
                t2 = 1
            if left <= 1e-9:
                return (got / (entry * (1 + FEE)) - 1) * 100, j
            peak = max(peak, h[j])
        if j == end:
            break
    px = o[last] if last > end else c[last]
    got += left * step_down(px, slip) * (1 - FEE - TAX)
    return (got / (entry * (1 + FEE)) - 1) * 100, last


@njit(cache=True)
def walk_all(o, h, l, c, tr, idx, u, pols, slip, passive):
    net = np.empty((len(idx), len(pols)), np.float32)
    ex = np.empty((len(idx), len(pols)), np.int16)
    for a in range(len(idx)):
        for b in range(len(pols)):
            net[a, b], ex[a, b] = walk(o, h, l, c, tr, idx[a], u[a], pols[b], slip, passive)
    return net, ex


@njit(cache=True)
def first_touch(o, h, l, idx, up, dn, horizon):
    """1 = +up % first, -1 = -dn % first, 0 = neither (stop first inside one bar)"""
    out = np.zeros(len(idx), np.int8)
    for a in range(len(idx)):
        e = o[idx[a] + 1]
        for j in range(idx[a] + 1, min(FORCE, idx[a] + horizon) + 1):
            if l[j] <= e * (1 - dn / 100):
                out[a] = -1
                break
            if h[j] >= e * (1 + up / 100):
                out[a] = 1
                break
    return out


# ---- features ------------------------------------------------------------------------------------------------------------
def read_bars(path: Path):
    """(o, h, l, c, amount) on the 380-minute grid; None when too thin. Bars start at their label (09:00:00 = minute 0)."""
    try:
        d = pd.read_csv(path, encoding="utf-8-sig", usecols=["datetime", "open", "high", "low", "close", "volume", "amount", "raw_bar"])
    except (OSError, ValueError):
        return None
    d = d[d["raw_bar"] == 1]
    t = d["datetime"].astype(str).str
    m = (pd.to_numeric(t.slice(11, 13), errors="coerce") * 60 + pd.to_numeric(t.slice(14, 16), errors="coerce") - 540).to_numpy(float)
    ok = (m >= 0) & (m < N)
    m = m[ok].astype(int)
    if not (m < FIRST).any():                # [2026-12-31] (review) known at the first decision - never the bar count of the whole day
        return None
    a = np.full((5, N), np.nan)
    for r, k in enumerate(("open", "high", "low", "close", "amount")):
        a[r, m] = pd.to_numeric(d[k], errors="coerce").to_numpy(float)[ok]
    c = pd.Series(a[3]).ffill().to_numpy()
    if not np.isfinite(c[:FIRST]).any():
        return None
    c = pd.Series(c).bfill().to_numpy()
    for r in range(3):
        a[r] = np.where(np.isfinite(a[r]) & (a[r] > 0), a[r], c)
    amt = np.nan_to_num(a[4])
    return a[0], np.maximum(a[1], c), np.minimum(a[2], c), c, amt


def sma(x, n):
    return pd.Series(x).rolling(n, min_periods=max(2, n // 3)).mean().to_numpy()


def lag(x, n):
    y = np.empty_like(x)
    y[:n] = np.nan
    y[n:] = x[:-n]
    return y


def rsi(c, n):
    d = pd.Series(c).diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, min_periods=5).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, min_periods=5).mean()
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).fillna(50).to_numpy()


def vwap_of(o, h, l, c, amt):
    v = amt / np.maximum(c, 1)
    cv = np.cumsum(v)
    return np.where(cv > 0, np.cumsum((h + l + c) / 3 * v) / np.maximum(cv, 1e-9), c), v


def symbol_features(b, prev_close, dfeat) -> dict[str, np.ndarray]:
    o, h, l, c, amt = b
    S = pd.Series
    f: dict[str, np.ndarray] = {}
    p = lambda a, bb: (a / bb - 1) * 100  # noqa: E731
    for n in (1, 3, 5, 10, 30, 60):
        f[f"ret{n}"] = p(c, lag(c, n))
    f["body"] = (c / o - 1) * 100
    f["up_wick"] = (h - np.maximum(o, c)) / c * 100
    f["lo_wick"] = (np.minimum(o, c) - l) / c * 100
    pc = lag(c, 1)
    tr = np.fmax(h - l, np.fmax(np.abs(h - pc), np.abs(l - pc))) / c * 100
    f["atr30"] = sma(tr, 30)
    f["atr10_30"] = sma(tr, 10) / np.maximum(f["atr30"], 1e-6)
    a30 = np.maximum(sma(amt, 30), 1)
    f["vol5_30"] = sma(amt, 5) / a30
    f["vol1_30"] = amt / a30
    f["turn30"] = np.log10(a30)
    ma5, ma20, ma60 = sma(c, 5), sma(c, 20), sma(c, 60)
    sd = S(c).rolling(20, min_periods=7).std().to_numpy()
    f["bb_z"] = (c - ma20) / np.maximum(sd, 1e-6 * c)
    f["bb_w"] = sd / c * 400
    f["bb_slope"] = p(ma20, lag(ma20, 5))
    f["rsi14"] = rsi(c, 14)
    macd = S(c).ewm(span=12).mean() - S(c).ewm(span=26).mean()
    mh = ((macd - macd.ewm(span=9).mean()) / c * 100).to_numpy()
    f["macd_h"], f["macd_h_d3"] = mh, mh - lag(mh, 3)
    f["ma5_20"], f["ma20_60"], f["ma5_slope"] = p(ma5, ma20), p(ma20, ma60), p(ma5, lag(ma5, 3))
    f["hi60"] = p(c, S(h).rolling(60, min_periods=5).max().to_numpy())
    f["lo60"] = p(c, S(l).rolling(60, min_periods=5).min().to_numpy())
    f["day_hi"], f["day_lo"] = p(c, np.maximum.accumulate(h)), p(c, np.minimum.accumulate(l))
    vw, v = vwap_of(o, h, l, c, amt)
    g = p(c, vw)
    var = np.cumsum(v * (c - vw) ** 2) / np.maximum(np.cumsum(v), 1e-9)
    f["vw_gap"], f["vw_z"] = g, (c - vw) / np.maximum(np.sqrt(var), 1e-4 * c)
    f["vw_slope10"], f["vw_slope30"] = p(vw, lag(vw, 10)), p(vw, lag(vw, 30))
    above = (c > vw).astype(float)
    f["vw_above"] = sma(above, 30)
    chg = np.flatnonzero(np.diff(above) != 0) + 1
    age = np.arange(N, dtype=float)
    last = np.zeros(N)
    last[chg] = chg
    f["vw_cross_age"] = (age - np.maximum.accumulate(last)) * np.where(above > 0, 1, -1)
    f["vw_touch"] = S(np.abs(l / vw - 1) * 100).rolling(5, min_periods=1).min().to_numpy()
    f["vw_gap_atr"] = g / np.maximum(f["atr30"], 0.02)
    f["vw_gap_d5"] = g - lag(g, 5)
    # 3-minute bars, only the completed ones (bar k = minutes 3k .. 3k+2, known at the end of minute 3k+2)
    c3 = c[2::3][: N // 3]
    m5, m20 = sma(c3, 5), sma(c3, 20)
    done = np.maximum((np.arange(N) + 1) // 3 - 1, 0)
    f["m3_ma5_20"], f["m3_rsi"], f["m3_slope"] = p(m5, m20)[done], rsi(c3, 14)[done], p(m20, lag(m20, 3))[done]
    f["rise_prev"] = p(c, prev_close) if prev_close > 0 else np.full(N, np.nan)
    f["rise_open"] = p(c, o[0])
    f["gap_open"] = np.full(N, p(o[0], prev_close) if prev_close > 0 else np.nan)
    f["minute"] = np.arange(N, dtype=float)
    f["log_price"] = np.log10(c)
    f["tick_pct"] = np.array([tick(x) for x in c]) / c * 100
    for k, s in (("d_ret5", "d_ret_5"), ("d_ret20", "d_ret_20"), ("d_ma20", "d_close_ma20_pct"), ("d_ma20_60", "d_ma20_ma60_pct"),
                 ("d_atr", "d_atr_pct"), ("d_turn", "d_turnover_log20"), ("d_hi60", "d_high60_dist_pct")):
        f[k] = np.full(N, dfeat.get(s, np.nan))
    f["_above"] = above
    return f


def unit_of(atr30):
    """the symbol's movement unit (%): r044 unit_pct is the live twin"""
    return np.clip(np.nan_to_num(atr30, nan=0.3) * np.sqrt(30), 0.6, 3.0)


def day_symbols(day: str) -> list[tuple]:
    """[(code, bars, features)] of the g013 universe of the day, funds left out"""
    from g013_edge_ai_dataset import _index_dir, _read_daily, load_panel, universe_for, EDGE_AI_DIR
    from r011_edge_ai import daily_features_from_frame, find_prev_data_dir, is_fund_product, prev_close_from_daily
    panel = load_panel(EDGE_AI_DIR / "cache" / "turnover_panel.csv")
    codes = universe_for(day, panel, SimpleNamespace(min_turnover=3e9, min_price=1000, max_codes=150))
    mins = _index_dir(DATA_ROOT / day, "_10s.txt")
    daily = _index_dir(find_prev_data_dir(DATA_ROOT, day), "_daily.csv")
    out = []
    for code in codes:
        fp = mins.get(code)
        if fp is None or is_fund_product(fp.name.split("_", 1)[1].rsplit("_", 1)[0]):
            continue
        b = read_bars(fp)
        if b is None:
            continue
        dd = _read_daily(daily.get(code))
        out.append((code, b, symbol_features(b, float(np.nan_to_num(prev_close_from_daily(dd, day))), daily_features_from_frame(dd, day))))
    return out


def build_day(day: str) -> str:
    t0 = time.time()
    dst = OUT / f"day_{day}.npz"
    if dst.exists():
        return f"{day} kept"
    from g013_edge_ai_dataset import _index_dir, _read_daily
    from r011_edge_ai import find_prev_data_dir, prev_close_from_daily
    rows = day_symbols(day)
    syms, bars, feats = [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]
    mins = _index_dir(DATA_ROOT / day, "_10s.txt")
    daily = _index_dir(find_prev_data_dir(DATA_ROOT, day), "_daily.csv")
    if len(syms) < 30:
        return f"{day} skipped ({len(syms)} codes)"
    M = lambda k: np.array([f[k] for f in feats])  # noqa: E731
    with np.errstate(all="ignore"):
        ab, up, r30, rop = M("_above").mean(0), np.nanmean(M("rise_prev") > 0, 0), np.nanmean(M("ret30"), 0), np.nanmean(M("rise_open"), 0)
        br = {"br_above_vw": ab, "br_up": up, "br_ret30": r30, "br_open": rop, "br_disp": np.nanstd(M("rise_open"), 0),
              "br_above_d15": ab - lag(ab, 15)}
        gaps = []
        for k, code in ETFS.items():
            b = read_bars(mins[code]) if code in mins else None
            if b is None:
                for s in ("ret5", "ret30", "open", "vw"):
                    br[f"{k}_{s}"] = np.full(N, np.nan)
                continue
            vw, _ = vwap_of(*b)
            c = b[3]
            br[f"{k}_ret5"], br[f"{k}_ret30"] = (c / lag(c, 5) - 1) * 100, (c / lag(c, 30) - 1) * 100
            br[f"{k}_open"], br[f"{k}_vw"] = (c / b[0][0] - 1) * 100, (c / vw - 1) * 100
            pc = prev_close_from_daily(_read_daily(daily.get(code)), day)
            if pc > 0:
                gaps.append((b[0][0] / pc - 1) * 100)
        br["mkt_gap"] = np.full(N, min(gaps) if gaps else np.nan)
    idx = np.arange(FIRST, LAST + 1, STEP)
    out: dict[str, list] = {}
    put = lambda k, v: out.setdefault(k, []).append(v)  # noqa: E731
    for s, (b, f) in enumerate(zip(bars, feats)):
        f.update(br)
        f["rs30"], f["rs_open"] = f["ret30"] - r30, f["rise_open"] - rop
        o, h, l, c, amt = b
        tr = amt > 0
        ii = idx[tr[idx]]                    # a decision needs a trade in its own bar
        if not len(ii):
            continue
        put("X", np.stack([f[k][ii] for k in FEATURES], 1).astype(np.float32))
        u = unit_of(f["atr30"][ii])
        put("meta", np.stack([np.full(len(ii), int(syms[s])), ii, u * 1000], 1).astype(np.int32))
        for k, slip, passive in (("0", 0, 0), ("1", 1, 0), ("2", 2, 0), ("p", 1, 1)):   # best / normal / worst / limit buy
            n, e = walk_all(o, h, l, c, tr, ii, u, POL, slip, passive)
            put("net" + k, n.astype(np.float16))
            put("ex" + k, e)
        put("touch", np.stack([first_touch(o, h, l, ii, 3.0, 1.5, 120), first_touch(o, h, l, ii, 1.5, 1.5, 60)], 1))
    X = out["X"]
    np.savez(dst, **{k: np.concatenate(v) for k, v in out.items()})
    return f"{day} {len(syms)} codes {sum(map(len, X))} rows {time.time() - t0:.1f}s"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("build",))
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--days", type=int, default=125)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    from g013_edge_ai_dataset import turnover_panel, latest_panel_dir, EDGE_AI_DIR
    turnover_panel(latest_panel_dir(), EDGE_AI_DIR / "cache" / "turnover_panel.csv")
    days = sorted(d.name for d in DATA_ROOT.iterdir() if d.is_dir() and d.name.isdigit() and len(d.name) == 8)[-a.days:]
    (OUT / "policies.json").write_text(json.dumps({"names": POL_NAMES, "pol": POL.tolist(), "features": FEATURES}, indent=0), encoding="utf-8")
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(build_day, days):
            print(r, flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    raise SystemExit(main())
