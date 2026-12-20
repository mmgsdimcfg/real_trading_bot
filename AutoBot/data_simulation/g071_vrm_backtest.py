# -*- coding: utf-8 -*-
"""G071 VWAP recovery momentum (r038) backtest on every stored 1-minute day (user request 2026-12-20, before any live use).

Signals  = r038 itself: chart_frame() (the timeline's indicators, previous-day warm-up of the last 180 bars as r012 / r003) and
           the required conditions, transition bar (this bar passes, the bar before did not), bar end label in
           [VRM_START, VRM_END). Per symbol: no buy while held, VRM_COOLDOWN_MIN after the exit, at most VRM_MAX_BUYS_PER_SYMBOL a day.
Universe = every <runtime>/data/<day>/<code>_<name>_10s.txt of a regular share (ETF / ETN names skipped, r011.is_fund_product).
           r003 judges only its watchlist (~40-100 symbols) - this is the strategy's own edge, not the bot's daily list.
Entry    = the NEXT bar's open (the user's spec) after the live VWAP gap re-check at that price (outside the band = no trade),
           +1 tick (the paper runner's buy). The paper order amount a trade (order_limits_for("vwap"), max(1, amount // price) shares), no portfolio cap unless --cap.
Exits    = the VWAP trade's sell settings, r024 adaptive engine (adaptive_exit_config_for("vwap"), normal regime) replayed on
           1-minute bars: stop = clamp(sl_atr_mult x ATR14%, sl_min, sl_max) net %, take-profit ladder tp_normal_pct / tp_ratios
           (limit at the level), break-even floor after be_arm_pct, trailing A / B (w1 / w2 x ATR factor, stage_a_ratio) after
           trail_arm_pct, force close at force_start (15:15), VWAP_TRADE_HORIZON_MIN / _TP_PCT / _SL_PCT as outer limits.
           Inside a bar the stop is checked first (low), then the take-profits (high) - conservative. Not replayed: the surge
           regime (needs tick features), AI adjust, distribution / volume factors of the trail width.
Costs    = r024 net basis (commission 0.015 % a side, sell tax 0.20 %) + 1 tick slippage on the buy and on every market sell.
Variants = all conditions, and each condition group left out (gap / ma / cloud / rsi / macd).

  python g071_vrm_backtest.py [--days 20261201 20261218] [--workers 14] [--cap]
Output: <runtime>/data/sim/g071/<run>/trades_<variant>.csv.gz, signals_20261218.csv, meta.json

Update log:
- [2026-12-20] type=feat owner=claude
    summary: 신규 - VWAP 회복 모멘텀 전 기간 백테스트 (사용자 요청 2026-12-20, 실전 적용 전 필수)
    impact: sim only
    compatibility: backward-compatible
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, time as dt_time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "live_trading"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLS = ["open", "high", "low", "close", "volume"]
GROUPS = {"gap": ("gap_min", "gap_max"), "ma": ("ma5", "ma20", "ma60"), "cloud": ("cloud",), "rsi": ("rsi_min", "rsi_max", "rsi_sig"),
          "macd": ("macd", "hist")}
VARIANTS = ["all"] + [f"no_{g}" for g in GROUPS]
FWD = (10, 30, 60)
ORDER_KRW = 500_000          # fallback only: _init() reads the paper runner's amount (r001 order_limits_for("vwap", live=False))

_G: dict = {}


def _init() -> None:
    import r001_define_config as cfg
    import r038_vwap_momentum as r038
    from r024_adaptive_exit import adaptive_exit_config_for
    _G["cfg"] = cfg
    _G["p"] = r038.VrmParams.from_config(cfg)
    _G["ec"] = adaptive_exit_config_for("vwap", cfg)
    lim = cfg.order_limits_for("vwap", live=False, cfg=cfg) if hasattr(cfg, "order_limits_for") else {}
    # (Codex round 3) only the sell settings this replay models: r038 uses the r024 engine when EXIT_ENGINE_MODE live + VWAP sell
    # mode all; any other setting would be a different exit -> refused instead of a wrong result
    sell_mode = cfg.sell_mode_for("vwap", cfg) if hasattr(cfg, "sell_mode_for") else "all"
    exit_mode = str(getattr(cfg, "EXIT_ENGINE_MODE", "live")).strip().lower()
    if sell_mode != "all" or exit_mode != "live":
        raise SystemExit(f"[G071] VWAP sell mode {sell_mode!r} / EXIT_ENGINE_MODE {exit_mode!r}: only 'all' + 'live' "
                         "(the r024 engine) is replayed")
    _G["order_krw"] = float(lim.get("order") or getattr(cfg, "VWAP_PAPER_ORDER_KRW", ORDER_KRW))


def _data_root() -> Path:
    import r001_define_config as cfg
    return Path(cfg.RUNTIME_DATA_DIR)


def day_files(day_dir: Path) -> dict[str, tuple[str, Path]]:
    out = {}
    for f in day_dir.glob("*_10s.txt"):
        stem = f.name[:-len("_10s.txt")]
        code, _, name = stem.partition("_")
        if len(code) == 6:
            out[code] = (name, f)
    return out


def read_10s(path: Path, day: str) -> pd.DataFrame | None:
    try:
        raw = pd.read_csv(path, usecols=lambda c: c in ("datetime", "open", "high", "low", "close", "volume", "raw_bar"))
    except Exception:
        return None
    if raw.empty:
        return None
    raw.index = pd.to_datetime(raw.pop("datetime"), errors="coerce")
    raw = raw[~raw.index.isna()].sort_index()
    for c in COLS:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw = raw.dropna(subset=["open", "high", "low", "close"])
    raw = raw[raw.index.strftime("%Y%m%d") == day]
    return raw if not raw.empty else None


_PREV_CLOSE: dict[str, dict[str, float]] = {}


def prior_warmup(root: Path, day: str, code: str, cfg) -> pd.DataFrame | None:
    """r003 _load_prior_day_warmup()[0] parity (as g003 _prior_day_warmup_frames): r012 load_prior_day_warmup with the day's
    base price from _prev_close.json; off / no base / price basis changed -> None"""
    import r012_prior_day_warmup as r012
    if not getattr(cfg, "ENABLE_PRIOR_DAY_INDICATOR_WARMUP", True) or int(getattr(cfg, "PRIOR_DAY_WARMUP_MINUTES", 180)) <= 0:
        return None
    if day not in _PREV_CLOSE:
        try:
            with open(root / day / "_prev_close.json", encoding="utf-8") as fh:
                _PREV_CLOSE[day] = {str(k).zfill(6): float(v) for k, v in json.load(fh).items()}
        except Exception:
            _PREV_CLOSE[day] = {}
    base = _PREV_CLOSE[day].get(str(code).zfill(6))
    if base is None:
        return None
    try:
        m1, _m3, _why = r012.load_prior_day_warmup(root, day, code, int(getattr(cfg, "PRIOR_DAY_WARMUP_MINUTES", 180)),
                                                   int(getattr(cfg, "PRIOR_DAY_WARMUP_MAX_LOOKBACK_DAYS", 7)), base,
                                                   float(getattr(cfg, "PRIOR_DAY_WARMUP_MAX_BASE_DIFF_PCT", 0.3)))
    except Exception:
        return None
    return m1 if m1 is not None and len(m1) else None


def minute_end_bars(raw: pd.DataFrame) -> pd.DataFrame | None:
    import r012_prior_day_warmup as r012
    cf = r012.causal_minute_frames(raw)
    return None if cf is None else cf[1][COLS].astype("float64")


def regular(m1: pd.DataFrame, day: str) -> pd.DataFrame | None:
    import r011_edge_ai as r011
    return r011.session_raw_1min(m1, pd.Timestamp(day))


def atr_pct(full: pd.DataFrame, n_day: int) -> np.ndarray:
    h, lo, c = (full[k].to_numpy() for k in ("high", "low", "close"))
    pc = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.vstack([h - lo, np.abs(h - pc), np.abs(lo - pc)]), axis=0)
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=1).mean().to_numpy()
    return (atr / c * 100.0)[len(full) - n_day:]


def cond_matrix(fr: pd.DataFrame, p) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(C n x 11 booleans in r038.REQUIRED order, valid n, keys) - the same tests as r038.check_required, vectorised"""
    import r038_vwap_momentum as r038
    keys = [k for k, _ in r038.REQUIRED]
    v = {k: fr[k].to_numpy(dtype="float64") for k in r038.NEEDS}
    valid = np.all(np.isfinite(np.vstack([v[k] for k in r038.NEEDS])), axis=0) & (v["vwap"] > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = (v["close"] / v["vwap"] - 1.0) * 100.0
        c = v["close"]
        eps = 1e-9
        cols = {"gap_min": gap >= p.vwap_gap_min - eps, "gap_max": gap <= p.vwap_gap_max + eps, "ma5": c > v["ma5"],
                "ma20": c > v["ma20"], "ma60": c > v["ma60"], "cloud": c > np.maximum(v["span_a"], v["span_b"]),
                "rsi_min": v["rsi"] >= p.rsi_min - eps, "rsi_max": v["rsi"] <= p.rsi_max + eps, "rsi_sig": v["rsi"] > v["rsi_sig"],
                "macd": v["macd"] > 0, "hist": v["hist"] > 0}
    return np.vstack([cols[k] for k in keys]).T, valid, keys


def simulate_exit(o, h, lo, c, idx, i_entry: int, entry: float, atr: float, ec, cfg, q0: int = 0) -> tuple[float, str, int, list]:
    """net % of the whole position (fractions weighted), reason of the last sale, exit bar index, fills [(frac, px, why)].
    r024 normal regime on bars: stop first (low), then the ladder (high), then peak / break-even / trail for the next bar.
    q0 > 0: whole shares as r024 (ladder plan, TRAIL_A rounding, small remainder merged; Codex round 2); 0 = fractions."""
    from r024_adaptive_exit import TakeProfitLadder, _merge_remainder, _round_half_up, pnl_pct, price_for_pnl, tick_size

    def ceil_t(x):
        t = tick_size(x)
        return math.ceil(x / t - 1e-9) * t

    def floor_t(x):
        t = tick_size(x)
        return math.floor(x / t + 1e-9) * t

    def mkt(x):                      # a market sell: one tick under the price
        return floor_t(x) - tick_size(x)

    a = atr if math.isfinite(atr) and atr > 0 else ec.atr_ref_pct
    sl = min(max(ec.sl_atr_mult * a, ec.sl_min_pct), ec.sl_max_pct)
    sl = min(sl, float(cfg.VWAP_TRADE_SL_PCT)) if float(cfg.VWAP_TRADE_SL_PCT) > 0 else sl
    stop = ceil_t(price_for_pnl(ec, entry, -sl))
    stop_src = "SL"
    m_vol = min(max(a / ec.atr_ref_pct, ec.m_vol_min), ec.m_vol_max)
    floor_pp = max(ec.w_min_pp, pnl_pct(ec, entry, entry + ec.w_min_ticks * tick_size(entry)) - pnl_pct(ec, entry, entry))
    w1 = min(max(ec.w1_base * m_vol, floor_pp), ec.w1_max)
    w2 = min(max(ec.w2_base * m_vol, w1), ec.w2_max)
    ladder = list(zip(ec.tp_normal_pct, ec.tp_ratios))
    q0 = int(q0)
    plan = TakeProfitLadder(ec).plan(q0) if q0 > 0 else None
    step = 0
    tp_outer = float(cfg.VWAP_TRADE_TP_PCT)
    horizon = float(cfg.VWAP_TRADE_HORIZON_MIN)
    t_entry = idx[i_entry] - pd.Timedelta(minutes=1)          # entry at the open of bar i_entry (its start)
    force = dt_time(*map(int, str(ec.force_start).split(":")))
    rem, fills, peak, be, a_done = (float(q0) if q0 > 0 else 1.0), [], entry, False, False
    sold = 0.0
    at_open = False      # (Codex round 4) the last sale was at the bar's open (its start), else inside the bar (its end, conservative)
    def take_profits(i: int, hi: float) -> None:
        """the ladder (r024, one step after the other) and the outer TP against the price hi of bar i (Codex round 11:
        called with the bar's open first, then with its high)"""
        nonlocal rem, sold, step, at_open
        if a_done:
            pass                                     # (Codex round 3) r024: no ladder step after TRAIL_A (trail_stage >= 1)
        elif q0 > 0:                                 # r024 TakeProfitLadder.evaluate: one step after the other, whole shares
            n_st = len(ladder)
            while step < n_st and rem > 1e-9:
                lv = ladder[step][0]
                tp = ceil_t(price_for_pnl(ec, entry, lv))
                if hi < tp:
                    break
                cum = plan[step]
                if step < n_st - 1 and cum - sold <= 0:
                    step += 1                        # covered by what was sold already: the step is done
                    continue
                px_l = max(o[i], tp) if i > i_entry else tp
                at_open = i > i_entry and o[i] >= tp     # (Codex rounds 5-6) a ladder sale at an open at / above the target
                f = int(rem) if step == n_st - 1 else min(int(cum - sold), int(rem))
                f = _merge_remainder(ec, f, int(rem), px_l)
                fills.append((float(f), px_l, f"TP{lv:g}"))
                rem -= f
                sold += f
                step += 1
        else:
            for lv, fr in list(ladder):
                tp = ceil_t(price_for_pnl(ec, entry, lv))
                if hi >= tp and rem > 1e-9:
                    f = min(fr, rem)
                    fills.append((f, max(o[i], tp) if i > i_entry else tp, f"TP{lv:g}"))
                    at_open = i > i_entry and o[i] >= tp
                    rem -= f
                    ladder.remove((lv, fr))
        tgt = ceil_t(entry * (1 + tp_outer / 100.0)) if tp_outer > 0 else float("inf")
        if rem > 1e-9 and hi >= tgt:
            # (Codex round 12) at an open above the target: the open price and time, as the ladder
            fills.append((rem, max(o[i], tgt) if i > i_entry else tgt, "TP_OUTER"))
            rem = 0.0
            at_open = i > i_entry and o[i] >= tgt

    def trail(i: int, lo_px: float) -> bool:
        """TRAIL_A / TRAIL_B of r024 against the price lo_px of bar i (the open first, then the low: Codex round 12).
        True = everything sold"""
        nonlocal rem, sold, a_done, at_open
        pk = pnl_pct(ec, entry, peak)
        if pk < ec.trail_arm_pct:
            return False
        pa = floor_t(price_for_pnl(ec, entry, pk - w1))
        pb = floor_t(price_for_pnl(ec, entry, pk - w2))
        if not a_done and lo_px <= pa:
            px_a = mkt(min(o[i], pa))
            if q0 > 0:
                base = int(rem)
                f = _round_half_up(base * ec.stage_a_ratio)
                if base - f <= 0 or f <= 0 or base <= 1:
                    f = base
                f = _merge_remainder(ec, f, base, px_a)
            else:
                f = rem * ec.stage_a_ratio
            fills.append((f, px_a, "TRAIL_A"))
            rem -= f
            sold += f
            a_done = True
            if rem <= 1e-9:
                at_open = o[i] <= pa                 # (Codex rounds 5-6) everything sold at an open at / under the trail
                return True
        if a_done and lo_px <= pb:
            fills.append((rem, mkt(min(o[i], pb)), "TRAIL_B"))
            rem = 0.0
            at_open = o[i] <= pb                     # (Codex rounds 5-6) opened at / under the trail: sold at the open
            return True
        return False

    def see_high(px: float) -> None:
        """the peak and the break-even stop after a price px was traded (r024: armed at be_arm_pct, floor be_floor_pct)"""
        nonlocal peak, be, stop, stop_src
        peak = max(peak, px)
        if not be and pnl_pct(ec, entry, peak) >= ec.be_arm_pct:
            be = True
        if be:
            s2 = ceil_t(price_for_pnl(ec, entry, ec.be_floor_pct))
            if s2 > stop:
                stop, stop_src = s2, "BE"

    i = i_entry
    for i in range(i_entry, len(c)):
        t_end = idx[i]
        if t_end.time() > force:                                # force close (15:15): the bar's open
            fills.append((rem, mkt(o[i]), "FORCE_CLOSE"))
            rem = 0.0
            at_open = True
            break
        if horizon > 0 and (t_end - t_entry).total_seconds() / 60.0 > horizon:
            fills.append((rem, mkt(o[i]), "HORIZON"))
            rem = 0.0
            at_open = True
            break
        if i > i_entry and o[i] > stop:
            # (Codex round 11) the open is the bar's first price: targets met at the open are sold there before the low
            take_profits(i, o[i])
            if rem <= 1e-9:
                break
            see_high(o[i])                           # (Codex round 13) the open's peak / break-even count before the low
            if trail(i, o[i]):                       # (Codex round 12) a trail met at the open: sold there, before the low
                break
        if lo[i] <= stop:
            px = min(o[i], stop) if i > i_entry else stop
            fills.append((rem, mkt(px) if px < stop else stop - tick_size(stop), stop_src))
            rem = 0.0
            at_open = i > i_entry and o[i] <= stop  # opened at / under the stop: sold at the open (Codex round 6)
            break
        if trail(i, lo[i]):
            break
        take_profits(i, h[i])
        if rem <= 1e-9:
            break
        see_high(h[i])
    if rem > 1e-9:                                              # data ended (a half day): the last close
        fills.append((rem, mkt(c[min(i, len(c) - 1)]), "LAST"))
        at_open = False
    tot = float(q0) if q0 > 0 else 1.0
    fills = [(f / tot, px, why) for f, px, why in fills]
    net = sum(f * pnl_pct(ec, entry, px) for f, px, _ in fills)
    return net, fills[-1][2], i, fills, (idx[i] - pd.Timedelta(minutes=1) if at_open else idx[i])


def run_day(args) -> dict:
    day, prev_day = args
    if not _G:
        _init()
    import r011_edge_ai as r011
    import r038_vwap_momentum as r038
    from r024_adaptive_exit import tick_size
    p, ec, cfg = _G["p"], _G["ec"], _G["cfg"]
    root = _data_root()
    files = day_files(root / day)

    out = {v: [] for v in VARIANTS}
    sig1218 = []
    n_sym = 0
    for code, (name, path) in files.items():
        if r011.is_fund_product(name):
            continue
        raw = read_10s(path, day)
        if raw is None:
            continue
        m1 = minute_end_bars(raw)
        d = regular(m1, day) if m1 is not None else None
        # (Codex round 10) no whole-day length filter (future information): the bar-count rule is per signal (inwin)
        if d is None or len(d) < 2 or d.index[0].time() > r038.REGULAR_FIRST_BAR_BY:
            continue
        warm = prior_warmup(root, day, code, cfg)
        n_sym += 1
        fr = r038.chart_frame(d, warm)
        full = pd.concat([warm[COLS], d[COLS]]) if warm is not None and len(warm) else d[COLS]
        atrp = atr_pct(full, len(d))
        C, valid, keys = cond_matrix(fr, p)
        o, h, lo, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
        idx = d.index
        tend = np.array([t.time() for t in idx])
        # (Codex round 9) r022 judges a bar only with r011.MIN_SESSION_BARS day bars (wait_bars before): the same here
        inwin = np.array([(p.start <= t < p.end) for t in tend]) & (np.arange(len(tend)) + 1 >= r011.MIN_SESSION_BARS)
        vw = fr["vwap"].to_numpy()
        for var in VARIANTS:
            keep = [j for j, k in enumerate(keys) if not (var != "all" and k in GROUPS[var[3:]])]
            ok = valid & np.all(C[:, keep], axis=1)
            prev_failed = np.r_[False, valid[:-1] & ~ok[:-1] & np.asarray((idx[1:] - idx[:-1]) == pd.Timedelta(minutes=1))]
            trans = ok & prev_failed & inwin
            held_until, buys, last_exit = -1, 0, None
            for i in np.flatnonzero(trans):
                if var == "all" and day == "20261218":
                    sig1218.append({"code": code, "name": name, "bar_start": (idx[i] - pd.Timedelta(minutes=1)).strftime("%H:%M")})
                if i <= held_until or i + 1 >= len(c):
                    continue
                if idx[i + 1] - idx[i] != pd.Timedelta(minutes=1):
                    out[var].append({"day": day, "code": code, "sig": idx[i].strftime("%H:%M"), "skip": "no_next_bar"})
                    continue
                if buys >= p.max_buys_per_symbol:
                    continue
                if last_exit is not None and p.cooldown_min > 0 and (idx[i] - last_exit).total_seconds() < p.cooldown_min * 60:
                    continue
                px = o[i + 1]
                gap_live = (px / vw[i] - 1) * 100
                if not (p.vwap_gap_min - 1e-9 <= gap_live <= p.vwap_gap_max + 1e-9):
                    out[var].append({"day": day, "code": code, "sig": idx[i].strftime("%H:%M"), "skip": "gap_recheck"})
                    continue
                entry = px + tick_size(px)
                qty = max(1, int(_G["order_krw"] // entry))
                net, why, j, fills, t_exit = simulate_exit(o, h, lo, c, idx, i + 1, entry, float(atrp[i]), ec, cfg, q0=qty)
                buys += 1
                held_until = j
                last_exit = t_exit
                rec = {"day": day, "code": code, "name": name, "sig": idx[i].strftime("%H:%M"), "entry": entry, "net": net,
                       "why": why, "exit_t": t_exit.strftime("%H:%M"), "held": int((t_exit - idx[i]).total_seconds() // 60),
                       "qty": qty, "atr": float(atrp[i]),
                       "vol_ratio": float(fr["vol_ratio"].iloc[i]), "turnover": float(fr["turnover"].iloc[i]),
                       "adx": float(fr["adx"].iloc[i]), "di_up": bool(fr["di_p"].iloc[i] > fr["di_m"].iloc[i]),
                       "ma5_20": bool(fr["ma5"].iloc[i] > fr["ma20"].iloc[i]), "pctb": float(fr["bb_pctb"].iloc[i]),
                       "bbw": float(fr["bb_width"].iloc[i]), "gap": float((c[i] / vw[i] - 1) * 100), "gap_live": float(gap_live)}
                for m in FWD:
                    # (Codex round 8) the bars of the first m MINUTES after the entry (idx[i] = the entry moment), not m rows
                    k = max(i + 2, int(idx.searchsorted(idx[i] + pd.Timedelta(minutes=m), side="right")))
                    rec[f"up{m}"] = (h[i + 1:k].max() / px - 1) * 100
                    rec[f"dn{m}"] = (lo[i + 1:k].min() / px - 1) * 100
                rec["krw"] = rec["qty"] * entry * net / 100.0
                out[var].append(rec)
    return {"day": day, "n_sym": n_sym, "trades": out, "sig1218": sig1218}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", nargs="*", default=None, help="first and last day (YYYYMMDD), default every folder")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = _data_root()
    days = sorted(q.name for q in root.iterdir() if q.is_dir() and q.name.isdigit() and len(q.name) == 8
                  and next(q.glob("*_10s.txt"), None) is not None)
    all_days = list(days)
    if a.days:
        lo_d, hi_d = a.days[0], a.days[-1]
        days = [d for d in days if lo_d <= d <= hi_d]
    tasks = [(d, (all_days[all_days.index(d) - 1] if all_days.index(d) > 0 else None)) for d in days]
    out_dir = Path(a.out) if a.out else root / "sim" / "g071" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    _init()                     # the settings check (a refused sell setting stops here, not in the pool workers)
    t0 = time.time()
    rows = {v: [] for v in VARIANTS}
    sig1218, n_sym = [], {}
    with Pool(a.workers, initializer=_init) as pool:
        for k, res in enumerate(pool.imap_unordered(run_day, tasks)):
            n_sym[res["day"]] = res["n_sym"]
            for v in VARIANTS:
                rows[v].extend(res["trades"][v])
            sig1218.extend(res["sig1218"])
            print(f"[G071] {k + 1}/{len(tasks)} {res['day']} symbols={res['n_sym']} trades={len([x for x in res['trades']['all'] if 'net' in x])} "
                  f"{time.time() - t0:.0f}s", flush=True)
    for v in VARIANTS:
        pd.DataFrame(rows[v]).to_csv(out_dir / f"trades_{v}.csv.gz", index=False)
    pd.DataFrame(sig1218).to_csv(out_dir / "signals_20261218.csv", index=False, encoding="utf-8-sig")
    (out_dir / "meta.json").write_text(json.dumps({"days": days, "symbols_per_day": n_sym, "seconds": round(time.time() - t0)},
                                                  ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[G071] done -> {out_dir}")


if __name__ == "__main__":
    main()
