# -*- coding: utf-8 -*-
"""60-tick bar basis for the VWAP trade and the VWAP recovery momentum (VRM) entries (user decision 2026-12-22).

Research (.ai-handoff/vwap-200-20261222.md): the same entry rule judged on completed 60-tick bars beat the 1-minute bars on 19 of
24 days (+0.039%p per symbol-day pair); the lowest 20 % cumulative turnover (volume / listed shares) was the worst group in both
periods. r001 VRM_BAR_BASIS / VWAP_BAR_BASIS = "60t" (default, live from 2026-12-22) or "1m" (the earlier behaviour).

What this module gives (pure functions + one shared feed; never raises into the caller):
  frames(code, now)   (day, warm, reason): the day's completed regular-session 60-tick bars (index = available_at, the moment
                      the bar was KNOWN complete: no look-ahead) and the previous collection day's last bars for the indicator
                      warm-up. reason "" = usable, else why not (no_file / no_ticks / feed_stale_<s>s / few_bars /
                      invalid_bar / no_vwap ...) - the caller does not buy (fail-closed).
  turnover_pct        cumulative KRX volume at the bar / listed shares x 100 (runtime/data/_stock_basic_info_cache.json lstg_stqty)
  vwap_slope_pct      exchange VWAP at the bar against the VWAP of the last bar known 30 minutes earlier, in %
  above_vwap_ratio    share of the last 30 minutes (time weighted, each bar = the time from the bar before to its own end)
                      that a bar closed above the exchange VWAP
The VWAP is the exchange's (wghn_avrg_stck_prc of the bar's last print, r009 TickBar.vwap_end) - the day's VWAP of every KRX
print, not a sum over the bars.
Feed: one r013 TickTriggerFeed (60 ticks, prior-day warm-up of PRIOR_TICKS prints) shared by r005 (VWAP live), r029 (VWAP paper)
and r038 (VRM); a lock keeps the reads of one feed in one thread at a time. Needs g011_tick_collector: the symbols past its 40
subscriptions have no file -> no buy (r031 keeps the VWAP / VRM lists inside those 40).

  last_quote(code, now) the newest received print's best ask / bid / price and its age (the feed's last read; {} = none)
  entry_quality       [2026-12-25] VRM E7: quote spread (ask1 - bid1) / price x 100 and the signal bar's upper wick
                      (high - close) / max(high - low, 1 KRX tick) against their caps - fail-closed (no quote = no buy)

Update log:
- [2026-12-25] type=feat owner=claude
    summary: (사용자 "VRM E7 실전 반영", 연구 entry-split-stop-60t-20261224: 27일 재생 H2 +52%, 건당 -0.32 -> -0.19%) last_quote +
      entry_quality - 호가 스프레드 <= VRM_MAX_SPREAD_PCT, 신호봉 윗꼬리 비율 <= VRM_MAX_UPPER_WICK. 호가 없음 / 오래됨 = 매수 안 함.
    impact: live (r038 VRM 60틱 판정이 부르면) - 0 = 끔
    compatibility: backward-compatible
- [2026-12-22] type=feat owner=claude
    summary: 신규 - VWAP 매매 / VRM 60틱봉 판정 기반 (틱봉 프레임, 회전율, VWAP 기울기, VWAP 위 체류, 공유 피드). 사용자 결정:
      그림자 장부 없이 바로 실전 (VRM_BAR_BASIS / VWAP_BAR_BASIS 기본 "60t"), 틱 없음 / 끊김 / 무효 봉 / 상장주식수 없음 = 매수 안 함.
    impact: live (r003 재시작 후 VWAP 실전 · VRM 실전 신규 매수 판정)
    compatibility: breaking (매수 판정 봉 기준 변경, 롤백: r016 set VRM_BAR_BASIS / VWAP_BAR_BASIS "1m" + r003 재시작)
"""
from __future__ import annotations

import json
import math
import threading
from datetime import datetime, time as dt_time
from pathlib import Path

import pandas as pd

BASIS_1M = "1m"
BASIS_60T = "60t"
BASES = (BASIS_1M, BASIS_60T)
BAR_TICKS = 60
PRIOR_TICKS = BAR_TICKS * 200          # prior-day warm-up: ~200 bars (MA60 needs 60, the cloud's span B 77, RSI / MACD settle)
WINDOW_MIN = 30.0                      # VWAP slope / time above VWAP window (research: 30 minutes)
INVALID_LOOKBACK = 20                  # an invalid bar (missed prints across a boundary) among the day's last 20 bars = no verdict
MIN_DAY_BARS = 2                       # a transition needs the bar and the one before
REGULAR_OPEN = dt_time(9, 0)
SHARES_FILE = "_stock_basic_info_cache.json"

FRAME_COLS = ["open", "high", "low", "close", "volume", "vwap", "acml_vol", "invalid", "start_ts", "end_ts"]


def basis_of(cfg, key: str) -> str:
    """the r001 basis key's value: exactly "1m" / "60t"; anything else = "60t" (r016 validate refuses other values)"""
    v = getattr(cfg, key, BASIS_60T)
    return v if v in BASES else BASIS_60T


def _f(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v if math.isfinite(v) else float("nan")


# ---------------------------------------------------------------------------------------------------------------------------
# frames
# ---------------------------------------------------------------------------------------------------------------------------
def bars_to_frame(bars) -> pd.DataFrame:
    """r009 TickBars -> DataFrame, FRAME_COLS, in the given order. Index = available_at rounded UP to the second (never earlier
    than known; r038's signal file keeps bar times in whole seconds) and [2026-12-22] (Codex 60t P1) strictly increasing: a bar
    known in the same second as the bar before gets that bar's time + 1 s (later, never earlier - each bar keeps its own key for
    the once-per-bar checks and the signal file; the same bars always give the same times)"""
    rows = [{"open": float(b.open), "high": float(b.high), "low": float(b.low), "close": float(b.close),
             "volume": float(b.volume), "vwap": float(getattr(b, "vwap_end", 0.0) or 0.0),
             "acml_vol": float(getattr(b, "acml_vol_end", 0) or 0), "invalid": bool(b.invalid),
             "start_ts": pd.Timestamp(b.start_ts), "end_ts": pd.Timestamp(b.end_ts)} for b in bars]
    times: list[pd.Timestamp] = []
    for b in bars:
        t = pd.Timestamp(b.available_at).ceil("s")
        if times and t <= times[-1]:
            t = times[-1] + pd.Timedelta(seconds=1)
        times.append(t)
    return pd.DataFrame(rows, index=pd.DatetimeIndex(times), columns=FRAME_COLS)


LATE_START = dt_time(9, 1)              # a dropped invalid first bar starting after this = the collection started late


def _late_start_end(bars, today) -> pd.Timestamp | None:
    """[2026-12-22] (Codex 60t P2) the end of today's first bar when it is invalid and starts after LATE_START (the collector began
    mid-session: the prints before it are missing) - the session-edge rule drops that bar, but its gap still counts as an invalid
    bar for INVALID_LOOKBACK bars. None = no such bar."""
    for i, b in enumerate(bars):
        if b.end_ts.date() != today:
            continue
        if i == 0 or bars[i - 1].end_ts.date() != today:
            if b.invalid and b.start_ts.time() >= LATE_START:
                return pd.Timestamp(b.end_ts)
            return None
    return None


def split_bars(bars, now: datetime) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(day, warm): the day's regular-session bars (bar end at/after 09:00 of now's date) and the earlier days' bars, both
    without the session-edge invalid bars (r013 rule: the first bar of a day, the unfinished last bar of an earlier day).
    [2026-12-22] (Codex 60t P2) day bars whose index (rounded up) is still after `now` are left for the next look.
    day.attrs["late_start_end"] = _late_start_end (or None)."""
    from r013_tick_trigger import _drop_session_edge_bars
    today = now.date()
    bars = list(bars)
    kept = _drop_session_edge_bars(bars, today)
    day = [b for b in kept if b.end_ts.date() == today and b.end_ts.time() >= REGULAR_OPEN]
    warm = [b for b in kept if b.end_ts.date() < today]
    day_all = bars_to_frame(day)
    day_f = day_all[day_all.index <= pd.Timestamp(now)]
    day_f.attrs["late_start_end"] = _late_start_end(bars, today)
    # [2026-12-22] (Codex 60t re-review P0) the newest completed bar of the given bars (the caller cuts them: frames at `now`,
    # the order guard not at all), whose key may be after `now` (moved +1 s in a burst): the order guard compares the signal
    # with it, not with the newest judged bar
    day_f.attrs["newest_key"] = pd.Timestamp(day_all.index[-1]) if len(day_all) else None
    return day_f, bars_to_frame(warm)


def frame_problem(day: pd.DataFrame, now: datetime, stale_s: float) -> str:
    """"" = the day's bars can be judged at `now`, else the reason (fail-closed)"""
    if day is None or len(day) < MIN_DAY_BARS:
        return f"few_bars_{0 if day is None else len(day)}"
    age = (pd.Timestamp(now) - pd.Timestamp(day.index[-1])).total_seconds()
    if age < -5 or age > float(stale_s):
        return f"bar_stale_{age:.0f}s"
    if bool(day["invalid"].iloc[-INVALID_LOOKBACK:].any()):
        return "invalid_bar"
    # (Codex 60t re-review P2) every day bar comes after the day's first (dropped) bar: count them, not their end times
    if day.attrs.get("late_start_end") is not None and len(day) < INVALID_LOOKBACK:
        return "invalid_bar"
    if not (_f(day["vwap"].iloc[-1]) > 0):
        return "no_vwap"
    return ""


# ---------------------------------------------------------------------------------------------------------------------------
# context values
# ---------------------------------------------------------------------------------------------------------------------------
_SHARES: dict = {"path": None, "mtime": None, "map": {}}
_SHARES_LOCK = threading.Lock()


def shares_of(code: str, data_dir: Path | None = None) -> int | None:
    """listed shares of the symbol (lstg_stqty, re-read when the cache file changes), None = unknown"""
    try:
        if data_dir is None:
            import r001_define_config as _cfg
            data_dir = Path(_cfg.RUNTIME_DATA_DIR)
        path = Path(data_dir) / SHARES_FILE
        with _SHARES_LOCK:
            mtime = path.stat().st_mtime
            if _SHARES["path"] != str(path) or _SHARES["mtime"] != mtime:
                doc = json.loads(path.read_text(encoding="utf-8"))
                m = {}
                for c, v in (doc.items() if isinstance(doc, dict) else []):
                    try:
                        q = int((v or {}).get("lstg_stqty") or 0)
                    except (TypeError, ValueError, AttributeError):
                        q = 0
                    if q > 0:
                        m[str(c).zfill(6)] = q
                _SHARES.update(path=str(path), mtime=mtime, map=m)
            return _SHARES["map"].get(str(code).zfill(6))
    except Exception:
        return None


def turnover_pct(acml_vol, shares) -> float:
    a, s = _f(acml_vol), _f(shares)
    return a / s * 100.0 if a == a and s == s and s > 0 and a >= 0 else float("nan")


def vwap_slope_pct(day: pd.DataFrame, window_min: float = WINDOW_MIN) -> float:
    """(VWAP at the last bar / VWAP of the last bar known window_min earlier - 1) x 100; NaN when no bar is that old"""
    if day is None or not len(day):
        return float("nan")
    t_end = pd.Timestamp(day.index[-1])
    ref = day[day.index <= t_end - pd.Timedelta(minutes=float(window_min))]
    if not len(ref):
        return float("nan")
    v0, v1 = _f(ref["vwap"].iloc[-1]), _f(day["vwap"].iloc[-1])
    return (v1 / v0 - 1.0) * 100.0 if v0 > 0 and v1 > 0 else float("nan")


def above_vwap_ratio(day: pd.DataFrame, window_min: float = WINDOW_MIN) -> float:
    """time-weighted share of [last bar - window_min, last bar] in which the bar closed above the exchange VWAP. Each bar covers
    (end of the bar before, its own end]. NaN when the day's bars do not cover the whole window or a VWAP is missing."""
    if day is None or len(day) < 2:
        return float("nan")
    ends = [pd.Timestamp(t) for t in day.index]
    t_end = ends[-1]
    t0 = t_end - pd.Timedelta(minutes=float(window_min))
    if ends[0] > t0:
        return float("nan")
    above = total = 0.0
    closes = day["close"].to_numpy(dtype="float64")
    vwaps = day["vwap"].to_numpy(dtype="float64")
    for i in range(1, len(ends)):
        lo, hi = max(ends[i - 1], t0), ends[i]
        if hi <= lo:
            continue
        if not (vwaps[i] > 0):
            return float("nan")
        w = (hi - lo).total_seconds()
        total += w
        if closes[i] > vwaps[i]:
            above += w
    return above / total if total > 0 else float("nan")


def context(day: pd.DataFrame, code: str, data_dir: Path | None = None) -> dict:
    """turnover / VWAP slope / time above VWAP at the day's last bar (NaN = unknown). shares None = not listed in the cache."""
    shares = shares_of(code, data_dir)
    acml = _f(day["acml_vol"].iloc[-1]) if day is not None and len(day) else float("nan")
    return {"shares": shares, "turnover": turnover_pct(acml, shares) if shares else float("nan"),
            "vwap_slope": vwap_slope_pct(day), "above_vwap": above_vwap_ratio(day)}


def round_ctx(ctx: dict) -> dict:
    """the context for a trace row (rounded, NaN left out; turnover % as turn_pct - "turnover" is r038's traded value)"""
    out = {}
    for k, dst, nd in (("turnover", "turn_pct", 4), ("vwap_slope", "vwap_slope", 4), ("above_vwap", "above_vwap", 3)):
        v = _f(ctx.get(k))
        if v == v:
            out[dst] = round(v, nd)
    return out


# ---------------------------------------------------------------------------------------------------------------------------
# [2026-12-25] entry quality (VRM E7)
# ---------------------------------------------------------------------------------------------------------------------------
def krx_tick(price: float) -> float:
    """the KRX price step at `price` (2023-01-25 table, KOSPI / KOSDAQ) - as r002 krx_tick_size, kept here without its imports"""
    for lim, step in ((2_000, 1), (5_000, 5), (20_000, 10), (50_000, 50), (200_000, 100), (500_000, 500)):
        if price < lim:
            return float(step)
    return 1_000.0


def upper_wick(high, low, close) -> float:
    """(high - close) / max(high - low, 1 KRX tick) of one bar, NaN = bad bar"""
    h, lo, c = _f(high), _f(low), _f(close)
    if not (h == h and lo == lo and c == c) or c <= 0 or h < lo:
        return float("nan")
    return max(0.0, h - c) / max(h - lo, krx_tick(c))


def entry_quality(bar, quote: dict | None, max_spread_pct: float, max_wick: float, max_quote_age_s: float) -> tuple[str, dict]:
    """(stage, fields) of the signal bar `bar` (a row with high / low / close) and the quote (last_quote): stage "" = passes,
    "no_quote" (no / bad / old quote while the spread cap is on), "wide_spread", "upper_wick" (also a bad bar while the wick cap is on).
    A cap <= 0 is off. fields: spread_pct / upper_wick / quote_age (rounded) for the trace row."""
    eps = 1e-9
    fields: dict = {}
    stage = ""
    if max_spread_pct > 0:
        q = quote or {}
        ask, bid, px, age = _f(q.get("ask")), _f(q.get("bid")), _f(q.get("price")), _f(q.get("age"))
        if age == age:
            fields["quote_age"] = round(age, 1)
        if not (ask == ask and bid == bid and px == px and ask > 0 and bid > 0 and px > 0 and ask >= bid
                and age == age and -5.0 <= age <= max_quote_age_s):
            stage = "no_quote"
        else:
            sp = (ask - bid) / px * 100.0
            fields["spread_pct"] = round(sp, 4)
            if sp > max_spread_pct + eps:
                stage = "wide_spread"
    if max_wick > 0:
        get = bar.get if hasattr(bar, "get") else (lambda k: getattr(bar, k, None))
        w = upper_wick(get("high"), get("low"), get("close"))
        if w == w:
            fields["upper_wick"] = round(w, 3)
        if not stage and not (w == w and w <= max_wick + eps):
            stage = "upper_wick"
    return stage, fields


def last_quote(code: str, now: datetime, cfg=None) -> dict:
    """{ask, bid, price, age} of the newest received print of the symbol as the shared feed read it (call after frames());
    age = now - its receive time in seconds. {} = none. Never raises."""
    try:
        if cfg is None:
            import r001_define_config as cfg   # noqa: N813
        with _FEED_LOCK:
            t = _feed_for(cfg).last_tick(str(code).zfill(6), now)
        if t is None:
            return {}
        recv = t.recv or t.ts
        return {"ask": float(t.ask1 or 0.0), "bid": float(t.bid1 or 0.0), "price": float(t.price or 0.0),
                "age": (now - recv).total_seconds()}
    except Exception:
        return {}


# ---------------------------------------------------------------------------------------------------------------------------
# the shared feed
# ---------------------------------------------------------------------------------------------------------------------------
_FEED: dict = {"feed": None, "key": None}
_FEED_LOCK = threading.RLock()


def _feed_for(cfg):
    from r013_tick_trigger import TickTriggerFeed
    key = (str(cfg.TICK_DATA_DIR), float(getattr(cfg, "TICK_BASIS_FEED_STALE_SECONDS", 120.0)))
    if _FEED["feed"] is None or _FEED["key"] != key:
        _FEED["feed"] = TickTriggerFeed(Path(cfg.TICK_DATA_DIR), (BAR_TICKS,), 5, 20, 60.0, key[1],
                                        prior_day_warmup=True, prior_ticks=PRIOR_TICKS)
        _FEED["key"] = key
    return _FEED["feed"]


def frames(code: str, now: datetime, stale_s: float, cfg=None,
           feed_stale_s: float | None = None) -> tuple[pd.DataFrame | None, pd.DataFrame | None, str]:
    """(day, warm, reason) of the symbol at `now` - reason "" = judge the day's last bar; otherwise no buy. Never raises.
    feed_stale_s ([2026-12-23] r022 Edge 60t after-market): the feed's idle limit for this read (None = the feed's own)."""
    try:
        if cfg is None:
            import r001_define_config as cfg   # noqa: N813
        with _FEED_LOCK:
            bars, why = _feed_for(cfg).tick_bars(str(code).zfill(6), now, BAR_TICKS, stale_s=feed_stale_s)
        if why:
            return None, None, f"no_tick:{why}"
        day, warm = split_bars(bars, now)
        problem = frame_problem(day, now, stale_s)
        return day, warm, problem
    except Exception as exc:
        return None, None, f"no_tick:error_{type(exc).__name__}"


def last_bar_time(code: str, now: datetime, cfg=None, known: bool = False) -> pd.Timestamp | None:
    """the key of the newest completed 60-tick bar of the day at `now`, None = none.
    known False: the newest bar that can be JUDGED at `now` (key <= now - r003 VWAP live judges once per new bar).
    known True ([2026-12-22] Codex 60t re-review P0 / re-review 3 P0): the newest bar completed by every print read so far -
    also those received while the read ran, after `now`; its key may be past `now` - r038 signal_current drops a signal once a
    newer bar is known."""
    try:
        if cfg is None:
            import r001_define_config as cfg   # noqa: N813
        with _FEED_LOCK:
            bars, why = _feed_for(cfg).tick_bars(str(code).zfill(6), now, BAR_TICKS, cut=not known)
        if why:
            return None
        day, _w = split_bars(bars, now)
        if known:
            return day.attrs.get("newest_key")
        return pd.Timestamp(day.index[-1]) if len(day) else None
    except Exception:
        return None


def reset_feed() -> None:
    """tests: drop the shared feed"""
    with _FEED_LOCK:
        _FEED.update(feed=None, key=None)
