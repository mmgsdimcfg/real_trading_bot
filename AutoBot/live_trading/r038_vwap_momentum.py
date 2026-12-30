# -*- coding: utf-8 -*-
"""VWAP recovery momentum (VWAP 회복 모멘텀, user request 2026-12-20): a 1-minute buy signal of its own, paper or live (VRM_MODE).

A fourth trading method beside the rule trade, the Edge AI trade and the VWAP trade. Their behaviour is not changed: this module
has its own switch (r001 VRM_ENABLED, default False), its own paper book (vrm_paper_<date>.jsonl, r022 record layout) and its own
timeline trace (strategy_eval_vrm_<date>.jsonl, r030). Real orders: VRM_MODE "live" (below, 2026-12-20) - off by default.

Indicators (the timeline chart's values, AutoBotHtsH shared/indicators.ts computeIndicators):
  1-minute regular-session bars of the day (end labels here; the chart labels a bar by its START minute = end - 1 min),
  warmed up with the previous trading day's last PRIOR_DAY_WARMUP_MINUTES bars (r012, as r003 / the chart's warmBot)
  - RSI(14) Wilder + signal (simple 6), MACD(5,12,4) + histogram, ADX(7) / DI+ / DI-, Bollinger(20, 2): r011.fast_indicators
    (= r002.calculate_indicators) over warm-up + day
  - MA 5 / 20 / 60: simple moving averages with a FULL window (the chart's MA lines; NaN until the window is full)
  - Ichimoku leading spans A / B AS DRAWN ON THAT BAR: span A = (tenkan 9 + kijun 26) / 2 of the bar 26 bars earlier, span B =
    the 52-bar midpoint of the bar 26 bars earlier (the chart's senkouA[i] / senkouB[i]; never the value plotted 26 bars ahead)
  - VWAP: sum(close x volume) / sum(volume) of the day's bars only (needs the bars from the open)
  The 180 warm-up bars are enough for every one of them (MA60 needs 60, span B needs 77); the chart's longer MA warm-up gives the
  same numbers.

Required conditions on a COMPLETED bar (all of them):
  VWAP gap   VRM_VWAP_GAP_MIN <= (close / VWAP - 1) x 100 <= VRM_VWAP_GAP_MAX
  MA         close > MA5, close > MA20, close > MA60
  cloud      close > max(span A, span B)
  RSI        VRM_RSI_MIN <= RSI <= VRM_RSI_MAX and RSI > RSI signal
  MACD       MACD > 0 and histogram > 0
A value that is missing / NaN is a failure (stage no_data). Recorded only (not used to buy): DI+ > DI-, MA5 > MA20, ADX, Bollinger
%B and width, volume against the previous 20 bars' average, the day's cumulative traded value.

Signal: the bar passes and the bar before it did not (a transition) - once. The paper buy follows at once on the live price (the
first moment of the next bar) after the VWAP gap is checked again with that price; outside the gap = no buy (stage gap_recheck).
Window VRM_START ~ VRM_END (bar end label and clock, regular session only). No buy while this book holds the symbol, while r003 says
the bot holds it or has a buy order on it (blocker), within VRM_COOLDOWN_MIN minutes of this book's last exit of it, or after
VRM_MAX_BUYS_PER_SYMBOL buys of it today; no buy on a stale bar (VRM_BAR_STALE_SECONDS).
Quantity, stop loss and exits: the VWAP trade's settings (order_limits_for("vwap", paper), the r024 adaptive exit engine for "vwap"
when EXIT_ENGINE_MODE = live and the VWAP sell mode is "all", else VWAP_TRADE_TP_PCT / VWAP_TRADE_SL_PCT / VWAP_TRADE_HORIZON_MIN).
stop_loss_ready(): no stop loss in those settings -> the method cannot be switched on (r016 set refuses, make_runner refuses).

Real orders (user 2026-12-20 "실전매매 항목도 추가", decision: share the VWAP trade's live limits): VRM_MODE "live" + r003 able to
place VWAP live orders (normal mode, VWAP sell mode all, VWAP_LIVE_* limits > 0, not dry-run, fills ledger) -> the runner judges the
same way, but at the order moment it hands the signal to r003 (live_signals) instead of a paper buy. r003 (_vrm_live_try_buy) places
it as a VWAP live order (r023 book "vwap", buy_detail "VWAP_LIVE VRM_..."): the VWAP live limits, the shared safety conditions of
r005 VRM_BUY_CONDITIONS and the VWAP live exits. One of paper / live: in live mode no paper buy; a refused live mode = no new buys.
The re-entry wait also counts the bot's sell orders of the symbol today (live_exit_source). (Codex live review 1) A real buy is
reserved in vrm_signals_<date>.jsonl BEFORE the order (live_pending, counts toward VRM_MAX_BUYS_PER_SYMBOL; a definite refusal
writes live_released) - an unknown broker answer keeps it; a record that cannot be written stops the live buys (fail-closed). A
signal belongs to the turn that made it: the next on_symbol of the symbol drops it (live_missed); the order carries its deadline
(the next bar's end, VRM_BAR_STALE_SECONDS, VRM_END) to r003 place_buy_order, checked right before the broker call.

60-tick basis (user decision 2026-12-22, r001 VRM_BAR_BASIS "60t", r041): the same required conditions on the day's completed
60-tick bars (g011 tick files, index = the moment the bar was known complete, prior-day 60-tick bars as the warm-up, VWAP = the
exchange's), the transition against the 60-tick bar before, then VWAP slope over 30 minutes > VRM_VWAP_SLOPE_MIN_PCT, time above
the VWAP in the last 30 minutes >= VRM_ABOVE_VWAP_MIN and cumulative turnover >= VRM_TURNOVER_MIN_PCT. Only the newest completed
bar is judged (a newer bar ends the old signal). No tick file / stale feed / an invalid bar / no listed shares = no buy.
[2026-12-25] entry quality "E7" (60-tick basis only, r041 entry_quality): the newest received print's quote spread
(ask1 - bid1) / price x 100 <= VRM_MAX_SPREAD_PCT and the signal bar's upper wick (high - close) / max(high - low, 1 tick)
<= VRM_MAX_UPPER_WICK; no quote / a quote older than VRM_BAR_STALE_SECONDS = no buy (stages no_quote / wide_spread / upper_wick).

Update log:
- [2026-12-30] type=fix owner=claude
    summary: (사용자 "검토 끝나면 지적사항 전부 수정해줘", Codex / Antigravity / Copilot 검토 buy-loss-critical-review-20261230) 하락 차단은 당일 봉으로만 판정, stop_loss_ready 는
      손절을 껐을 때 최후 손절선이 있어야 참
    impact: live (r003 재시작 후)
- [2026-12-30] type=fix owner=claude
    summary: (사용자 "VRM 에도 하락 차단") VrmParams.trend_gate (r001 VRM_ENTRY_TREND_GATE): 전환 봉이라도 MA5 하락 / 현재가 < MA5 / MA5 < MA20 이면
      매수 안 함 (stage no_trend, trend_why). 전환 판정은 그대로. 실전 신호에 trend_ma5 (주문가 하한)
    impact: live, paper (r003 재시작 후)
- [2026-12-25] type=feat owner=claude
    summary: (사용자 "VRM E7 실전 반영", 연구 entry-split-stop-60t-20261224: 27일 60틱 재생 뒤 14일(H2) 손익 +52%, 건당 -0.32 -> -0.19%)
      60틱 판정 마지막 단계에 호가 스프레드 <= VRM_MAX_SPREAD_PCT (0.15%) + 신호봉 윗꼬리 <= VRM_MAX_UPPER_WICK (0.35).
      호가 없음 / 오래됨 = 매수 안 함 (no_quote). 단계 wide_spread / upper_wick, 기록 spread_pct / upper_wick / quote_age.
    impact: live (r003 재시작 후 VRM 60틱 신규 매수 판정) - 1분봉 기준 무변경
    compatibility: backward-compatible (롤백: VRM_MAX_SPREAD_PCT 0 / VRM_MAX_UPPER_WICK 0)
- [2026-12-22] type=feat owner=claude
    summary: (사용자 결정, 그림자 장부 없이 바로 실전) VRM_BAR_BASIS "60t" - 60틱 완성봉 판정 (_on_symbol / _check_entry_tick) +
      VWAP 기울기 / VWAP 위 체류 / 회전율 단계 (vwap_falling / below_vwap_time / low_turnover / no_shares / no_tick ...).
      신호 봉 뒤 처리 (_signal_bar) 는 1분봉과 같은 코드 (_check_entry 에서 옮김, 동작 무변경).
    impact: live (r003 재시작 후 VRM 신규 매수 판정) - "1m" 이면 종전
    compatibility: breaking (판정 봉 변경, 롤백 VRM_BAR_BASIS "1m")
- [2026-12-20] type=feat owner=claude
    summary: (사용자 "실전매매 항목도 추가", 결정: VWAP 실전 한도 공유) VRM_MODE live - 주문 시점 신호를 r003 에 넘김
      (live_signals / take_live_signal / live_result), 실전 모드는 가상 매수 없음, 재진입 대기에 봇 매도 주문 시각 포함
    impact: VRM_ENABLED False / VRM_MODE paper 기본값이면 무변경
    compatibility: backward-compatible
- [2026-12-20] type=feat owner=claude
    summary: 새 매매 방식 "VWAP 회복 모멘텀" (사용자 요청 2026-12-20, 결정: 새 독립 방식 / 감시목록 전체 / VWAP 매매의 수량·청산 /
      가상만). 지표(앱 타임라인과 같은 값), 필수 조건 5묶음, 완성봉 전환 1회 신호, 주문 직전 VWAP 이격 재확인, 09:05~14:30,
      보유·주문 중·재진입 30분·하루 2회 제한, 판정마다 조건별 통과 / 실패 + 값을 strategy_eval_vrm 트레이스에 기록
    impact: paper only, 기본 꺼짐 (VRM_ENABLED False) - 켜지 않으면 r003 동작 무변경
    compatibility: backward-compatible (새 파일 / 새 키)
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, time as dt_time, timedelta
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import pandas as pd

TAG = "[VRM PAPER   ]"
LIVE_TAG = "[VRM LIVE    ]"     # (Codex VRM live review 13) live handoffs / real order outcomes: the app reads them as live
FILE_PREFIX = "vrm_paper"
TRACE_STRATEGY = "vrm"
MODEL_ID = "vrm_v1"
REGULAR_FIRST_BAR_BY = dt_time(9, 2)     # the day's bars must start here (end label) or earlier: the VWAP needs the open
REGULAR_OPEN_BAR = dt_time(9, 1)         # the 09:00~09:01 bar (end label): a day that starts later is filled from the sources first
NEXT_BAR_S = 60.0                        # the order belongs to the bar after the signal bar: [bar_end, bar_end + 60 s)
# [2026-12-20] (Codex live review 4) every outcome _use_signal / live_reserve / live_result writes to vrm_signals_<date>.jsonl -
# anything else read back is a damaged record (restore_problem)
def _valid_code(code) -> bool:
    """(Codex VRM live review 35) a symbol code in the VRM records: 6 ASCII letters / digits (KRX codes like 0008Z0 exist) - one
    rule for the signal file and the trade history"""
    return isinstance(code, str) and len(code) == 6 and code.isascii() and code.isalnum()


# (Codex VRM live review 36) every event r022's paper book writes (vrm_paper_<date>.jsonl); a missing / other event is a damaged
# record (a torn ENTRY must not vanish from the day's buy count) - a new event type written there must be added here
_HISTORY_EVENTS = frozenset({"ENTRY", "EXIT", "CARRY", "CARRIED", "CANDIDATE", "LIMIT", "LIMIT_DROPPED", "LIMIT_EXPIRED", "PARTIAL",
                             "TRAIL_PEAK", "TRAIL_START", "VWAP_OBV_CHECK"})
# what r022 writes as an EXIT "ts" (isoformat, seconds; an aware time only as KST)
_TS_ISO = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\+09:00)?")
_BAR_ISO = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")   # (Codex live review 9) what _append_signal writes as "bar"
_SIGNAL_OUTCOMES = frozenset({"late", "held_elsewhere", "cooldown", "max_buys", "gap_recheck", "live", "order",
                              "live_pending", "live_released", "live_ordered", "live_unknown"})

# chart parameters (AutoBotHtsH shared/indicators.ts BOT_PARAMS / MA_PERIODS) - not trading settings
MA_PERIODS = (5, 20, 60)
ICHI_TENKAN, ICHI_KIJUN, ICHI_SENKOU_B, ICHI_SHIFT = 9, 26, 52, 26
VOL_RATIO_BARS = 20

# required conditions in the order they are judged: key -> the name the timeline shows
REQUIRED: tuple[tuple[str, str], ...] = (
    ("gap_min", "VWAP 이격 하한"),
    ("gap_max", "VWAP 이격 상한"),
    ("ma5", "종가 > MA5"),
    ("ma20", "종가 > MA20"),
    ("ma60", "종가 > MA60"),
    ("cloud", "종가 > 구름"),
    ("rsi_min", "RSI 하한"),
    ("rsi_max", "RSI 상한"),
    ("rsi_sig", "RSI > 시그널"),
    ("macd", "MACD > 0"),
    ("hist", "히스토그램 > 0"),
)
REQUIRED_KO = dict(REQUIRED)
# the values each condition needs (a missing one = no_data)
NEEDS = ("close", "vwap", "ma5", "ma20", "ma60", "span_a", "span_b", "rsi", "rsi_sig", "macd", "hist")


def _hhmm(v, default: dt_time) -> dt_time:
    """'0905' / '09:05' / time -> time (bad -> default)"""
    if isinstance(v, dt_time):
        return v
    s = str(v or "").strip().replace(":", "")
    if len(s) == 4 and s.isdigit():
        h, m = int(s[:2]), int(s[2:])
        if 0 <= h < 24 and 0 <= m < 60:
            return dt_time(h, m)
    return default


@dataclass(frozen=True)
class VrmParams:
    vwap_gap_min: float = -0.15
    vwap_gap_max: float = 1.50
    rsi_min: float = 55.0
    rsi_max: float = 75.0
    start: dt_time = dt_time(9, 5)
    end: dt_time = dt_time(14, 30)
    cooldown_min: float = 30.0
    max_buys_per_symbol: int = 2
    bar_stale_s: float = 90.0
    # [2026-12-22] (user) the bars the entry is judged on: "1m" (the earlier behaviour) | "60t" (r041: completed 60-tick bars, exchange
    # VWAP, + VWAP slope / time above VWAP / turnover). The dataclass default stays "1m" (tests, replays); r001 VRM_BAR_BASIS = "60t"
    bar_basis: str = "1m"
    slope_min: float = 0.0          # VWAP slope over 30 minutes (%) must be above this
    above_min: float = 0.8          # share of the last 30 minutes above the VWAP (0..1)
    turnover_min: float = 0.25      # cumulative turnover (% of listed shares)
    # [2026-12-25] (user, VRM E7) 60-tick basis only; 0 = off. The dataclass defaults stay off (tests, replays); r001 0.15 / 0.35
    spread_max: float = 0.0         # quote spread (ask1 - bid1) / price x 100 at the judgement must be <= this
    # [2026-12-30] (user) no buy unless MA5 is rising, the price is at / over it and MA5 >= MA20 (r029 falling_why); r001 True
    trend_gate: bool = False
    wick_max: float = 0.0           # the signal bar's upper wick (high - close) / max(high - low, 1 tick) must be <= this

    @classmethod
    def from_config(cls, cfg) -> "VrmParams":
        d = cls()
        def g(k, dv):
            try:
                v = float(getattr(cfg, k, dv))
            except (TypeError, ValueError):
                return float(dv)
            return v if math.isfinite(v) else float(dv)
        import r041_tick_basis as r041
        return cls(vwap_gap_min=g("VRM_VWAP_GAP_MIN", d.vwap_gap_min), vwap_gap_max=g("VRM_VWAP_GAP_MAX", d.vwap_gap_max),
                   rsi_min=g("VRM_RSI_MIN", d.rsi_min), rsi_max=g("VRM_RSI_MAX", d.rsi_max),
                   start=_hhmm(getattr(cfg, "VRM_START", None), d.start), end=_hhmm(getattr(cfg, "VRM_END", None), d.end),
                   cooldown_min=max(0.0, g("VRM_COOLDOWN_MIN", d.cooldown_min)),
                   max_buys_per_symbol=max(0, int(g("VRM_MAX_BUYS_PER_SYMBOL", d.max_buys_per_symbol))),
                   bar_stale_s=max(1.0, g("VRM_BAR_STALE_SECONDS", d.bar_stale_s)),
                   bar_basis=r041.basis_of(cfg, "VRM_BAR_BASIS"),
                   slope_min=g("VRM_VWAP_SLOPE_MIN_PCT", d.slope_min),
                   above_min=min(1.0, max(0.0, g("VRM_ABOVE_VWAP_MIN", d.above_min))),
                   turnover_min=max(0.0, g("VRM_TURNOVER_MIN_PCT", d.turnover_min)),
                   spread_max=max(0.0, g("VRM_MAX_SPREAD_PCT", d.spread_max)),
                   wick_max=max(0.0, g("VRM_MAX_UPPER_WICK", d.wick_max)),
                   trend_gate=getattr(cfg, "VRM_ENTRY_TREND_GATE", True) is not False)


# ---------------------------------------------------------------------------------------------------------------------------
# indicators
# ---------------------------------------------------------------------------------------------------------------------------
def _sma_full(x: np.ndarray, n: int) -> np.ndarray:
    """simple moving average with a full window (NaN before; a NaN inside the window -> NaN), the chart's sma()"""
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        c = np.cumsum(np.r_[0.0, x])
        out[n - 1:] = (c[n:] - c[:-n]) / n
    return out


def _mid_full(h: np.ndarray, l: np.ndarray, n: int) -> np.ndarray:
    """(highest high + lowest low) / 2 over a full window of n bars (NaN before)"""
    out = np.full(len(h), np.nan)
    if len(h) >= n:
        hv = np.lib.stride_tricks.sliding_window_view(h, n).max(axis=1)
        lv = np.lib.stride_tricks.sliding_window_view(l, n).min(axis=1)
        out[n - 1:] = (hv + lv) / 2.0
    return out


def _shift_fwd(x: np.ndarray, k: int) -> np.ndarray:
    """value of k bars earlier (NaN for the first k)"""
    out = np.full(len(x), np.nan)
    if len(x) > k:
        out[k:] = x[:-k]
    return out


def chart_frame(day: pd.DataFrame, warm: pd.DataFrame | None = None, vwap=None) -> pd.DataFrame:
    """The day's bars with the indicator columns the conditions use (index = the day's end labels).

    day  : the day's regular-session 1-minute OHLCV bars (end labels), from the open
    warm : the previous trading day's last bars (r012 load_prior_day_warmup), or None
    vwap : [2026-12-22] the VWAP of each day bar from elsewhere (60-tick basis: the exchange VWAP at the bar's end), or None = the
           day's bars' close x volume
    Columns: close vwap ma5 ma20 ma60 span_a span_b rsi rsi_sig macd hist adx di_p di_m bb_pctb bb_width vol_ratio turnover"""
    import r011_edge_ai as r011
    cols = ["open", "high", "low", "close", "volume"]
    d = day[cols].astype("float64")
    w = None
    if warm is not None and len(warm):
        w = warm.loc[warm.index < d.index[0], cols].astype("float64") if len(d) else None
    full = pd.concat([w, d]) if w is not None and len(w) else d
    nw = len(full) - len(d)
    ind = r011.fast_indicators(full)
    c = full["close"].to_numpy()
    h = full["high"].to_numpy()
    lo = full["low"].to_numpy()
    v = full["volume"].to_numpy()
    out = pd.DataFrame(index=d.index)
    out["close"] = d["close"].to_numpy()
    dv = d["volume"].to_numpy()
    cum_v = np.cumsum(dv)
    cum_pv = np.cumsum(d["close"].to_numpy() * dv)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["vwap"] = np.where(cum_v > 0, cum_pv / np.where(cum_v > 0, cum_v, 1.0), np.nan)
    if vwap is not None:
        ext = np.asarray(vwap, dtype="float64")
        out["vwap"] = np.where(ext > 0, ext, np.nan)       # 0 = the print carried no VWAP: no_data
    for n in MA_PERIODS:
        out[f"ma{n}"] = _sma_full(c, n)[nw:]
    tenkan = _mid_full(h, lo, ICHI_TENKAN)
    kijun = _mid_full(h, lo, ICHI_KIJUN)
    out["span_a"] = _shift_fwd((tenkan + kijun) / 2.0, ICHI_SHIFT)[nw:]
    out["span_b"] = _shift_fwd(_mid_full(h, lo, ICHI_SENKOU_B), ICHI_SHIFT)[nw:]
    for src, dst in (("RSI", "rsi"), ("RSI_SIGNAL", "rsi_sig"), ("MACD", "macd"), ("MACD_HIST", "hist"), ("ADX", "adx"),
                     ("DI_PLUS", "di_p"), ("DI_MINUS", "di_m")):
        out[dst] = np.asarray(ind[src], dtype="float64")[nw:]
    up = np.asarray(ind["BB_UPPER"], dtype="float64")[nw:]
    lw = np.asarray(ind["BB_LOWER"], dtype="float64")[nw:]
    mid = np.asarray(ind["BB_MIDDLE"], dtype="float64")[nw:]
    with np.errstate(invalid="ignore", divide="ignore"):
        out["bb_pctb"] = np.where(up - lw > 0, (out["close"].to_numpy() - lw) / (up - lw), np.nan)
        out["bb_width"] = np.where(mid > 0, (up - lw) / mid * 100.0, np.nan)
        prev20 = pd.Series(v).shift(1).rolling(VOL_RATIO_BARS, min_periods=VOL_RATIO_BARS).mean().to_numpy()[nw:]
        out["vol_ratio"] = np.where(prev20 > 0, dv / np.where(prev20 > 0, prev20, 1.0), np.nan)
    out["turnover"] = cum_pv
    return out


# ---------------------------------------------------------------------------------------------------------------------------
# conditions
# ---------------------------------------------------------------------------------------------------------------------------
def _f(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v if math.isfinite(v) else float("nan")


def vwap_gap_pct(price: float, vwap: float) -> float:
    p, v = _f(price), _f(vwap)
    return (p / v - 1.0) * 100.0 if v == v and v > 0 and p == p else float("nan")


def check_required(row: Mapping, p: VrmParams = VrmParams()) -> tuple[bool, list[str], dict]:
    """(all passed?, failed keys in judging order, values). A missing / NaN value -> ['no_data:<name>', ...] (no condition judged)."""
    val = {k: _f(row.get(k)) for k in NEEDS}
    missing = [k for k in NEEDS if not (val[k] == val[k])]
    gap = vwap_gap_pct(val["close"], val["vwap"])
    val["gap"] = gap
    if missing or not (gap == gap):
        return False, [f"no_data:{k}" for k in (missing or ["vwap"])], val
    c = val["close"]
    eps = 1e-9
    ok = {
        "gap_min": gap >= p.vwap_gap_min - eps,
        "gap_max": gap <= p.vwap_gap_max + eps,
        "ma5": c > val["ma5"],
        "ma20": c > val["ma20"],
        "ma60": c > val["ma60"],
        "cloud": c > max(val["span_a"], val["span_b"]),
        "rsi_min": val["rsi"] >= p.rsi_min - eps,
        "rsi_max": val["rsi"] <= p.rsi_max + eps,
        "rsi_sig": val["rsi"] > val["rsi_sig"],
        "macd": val["macd"] > 0,
        "hist": val["hist"] > 0,
    }
    failed = [k for k, _ in REQUIRED if not ok[k]]
    return not failed, failed, val


def failed_ko(failed: list[str]) -> list[str]:
    """the timeline names of failed keys (no_data:<x> -> '지표 없음(<x>)')"""
    return [f"지표 없음({k.split(':', 1)[1]})" if k.startswith("no_data:") else REQUIRED_KO.get(k, k) for k in failed]


@dataclass
class BarVerdict:
    ok: bool                       # this bar passes every required condition
    failed: list[str]
    values: dict
    prev_ok: bool | None           # the bar before (None = no bar before / no data there)
    transition: bool               # ok and the bar before was judged and failed
    extra: dict = field(default_factory=dict)


LOG_ONLY = ("adx", "di_p", "di_m", "bb_pctb", "bb_width", "vol_ratio", "turnover")


def judge(frame: pd.DataFrame, p: VrmParams = VrmParams(), i: int = -1, consecutive: bool = False) -> BarVerdict:
    """the verdict of bar i of chart_frame() (transition against bar i-1). consecutive [2026-12-22]: the rows are consecutive bars
    whatever their times (60-tick bars - the caller dropped the day's frame when a bar is invalid), else 1 minute apart"""
    n = len(frame)
    i = i if i >= 0 else n + i
    row = frame.iloc[i]
    ok, failed, vals = check_required(row, p)
    prev_ok = None
    # (Codex round 2) the bar before must be the minute right before this one: a missing minute (no row) = not judged
    if i >= 1 and (consecutive or pd.Timestamp(frame.index[i]) - pd.Timestamp(frame.index[i - 1]) == pd.Timedelta(minutes=1)):
        pok, pfailed, _ = check_required(frame.iloc[i - 1], p)
        prev_ok = None if (not pok and any(k.startswith("no_data:") for k in pfailed)) else pok
    extra = {k: _f(row.get(k)) for k in LOG_ONLY}
    di_p, di_m = extra["di_p"], extra["di_m"]
    extra["di_up"] = bool(di_p > di_m) if di_p == di_p and di_m == di_m else None
    ma5, ma20 = vals.get("ma5"), vals.get("ma20")
    extra["ma5_over_20"] = bool(ma5 > ma20) if ma5 == ma5 and ma20 == ma20 else None
    # a transition needs a bar before that was judged and failed: no bar before / no data there -> no signal
    return BarVerdict(ok=ok, failed=failed, values=vals, prev_ok=prev_ok, transition=bool(ok and prev_ok is False), extra=extra)


def trace_fields(v: BarVerdict) -> dict:
    """what the timeline trace keeps of one verdict: each value, the failed condition names, the record-only values"""
    out: dict = {"failed": ",".join(v.failed) if v.failed else "", "failed_ko": ", ".join(failed_ko(v.failed)),
                 "cond_ok": bool(v.ok)}       # (Codex round 2) kept by r030 also when nothing failed (it drops empty strings)
    for k in ("close", "vwap", "gap", "ma5", "ma20", "ma60", "span_a", "span_b", "rsi", "rsi_sig", "macd", "hist"):
        x = v.values.get(k)
        if isinstance(x, float) and x == x:
            out[k] = round(x, 4)
    for k, x in v.extra.items():
        if isinstance(x, bool):
            out[k] = x
        elif isinstance(x, float) and x == x:
            out[k] = round(x, 4) if k != "turnover" else round(x)
    out["prev_ok"] = v.prev_ok
    return out


# ---------------------------------------------------------------------------------------------------------------------------
# stop loss check (the method cannot be switched on without one)
# ---------------------------------------------------------------------------------------------------------------------------
def stop_loss_ready(cfg) -> tuple[bool, str]:
    """(ok, why) - the VWAP trade's sell settings the method uses have a stop loss: VWAP sell mode not "off", and either the r024
    adaptive engine judges the sells (EXIT_ENGINE_MODE live + VWAP sell mode all: its stop is always > 0) or VWAP_TRADE_SL_PCT > 0"""
    try:
        import r001_define_config as _r001
        sell_mode = _r001.sell_mode_for("vwap", cfg) if hasattr(_r001, "sell_mode_for") else "all"
        if sell_mode == "off":
            return False, "VWAP 매도 꺼짐 (VWAP_AUTO_SELL_MODE off) - 손절 없음"
        # [2026-12-30] (user) the user's own switch, not a missing value: VRM may run without a loss stop then (the app warns)
        if hasattr(_r001, "stop_loss_on") and not _r001.stop_loss_on("vwap", cfg):
            last = _r001.last_stop_loss_pct(cfg)      # (review) only with the last line left
            if last > 0:
                return True, f"손절 꺼짐 (사용자 설정 VWAP_STOP_LOSS_ON) - 최후 손절선 {last:g}%"
            return False, "손절 꺼짐 + 최후 손절선 없음 (LAST_STOP_LOSS_PCT 0)"
        exit_mode = str(getattr(cfg, "EXIT_ENGINE_MODE", "live")).strip().lower()
        if exit_mode == "live" and sell_mode == "all":
            from r024_adaptive_exit import adaptive_exit_config_for
            ec = adaptive_exit_config_for("vwap", cfg)
            if ec.sl_on and float(getattr(ec, "sl_min_pct", 0) or 0) > 0:
                return True, f"r024 engine stop {float(ec.sl_min_pct):g}~{float(ec.sl_max_pct):g}%"
            return False, "r024 엔진 손절 0"
        sl = _f(getattr(cfg, "VWAP_TRADE_SL_PCT", 0))
        if sl == sl and sl > 0:
            return True, f"VWAP_TRADE_SL_PCT {sl:g}%"
        return False, "VWAP_TRADE_SL_PCT 없음 / 0"
    except Exception as exc:
        return False, f"손절 확인 실패 ({type(exc).__name__}: {exc})"


# ---------------------------------------------------------------------------------------------------------------------------
# paper runner
# ---------------------------------------------------------------------------------------------------------------------------
import r022_edge_only as r022   # noqa: E402  (after the pure part: the tests of the conditions need no r022)


class _NoModel:
    meta = {"model_id": MODEL_ID}
    error = ""

    def maybe_reload(self) -> None:
        return None


class VrmPaperRunner(r022.EdgeOnlyRunner):
    """r022's paper book (store, exits, session close, status file, restore, trace) with the VWAP recovery momentum signal"""
    FILE_PREFIX = FILE_PREFIX
    TRACE_STRATEGY = TRACE_STRATEGY
    # (code, now) -> the previous day's 1-minute warm-up bars (r003 _load_prior_day_warmup()[0]); None = no warm-up
    warmup_source: Callable[[str, datetime], pd.DataFrame | None] | None = None
    # (code) -> why the bot may not buy the symbol now (r003: real holding / open order), None = free. A failure = blocked
    blocker: Callable[[str], str | None] | None = None
    # () -> the wall clock at the order moment (r003: datetime.now). None = the poll's `now` (tests, replays). (Codex round 2)
    clock: Callable[[], datetime] | None = None
    # [2026-12-20] live mode: the signal goes to r003 (take_live_signal) instead of a paper buy
    live: bool = False
    # (code) -> the last time the bot sold the symbol today (r003: its sell orders), None = none. Live mode re-entry wait
    live_exit_source: Callable[[str], pd.Timestamp | None] | None = None

    def __init__(self, out_dir: Path, data_root: Path, date_str: str, log: Callable[[str], None], params: VrmParams,
                 max_positions: int = 3, max_entries: int = 20, tp_pct: float = 5.0, sl_pct: float = 2.5,
                 horizon_min: float = 360, exclude_funds: bool = True, close_only: bool = False,
                 order_krw: float = 0.0, daily_loss_krw: float = 0.0, adaptive_cfg=None, sell_mode: str = "all",
                 live: bool = False):
        self.params = params
        self.live = bool(live)        # (Codex VRM live review 17) known before _restore: its lines carry the live tag
        self.entry_end = params.end
        # set before the base __init__ (its _restore() fills them from the day's file)
        self.buys_today: dict[str, int] = {}
        self.last_exit: dict[str, pd.Timestamp] = {}
        self._warm: dict[str, pd.DataFrame | None] = {}
        # (Codex round 1) signal bars already used (bought, blocked or cancelled): kept in a file so a restart never uses one again
        self.signal_used: dict[str, pd.Timestamp] = {}
        self._fill_tried: dict[str, pd.Timestamp] = {}
        self._fill_pending: dict[str, bool] = {}     # (Codex round 3) a source has not answered: the bar is not judged yet
        self._fill_errors: set[str] = set()
        self._pending_traced: dict[str, str] = {}             # the bar (HH:MM) whose wait is already in the trace
        self.live_signals: dict[str, dict] = {}               # [2026-12-20] live mode: code -> the signal r003 has not taken yet
        self.record_broken = ""                               # (Codex live review 1) a signal / reservation write failed: no live buys
        self.restore_problem = ""                             # (Codex live review 2) the day's signal file could not be read whole
        self._need_newline = False                            # (Codex live review 5) the file's last line is torn: next append on a new line
        self._signal_size: int | None = None                  # (Codex live review 9) the file's length after this runner's last read / write
        self.signal_path = Path(out_dir) / f"vrm_signals_{date_str}.jsonl"
        # (Codex VRM live review 16) a live record failure stops the live buys for the whole day, also across a restart: this file
        # (separate from the signal file, which may still read back whole) is checked when the runner starts
        self.halt_path = Path(out_dir) / f"vrm_live_halt_{date_str}.json"
        self._halt_unsaved = ""        # (Codex VRM live review 18) a halt whose file could not be written yet: no append until it is
        self.vrm_exits = {"tp": max(0.0, _f(tp_pct) if _f(tp_pct) == _f(tp_pct) else 0.0),
                          "sl": max(0.0, _f(sl_pct) if _f(sl_pct) == _f(sl_pct) else 0.0),
                          "horizon": max(0.0, _f(horizon_min) if _f(horizon_min) == _f(horizon_min) else 0.0)}
        super().__init__(Path(out_dir), Path(data_root), Path(out_dir), date_str, lambda m: log(str(m).replace(r022.TAG, TAG)), None,
                         max_positions=max_positions, max_entries=max_entries, model=_NoModel(), exclude_funds=exclude_funds,
                         # (user 2026-12-20) re-entry: VRM_COOLDOWN_MIN after any exit + VRM_MAX_BUYS_PER_SYMBOL, not the SL day block
                         no_reentry_after_sl=False, log_only=False, nxt=False, close_only=close_only,
                         order_krw=order_krw, daily_loss_krw=daily_loss_krw, adaptive_cfg=adaptive_cfg,
                         extra_exits=self.vrm_exits, sell_mode=sell_mode)

    def _label(self) -> dict:
        lab = self._model_label()
        return {k: (self.vrm_exits[k] if self.vrm_exits.get(k, 0) > 0 else v) for k, v in lab.items()}

    def _threshold(self, **_kw):
        return None

    def _emit(self, rec: dict) -> bool:
        """one trade-history record, synced (_append_synced); (Codex VRM live review 40) a file whose last line has no newline gets one first - a new
        record never joins the line before it. False when it could not be written. (Codex VRM live review 41) a halt not on disk
        yet is written first, or nothing is appended: an append must never repair the damage a halt was not saved for.
        (Codex VRM live review 42) a failed append (possibly half written) in any mode: no live buys from now on (record_broken)
        and none after a restart today (the halt file, saved before any later append) - paper goes on"""
        try:
            if self._halt_unsaved and not self._persist_halt(self._halt_unsaved):
                self.record_broken = self.record_broken or self._halt_unsaved
                self._safe_log(f"{self.tag} trade record not appended: the live halt file is not written yet")
                return False
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            self._append_synced(self.out_path, json.dumps(rec, ensure_ascii=False, default=str))
            return True
        except Exception as exc:
            why = f"거래 기록 쓰기 실패 ({type(exc).__name__})"
            self._safe_log(f"{self.tag} trade record write failed ({type(exc).__name__}: {exc}) - live buys stop today")
            try:
                self._halt_live(why)
            except Exception:
                self.record_broken = self.record_broken or why
            return False

    @staticmethod
    def _append_synced(path: Path, line: str) -> None:
        """(Codex VRM live review 43) one trade-history line, flushed and synced before it counts (a power loss must not drop an
        ENTRY that the day's buy count / VRM_MAX_BUYS_PER_SYMBOL rests on): a newline first when the last line has none; a new
        file's directory entry synced too (POSIX; NTFS: the handle's fsync covers it). Raises on any failure."""
        path = Path(path)
        try:
            with path.open("rb") as fh:
                fh.seek(0, 2)
                created = False
                lead = b""
                if fh.tell() > 0:
                    fh.seek(-1, 2)
                    lead = b"" if fh.read(1) == b"\n" else b"\n"
        except FileNotFoundError:
            created, lead = True, b""
        with path.open("ab") as fh:
            fh.write(lead + line.encode("utf-8") + b"\n")
            fh.flush()
            os.fsync(fh.fileno())
        if created and os.name != "nt":
            dfd = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)

    def _restore(self) -> None:
        super()._restore()
        # (Codex VRM live review 40) the inherited restore emptied the day (a record it could not use): live buys stay off today
        if getattr(self, "restore_failed", ""):
            self.restore_problem = self.restore_problem or f"거래 기록 복구 실패 ({self.restore_failed})"
        self._restore_signals()
        self._restore_halt()
        # (Codex VRM live review 17) damage found in the signal file (a torn last line, an unreadable line, a mismatch) stops live
        # buys for the whole day: the halt file keeps it after a later append repairs the file and the bot restarts again. Any mode:
        # a paper run's append can repair what an earlier live run left (the halt file only stops live buys)
        # (Codex VRM live review 33) the day's buy counts / last exits (VRM_MAX_BUYS_PER_SYMBOL, the re-entry wait) from the trade
        # history - also a paper run's, which a later live start of the same day counts on: a history that cannot be read whole
        # (read error, an unreadable line, a bad exit time) is a restore problem too - live buys stay off today (halt file), paper
        # goes on with what was read
        self._restore_counters()
        if self.restore_problem:
            self._persist_halt(self.restore_problem)

    def _restore_counters(self) -> None:
        """(Codex VRM live review 33/34) every line read strictly (UTF-8, a JSON object); an ENTRY / EXIT needs a 6-character code,
        an EXIT a time that parses - anything else is a damaged record: restore_problem (live off today), the good lines count"""
        # (Codex VRM live review 35) only a missing file is an empty history: a directory / unreadable path there is a failure
        try:
            data = self.out_path.read_bytes()
        except FileNotFoundError:
            return
        except Exception as exc:
            self.restore_problem = self.restore_problem or f"거래 기록 읽기 실패 ({type(exc).__name__})"
            self._safe_log(f"{self.tag} restore of the re-entry counters failed ({type(exc).__name__}: {exc})")
            return
        # (Codex VRM live review 40) a last line without its newline is an unfinished write: live off today (the next append
        # starts a new line - _emit)
        if data and not data.endswith(b"\n"):
            self.restore_problem = self.restore_problem or "거래 기록 마지막 줄 끝 없음 (쓰기 중단)"
            self._safe_log(f"{self.tag} trade history ends without a newline: {data[-60:]!r}")
        for raw in data.split(b"\n"):
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw.decode("utf-8"))
                if not isinstance(rec, dict):
                    raise ValueError("not an object")
                event = rec.get("event")
                if not isinstance(event, str) or event not in _HISTORY_EVENTS:
                    raise ValueError("event")
                if event not in ("ENTRY", "EXIT"):
                    continue
                code = rec.get("code")
                if not _valid_code(code):
                    raise ValueError("code")
                if event == "ENTRY":
                    self.buys_today[code] = self.buys_today.get(code, 0) + 1
                    continue
                # (Codex VRM live review 36) the whole written form (a date alone would restore as midnight) of this trading day
                if not isinstance(rec.get("ts"), str) or not _TS_ISO.fullmatch(rec["ts"]):
                    raise ValueError("exit time form")
                ts = pd.Timestamp(rec["ts"])
                if pd.isna(ts):
                    raise ValueError("exit time")
                if ts.tzinfo is not None:
                    ts = ts.tz_convert("Asia/Seoul").tz_localize(None)
                if ts.strftime("%Y%m%d") != self.date_str:
                    raise ValueError("exit time not today")
                if code not in self.last_exit or ts > self.last_exit[code]:
                    self.last_exit[code] = ts
            except (ValueError, TypeError, AttributeError, OverflowError) as exc:   # UnicodeDecodeError is a ValueError
                self.restore_problem = self.restore_problem or f"거래 기록 줄 읽기 실패 ({type(exc).__name__}): {raw[:60]!r}"
                self._safe_log(f"{self.tag} unreadable trade history line ({type(exc).__name__}): {raw[:80]!r}")

    def _restore_halt(self) -> None:
        """(Codex VRM live review 16) today's live halt (a record failure earlier today): live buys stay off after a restart.
        An unreadable halt file counts as a halt (fail-closed). Paper is not affected."""
        try:
            if not self.halt_path.exists():
                return
            try:
                why = str(json.loads(self.halt_path.read_text(encoding="utf-8")).get("why", ""))[:80]
            except Exception:
                why = "읽기 실패"
        except Exception as exc:
            why = f"확인 실패 ({type(exc).__name__})"
        self.restore_problem = self.restore_problem or f"오늘 실전 신규 매수 멈춤 기록 ({why}) - {self.halt_path.name}"

    def _halt_live(self, why: str) -> None:
        """(Codex VRM live review 16) a live record failure: no live buys in this process (record_broken) and none after a restart
        today (the halt file, written + synced; its own failure is logged - this process stays stopped either way)"""
        self.record_broken = self.record_broken or why
        self._persist_halt(why)

    def _persist_halt(self, why: str) -> bool:
        """the day's halt file (vrm_live_halt_<date>.json): written once, flushed and synced. True = on disk. (Codex VRM live
        review 18) a failure is remembered (_halt_unsaved): _append_signal retries it first and appends nothing while it fails -
        an append must never repair the damage a halt was not saved for"""
        try:
            exists = self.halt_path.exists()
            if exists and not self._halt_unsaved:
                return True
            # (Codex VRM live review 19) a file left by a write / sync that failed is synced again (file + directory) before it counts
            with open(self.halt_path, "a" if exists else "w", encoding="utf-8") as fh:
                if not exists:
                    fh.write(json.dumps({"why": why, "at": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            if os.name != "nt":
                dfd = os.open(str(self.halt_path.parent), os.O_RDONLY)
                try:
                    os.fsync(dfd)
                finally:
                    os.close(dfd)
            self._halt_unsaved = ""
            return True
        except Exception as exc:
            self._halt_unsaved = self._halt_unsaved or why
            self._safe_log(f"{LIVE_TAG} live halt record failed ({type(exc).__name__}: {exc}) - no signal record is appended until "
                           f"it is written")
            return False

    def _restore_signals(self) -> None:
        """(Codex live review 2) a file that cannot be read, or a line that cannot be parsed (a torn write), may hide a used
        signal or a real buy: restore_problem - the live buys stay off today (take_live_signal); paper is not affected.
        (Codex live review 3) each line is decoded on its own (one bad byte does not drop the other lines - paper keeps its used
        signals), and the live records are reconciled per signal (code, bar): live_pending -> live_ordered / live_unknown (kept)
        or live_released (one release of its own pending only). A release / order without its pending, or a second pending of
        the same signal, is inconsistent: counted on the safe side (no release, an order without pending counts) + restore_problem"""
        try:
            # (Codex VRM live review 35) a directory / unreadable path there is a read failure (below), not an empty file
            if not self.signal_path.exists():
                self._signal_size = 0
                return
            live_state: dict[tuple[str, pd.Timestamp], str] = {}
            data = self.signal_path.read_bytes()
            self._signal_size = len(data)
            if data and not data.endswith(b"\n"):
                # (Codex live review 5) the last write did not finish: not trusted for live, and the next append starts on a
                # new line (_append_signal) so it is not glued to the torn one
                self._need_newline = True
                self.restore_problem = self.restore_problem or "신호 기록 마지막 줄이 끝나지 않음 (쓰기 중단)"
            for raw in data.split(b"\n"):
                if not raw.strip():
                    continue
                try:
                    line = raw.decode("utf-8")
                    rec = json.loads(line)
                    if not isinstance(rec.get("bar"), str) or not _BAR_ISO.fullmatch(rec["bar"]):   # (review 9) "today", "now" ...
                        raise ValueError("bar not in the written form")
                    code, bar, outcome = rec["code"], pd.Timestamp(rec["bar"]), rec.get("outcome")
                    # (Codex live review 4) a record that parses but means nothing (a null / other-day bar, a bad code) is a
                    # damaged record too
                    if (not _valid_code(code) or pd.isna(bar)
                            or bar.tzinfo is not None or bar.strftime("%Y%m%d") != self.date_str):   # (review 7) naive only
                        raise ValueError("invalid record")
                except (ValueError, KeyError, TypeError, AttributeError, OverflowError):   # (review 8) huge numeric bar
                    self.restore_problem = self.restore_problem or f"신호 기록 줄 읽기 실패: {raw[:60]!r}"
                    continue
                if code not in self.signal_used or bar > self.signal_used[code]:
                    self.signal_used[code] = bar
                # (Codex live review 5) a good signal with an outcome this runner never writes: the signal stays spent (paper),
                # the file is not trusted for live
                if not isinstance(outcome, str) or outcome not in _SIGNAL_OUTCOMES:   # (Codex live review 6) a list is unhashable
                    self.restore_problem = self.restore_problem or f"신호 기록 결과 값 이상: {raw[:60]!r}"
                    continue
                # [2026-12-20] (Codex live review 1) a real buy is reserved before the order; a definite refusal releases it
                key = (code, bar)
                if outcome not in ("live_pending", "live_released", "live_ordered", "live_unknown"):
                    continue
                prev = live_state.get(key)
                if outcome == "live_pending":
                    self.buys_today[code] = self.buys_today.get(code, 0) + 1
                    live_state[key] = "pending"
                    if prev is not None:
                        self.restore_problem = self.restore_problem or f"신호 기록 불일치: {code} {bar} 예약 2번"
                elif prev == "pending" and outcome == "live_released":
                    self.buys_today[code] = max(0, self.buys_today.get(code, 0) - 1)
                    live_state[key] = "released"
                elif prev == "pending":
                    live_state[key] = "sent"
                else:
                    if outcome in ("live_ordered", "live_unknown") and prev is None:
                        self.buys_today[code] = self.buys_today.get(code, 0) + 1     # an order is a buy, whatever came before
                        live_state[key] = "sent"
                    self.restore_problem = self.restore_problem or f"신호 기록 불일치: {code} {bar} {outcome} (예약 상태 {prev or '없음'})"
        except Exception as exc:
            self.restore_problem = f"신호 기록 읽기 실패 ({type(exc).__name__})"
            self._safe_log(f"{self.tag} restore of the used signals failed ({type(exc).__name__}: {exc})")

    def _append_signal(self, rec: dict) -> None:
        """one record line of vrm_signals_<date>.jsonl, flushed and synced to the disk (raises on failure - a live reservation is
        not taken then: Codex live review 6, a power loss after the broker took the order must not erase it). (Codex live review
        5) after a torn last line (restore) or a failed write the next record starts on a new line, never glued to the torn one"""
        self.signal_path.parent.mkdir(parents=True, exist_ok=True)
        # (Codex VRM live review 18) a halt not on disk yet: written first, or nothing is appended (raises: live stops, paper logs)
        if self._halt_unsaved and not self._persist_halt(self._halt_unsaved):
            raise OSError("vrm live halt file not written - signal record not appended")
        # (Codex live review 9) the file is this runner's alone: deleted / cut / grown by someone else since the last read or
        # write = records may be lost -> not trusted for live (raises: no reservation, record_broken)
        want = getattr(self, "_signal_size", None)
        if want is not None:
            try:
                have = self.signal_path.stat().st_size
            except FileNotFoundError:
                have = 0
            if have != want:
                self._signal_size = None
                # (Codex VRM live review 19) records may be lost (live reservations too): the day's live halt, in any mode,
                # durable before any later append (_halt_unsaved blocks them until it is)
                self._halt_unsaved = self._halt_unsaved or f"신호 기록 파일이 밖에서 바뀜 ({want} -> {have} bytes)"
                self._persist_halt(self._halt_unsaved)
                raise OSError(f"signal file changed outside the runner ({want} -> {have} bytes)")
        lead = "\n" if getattr(self, "_need_newline", False) else ""
        self._need_newline = True                  # until this write is known to be whole
        self._signal_size = None                   # unknown until this write is known to be whole
        created = not getattr(self, "_signal_file_synced", False)
        try:
            with self.signal_path.open("ab") as fh:
                fh.write((lead + json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
                fh.flush()
                os.fsync(fh.fileno())
                size = fh.tell()
            if created:
                # (Codex live review 7) POSIX: the new file's directory entry is durable only after the directory is synced
                # (Windows / NTFS: the open handle's fsync covers it; os.open of a directory is not possible there)
                if os.name != "nt":
                    dfd = os.open(str(self.signal_path.parent), os.O_RDONLY)
                    try:
                        os.fsync(dfd)
                    finally:
                        os.close(dfd)
                self._signal_file_synced = True
        except Exception as exc:
            # (Codex VRM live review 20) a failed append (any mode) leaves the file's size unknown and maybe torn: the day's live
            # halt, durable before any later append - no new size baseline is ever taken without it
            self._halt_unsaved = self._halt_unsaved or f"신호 기록 쓰기 실패 ({type(exc).__name__})"
            self._persist_halt(self._halt_unsaved)
            raise
        self._need_newline = False
        self._signal_size = size

    def _use_signal(self, code: str, bar_end: pd.Timestamp, now: datetime, outcome: str) -> None:
        """the signal bar is spent (whatever the outcome): memory first, then the file (a write failure is logged, the memory
        still blocks it in this process). (Codex VRM live review 44) a failure of any kind (directory, size check, write) in any
        mode is the day's live halt (live: record_broken + the halt file; paper: the halt file): a same-day live restart cannot use
        the bar again"""
        self.signal_used[code] = pd.Timestamp(bar_end)
        try:
            self._append_signal({"code": code, "bar": pd.Timestamp(bar_end).isoformat(),
                                 "at": pd.Timestamp(now).isoformat(timespec="seconds"), "outcome": outcome})
        except Exception as exc:
            self._safe_log(f"{self.tag} {code} used-signal record failed ({type(exc).__name__}: {exc})")
            why = f"신호 기록 실패 ({type(exc).__name__})"
            if self.live:
                self._halt_live(why)                                    # (Codex live review 1) fail-closed
            else:   # (Codex VRM live review 44) paper goes on; the halt file (durable first) keeps a same-day live start off
                self._halt_unsaved = self._halt_unsaved or why
                self._persist_halt(self._halt_unsaved)

    def _stage(self, code: str, stage: str, prob: float | None = None) -> None:
        """r022's stage + trace. While a history source is still fetching (_fill_pending) a bar that ends at no_history or at
        r022's wait_bars (a short restart frame) is NOT a judged bar: r022's last_bar is forgotten so the next poll judges the
        same bar again (Codex rounds 4-6), and its wait is traced once per bar (Codex round 5)"""
        pend = getattr(self, "_trace_pending", None)
        waiting = (stage in ("no_history", "wait_bars") and bool(self._fill_pending.get(code))
                   and pend is not None and pend[0] == code)
        if waiting:
            if self._pending_traced.get(code) == pend[2]:
                self._trace_pending = None
            self._pending_traced[code] = pend[2]
        super()._stage(code, stage, prob)
        if waiting:
            self.last_bar.pop(code, None)

    def _close(self, code: str, now: datetime, reason: str, exit_px: float, fill: str | None = None,
               estimated: bool = False) -> bool:
        done = super()._close(code, now, reason, exit_px, fill=fill, estimated=estimated)
        if done:
            self.last_exit[code] = pd.Timestamp(now)
        return done

    def _append(self, code: str, raw: pd.DataFrame) -> pd.DataFrame:
        """r022 adds only bars newer than the stored last one; a bar missing earlier in the day that a later frame brings
        is added too (Codex round 10: the VWAP and the indicators use every bar of the day). Bars already stored win."""
        old = self.bars.get(code)
        if old is None or old.empty or raw is None or raw.empty:
            return super()._append(code, raw)
        add = raw[~raw.index.isin(old.index)]
        if add.empty:
            return old
        merged = pd.concat([old, add[old.columns.intersection(add.columns)]])
        merged = merged[~merged.index.duplicated(keep="first")].sort_index()
        self.bars[code] = merged
        return merged

    def _with_history(self, code: str, store: pd.DataFrame, now: datetime) -> pd.DataFrame:
        """the day's bars FROM THE OPEN (the VWAP needs them). A frame that does not start at 09:01 (REGULAR_OPEN_BAR: a
        restart, a late collector, or no trade in the first minute) is completed from the sources before it is judged:
        the tick file (tick_feed.bars, read now: None = no file) and the KIS 1-minute history (history_source, r003: fetched
        in the background, None = still fetching).
        (Codex rounds 2-9) one rule:
          - while the KIS history is still fetching (or a source raised) NOTHING is merged and the bar is not judged
            (_fill_pending -> no_history, the bar judged again on the next poll - _stage); the stored frame keeps its first
            bar, so the range to fill stays the same until the answer comes;
          - once every source answered, every bar before the stored frame's first bar that a source has is added (a hole
            inside the tick file too; the tick file's bar wins over the KIS one), and the frame's first bar is remembered
            (_fill_tried): a day that still starts after 09:02 is no_history in _check_entry (no VWAP from the open).
        Never raises."""
        self._fill_pending.pop(code, None)
        try:
            if store is None or store.empty or pd.Timestamp(store.index[0]).time() <= REGULAR_OPEN_BAR:
                return store
            first = pd.Timestamp(store.index[0])
            if self._fill_tried.get(code) == first:
                return store
            day = first.normalize()
            waiting = False
            best = store
            srcs = ((getattr(getattr(self, "tick_feed", None), "bars", None), False), (getattr(self, "history_source", None), True))
            for src, is_async in srcs:
                if not callable(src):
                    continue
                try:
                    tb = src(code, now)
                except Exception as exc:
                    if code not in self._fill_errors:
                        self._fill_errors.add(code)
                        self._safe_log(f"{self.tag} {code} history source failed ({type(exc).__name__}: {exc}) - asked again")
                    waiting = True
                    continue
                if tb is None:
                    waiting = waiting or is_async
                    continue
                if tb.empty:
                    continue
                cand = tb[(tb.index < first) & (tb.index.normalize() == day)]
                cand = cand[~cand.index.isin(best.index)]
                if cand.empty:
                    continue
                merged = pd.concat([cand[["open", "high", "low", "close", "volume"]], best])
                best = merged[~merged.index.duplicated(keep="last")].sort_index()
            if waiting:
                self._fill_pending[code] = True
                return store
            self._fill_tried[code] = pd.Timestamp(best.index[0])
            return best
        except Exception as exc:
            self._safe_log(f"{self.tag} {code} history fill failed: {type(exc).__name__}: {exc}")
            self._fill_pending[code] = True    # not judged on a frame that may miss bars from the open
            return store

    def _warm_of(self, code: str, now: datetime) -> pd.DataFrame | None:
        if code not in self._warm:
            w = None
            if self.warmup_source is not None:
                try:
                    w = self.warmup_source(code, now)
                except Exception as exc:
                    self._safe_log(f"{self.tag} {code} warm-up failed ({type(exc).__name__}: {exc})")
                    w = None
            if w is None:          # not cached: asked again on the next bar (r003 retries a missing base price itself)
                return None
            self._warm[code] = w
        return self._warm[code]

    def _check_entry(self, code: str, name: str, now: datetime, price: float, store: pd.DataFrame, group: str = "watch",
                     block: str | None = None, session: str = "regular") -> None:
        p = self.params
        self._expire_live(code, now)                 # [2026-12-20] a new bar: a signal r003 never took is over
        if session != "regular":
            self._stage(code, "outside_window")
            return
        bar_end = pd.Timestamp(store.index[-1])
        if bar_end.time() < p.start or bar_end.time() >= p.end or now.time() >= p.end:
            self._stage(code, "outside_window")
            return
        age = (pd.Timestamp(now) - bar_end).total_seconds()
        if age < -5 or age > p.bar_stale_s:
            self._trace_info = {"bar_age": round(age, 1)}
            self._stage(code, "stale")
            return
        if self._fill_pending.get(code):
            # (Codex round 3) the day starts after 09:01 and a source is still fetching the earlier bars: no verdict on a VWAP
            # that may miss the first minute (judged once the source answers)
            self._trace_info = {"history": "pending"}
            self._stage(code, "no_history")          # _stage: traced once per bar, the bar judged again on the next poll
            return
        if pd.Timestamp(store.index[0]).time() > REGULAR_FIRST_BAR_BY:
            self._stage(code, "no_history")          # the day's VWAP needs the bars from the open
            return
        frame = chart_frame(store, self._warm_of(code, now))
        v = judge(frame, p)
        info = trace_fields(v)
        info["bar_age"] = round(age, 1)
        self._trace_info = info
        if not v.ok:
            self._stage(code, "no_data" if any(k.startswith("no_data:") for k in v.failed) else "vrm_fail")
            return
        if not v.transition:
            # (Codex round 2) the bar before had no data / is missing: not "the bar before passed too"
            self._stage(code, "no_prev" if v.prev_ok is None else "no_transition")
            return
        if self._falling(code, frame, price, v, info):
            return
        self._signal_bar(code, name, now, price, group, session, bar_end, age, v, info)

    def _falling(self, code: str, frame: pd.DataFrame, price: float, v: BarVerdict, info: dict) -> bool:
        """[2026-12-30] (user, r001 VRM_ENTRY_TREND_GATE) a transition bar on a falling MA5 is not a signal (stage no_trend): r029
        falling_why on the judged frame. The transition itself is unchanged, so the gate only takes buys away. v.values["trend_ma5"]
        = the floor of the order price."""
        if not self.params.trend_gate:
            return False
        from r029_vwap_trade import falling_why
        prev = _f(frame["ma5"].iloc[-2]) if len(frame) > 1 else float("nan")
        why = falling_why(v.values["close"], _f(price), v.values["ma5"], prev, v.values["ma20"])
        if not why:                              # (review) MA20 of the day's own bars only: a gap-up chart falling since the open
            from r005_buy_conditions import today_bars_short
            why = today_bars_short(frame.index)
        if why:
            info["trend_why"] = why
            self._stage(code, "no_trend")
            return True
        v.values["trend_ma5"] = v.values["ma5"]
        return False

    def _signal_bar(self, code: str, name: str, now: datetime, price: float, group: str, session: str, bar_end: pd.Timestamp,
                    age: float, v: BarVerdict, info: dict, reason_tail: str = "") -> None:
        """a transition bar (1-minute or [2026-12-22] 60-tick): one use, blocks, re-entry wait, day count, the VWAP gap with the
        live price, the order moment - then the live hand-over or the paper buy (moved out of _check_entry unchanged)"""
        p = self.params
        # (Codex round 1) one use per signal bar, also across a restart (a cancelled or blocked signal is not tried again)
        if self.signal_used.get(code) is not None and self.signal_used[code] >= bar_end:
            info["used_at"] = self.signal_used[code].strftime("%H:%M")
            self._stage(code, "signal_used")
            return
        # (Codex round 1) the order is on the NEXT bar only: once that bar is over too, the signal is dropped
        if age >= NEXT_BAR_S:
            self._use_signal(code, bar_end, now, "late")
            self._stage(code, "late")
            self.log(f"{self.tag} {code}_{name} | 신호 {bar_end:%H:%M} - 다음 봉이 지나 매수 안 함 (경과 {age:.0f}초)")
            return
        # the signal bar: the blocks that do not depend on the bar
        why = None
        if self.blocker is not None:
            try:
                why = self.blocker(code)
            except Exception as exc:
                why = f"blocker_error:{type(exc).__name__}"
        if why:
            info["block"] = str(why)[:80]
            self._use_signal(code, bar_end, now, "held_elsewhere")
            self._stage(code, "held_elsewhere")
            self.log(f"{self.tag} {code}_{name} | 신호 {bar_end:%H:%M} - 매수 안 함 ({why})")
            return
        last = self._last_exit(code)
        if last is not None and p.cooldown_min > 0 and pd.Timestamp(now) < last + pd.Timedelta(minutes=p.cooldown_min):
            info["last_exit"] = last.strftime("%H:%M:%S")
            self._use_signal(code, bar_end, now, "cooldown")
            self._stage(code, "cooldown")
            self.log(f"{self.tag} {code}_{name} | 신호 {bar_end:%H:%M} - 재진입 대기 (청산 {last:%H:%M} + {p.cooldown_min:g}분)")
            return
        if self.buys_today.get(code, 0) >= p.max_buys_per_symbol:
            info["buys_today"] = self.buys_today.get(code, 0)
            self._use_signal(code, bar_end, now, "max_buys")
            self._stage(code, "max_buys")
            self.log(f"{self.tag} {code}_{name} | 신호 {bar_end:%H:%M} - 오늘 이 종목 {self.buys_today.get(code, 0)}회 매수 (상한 {p.max_buys_per_symbol})")
            return
        # the order moment: the VWAP gap again with the live price
        gap_now = vwap_gap_pct(price, v.values["vwap"])
        info["gap_live"] = round(gap_now, 4) if gap_now == gap_now else None
        if not (gap_now == gap_now and p.vwap_gap_min - 1e-9 <= gap_now <= p.vwap_gap_max + 1e-9):
            self._use_signal(code, bar_end, now, "gap_recheck")
            self._stage(code, "gap_recheck")
            self.log(f"{self.tag} {code}_{name} | 신호 {bar_end:%H:%M} - 주문 전 VWAP 이격 재확인 실패 "
                     f"(현재가 {price:,.0f} VWAP {v.values['vwap']:,.1f} 이격 {gap_now:+.2f}%)")
            return
        vals = v.values
        reason = (f"VRM_gap={vals['gap']:+.2f}%/live{gap_now:+.2f}%_RSI={vals['rsi']:.1f}>SIG={vals['rsi_sig']:.1f}"
                  f"_MACD={vals['macd']:.2f}_H={vals['hist']:.2f}{reason_tail}")
        if self.clock is not None:
            try:
                wall = pd.Timestamp(self.clock())
            except Exception:
                wall = pd.Timestamp(now)
            late_s = (wall - bar_end).total_seconds()
            info["order_age"] = round(late_s, 1)
            # (Codex round 7) the bar delay limit (VRM_BAR_STALE_SECONDS) holds at the order moment too
            if late_s >= NEXT_BAR_S or late_s > p.bar_stale_s or wall.time() >= p.end:
                self._use_signal(code, bar_end, now, "late")
                self._stage(code, "late")
                self.log(f"{self.tag} {code}_{name} | 신호 {bar_end:%H:%M} - 주문 시각 {wall:%H:%M:%S} 다음 봉 지남 / 마감 - 매수 안 함")
                return
        if self.live:
            # [2026-12-20] live: r003 places it (VWAP live limits / safety conditions / order) in the same turn - no paper buy
            self._use_signal(code, bar_end, now, "live")
            # the last moment of the order: its next bar, the bar delay limit and VRM_END (r003 checks it before the broker call)
            deadline = min(bar_end + pd.Timedelta(seconds=NEXT_BAR_S), bar_end + pd.Timedelta(seconds=float(p.bar_stale_s)),
                           pd.Timestamp(datetime.combine(bar_end.date(), p.end)))
            # [2026-12-22] (Codex 60t P0 / P3) a 60-tick signal belongs to ITS bar only (signal_current); its label keeps seconds
            tick = p.bar_basis == "60t"
            self.live_signals[code] = {"bar_end": bar_end, "bar": bar_end.strftime("%H:%M:%S" if tick else "%H:%M"),
                                       "reason": reason, "name": name,
                                       "vwap": float(v.values["vwap"]), "price": float(price), "at": pd.Timestamp(now),
                                       "gap_min": float(p.vwap_gap_min), "gap_max": float(p.vwap_gap_max),
                                       "trend_ma5": v.values.get("trend_ma5"),   # [2026-12-30] None = the gate is off
                                       "deadline": deadline.to_pydatetime(), "basis": "60t" if tick else "1m"}
            self._stage(code, "live_signal")
            self.log(f"{LIVE_TAG} {code}_{name} | 신호 {bar_end.strftime('%H:%M:%S' if tick else '%H:%M')} - 실전 주문으로 넘김 | {reason}")
            return
        before = self.entries.get(group, 0)
        self._use_signal(code, bar_end, now, "order")
        self._open_position(code, name, now, price, group, session, prob=None, threshold=None, reason=reason, model_id=MODEL_ID)
        if self.entries.get(group, 0) > before:
            self.buys_today[code] = self.buys_today.get(code, 0) + 1

    # ---- [2026-12-22] 60-tick basis (r001 VRM_BAR_BASIS "60t") -----------------------------------------------------------
    _TICK_STAGE = (("no_tick", "no_tick"), ("few_bars", "wait_bars"), ("bar_stale", "stale"), ("invalid_bar", "invalid_bar"),
                   ("no_vwap", "no_vwap"))

    def _on_symbol(self, code: str, name: str, now: datetime, frame_1m, price: float, group: str = "watch") -> None:
        """60-tick basis: r022's poll (exits, close-only, held / sold, window, target list, limits) with the day's completed
        60-tick bars (r041) as "the new bar" instead of the 1-minute frame; 1-minute basis: r022 unchanged."""
        if self.params.bar_basis != "60t":
            super()._on_symbol(code, name, now, frame_1m, price, group)
            return
        import r041_tick_basis as r041
        if not (price > 0):
            return
        p = self.params
        st = self.sym_state.setdefault(code, {"stage": "wait_bars", "prob": None, "bar": None, "bars": 0})
        st.update(name=name, group=group, price=price, at=now.isoformat(timespec="seconds"))
        self._trace_pending = None
        self._trace_info = None
        was_open = code in self.positions
        if was_open:
            self._check_exit(code, now, price)
            if code not in self.positions:
                self._stage(code, "sold")
        if self.close_only:
            if code in self.positions:
                self._stage(code, "held", self.positions[code].get("prob"))
            return
        if frame_1m is None:   # as r022: an exits-only poll (no frame) judges no entry. (Codex 60t P1) an EMPTY frame (r003:
            return             # the 1-minute fetch failed) still judges - the 60-tick entries do not use the 1-minute bars
        t_now = now.time()
        if not (dt_time(9, 0) <= t_now < dt_time(15, 30)):
            return                                      # regular session only (VRM has no NXT entries)
        day, warm, why = r041.frames(code, now, p.bar_stale_s)
        # the "new bar" of r022: the day's last completed 60-tick bar; without bars, once a minute (a trace row per minute)
        has_bar = day is not None and len(day) > 0
        key = pd.Timestamp(day.index[-1]) if has_bar else pd.Timestamp(now).floor("min")
        # (Codex 60t re-review P2) the no-bar minute key is its own kind: never equal to a real bar at the same second
        seen = ("60t", key) if has_bar else ("none", key)
        if self.last_bar.get(code) == seen:
            return
        self.last_bar[code] = seen
        self._trace_pending = (code, now, key.strftime("%H:%M:%S"))
        st.update(bar=key.strftime("%H:%M:%S"), bars=int(len(day)) if day is not None else 0)
        if was_open:
            self._stage(code, "held" if code in self.positions else "sold",
                        self.positions[code].get("prob") if code in self.positions else None)
            return
        if key.time() < p.start or key.time() >= p.end or t_now >= p.end:
            self._stage(code, "outside_window")
            return
        if self.targets and code not in self.targets:
            self._stage(code, "not_target")
            return
        if self.exclude_funds and r022.r011.is_fund_product(name):
            self._stage(code, "fund")
            return
        max_pos, max_ent = self.limits[group]
        if (self._open_count(group) >= max_pos or self.entries[group] >= max_ent
                or (self.daily_loss_krw > 0 and self.daily_realized_krw <= -self.daily_loss_krw)):
            self._stage(code, "limit")
            return
        self._expire_live(code, now)
        if why:
            self._trace_info = {"tick": str(why)[:80], "basis": "60t"}
            self._stage(code, next((s for k, s in self._TICK_STAGE if why.startswith(k)), "no_tick"))
            return
        self._check_entry_tick(code, name, now, float(price), day, warm, group)

    def _check_entry_tick(self, code: str, name: str, now: datetime, price: float, day: pd.DataFrame,
                          warm: pd.DataFrame | None, group: str = "watch") -> None:
        """the required conditions on the day's last completed 60-tick bar (exchange VWAP, prior-day 60-tick warm-up), the
        transition against the 60-tick bar before, then VWAP slope / time above VWAP / turnover (r041) - then _signal_bar.
        The bar is the newest completed one (r041 frames at `now`): a newer bar replaces the signal."""
        import r041_tick_basis as r041
        p = self.params
        bar_end = pd.Timestamp(day.index[-1])
        age = (pd.Timestamp(now) - bar_end).total_seconds()
        frame = chart_frame(day, warm if warm is not None and len(warm) else None, vwap=day["vwap"].to_numpy())
        v = judge(frame, p, consecutive=True)
        ctx = r041.context(day, code)
        info = trace_fields(v)
        info.update(r041.round_ctx(ctx))
        info["bar_age"] = round(age, 1)
        info["basis"] = "60t"
        self._trace_info = info
        if not v.ok:
            self._stage(code, "no_data" if any(k.startswith("no_data:") for k in v.failed) else "vrm_fail")
            return
        if not v.transition:
            self._stage(code, "no_prev" if v.prev_ok is None else "no_transition")
            return
        if self._falling(code, frame, price, v, info):
            return
        eps = 1e-9
        turn, slope, above = ctx["turnover"], ctx["vwap_slope"], ctx["above_vwap"]
        if not ctx["shares"]:
            stage = "no_shares"
        elif not (turn == turn and turn >= p.turnover_min - eps):
            stage = "low_turnover"
        elif not (slope == slope and slope > p.slope_min):
            stage = "vwap_falling"
        elif not (above == above and above >= p.above_min - eps):
            stage = "below_vwap_time"
        else:
            stage = ""
        if stage:
            self._stage(code, stage)
            return
        tail = f"_T60_TO={turn:.2f}%_SL={slope:+.3f}%_AB={above:.2f}"
        if p.spread_max > 0 or p.wick_max > 0:
            # [2026-12-25] (user, VRM E7) quote spread + the signal bar's upper wick, fail-closed (r041 entry_quality)
            # (agy P2) the quote's age on the wall clock (self.clock, as _signal_bar's order-moment check): `now` is the symbol
            # turn's start, earlier API calls of the turn would make a fresh print look like a future one; tests / replays: `now`
            q_at = now
            if self.clock is not None:
                try:
                    q_at = pd.Timestamp(self.clock()).to_pydatetime()
                except Exception:
                    q_at = now
            quote = r041.last_quote(code, q_at) if p.spread_max > 0 else None
            stage, q = r041.entry_quality(day.iloc[-1], quote, p.spread_max, p.wick_max, float(p.bar_stale_s))
            info.update(q)
            if stage:
                self._stage(code, stage)
                return
            if "spread_pct" in q:
                tail += f"_SP={q['spread_pct']:.3f}%"
            if "upper_wick" in q:
                tail += f"_WK={q['upper_wick']:.2f}"
        self._signal_bar(code, name, now, price, group, "regular", bar_end, age, v, info, reason_tail=tail)

    # ---- [2026-12-20] live mode ----------------------------------------------------------------------------------------
    def _last_exit(self, code: str) -> pd.Timestamp | None:
        """the paper book's last exit of the symbol, and in live mode the bot's last sell order of it today (the later)"""
        last = self.last_exit.get(code)
        if self.live and self.live_exit_source is not None:
            try:
                sold = self.live_exit_source(code)
            except Exception:
                sold = None
            if sold is not None and (last is None or pd.Timestamp(sold) > last):
                last = pd.Timestamp(sold)
        return last

    def _expire_live(self, code: str, now: datetime) -> None:
        sig = self.live_signals.pop(code, None)
        if sig is not None:
            self.live_result(code, now, sig, "live_missed", "주문 위치에 가지 못함 (규칙 매수 · 재확인 턴 · 보유 / 주문 중)")

    def take_live_signal(self, code: str, wall: datetime) -> dict | None:
        """r003 at the order slot: the symbol's signal (removed), or None. A signal past its next bar, the bar delay limit or
        VRM_END is dropped (traced live_late)."""
        sig = self.live_signals.pop(str(code).zfill(6), None)
        if sig is None:
            return None
        late = (pd.Timestamp(wall) - sig["bar_end"]).total_seconds()
        if late >= NEXT_BAR_S or late > self.params.bar_stale_s or pd.Timestamp(wall) >= pd.Timestamp(sig["deadline"]):
            self.live_result(str(code).zfill(6), wall, sig, "live_late", f"신호 봉 후 {late:.0f}초")
            return None
        broken = self.record_broken or self.restore_problem
        if broken:
            self.live_result(str(code).zfill(6), wall, sig, "live_refused", f"{broken} - 실전 신규 매수 멈춤 (계좌 확인 + vrm_signals / vrm_paper 기록 확인 후 그날 halt 파일 삭제, 재시작)")
            return None
        stale = self.signal_current(code, sig, wall)
        if stale:
            self.live_result(str(code).zfill(6), wall, sig, "live_late", stale)
            return None
        return {**sig, "late_s": round(late, 1)}

    def signal_current(self, code: str, sig: dict, wall: datetime) -> str | None:
        """[2026-12-22] (Codex 60t P0) None = the signal's bar is still the newest completed 60-tick bar at `wall`; else why not
        (a newer bar completed during the checks / quotes: its own verdict replaces this one; bars unreadable = not current).
        1-minute signals: always None (their next-bar deadline covers it). r003 asks at the hand-over, after the buy conditions
        and right before the broker call (place_buy_order guard). Never raises."""
        if sig.get("basis") != "60t":
            return None
        try:
            import r041_tick_basis as r041
            t = r041.last_bar_time(str(code).zfill(6), wall, known=True)   # (Codex re-review P0) known, not only judgeable
            if t is None:
                return "60틱봉 확인 불가"
            if pd.Timestamp(t) != pd.Timestamp(sig["bar_end"]):
                return f"새 60틱봉 {pd.Timestamp(t):%H:%M:%S} 완성 (신호 봉 {pd.Timestamp(sig['bar_end']):%H:%M:%S})"
            return None
        except Exception as exc:
            return f"60틱봉 확인 오류 ({type(exc).__name__})"

    @property
    def tag(self) -> str:
        """(Codex VRM live review 14) the log tag of a signal decision: a live runner's lines are live events in the app"""
        return LIVE_TAG if self.live else TAG

    @property
    def trace_mode(self) -> str:
        """(Codex live review 8) r022 _stage's trace mode: a live VRM runner's judged bars (live_signal included) are "live" rows"""
        return "live" if self.live else "paper"

    def end_turn(self, code: str, now: datetime) -> None:
        """(Codex live review 4) r003 at the start of the symbol's turn, before the frame fetch: last turn's signal ends here"""
        self._expire_live(str(code).zfill(6), now)

    def on_symbol(self, code, name, now, frame_1m, live_price, group: str = "watch", nxt_tradeable=None) -> None:
        """(Codex live review 1) a signal belongs to the turn that made it: one still here at the symbol's next look (r003 did
        not reach its order slot: a rule buy, a re-check turn, a pending order ...) is dropped before anything else"""
        try:
            self._expire_live(str(code).zfill(6), now)
        except Exception:
            pass
        super().on_symbol(code, name, now, frame_1m, live_price, group=group, nxt_tradeable=nxt_tradeable)

    def live_reserve(self, code: str, now: datetime, sig: dict) -> bool:
        """(Codex live review 1) before the real order: the buy is counted (VRM_MAX_BUYS_PER_SYMBOL) and written (live_pending) -
        False = it could not be written: no order (and no more live buys today in this process)"""
        code = str(code).zfill(6)
        try:
            self._append_signal({"code": code, "bar": pd.Timestamp(sig["bar_end"]).isoformat(),
                                 "at": pd.Timestamp(now).isoformat(timespec="seconds"), "outcome": "live_pending"})
        except Exception as exc:
            self._halt_live(f"매수 예약 기록 실패 ({type(exc).__name__})")
            self._safe_log(f"{LIVE_TAG} {code} live reservation record failed ({type(exc).__name__}: {exc}) - live buys stop")
            return False
        self.buys_today[code] = self.buys_today.get(code, 0) + 1
        sig["reserved"] = True
        return True

    def live_result(self, code: str, now: datetime, sig: dict, stage: str, why: str = "") -> None:
        """the outcome of a handed-over signal: live_ordered (counts toward the day's buys, kept across a restart),
        live_refused / live_late / live_missed - a log line and a trace row (mode live) of the signal bar"""
        code = str(code).zfill(6)
        # (Codex live review 1) the reservation (live_reserve) counted it: a definite refusal releases it; live_ordered /
        # live_unknown (the broker's answer was lost - it may be at the broker) keep it
        if sig.get("reserved") and stage == "live_refused":
            sig["reserved"] = False
            self.buys_today[code] = max(0, self.buys_today.get(code, 0) - 1)
            outcome = "live_released"
        else:
            outcome = stage if stage in ("live_ordered", "live_unknown") else ""
        if outcome:
            try:
                self._append_signal({"code": code, "bar": pd.Timestamp(sig["bar_end"]).isoformat(),
                                     "at": pd.Timestamp(now).isoformat(timespec="seconds"), "outcome": outcome})
            except Exception as exc:
                # a lost live_released leaves live_pending in the file: a restart counts that buy (the safe side).
                # (Codex live review 3) a failed / partial append may have torn the file: no more live buys in this process
                self._halt_live(f"주문 결과 기록 실패 ({type(exc).__name__})")
                self._safe_log(f"{LIVE_TAG} {code} live outcome record failed ({type(exc).__name__}: {exc}) - live buys stop")
        st = self.sym_state.get(code)
        if st is not None:
            st["stage"] = stage
        ko = {"live_ordered": "실전 매수 주문 접수", "live_refused": "실전 주문 안 함", "live_late": "실전 주문 전에 다음 봉 지남",
              "live_missed": "실전 주문 안 함", "live_unknown": "실전 주문 응답 불명 (브로커 확인 대기, 1회로 셈)"}.get(stage, stage)
        self._safe_log(f"{LIVE_TAG} {code}_{sig.get('name', '')} | 신호 {sig.get('bar', '')} - {ko}" + (f" ({why})" if why else ""))
        if not self.trace_enabled:
            return
        try:
            import r030_strategy_trace as r030
            r030.trace(self.out_path.parent, self.TRACE_STRATEGY, self.date_str, now, code, "live", stage, bar=sig.get("bar"),
                       price=sig.get("price"), why=str(why)[:160])
        except Exception:
            pass


def make_runner(cfg, out_dir: Path, date_str: str, log: Callable[[str], None], confirm_delay_s: float = 2.0,
                quote_source: Callable[[str], float | None] | None = None, live_ok: bool | None = None, live_why: str = ""):
    """The runner r003 uses, or None. VRM_ENABLED True + VRM_MODE paper -> trading (no orders); VRM_MODE live -> the same
    judging, the signal handed to r003 for a VWAP live order (live_ok: r003 can place them now, live_why: why not) - no paper buy;
    off (or live refused) with today's paper positions still open -> a close-only runner. No stop loss in the VWAP sell settings
    -> refused. Never raises."""
    try:
        out_dir = Path(out_dir)
        r022.settle_earlier_days(out_dir, Path(cfg.TICK_DATA_DIR), date_str, lambda m: log(str(m).replace(r022.TAG, TAG)),
                                 True, prefix=FILE_PREFIX)
        r022.close_today_after_close(out_dir, Path(cfg.TICK_DATA_DIR), date_str, lambda m: log(str(m).replace(r022.TAG, TAG)),
                                     prefix=FILE_PREFIX, quote=quote_source, nxt_open=False)
        enabled = getattr(cfg, "VRM_ENABLED", False) is True
        # (Codex live review 5) the exact strings only (r016 validate_vrm, r003 _vrm_live_switch_on, the app): anything else buys nothing
        _raw_mode = getattr(cfg, "VRM_MODE", "paper")
        mode = _raw_mode if _raw_mode in ("paper", "live") else repr(_raw_mode)
        close_only = False
        if enabled and mode not in ("paper", "live"):
            log(f"{TAG} VRM_MODE={mode!r} refused - 'paper' or 'live' - no new buys")
            enabled = False
        live = enabled and mode == "live"
        if live and live_ok is not True:
            # one of paper / live (user 2026-12-12): a refused live mode buys nothing, also not on paper
            log(f"{LIVE_TAG} VRM_MODE=live refused ({live_why or 'r003 실전 주문 조건 확인 안 됨'}) - no new buys")
            enabled = live = False
        if enabled:
            ok, why = stop_loss_ready(cfg)
            if not ok:
                log(f"{LIVE_TAG if live else TAG} refused - no stop loss in the VWAP sell settings ({why}) - no new buys")
                enabled = False
        if not enabled:
            if not r022.open_codes_in(out_dir / f"{FILE_PREFIX}_{date_str}.jsonl"):
                return None
            log(f"{TAG} VWAP recovery momentum off - closing today's open paper position(s) only")
            close_only = True
        import r001_define_config as _r001
        from r024_adaptive_exit import adaptive_exit_config_for
        lim = _r001.order_limits_for("vwap", live=False, cfg=cfg) if hasattr(_r001, "order_limits_for") else {}
        sell_mode = _r001.sell_mode_for("vwap", cfg) if hasattr(_r001, "sell_mode_for") else "all"
        exit_mode = str(getattr(cfg, "EXIT_ENGINE_MODE", "live")).strip().lower()
        adaptive_cfg = adaptive_exit_config_for("vwap", cfg) if (exit_mode == "live" and sell_mode == "all") else None
        params = VrmParams.from_config(cfg)
        runner = VrmPaperRunner(
            out_dir, Path(getattr(cfg, "RUNTIME_DATA_DIR", out_dir.parent)), date_str, log, params,
            # live: the paper gates never stop the judging (r003 checks the VWAP live limits); the paper book only closes leftovers
            max_positions=10**6 if live else int(lim.get("positions") or getattr(cfg, "VWAP_TRADE_MAX_POSITIONS", 3)),
            max_entries=10**6 if live else int(lim.get("entries") or getattr(cfg, "VWAP_TRADE_MAX_ENTRIES_PER_DAY", 20)),
            tp_pct=float(getattr(cfg, "VWAP_TRADE_TP_PCT", 5.0)), sl_pct=float(getattr(cfg, "VWAP_TRADE_SL_PCT", 2.5)),
            horizon_min=float(getattr(cfg, "VWAP_TRADE_HORIZON_MIN", 360)),
            exclude_funds=bool(getattr(cfg, "VWAP_TRADE_EXCLUDE_FUNDS", True)), close_only=close_only,
            order_krw=float(lim.get("order") or getattr(cfg, "VWAP_PAPER_ORDER_KRW", 500_000)),
            daily_loss_krw=0.0 if live else float(lim.get("loss") or getattr(cfg, "VWAP_PAPER_DAILY_LOSS_KRW", 150_000)),
            adaptive_cfg=adaptive_cfg, sell_mode=sell_mode, live=live)
        import r001_define_config as _r001s
        runner.stop_on = _r001s.stop_loss_on("vwap", cfg)   # [2026-12-30] VWAP_STOP_LOSS_ON (shared exits)
        runner._adaptive_tick_dir = Path(cfg.TICK_DATA_DIR)
        runner._adaptive_data_dir = Path(getattr(cfg, "RUNTIME_DATA_DIR", out_dir.parent))
        runner.trace_enabled = True
        runner.day_close = True
        runner.tick_feed = r022.CollectorTickFeed(Path(cfg.TICK_DATA_DIR) / date_str, date_str, confirm_delay_s)
        runner.nxt_feed = None
        runner.collector_feed = None
        runner.live = live
        if live and runner.restore_problem:
            log(f"{LIVE_TAG} LIVE buys stopped today: {runner.restore_problem} ({runner.signal_path} / {runner.out_path}) - check the account, fix the record, then remove {runner.halt_path.name} (it keeps live off today after a repair) and restart")
        if live:
            log(f"{LIVE_TAG} LIVE mode - real VWAP orders through r003 (VWAP live limits / exits shared, no paper buys) | window "
                f"{params.start:%H:%M}~{params.end:%H:%M} | gap {params.vwap_gap_min:g}~{params.vwap_gap_max:g}% RSI "
                f"{params.rsi_min:g}~{params.rsi_max:g} | cooldown {params.cooldown_min:g}min max {params.max_buys_per_symbol}/symbol")
        if not close_only:   # [2026-12-22] the bars the entry is judged on
            log(f"{LIVE_TAG if live else TAG} bars={params.bar_basis}"
                + (f" (60-tick, exchange VWAP) | VWAP slope 30m > {params.slope_min:g}% | above VWAP 30m >= {params.above_min:g} | "
                   f"turnover >= {params.turnover_min:g}% | no tick file / stale / invalid bar = no buy" if params.bar_basis == "60t" else ""))
        if live:
            pass
        elif not close_only:
            lab = runner._label()
            log(f"{TAG} paper mode enabled (no orders) | window {params.start:%H:%M}~{params.end:%H:%M} | gap {params.vwap_gap_min:g}~"
                f"{params.vwap_gap_max:g}% RSI {params.rsi_min:g}~{params.rsi_max:g} | cooldown {params.cooldown_min:g}min "
                f"max {params.max_buys_per_symbol}/symbol | max_positions={runner.max_positions} max_entries={runner.max_entries} | "
                f"exits {'r024 engine (vwap)' if adaptive_cfg is not None else 'fixed'} +{lab['tp']:g}% / -{lab['sl']:g}% / "
                f"{lab['horizon']:g}min | out={runner.out_path}")
        return runner
    except Exception as exc:
        # (Codex VRM live review 15) a live setting's init failure is a live line
        _live_set = getattr(cfg, "VRM_ENABLED", False) is True and getattr(cfg, "VRM_MODE", "paper") == "live"
        log(f"{LIVE_TAG if _live_set else TAG} init failed, VWAP recovery momentum disabled: {type(exc).__name__}: {exc}")
        return None


__all__ = ["VrmParams", "VrmPaperRunner", "REQUIRED", "REQUIRED_KO", "chart_frame", "check_required", "judge", "trace_fields",
           "failed_ko", "vwap_gap_pct", "stop_loss_ready", "make_runner", "TAG", "LIVE_TAG", "FILE_PREFIX", "TRACE_STRATEGY"]
