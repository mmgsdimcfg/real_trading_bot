# -*- coding: utf-8 -*-
"""VWAP recovery momentum (VWAP 회복 모멘텀, user request 2026-12-20): a 1-minute buy signal of its own, PAPER only for now.

A fourth trading method beside the rule trade, the Edge AI trade and the VWAP trade. Their behaviour is not changed: this module
has its own switch (r001 VRM_ENABLED, default False), its own paper book (vrm_paper_<date>.jsonl, r022 record layout) and its own
timeline trace (strategy_eval_vrm_<date>.jsonl, r030). Real orders do not exist for it (VRM_MODE "live" is refused) - the user
approves a live path only after the backtest report.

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

Update log:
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
from dataclasses import dataclass, field
from datetime import datetime, time as dt_time, timedelta
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import pandas as pd

TAG = "[VRM PAPER   ]"
FILE_PREFIX = "vrm_paper"
TRACE_STRATEGY = "vrm"
MODEL_ID = "vrm_v1"
REGULAR_FIRST_BAR_BY = dt_time(9, 2)     # the day's bars must start here (end label) or earlier: the VWAP needs the open
REGULAR_OPEN_BAR = dt_time(9, 1)         # the 09:00~09:01 bar (end label): a day that starts later is filled from the sources first
NEXT_BAR_S = 60.0                        # the order belongs to the bar after the signal bar: [bar_end, bar_end + 60 s)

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

    @classmethod
    def from_config(cls, cfg) -> "VrmParams":
        d = cls()
        def g(k, dv):
            try:
                v = float(getattr(cfg, k, dv))
            except (TypeError, ValueError):
                return float(dv)
            return v if math.isfinite(v) else float(dv)
        return cls(vwap_gap_min=g("VRM_VWAP_GAP_MIN", d.vwap_gap_min), vwap_gap_max=g("VRM_VWAP_GAP_MAX", d.vwap_gap_max),
                   rsi_min=g("VRM_RSI_MIN", d.rsi_min), rsi_max=g("VRM_RSI_MAX", d.rsi_max),
                   start=_hhmm(getattr(cfg, "VRM_START", None), d.start), end=_hhmm(getattr(cfg, "VRM_END", None), d.end),
                   cooldown_min=max(0.0, g("VRM_COOLDOWN_MIN", d.cooldown_min)),
                   max_buys_per_symbol=max(0, int(g("VRM_MAX_BUYS_PER_SYMBOL", d.max_buys_per_symbol))),
                   bar_stale_s=max(1.0, g("VRM_BAR_STALE_SECONDS", d.bar_stale_s)))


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


def chart_frame(day: pd.DataFrame, warm: pd.DataFrame | None = None) -> pd.DataFrame:
    """The day's bars with the indicator columns the conditions use (index = the day's end labels).

    day  : the day's regular-session 1-minute OHLCV bars (end labels), from the open
    warm : the previous trading day's last bars (r012 load_prior_day_warmup), or None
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


def judge(frame: pd.DataFrame, p: VrmParams = VrmParams(), i: int = -1) -> BarVerdict:
    """the verdict of bar i of chart_frame() (transition against bar i-1)"""
    n = len(frame)
    i = i if i >= 0 else n + i
    row = frame.iloc[i]
    ok, failed, vals = check_required(row, p)
    prev_ok = None
    # (Codex round 2) the bar before must be the minute right before this one: a missing minute (no row) = not judged
    if i >= 1 and pd.Timestamp(frame.index[i]) - pd.Timestamp(frame.index[i - 1]) == pd.Timedelta(minutes=1):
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
        exit_mode = str(getattr(cfg, "EXIT_ENGINE_MODE", "live")).strip().lower()
        if exit_mode == "live" and sell_mode == "all":
            from r024_adaptive_exit import adaptive_exit_config_for
            ec = adaptive_exit_config_for("vwap", cfg)
            if float(getattr(ec, "sl_min_pct", 0) or 0) > 0:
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

    def __init__(self, out_dir: Path, data_root: Path, date_str: str, log: Callable[[str], None], params: VrmParams,
                 max_positions: int = 3, max_entries: int = 20, tp_pct: float = 5.0, sl_pct: float = 2.5,
                 horizon_min: float = 360, exclude_funds: bool = True, close_only: bool = False,
                 order_krw: float = 0.0, daily_loss_krw: float = 0.0, adaptive_cfg=None, sell_mode: str = "all"):
        self.params = params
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
        self.signal_path = Path(out_dir) / f"vrm_signals_{date_str}.jsonl"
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

    def _restore(self) -> None:
        super()._restore()
        self._restore_signals()
        if not self.out_path.is_file():
            return
        try:
            for line in self.out_path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                code = str(rec.get("code") or "")
                if rec.get("event") == "ENTRY":
                    self.buys_today[code] = self.buys_today.get(code, 0) + 1
                elif rec.get("event") == "EXIT" and rec.get("ts"):
                    self.last_exit[code] = pd.Timestamp(rec["ts"])
        except Exception as exc:
            self._safe_log(f"{TAG} restore of the re-entry counters failed ({type(exc).__name__}: {exc})")

    def _restore_signals(self) -> None:
        try:
            if not self.signal_path.is_file():
                return
            for line in self.signal_path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    rec = json.loads(line)
                    code, bar = str(rec["code"]), pd.Timestamp(rec["bar"])
                except (ValueError, KeyError, TypeError):
                    continue
                if code not in self.signal_used or bar > self.signal_used[code]:
                    self.signal_used[code] = bar
        except Exception as exc:
            self._safe_log(f"{TAG} restore of the used signals failed ({type(exc).__name__}: {exc})")

    def _use_signal(self, code: str, bar_end: pd.Timestamp, now: datetime, outcome: str) -> None:
        """the signal bar is spent (whatever the outcome): memory first, then the file (a write failure is logged, the memory
        still blocks it in this process)"""
        self.signal_used[code] = pd.Timestamp(bar_end)
        try:
            self.signal_path.parent.mkdir(parents=True, exist_ok=True)
            with self.signal_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"code": code, "bar": pd.Timestamp(bar_end).isoformat(),
                                     "at": pd.Timestamp(now).isoformat(timespec="seconds"), "outcome": outcome},
                                    ensure_ascii=False) + "\n")
        except Exception as exc:
            self._safe_log(f"{TAG} {code} used-signal record failed ({type(exc).__name__}: {exc})")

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
                        self._safe_log(f"{TAG} {code} history source failed ({type(exc).__name__}: {exc}) - asked again")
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
            self._safe_log(f"{TAG} {code} history fill failed: {type(exc).__name__}: {exc}")
            self._fill_pending[code] = True    # not judged on a frame that may miss bars from the open
            return store

    def _warm_of(self, code: str, now: datetime) -> pd.DataFrame | None:
        if code not in self._warm:
            w = None
            if self.warmup_source is not None:
                try:
                    w = self.warmup_source(code, now)
                except Exception as exc:
                    self._safe_log(f"{TAG} {code} warm-up failed ({type(exc).__name__}: {exc})")
                    w = None
            if w is None:          # not cached: asked again on the next bar (r003 retries a missing base price itself)
                return None
            self._warm[code] = w
        return self._warm[code]

    def _check_entry(self, code: str, name: str, now: datetime, price: float, store: pd.DataFrame, group: str = "watch",
                     block: str | None = None, session: str = "regular") -> None:
        p = self.params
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
        # (Codex round 1) one use per signal bar, also across a restart (a cancelled or blocked signal is not tried again)
        if self.signal_used.get(code) is not None and self.signal_used[code] >= bar_end:
            info["used_at"] = self.signal_used[code].strftime("%H:%M")
            self._stage(code, "signal_used")
            return
        # (Codex round 1) the order is on the NEXT bar only: once that bar is over too, the signal is dropped
        if age >= NEXT_BAR_S:
            self._use_signal(code, bar_end, now, "late")
            self._stage(code, "late")
            self.log(f"{TAG} {code}_{name} | 신호 {bar_end:%H:%M} - 다음 봉이 지나 매수 안 함 (경과 {age:.0f}초)")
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
            self.log(f"{TAG} {code}_{name} | 신호 {bar_end:%H:%M} - 매수 안 함 ({why})")
            return
        last = self.last_exit.get(code)
        if last is not None and p.cooldown_min > 0 and pd.Timestamp(now) < last + pd.Timedelta(minutes=p.cooldown_min):
            info["last_exit"] = last.strftime("%H:%M:%S")
            self._use_signal(code, bar_end, now, "cooldown")
            self._stage(code, "cooldown")
            self.log(f"{TAG} {code}_{name} | 신호 {bar_end:%H:%M} - 재진입 대기 (청산 {last:%H:%M} + {p.cooldown_min:g}분)")
            return
        if self.buys_today.get(code, 0) >= p.max_buys_per_symbol:
            info["buys_today"] = self.buys_today.get(code, 0)
            self._use_signal(code, bar_end, now, "max_buys")
            self._stage(code, "max_buys")
            self.log(f"{TAG} {code}_{name} | 신호 {bar_end:%H:%M} - 오늘 이 종목 {self.buys_today.get(code, 0)}회 매수 (상한 {p.max_buys_per_symbol})")
            return
        # the order moment: the VWAP gap again with the live price
        gap_now = vwap_gap_pct(price, v.values["vwap"])
        info["gap_live"] = round(gap_now, 4) if gap_now == gap_now else None
        if not (gap_now == gap_now and p.vwap_gap_min - 1e-9 <= gap_now <= p.vwap_gap_max + 1e-9):
            self._use_signal(code, bar_end, now, "gap_recheck")
            self._stage(code, "gap_recheck")
            self.log(f"{TAG} {code}_{name} | 신호 {bar_end:%H:%M} - 주문 전 VWAP 이격 재확인 실패 "
                     f"(현재가 {price:,.0f} VWAP {v.values['vwap']:,.1f} 이격 {gap_now:+.2f}%)")
            return
        vals = v.values
        reason = (f"VRM_gap={vals['gap']:+.2f}%/live{gap_now:+.2f}%_RSI={vals['rsi']:.1f}>SIG={vals['rsi_sig']:.1f}"
                  f"_MACD={vals['macd']:.2f}_H={vals['hist']:.2f}")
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
                self.log(f"{TAG} {code}_{name} | 신호 {bar_end:%H:%M} - 주문 시각 {wall:%H:%M:%S} 다음 봉 지남 / 마감 - 매수 안 함")
                return
        before = self.entries.get(group, 0)
        self._use_signal(code, bar_end, now, "order")
        self._open_position(code, name, now, price, group, session, prob=None, threshold=None, reason=reason, model_id=MODEL_ID)
        if self.entries.get(group, 0) > before:
            self.buys_today[code] = self.buys_today.get(code, 0) + 1


def make_runner(cfg, out_dir: Path, date_str: str, log: Callable[[str], None], confirm_delay_s: float = 2.0,
                quote_source: Callable[[str], float | None] | None = None):
    """The runner r003 uses, or None. VRM_ENABLED True + VRM_MODE paper -> trading (no orders); off with today's paper positions
    still open -> a close-only runner. VRM_MODE live is refused (no real-order path; user 2026-12-20). No stop loss in the VWAP
    sell settings -> refused. Never raises."""
    try:
        out_dir = Path(out_dir)
        r022.settle_earlier_days(out_dir, Path(cfg.TICK_DATA_DIR), date_str, lambda m: log(str(m).replace(r022.TAG, TAG)),
                                 True, prefix=FILE_PREFIX)
        r022.close_today_after_close(out_dir, Path(cfg.TICK_DATA_DIR), date_str, lambda m: log(str(m).replace(r022.TAG, TAG)),
                                     prefix=FILE_PREFIX, quote=quote_source, nxt_open=False)
        enabled = getattr(cfg, "VRM_ENABLED", False) is True
        mode = str(getattr(cfg, "VRM_MODE", "paper")).strip().lower()
        close_only = False
        if enabled and mode != "paper":
            log(f"{TAG} VRM_MODE={mode!r} refused - only 'paper' exists (real orders need the user's approval) - no new buys")
            enabled = False
        if enabled:
            ok, why = stop_loss_ready(cfg)
            if not ok:
                log(f"{TAG} refused - no stop loss in the VWAP sell settings ({why}) - no new buys")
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
            max_positions=int(lim.get("positions") or getattr(cfg, "VWAP_TRADE_MAX_POSITIONS", 3)),
            max_entries=int(lim.get("entries") or getattr(cfg, "VWAP_TRADE_MAX_ENTRIES_PER_DAY", 20)),
            tp_pct=float(getattr(cfg, "VWAP_TRADE_TP_PCT", 5.0)), sl_pct=float(getattr(cfg, "VWAP_TRADE_SL_PCT", 2.5)),
            horizon_min=float(getattr(cfg, "VWAP_TRADE_HORIZON_MIN", 360)),
            exclude_funds=bool(getattr(cfg, "VWAP_TRADE_EXCLUDE_FUNDS", True)), close_only=close_only,
            order_krw=float(lim.get("order") or getattr(cfg, "VWAP_PAPER_ORDER_KRW", 500_000)),
            daily_loss_krw=float(lim.get("loss") or getattr(cfg, "VWAP_PAPER_DAILY_LOSS_KRW", 150_000)),
            adaptive_cfg=adaptive_cfg, sell_mode=sell_mode)
        runner._adaptive_tick_dir = Path(cfg.TICK_DATA_DIR)
        runner._adaptive_data_dir = Path(getattr(cfg, "RUNTIME_DATA_DIR", out_dir.parent))
        runner.trace_enabled = True
        runner.day_close = True
        runner.tick_feed = r022.CollectorTickFeed(Path(cfg.TICK_DATA_DIR) / date_str, date_str, confirm_delay_s)
        runner.nxt_feed = None
        runner.collector_feed = None
        if not close_only:
            lab = runner._label()
            log(f"{TAG} paper mode enabled (no orders) | window {params.start:%H:%M}~{params.end:%H:%M} | gap {params.vwap_gap_min:g}~"
                f"{params.vwap_gap_max:g}% RSI {params.rsi_min:g}~{params.rsi_max:g} | cooldown {params.cooldown_min:g}min "
                f"max {params.max_buys_per_symbol}/symbol | max_positions={runner.max_positions} max_entries={runner.max_entries} | "
                f"exits {'r024 engine (vwap)' if adaptive_cfg is not None else 'fixed'} +{lab['tp']:g}% / -{lab['sl']:g}% / "
                f"{lab['horizon']:g}min | out={runner.out_path}")
        return runner
    except Exception as exc:
        log(f"{TAG} init failed, VWAP recovery momentum disabled: {type(exc).__name__}: {exc}")
        return None


__all__ = ["VrmParams", "VrmPaperRunner", "REQUIRED", "REQUIRED_KO", "chart_frame", "check_required", "judge", "trace_fields",
           "failed_ko", "vwap_gap_pct", "stop_loss_ready", "make_runner", "TAG", "FILE_PREFIX", "TRACE_STRATEGY"]
