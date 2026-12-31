# -*- coding: utf-8 -*-
"""Per-method symbol selection after the close (user request 2026-11-30): besides the g002 picks (the rule trade's "Select" list),
choose 50 symbols for the VWAP trade and 50 for the Edge AI trade from the same day's g001 data, none of them in two lists.

    Select  = the g002 picks (decided first, unchanged)
    VWAP    = completed regular-session reference bars and minimum coverage, at least 70% of measured closes above their running VWAP,
              last continuous close above VWAP, VWAP rising from one hour after the open, turnover >= 3 bn KRW, price >= 1,000
              and below the upper-limit cutoff against a valid previous close; ranked by above-VWAP share, then turnover
    Edge AI = the Edge AI trade model (runtime edge_ai/trade, else the filter model) run on the day's 1-minute bars at every bar
              where the live entry trigger fires (the same points and features as the training set, g013 build_symbol_day):
              ranked by the number of bars whose probability reached the model threshold, then the mean of the 3 best
              probabilities (a "no trade" model - threshold 1.0 - ranks by probability only). Pool: the 300 symbols with the
              largest turnover after the same price / turnover / fund filters
    overlap = Select first; a symbol both VWAP and Edge AI want goes to the list where it ranks higher (rank / list length), the
              other list takes its next candidate - every list keeps up to 50

Outputs in the scan's data folder: _D_vwap_picks.txt, _D_edgeai_picks.txt ("code,name" per line, rank order - the same format
as _D_picks.txt) and _D_method_selection.md (the metrics of every listed symbol). Nothing here trades: r031 / r016 `targets`
turn the lists into r004 and the per-method target lists (sizes there), AutoBotHtsH shows them as watchlist tabs.

Usage:
    python g060_method_selection.py --date 20261130 [--workers 4] [--picks-file ...]
    (g002 calls run() after it wrote the picks)

Update log:
- [2026-12-31] type=feat owner=claude
    summary: (사용자 edge-paper-dual-policy-20261231) Edge AI 점수 계산에 VWAP 특징 전달 (모델 버전이 v4 일 때만 쓰임)
    impact: Edge AI 선별 점수
- [2026-12-21] type=feat owner=claude
    summary: 사용자 요청 "VWAP 관심종목이 2개뿐 - 최대 20개가 될 수 있도록" - VWAP 목록 = 엄격 통과(지금 조건 그대로) 먼저, 남는 자리를
      보충 후보로 채움: 하드 조건(데이터 · 가격 · 거래대금 · 수집률 · 전일 종가 · 상한가 · 호가 비용 · 200일선) 통과 + 종가 > VWAP 이고
      VWAP 위 비율 / VWAP 상승만 못 미친 종목, VWAP 위 비율 순 (VWAP_FILL_ABOVE_MIN 50% 이상). 목록 크기는 r031 이 자름 (VWAP 최대 20).
      보고서 "보충" 표시. _D_edgeai_reserve.txt (Edge AI 순위에서 목록 밖 다음 30종목 - 09:30 재평가 r040 의 예비).
    impact: scanner (VWAP 목록 종목 수 증가, 주문 없음 - r016 targets 적용 때 반영)
    compatibility: backward-compatible (파일 추가, 엄격 통과 종목 순서 그대로 앞)
- [2026-12-20] type=feat owner=claude
    summary: (사용자) Edge AI 후보 풀에도 호가 비용 필터 - r001 EDGE_MAX_TICK_PCT (Edge AI 매수 필터와 같은 키, 0 = 끔): 종가 1틱 비율이
      기준 이상인 종목은 풀에 넣지 않는다 (매수 필터가 어차피 막는 종목이 목록 자리를 차지하지 않게, 12-18 재선별에서 50 중 18종목).
    impact: scanner (Edge AI 목록 종목 변경, 주문 없음)
    compatibility: backward-compatible (EDGE_MAX_TICK_PCT 0 이면 이전과 같음)
- [2026-12-20] type=feat owner=claude
    summary: (사용자) VWAP 후보 호가 비용 필터 - r001 VWAP_SELECT_MAX_TICK_PCT(기본 0.13, 0 = 끔): 대상일 종가에서 1틱 / 가격 % 가 이 값
      이상이면 VWAP 목록에서 빼고(제외 사유 tick_cost, 다른 조건을 모두 통과한 종목만 셈) 다음 순위가 채운다. 판정은 r011.tick_cost_over
      (Edge AI EDGE_MAX_TICK_PCT 와 같은 계산). 근거 .ai-handoff/buy-signal-3way-20261220.md (VWAP 57일 시뮬 시험 구간 건당 +0.14%p).
    impact: scanner (VWAP 목록 종목 변경, 주문 없음 - r016 targets 로 적용할 때 반영)
    compatibility: backward-compatible (0 이면 이전과 같음, vwap_ok / rank_vwap 의 max_tick_pct 기본 0)
- [2026-12-12] type=feat owner=claude
    summary: (사용자) 종가 > 200일선 필수 - VWAP / Edge AI 후보에서 대상일 종가가 200일 단순이동평균 이하이거나 일봉 200개 미만(또는
      일봉 마지막 행이 대상일이 아님)인 종목 제외. r001 SELECT_ABOVE_MA200 (기본 True, g002 와 같은 키). 제외 수는 로그와 보고서에.
    impact: scanner (후보 수 감소, 주문 없음)
    compatibility: backward-compatible (SELECT_ABOVE_MA200=False 면 이전과 같음)
- [2026-12-01] type=fix owner=claude
    summary: 검토 - 관리종목 / 거래정지(g001 _stock_basic_info_cache.json) 제외, 목록 첫 줄 `# picks=<picks 파일 sha1 16자> status=..`
      (r016 이 다른 picks 로 만든 목록을 섞지 않게, 빈 목록의 이유), 목록은 임시 파일 -> 교체. assign: 소유 방식이 잘라낸 공유
      종목은 다른 쪽이 받음(양방향, 전에는 VWAP -> Edge AI 만).
    impact: scanner (주문 없음)
    compatibility: backward-compatible (머리줄은 "code,name" 을 읽는 쪽이 건너뜀)
- [2026-11-30] type=feat owner=claude
    summary: 신규 - 매매 방식별 대상 종목 선별 (사용자 요청 2026-11-30): Select(g002 picks) 우선, VWAP 50(1분봉 VWAP 위 비율 70% 이상 ·
      VWAP 오름세 · 거래대금), EdgeAI 50(Edge AI 매매 모델 확률, 학습과 같은 진입 트리거 지점), 겹치면 순위가 높은 쪽에 배정.
    impact: scanner (선별 파일 추가 - r031 split 구성과 AutoBotHtsH 관심종목 탭이 읽음, 주문 없음)
    compatibility: backward-compatible (새 파일만 추가, 기존 _D_picks.txt 그대로)
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import date as dt_date, datetime, time as dt_time, timedelta
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "live_trading"))
sys.path.insert(0, str(HERE))

import contextlib as _ctx  # noqa: E402
import io as _io  # noqa: E402

# quiet: every scoring process imports this module, and r001 prints its applied overrides on import
with _ctx.redirect_stdout(_io.StringIO()):
    import r001_define_config as cfg  # noqa: E402
from r014_market_calendar import DEFAULT_CLOSE, DEFAULT_OPEN, session_hours  # noqa: E402

N_PER_METHOD = 50
MIN_TURNOVER = 3e9          # KRW of the day's regular session (sum close x volume of the 1-minute bars)
MIN_PRICE = 1000.0
VWAP_ABOVE_MIN = 0.70
VWAP_MIN_COVERAGE = 0.90
# [2026-12-21] (user: VWAP list up to 20) fill candidates after the strict passes: every hard check, close > VWAP, above share >= this
VWAP_FILL_ABOVE_MIN = 0.50
EDGE_RESERVE_N = 30          # [2026-12-21] Edge AI reserves (the 09:30 re-evaluation, r040)
UPPER_LIMIT_PCT = 29.5      # a close this far above the previous close = locked at the upper limit (no fills to buy)
EDGE_POOL_MAX = 300
EDGE_MIN_GAP = 5            # bars between two scored points of one symbol (g013 --min-gap)
EDGE_TOP_K = 3

DATA_ROOT = Path(cfg.RUNTIME_DATA_DIR)


# ---------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------
def index_files(day_dir: Path, suffix: str) -> dict[str, Path]:
    """code -> file of one data folder ("<code>_<name><suffix>")"""
    out: dict[str, Path] = {}
    if not day_dir.is_dir():
        return out
    for name in sorted(os.listdir(day_dir)):
        if name.endswith(suffix) and not name.startswith("_"):
            out.setdefault(name.split("_", 1)[0], day_dir / name)
    return out


def name_of(path: Path, suffix: str) -> str:
    stem = path.name[: -len(suffix)]
    return stem.split("_", 1)[1] if "_" in stem else stem


def read_picks(path: Path) -> list[tuple[str, str]]:
    """[(code, name)] of a "code,name" file (the format g002 writes)"""
    if not path.is_file():
        return []
    return parse_picks(path.read_text(encoding="utf-8-sig"))


def parse_picks(text: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",", 1)]
        if parts and len(parts[0]) == 6 and parts[0].isalnum():
            out.append((parts[0].upper(), parts[1] if len(parts) > 1 else parts[0]))
    return out


def write_picks(path: Path, rows: list[tuple[str, str]], header: str = "") -> None:
    """atomic; `header` = one `# k=v ...` line first (r031 reads it, every "code,name" reader skips it)"""
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    lines = ([f"# {header}"] if header else []) + [f"{c},{n}" for c, n in rows]
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, path)


def load_basic_info(data_root: Path) -> dict[str, dict]:
    """{code: {admn_item_yn, tr_stop_yn, ...}} of g001's _stock_basic_info_cache.json (data root); {} without / broken file"""
    import json

    p = Path(data_root) / "_stock_basic_info_cache.json"
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return raw if isinstance(raw, dict) else {}


def prev_close_of(daily_file: Path | None, date: str) -> float | None:
    if daily_file is None:
        return None
    try:
        d = pd.read_csv(daily_file, encoding="utf-8-sig", usecols=["date", "close"], dtype={"date": str})
    except Exception:
        return None
    d = d[d["date"].str.slice(0, 8) < date]
    if d.empty:
        return None
    v = pd.to_numeric(d["close"], errors="coerce").iloc[-1]
    return float(v) if v and math.isfinite(v) and v > 0 else None


MA200_PERIOD = 200   # [2026-12-12] (user) 종가 > 200일선 (g002 MA200_PERIOD 와 같은 값)


def ma200_state(daily_file: Path | None, date: str) -> str:
    """[2026-12-12] "ok" = 일봉 마지막 행이 `date` 이고 그 종가 > 마지막 200개 종가 평균. "below_ma200" = 종가 <= 200일선.
    "ma200_unknown" = 파일 없음 / 읽기 실패 / 마지막 행이 대상일 아님 / 종가 200개 미만 또는 빈 값 (판단 불가 -> 제외)."""
    if daily_file is None:
        return "ma200_unknown"
    try:
        d = pd.read_csv(daily_file, encoding="utf-8-sig", usecols=["date", "close"], dtype={"date": str})
    except Exception:
        return "ma200_unknown"
    # [2026-12-12] (Antigravity) the same rows as g002 _load_daily_csv: sorted, up to `date`, the last one must be `date`
    d = d.assign(day=d["date"].astype(str).str.slice(0, 8)).sort_values("day")
    d = d[d["day"] <= date]
    if len(d) < MA200_PERIOD or d["day"].iloc[-1] != date:
        return "ma200_unknown"
    c = pd.to_numeric(d["close"], errors="coerce").iloc[-MA200_PERIOD:]
    if c.isna().any() or not (np.isfinite(c) & (c > 0)).all():   # inf / 0 close = unknown (as g002 _ma200_of)
        return "ma200_unknown"
    return "ok" if float(c.iloc[-1]) > float(c.mean()) else "below_ma200"


# ---------------------------------------------------------------------------
# VWAP
# ---------------------------------------------------------------------------
class VwapWindow(NamedTuple):
    open_time: dt_time
    eval_from: dt_time
    anchor: dt_time
    end: dt_time
    last_hour_from: dt_time
    minutes: int
    last_hour_minutes: int


def vwap_window(hours: tuple[dt_time, dt_time] | None) -> VwapWindow | None:
    if hours is None:
        return None
    start, close = (datetime.combine(dt_date(2000, 1, 1), t) for t in hours)
    end = close - timedelta(minutes=10)
    eval_from = start + timedelta(minutes=5)
    anchor = start + timedelta(hours=1)
    if end < anchor:
        return None
    last_hour_from = max(eval_from, end - timedelta(hours=1))
    return VwapWindow(start.time(), eval_from.time(), anchor.time(), end.time(), last_hour_from.time(),
                      (end - eval_from) // timedelta(minutes=1), (end - last_hour_from) // timedelta(minutes=1))


STANDARD_VWAP_WINDOW = vwap_window((DEFAULT_OPEN, DEFAULT_CLOSE))


def session_bars(minute_file: Path, date: str, window: VwapWindow | None = None) -> pd.DataFrame | None:
    """regular-session 1-minute bars (minute-END labels) of the g001 10s file - the bars the live strategies see"""
    from g013_edge_ai_dataset import load_minute_bars
    from r011_edge_ai import session_raw_1min

    raw = load_minute_bars(minute_file)
    day = pd.Timestamp(date)
    if window is None:
        return session_raw_1min(raw, day)
    return session_raw_1min(raw, day, open_time=window.open_time, last_bar=window.end)


def vwap_metrics(raw: pd.DataFrame | None, prev_close: float | None, window: VwapWindow = STANDARD_VWAP_WINDOW) -> dict | None:
    """VWAP metrics of sorted, de-duplicated minute-END bars clipped to the evaluation session."""
    if raw is None or len(raw) < 30:
        return None
    c = raw["close"].to_numpy(float)
    v = raw["volume"].to_numpy(float)
    cum_v = np.cumsum(v)
    if cum_v[-1] <= 0:
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        vw = np.cumsum(c * v) / np.where(cum_v > 0, cum_v, np.nan)
    times = np.array(raw.index.time)
    mask = (times > window.eval_from) & (times <= window.end) & np.isfinite(vw)
    observed = int(mask.sum())
    if observed < 30:
        return None
    above = float(np.mean(c[mask] > vw[mask]))
    anchor = np.nonzero((times == window.anchor) & np.isfinite(vw))[0]
    vwap_10 = float(vw[anchor[0]]) if len(anchor) else float("nan")
    close, vwap = float(c[-1]), float(vw[-1])
    rise = (close / prev_close - 1.0) * 100.0 if prev_close and math.isfinite(prev_close) and prev_close > 0 else float("nan")
    return {"has_eval_end": bool(times[-1] == window.end), "above": above, "close": close, "vwap": vwap, "vwap_10": vwap_10,
            "coverage": observed / window.minutes,
            "late_coverage": int(np.count_nonzero(mask & (times > window.last_hour_from))) / window.last_hour_minutes,
            "turnover": float(np.nansum(c * v)),
            "rise_pct": rise, "close_vs_vwap_pct": (close / vwap - 1.0) * 100.0 if vwap > 0 else float("nan")}


def vwap_ok(m: dict | None, max_tick_pct: float = 0.0) -> tuple[bool, str]:
    """[2026-12-20] max_tick_pct > 0: the close where one tick is that % of the price or more fails last ("tick_cost")"""
    if m is None:
        return False, "no_bars"
    if not m["has_eval_end"]:
        return False, "missing_eval_end"
    if not math.isfinite(m["vwap_10"]):
        return False, "missing_vwap_anchor"
    if m["close"] < MIN_PRICE:
        return False, "price"
    if m["turnover"] < MIN_TURNOVER:
        return False, "turnover"
    if min(m["coverage"], m["late_coverage"]) < VWAP_MIN_COVERAGE:
        return False, "sparse_bars"
    if not math.isfinite(m["rise_pct"]):
        return False, "missing_prev_close"
    if m["rise_pct"] >= UPPER_LIMIT_PCT:
        return False, "upper_limit"
    if m["above"] < VWAP_ABOVE_MIN:
        return False, "above_ratio"
    if not m["close"] > m["vwap"]:
        return False, "close_below_vwap"
    if not m["vwap"] > m["vwap_10"]:
        return False, "vwap_not_rising"
    if max_tick_pct and max_tick_pct > 0:   # [2026-12-20] (user) r001 VWAP_SELECT_MAX_TICK_PCT
        from r011_edge_ai import tick_cost_over
        if tick_cost_over(m["close"], max_tick_pct) is not None:
            return False, "tick_cost"
    return True, ""


def _tick_limit(key: str) -> float:
    """[2026-12-20] an r001 tick cost limit in % (live_overrides applied); unreadable / not positive = 0 (off)"""
    try:
        v = float(getattr(cfg, key, 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return v if math.isfinite(v) and v > 0 else 0.0


def vwap_tick_max() -> float:
    """[2026-12-20] r001 VWAP_SELECT_MAX_TICK_PCT"""
    return _tick_limit("VWAP_SELECT_MAX_TICK_PCT")


def edge_tick_max() -> float:
    """[2026-12-20] (user) r001 EDGE_MAX_TICK_PCT - the Edge AI buy filter's own key, so the list never holds what it cannot buy"""
    return _tick_limit("EDGE_MAX_TICK_PCT")


def rank_vwap(cands: dict[str, dict], max_tick_pct: float = 0.0) -> list[str]:
    """codes that pass, by the above share then turnover"""
    ok = [c for c, m in cands.items() if vwap_ok(m, max_tick_pct)[0]]
    return sorted(ok, key=lambda c: (-round(cands[c]["above"], 4), -cands[c]["turnover"], c))


def vwap_fill_ok(m: dict | None, max_tick_pct: float = 0.0) -> bool:
    """[2026-12-21] (user: VWAP list up to 20) a fill candidate: fails the strict list only on the above share (>= VWAP_FILL_ABOVE_MIN)
    and / or the VWAP rise; every data / price / turnover / limit / tick check passes and the close is above the VWAP"""
    ok, why = vwap_ok(m, max_tick_pct)
    if ok or why not in ("above_ratio", "vwap_not_rising"):
        return False
    if not (m["above"] >= VWAP_FILL_ABOVE_MIN and m["close"] > m["vwap"]):
        return False
    if max_tick_pct and max_tick_pct > 0:   # vwap_ok stopped before the tick check
        from r011_edge_ai import tick_cost_over
        if tick_cost_over(m["close"], max_tick_pct) is not None:
            return False
    return True


def rank_vwap_fill(cands: dict[str, dict], max_tick_pct: float = 0.0) -> list[str]:
    """[2026-12-21] the fill candidates, by the above share then turnover (after every strict pass)"""
    ok = [c for c, m in cands.items() if vwap_fill_ok(m, max_tick_pct)]
    return sorted(ok, key=lambda c: (-round(cands[c]["above"], 4), -cands[c]["turnover"], c))


# ---------------------------------------------------------------------------
# Edge AI
# ---------------------------------------------------------------------------
_MODEL = None
_CONFIG = None


def _edge_snapshot() -> tuple[Path, str | None]:
    from r011_edge_ai import TRADE_MODEL_SUBDIR

    root = Path(getattr(cfg, "EDGE_AI_DIR", Path(cfg.RUNTIME_ROOT) / "edge_ai"))
    trade_dir = root / TRADE_MODEL_SUBDIR
    model_dir = trade_dir if (trade_dir / "current_meta.json").is_file() else root
    try:
        return model_dir, (model_dir / "current_meta.json").read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return model_dir, None


def _init_worker(snapshot: tuple[Path, str | None]) -> None:
    global _MODEL, _CONFIG
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        from r011_edge_ai import EdgeAIModel, build_strategy_config
    _MODEL = EdgeAIModel.from_snapshot(*snapshot)
    _CONFIG = build_strategy_config(cfg)


def edge_score(task: tuple[str, str, str, str | None]) -> tuple[str, dict | None]:
    """(code, {n_pass, top_mean, max, points, threshold, model_id}) - the probabilities at the bars where the live entry trigger
    fires, with the training set's features (g013 build_symbol_day without the labels)"""
    code, date, minute_file, daily_file = task
    if _MODEL is None:
        _init_worker(_edge_snapshot())
    if _MODEL.booster is None:
        return code, {"error": _MODEL.error}
    try:
        from g013_edge_ai_dataset import ENTRY_END, ENTRY_START, TRIGGER_CACHE_BARS, load_minute_bars, offline_feature_frames
        from r011_edge_ai import (MIN_SESSION_BARS, NO_TRADE_THRESHOLD, completed_3min, compute_features, daily_features_from_frame, fast_indicators,
                                  hybrid_trigger_with_context, session_raw_1min, valid_prob, vwap_features)

        raw = session_raw_1min(load_minute_bars(Path(minute_file)), pd.Timestamp(date))
        if raw is None or len(raw) < MIN_SESSION_BARS + 2:
            return code, None
        m1 = fast_indicators(raw)
        m3_all = completed_3min(m1)
        daily = pd.read_csv(daily_file, encoding="utf-8-sig", dtype={"date": str}) if daily_file else None
        daily_feats = daily_features_from_frame(daily, date)
        prev_close = float("nan")
        if daily is not None and not daily.empty:
            d = daily[daily["date"].astype(str).str.slice(0, 8) < date]
            if not d.empty:
                prev_close = float(pd.to_numeric(d["close"], errors="coerce").iloc[-1])
        o = m1["open"].to_numpy(float)
        c = m1["close"].to_numpy(float)
        v = m1["volume"].to_numpy(float)
        mid = m1["BB_MIDDLE"].to_numpy(float)
        times = m1.index.time
        cum_pv, cum_v = np.cumsum(c * v), np.cumsum(v)
        probs: list[float] = []
        threshold = None
        model_id = None
        last = -10**9
        for i in range(MIN_SESSION_BARS - 1, len(m1) - 1):
            if times[i] < ENTRY_START or times[i] > ENTRY_END or i - last < EDGE_MIN_GAP or not c[i] > mid[i]:
                continue
            now = m1.index[i]
            info: dict = {}
            ok, _reason = hybrid_trigger_with_context(m1.iloc[max(0, i + 1 - TRIGGER_CACHE_BARS): i + 1],
                                                      m3_all[m3_all.index <= now] if m3_all is not None else None, float(c[i]), info)
            if not ok:
                continue
            frames = offline_feature_frames(raw, m1, m3_all, i)
            if frames is None:
                continue
            vwap = cum_pv[i] / cum_v[i] if cum_v[i] > 0 else float("nan")
            feats = compute_features(frames[0], frames[1], now, float(c[i]), prev_close, o[0], vwap, daily_feats, _CONFIG,
                                     trigger_info=info, vwap_feats=vwap_features(m1.iloc[: i + 1]))
            p, meta = _MODEL.predict_with_meta(feats)
            if p is None or not valid_prob(p):
                continue
            probs.append(float(p))
            t = meta.get("threshold")
            threshold = float(t) if valid_prob(t) else None
            model_id = meta.get("model_id")
            last = i
        if not probs:
            return code, {"points": 0, "n_pass": 0, "top_mean": 0.0, "max": 0.0, "threshold": threshold, "model_id": model_id}
        top = sorted(probs, reverse=True)[:EDGE_TOP_K]
        n_pass = sum(1 for p in probs if threshold is not None and threshold < NO_TRADE_THRESHOLD and p >= threshold)
        return code, {"points": len(probs), "n_pass": n_pass, "top_mean": float(np.mean(top)), "max": top[0],
                      "threshold": threshold, "model_id": model_id}
    except Exception as exc:  # one bad file must not stop the selection
        return code, {"error": f"{type(exc).__name__}: {exc}"}


def rank_edge(scores: dict[str, dict]) -> list[str]:
    ok = [c for c, s in scores.items() if s and not s.get("error") and s.get("points", 0) > 0]
    return sorted(ok, key=lambda c: (-scores[c]["n_pass"], -round(scores[c]["top_mean"], 6), -scores[c]["max"], c))


# ---------------------------------------------------------------------------
# assignment
# ---------------------------------------------------------------------------
def assign(select: list[str], vwap_ranked: list[str], edge_ranked: list[str], n: int = N_PER_METHOD) -> tuple[list[str], list[str]]:
    """(vwap, edge): Select is taken out first; a code both lists want goes to the one where its relative rank (rank / list
    length) is better (ties: VWAP), the other list goes on to its next candidates. Each list keeps up to n."""
    taken = set(select)
    v = [c for c in vwap_ranked if c not in taken]
    e = [c for c in edge_ranked if c not in taken]
    rv = {c: i / max(1, len(v)) for i, c in enumerate(v)}
    re_ = {c: i / max(1, len(e)) for i, c in enumerate(e)}
    both = set(v) & set(e)
    owner = {c: ("v" if rv[c] <= re_[c] else "e") for c in both}
    # [2026-12-01] (Codex review) a shared code its owner cuts off (past its first n) goes to the other list - both ways (was: only
    # VWAP -> Edge AI); each code moves at most once, so this ends
    moved: set[str] = set()
    while True:
        v_out = [c for c in v if owner.get(c, "v") == "v"][:n]
        e_out = [c for c in e if owner.get(c, "e") == "e"][:n]
        kept = set(v_out) | set(e_out)
        free = [c for c in both if c not in kept and c not in moved]
        if not free:
            return v_out, e_out
        for c in free:
            owner[c] = "e" if owner[c] == "v" else "v"
            moved.add(c)


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
def run(date: str, data_root: Path | None = None, picks_file: Path | None = None, workers: int | None = None,
        is_excluded_name=None, log=print) -> dict:
    """Write _D_vwap_picks.txt / _D_edgeai_picks.txt / _D_method_selection.md of `date`. is_excluded_name(name) -> True drops a
    symbol from both pools (g002 passes its preferred-share / SPAC rule). Returns the lists and counts."""
    from r011_edge_ai import is_fund_product

    started = time.time()
    root = Path(data_root or DATA_ROOT)
    day = root / date
    window = vwap_window(session_hours(date))
    picks_file = Path(picks_file or day / f"_{date}_picks.txt")
    # [2026-12-01] (Codex review) the picks these lists are made from: r016 uses the lists only with the same picks file; the
    # fingerprint and the list come from one read of the file
    import hashlib
    try:
        raw = picks_file.read_bytes()
        key = hashlib.sha1(raw).hexdigest()[:16]   # = r031.file_key of the same file
    except OSError:
        raw, key = b"", "none"
    select = [c for c, _ in parse_picks(raw.decode("utf-8-sig", errors="replace"))]
    minute = index_files(day, "_10s.txt")
    dailies = index_files(day, "_daily.csv")
    if not minute:
        raise RuntimeError(f"no g001 _10s files in {day}")
    names = {c: name_of(p, "_10s.txt") for c, p in minute.items()}
    # [2026-12-01] (review) 관리종목 / 거래정지 - the same structural exclusion as g002 (g001's KIS basic-info cache at the data
    # root; without the file nothing is excluded, like g002)
    basic = load_basic_info(root)
    selected = set(select)

    def usable(code: str) -> bool:
        n = names.get(code, "")
        b = basic.get(code) or {}
        return (code not in selected and code.isdigit() and not is_fund_product(n)
                and not (is_excluded_name and is_excluded_name(n))
                and not (b.get("admn_item_yn") or b.get("tr_stop_yn")))

    # Edge AI keeps its usual session and turnover pool. VWAP follows the day's calendar on special sessions.
    metrics: dict[str, dict] = {}
    vwap_metrics_by_code: dict[str, dict] = {}
    rejects: Counter[str] = Counter()
    ma200_on = bool(getattr(cfg, "SELECT_ABOVE_MA200", True))   # [2026-12-12] (user) r001, default True
    ma200_out: Counter[str] = Counter()                          # [2026-12-12] symbols dropped by the 200-day MA rule
    tick_max = vwap_tick_max()                                   # [2026-12-20] (user) VWAP tick cost filter, 0 = off
    for code, f in minute.items():
        if not usable(code):
            continue
        if ma200_on:   # [2026-12-12] both pools: close above the 200-day MA (else no VWAP metrics, no Edge AI pool)
            st = ma200_state(dailies.get(code), date)
            if st != "ok":
                ma200_out[st] += 1
                continue
        prev_close = None
        try:
            prev_close = prev_close_of(dailies.get(code), date)
            m = vwap_metrics(session_bars(f, date), prev_close)
        except Exception:
            m = None
        if m is not None:
            metrics[code] = m
        if window is None:
            continue
        if window != STANDARD_VWAP_WINDOW:
            try:
                m = vwap_metrics(session_bars(f, date, window), prev_close, window)
            except Exception:
                m = None
        ok, reason = vwap_ok(m, tick_max)
        if not ok:
            rejects[reason] += 1
        if m is not None:
            vwap_metrics_by_code[code] = m
    vwap_ranked = rank_vwap(vwap_metrics_by_code, tick_max)
    vwap_strict = set(vwap_ranked)
    vwap_fill = rank_vwap_fill(vwap_metrics_by_code, tick_max)   # [2026-12-21] (user) after the strict passes
    vwap_ranked = vwap_ranked + [c for c in vwap_fill if c not in vwap_strict]
    if ma200_on:   # [2026-12-12]
        log(f"[G060] MA200: dropped {sum(ma200_out.values())} ({dict(ma200_out)})")
    log(f"[G060] VWAP: {len(vwap_metrics_by_code)} symbols measured, {len(vwap_strict)} pass (above >= {VWAP_ABOVE_MIN:.0%}, "
        f"tick < {tick_max or 'off'}%) + {len(vwap_ranked) - len(vwap_strict)} fill (above >= {VWAP_FILL_ABOVE_MIN:.0%}, "
        f"close > VWAP), rejected {dict(rejects)}")

    from r011_edge_ai import tick_cost_over
    edge_tick = edge_tick_max()   # [2026-12-20] (user) same limit as the Edge AI buy filter, 0 = off
    base_pool = [c for c, m in metrics.items() if m["close"] >= MIN_PRICE and m["turnover"] >= MIN_TURNOVER
                 and not (math.isfinite(m["rise_pct"]) and m["rise_pct"] >= UPPER_LIMIT_PCT)]
    pool = [c for c in base_pool if tick_cost_over(metrics[c]["close"], edge_tick) is None]
    edge_tick_out = len(base_pool) - len(pool)
    pool = sorted(pool, key=lambda c: -metrics[c]["turnover"])[:EDGE_POOL_MAX]
    tasks = [(c, date, str(minute[c]), str(dailies[c]) if c in dailies else None) for c in pool]
    scores: dict[str, dict] = {}
    workers = max(1, int(workers or min(8, (os.cpu_count() or 2))))
    snapshot = _edge_snapshot()
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(snapshot,)) as ex:
            for code, s in ex.map(edge_score, tasks, chunksize=4):
                scores[code] = s
    else:
        _init_worker(snapshot)
        for t in tasks:
            code, s = edge_score(t)
            scores[code] = s
    edge_ranked = rank_edge(scores)
    errors = sum(1 for s in scores.values() if s and s.get("error"))
    model = next((s for s in scores.values() if s and s.get("model_id")), {})
    log(f"[G060] Edge AI: pool {len(pool)} (tick >= {edge_tick or 'off'}% dropped {edge_tick_out}), scored {len(edge_ranked)}, "
        f"errors {errors}, model {model.get('model_id')} threshold {model.get('threshold')}")

    vwap, edge = assign(select, vwap_ranked, edge_ranked)
    # status: why a list is empty (r016 says it instead of a method that silently buys nothing)
    v_status = "ok" if vwap else "no_session" if window is None else "allocated_to_edge" if vwap_ranked else "none_passed"
    e_status = ("ok" if edge else "model_failed" if pool and errors >= len(pool) else "no_pool" if not pool else "none_scored")
    write_picks(day / f"_{date}_vwap_picks.txt", [(c, names.get(c, c)) for c in vwap], f"picks={key} status={v_status}")
    write_picks(day / f"_{date}_edgeai_picks.txt", [(c, names.get(c, c)) for c in edge],
                f"picks={key} status={e_status} model={model.get('model_id') or '-'} threshold={model.get('threshold')}")
    # [2026-12-21] the next Edge AI candidates outside both lists: reserves of the 09:30 re-evaluation (r040)
    _taken = set(select) | set(vwap) | set(edge)
    edge_reserve = [c for c in edge_ranked if c not in _taken][:EDGE_RESERVE_N]
    write_picks(day / f"_{date}_edgeai_reserve.txt", [(c, names.get(c, c)) for c in edge_reserve], f"picks={key} status=reserve")
    (day / f"_{date}_method_selection.md").write_text(
        render_report(date, select, vwap, edge, vwap_metrics_by_code, scores, names, len(pool), model, window, rejects,
                      ma200_out if ma200_on else None, tick_max, edge_tick, vwap_strict), encoding="utf-8")   # [2026-12-12] ma200_out, [2026-12-20] tick
    log(f"[G060] Select {len(select)} / VWAP {len(vwap)} / Edge AI {len(edge)} - {time.time() - started:.0f}s")
    return {"select": select, "vwap": vwap, "edge": edge, "vwap_pass": len(vwap_ranked), "edge_scored": len(edge_ranked),
            "model": model.get("model_id"), "threshold": model.get("threshold"),
            "ma200_dropped": dict(ma200_out), "vwap_tick_max": tick_max,   # [2026-12-12], [2026-12-20] tick limits
            "edge_tick_max": edge_tick, "edge_tick_dropped": edge_tick_out}


def render_report(date, select, vwap, edge, metrics, scores, names, pool_n, model, window=STANDARD_VWAP_WINDOW, rejects=None,
                  ma200_out=None, tick_max=0.0, edge_tick=0.0, strict=None) -> str:   # [2026-12-21] strict: None = no fill marks   # [2026-12-12] ma200_out: None = rule off, [2026-12-20] tick_max 0 = off
    f = lambda x, d=2: "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:,.{d}f}"
    lines = [f"# {date} 매매 방식별 선별 (g060)", "",
             f"- Select (규칙, g002 선별): {len(select)}종목",
             f"- VWAP: {len(vwap)}종목",
             f"- Edge AI: {len(edge)}종목 - 모델 {model.get('model_id') or '-'} (기준 {f(model.get('threshold'), 3)}), "
             f"거래대금 상위 {pool_n}종목의 진입 트리거 지점 확률 (기준 통과 횟수 -> 상위 {EDGE_TOP_K}개 평균)",
             "- 겹치는 종목: Select 우선, VWAP / Edge AI 는 순위(순위 / 목록 길이)가 더 높은 쪽", "",
             "## VWAP", ""]
    if ma200_out is not None:   # [2026-12-12] (user) both pools
        lines[-2:-2] = [f"- 200일선: VWAP / Edge AI 후보는 종가 > 200일선만 - 종가 200일선 이하 {ma200_out.get('below_ma200', 0)}, "
                        f"일봉 200개 미만 등 판단 불가 {ma200_out.get('ma200_unknown', 0)} 종목 제외", ""]
    if edge_tick:   # [2026-12-20] (user) r001 EDGE_MAX_TICK_PCT
        lines[-2:-2] = [f"- Edge AI 후보 풀: 종가에서 1틱이 가격의 {edge_tick:g}% 이상이면 제외 (Edge AI 매수 필터와 같은 기준)", ""]
    if window:
        lines += [f"- {window.eval_from:%H:%M} 직후~{window.end:%H:%M} 및 마지막 1시간 완료 봉 수집률 각각 {VWAP_MIN_COVERAGE:.0%} 이상",
                  f"- {window.anchor:%H:%M}·{window.end:%H:%M} 완료 봉 필수, VWAP 위 마감 비율 {VWAP_ABOVE_MIN:.0%} 이상, "
                  f"마감가 > VWAP, VWAP {window.anchor:%H:%M} 대비 상승",
                  f"- 거래대금 {MIN_TURNOVER / 1e8:.0f}억 이상, {MIN_PRICE:,.0f}원 이상, 유효 전일 종가 기준 상한가 근접 제외"]
        if tick_max:   # [2026-12-20] (user)
            lines.append(f"- 호가 비용: 종가에서 1틱이 가격의 {tick_max:g}% 이상이면 제외 (다음 순위가 채움)")
        # [2026-12-21] (user: up to 20)
        lines.append(f"- 보충: 엄격 통과 뒤 남는 자리는 위 하드 조건을 모두 통과하고 마감가 > VWAP 이며 VWAP 위 비율 {VWAP_FILL_ABOVE_MIN:.0%} 이상인 "
                     "종목으로 VWAP 위 비율 순 채움 (표의 '보충'). 대상 목록 크기는 구성(r031)에서 최대 20")
    else:
        lines.append("- 평가 가능한 정규장 일정 없음")
    if rejects:
        labels = {"no_bars": "분봉 부족", "missing_eval_end": "종료 봉 누락", "missing_vwap_anchor": "기준 봉 누락",
                  "sparse_bars": "수집률 부족", "missing_prev_close": "전일 종가 누락", "upper_limit": "상한가 근접",
                  "price": "가격 미달", "turnover": "거래대금 미달", "above_ratio": "VWAP 위 비율 미달",
                  "close_below_vwap": "종가 VWAP 이하", "vwap_not_rising": "VWAP 상승 미충족",
                  "tick_cost": "호가 비용(1틱 비율)"}   # [2026-12-20]
        counts = ", ".join(f"{labels.get(k, k)} {v}" for k, v in sorted(rejects.items()))
        lines.append(f"- 제외 사유별 종목 수 (첫 탈락 조건) {counts}")
    lines += ["", "| # | 종목 | VWAP 위 비율 | 전체 / 마지막 1시간 수집률 | 마감 / VWAP | 등락 | 거래대금(억) |",
              "|---|---|---|---|---|---|---|"]
    for i, c in enumerate(vwap, 1):
        m = metrics.get(c, {})
        fill = " (보충)" if strict is not None and c not in strict else ""   # [2026-12-21]
        lines.append(f"| {i} | {c} {names.get(c, '')}{fill} | {f(m.get('above', 0) * 100, 1)}% | "
                     f"{m.get('coverage', 0):.0%} / {m.get('late_coverage', 0):.0%} | {f(m.get('close_vs_vwap_pct'))}% | "
                     f"{f(m.get('rise_pct'))}% | {f(m.get('turnover', 0) / 1e8, 0)} |")
    lines += ["", "## Edge AI", "", "| # | 종목 | 기준 통과 | 상위 평균 | 최고 | 평가 지점 |", "|---|---|---|---|---|---|"]
    for i, c in enumerate(edge, 1):
        s = scores.get(c) or {}
        lines.append(f"| {i} | {c} {names.get(c, '')} | {s.get('n_pass', 0)} | {f(s.get('top_mean'), 3)} | {f(s.get('max'), 3)} | "
                     f"{s.get('points', 0)} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--date", required=True, help="scan date YYYYMMDD (the g001 data folder)")
    ap.add_argument("--workers", type=int, default=0, help="Edge AI scoring processes (0 = up to 8)")
    ap.add_argument("--picks-file", default="", help="the Select list (default <data>/D/_D_picks.txt)")
    args = ap.parse_args()
    exclude = None
    try:
        from g002_data_scan_trade_candidates import _is_preferred_or_spac_name as exclude
    except Exception:
        exclude = None
    run(args.date, picks_file=Path(args.picks_file) if args.picks_file else None, workers=args.workers or None,
        is_excluded_name=exclude)


if __name__ == "__main__":
    main()
