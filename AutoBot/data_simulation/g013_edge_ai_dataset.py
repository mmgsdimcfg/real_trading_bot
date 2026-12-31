# -*- coding: utf-8 -*-
"""Edge AI dataset builder: 1m-trigger events + triple-barrier labels from collected 1m data.

For every trade date D in runtime/data and every code in D's universe:
  1. Rebuild the real 1m bars from g001's <code>_*_10s.txt (raw_bar==1 anchors, minute-START label in the
     file -> converted to minute-END label like r003; volume x interpolation factor, same as g003).
  2. Event = bar where the primary trigger passes, evaluated like r005 _008 (r011.hybrid_trigger_with_context:
     r002 1m trigger on the last <= 200 bars + the 3m uptrend_continuation context), 09:05 <= t <= 14:50, at least
     --min-gap bars after the previous event of the same code.
  3. Features = r011.feature_frames() + compute_features() (the SAME functions r005 _028 calls live), i.e. indicators
     on the fixed FEATURE_HISTORY_BARS window; events whose window is not fully covered are skipped (live fails open).
  4. Label = triple barrier on the following bars: entry = next 1m open + slippage, TP/SL in %, time limit.
     A later bar that OPENS beyond a barrier exits at that open (gap); otherwise same-bar TP/SL ambiguity is
     resolved as SL (conservative). Net of fees/tax/slippage. y = net_ret > 0.

Universe of D (no look-ahead): codes whose 20-day average turnover over dates < D is >= --min-turnover and
price >= --min-price, common shares only; deterministic random sample of --max-codes per day, plus the
scanner picks produced the evening before (data/<prev>/_<prev>_picks.txt = what r003 trades on D).

Output: runtime/edge_ai/dataset/<tag>/events_YYYYMMDD.csv.gz (one file per day, incremental).
<tag> = v<FEATURE_VERSION>_tp_sl_h_<hash of every other generation setting>; params.json must match (no mixing).

Live feedback (--live): r005 _028 writes every live buy signal it scored to runtime/edge_ai/live/edge_ai_D.jsonl
(features as computed live + P(win)). For each such signal (first record per code and 1m bar) this labels the
outcome with the same triple barrier and recomputes the offline features at that bar, so g014 can report
(a) how the model did on REAL buy signals and (b) live-vs-offline feature drift (train/serve skew check).
Output: runtime/edge_ai/live_labeled/<tag>/live_YYYYMMDD.csv.gz.

Run:
  ~/venv/bin/python data_simulation/g013_edge_ai_dataset.py                # all days not built yet
  ~/venv/bin/python data_simulation/g013_edge_ai_dataset.py --dates 20261022 --rebuild
  ~/venv/bin/python data_simulation/g013_edge_ai_dataset.py --edge-codes 20260604 --out codes.txt   # codes a partial g001 needs

Update log:
- [2026-12-31] type=feat owner=claude
    summary: (사용자 edge-paper-dual-policy-20261231) VWAP 특징 7개를 넣어 저장 (r011 FEATURE_VERSION 4, 새 v4_ 폴더)
    impact: 학습 데이터
- [2026-12-07] type=feat owner=claude
    summary: g063 이 압축한 날짜(_archive_D.json)는 원본 종목 파일이 없으므로 만들지 않는다(날짜마다 skip 줄 대신 한 줄 요약).
      다시 쓰려면 r021 unarchive(g063 --restore)로 풀면 된다.
    impact: sim
    compatibility: backward-compatible
- [2026-12-06] type=feat owner=claude
    summary: 사용자 결정 "수동으로 지정한 익절 / 손절 / 기준값은 모두 무시, 삭제 - 학습으로 도출한 값을 사용" - 라벨의 tp / sl /
      horizon 을 g062 청산값 탐색의 선택(<edge_ai>/exit_choice.json: gate = 필터 모델, trade = 매매 모델)에서 읽는다. 앱의
      EDGE_ONLY_TP_PCT / SL_PCT / HORIZON_MIN 은 더 읽지 않는다. 선택이 아직 없을 때만 DEFAULT_LABEL(+2 / -1.77 / 400). 청산값만
      다른 새 태그는 같은 생성 설정의 다른 태그(donor)에 그날 파일이 있으면 피처를 그대로 쓰고 라벨만 다시 계산한다(피처 재계산 없음).
    impact: sim (r021 edge_ai: exit_search -> edge_dataset / trade_dataset)
    compatibility: 라벨이 바뀌면 새 데이터셋 태그 (옛 태그 그대로 둠)
- [2026-12-06] type=feat owner=claude
    summary: 사용자 요청 "Edge AI 학습에 필요한 데이터만 수집" (실험: 하루 학습 종목 50 -> 116개에서 OOS AUC 0.711 -> 0.712 로
      변화 없음, 수집은 3260종목 40분 중 학습에 쓰는 건 150종목). --edge-codes D --out F: D 의 universe 와 다음 거래일의
      universe(그날은 D 폴더의 daily.csv 를 읽는다)의 합집합을 F 에 쓴다 - g001 --codes-file 의 입력. g001 의 일부 수집 표시
      (_g001_done.json scope=codes, failed 0)도 완료로 보되, build_day 는 그날 universe 가 그 날짜(와 이전 폴더가 일부
      수집이면 그 폴더)의 codes 에 다 들어 있을 때만 저장한다(빠진 종목이 있으면 저장 안 함, 사유 출력 - 조용히 작은 날이
      되지 않게). 거래대금 패널은 일부 수집 폴더를 건너뛴 가장 최근 폴더에서 만든다.
    impact: sim (r021 backfill --edge-only)
    compatibility: backward-compatible (전체 수집 날짜의 동작과 데이터셋 태그 불변)
- [2026-11-27] type=feat owner=claude
    summary: Edge AI 재설계 (2) 실전 재현 라벨 - --live-label: --tp / --sl / --horizon 을 실제 쓰는 청산값(live_label: r001
      EDGE_ONLY_TP_PCT / EDGE_ONLY_SL_PCT / EDGE_ONLY_HORIZON_MIN, 0 이면 +2 / -1.77 / 400)으로 만든다. 전에는 Edge AI 매매는
      +3 / -1.27 / 300 인데 라벨은 +2 / -1.77 / 400 이었다. Edge AI 매매 모델(g014 --role trade)의 데이터셋.
    impact: sim (r021 trade_dataset 단계 - 청산값이 바뀌면 새 태그 폴더를 처음부터 만든다)
    compatibility: backward-compatible (플래그 없는 호출은 그대로 - 규칙 매매 필터 모델의 데이터셋)
- [2026-11-12] type=feat owner=claude
    summary: 라벨에 "손절 전 상승폭" 열 추가(run_mfe_pct / run_stopped / run_tp_bars / y_tp). 사용자 요청: 매수 후 +2~5% 상승이
      실제로 나온 진입을 학습. 시간 제한/익절 없이 진입 후 FORCE_EXIT 까지 보되 -sl 손절에 먼저 닿으면 거기서 끝난다
      (손절 봉의 고가는 세지 않음 - 보수적). y_tp = run_mfe_pct >= tp. 기존 열(y, net_ret 등)은 그대로.
    impact: sim (g014 --target y_tp)
    compatibility: backward-compatible (열 추가. 옛 데이터셋에는 없으므로 y_tp 학습은 새 태그로 다시 만든 뒤)
- [2026-11-10] type=fix owner=claude
    summary: g001 완료 표식이 유효한 날(reason=ok)은 30분 무수정 대기 없이 확정 - postclose가 g001 직후 g013을 돌리면
      방금 수집한 날이 조용히 빠지던 문제. 30분 규칙에 걸린 날도 skip 사유를 출력.
    impact: sim (r021 postclose/edge_ai, g015)
    compatibility: backward-compatible (표식 없는 옛 날짜는 기존 규칙)
- [2026-11-02] type=fix owner=claude
    summary: 날짜 확정 조건에 g001 완료 표식(_g001_done.json, failed==0) 추가 - 20261103부터 표식 없는 날짜는
      "g001 미완료"로 건너뛰고 다음 실행에서 다시 본다(Codex 검토: 30분 무수정만으로는 중단/재실행 중인 날을 불완전한
      채 확정). 표식은 scope=full, failed=0(정수)이어야 하고, g001이 날짜 폴더 잠금(.g001.lock)을 쥐고 있으면 건너뜀.
      잘못된 표식은 그 날짜만 건너뛴다. 그 이전 날짜는 표식이 없으므로 기존 30분 규칙 유지.
      build_day는 읽기 전후 원본 상태(잠금/표식/10s 최신 수정 시각)를 비교해 그 사이 g001이 다시 쓰기 시작했으면
      결과 파일을 확정하지 않는다(events=-1, 다음 실행에서 재시도) - g001을 막지 않는 낙관적 검사.
    impact: sim (g015 cron)
    compatibility: backward-compatible (20261102 이전 날짜 동작 불변)
- [2026-10-26] type=feat owner=claude
    summary: 신규 - Edge AI(LightGBM 메타 라벨링) 학습 데이터 생성기.
    impact: sim
    compatibility: backward-compatible
- [2026-10-27] type=fix owner=claude
    summary: Codex 1차 리뷰 반영 - 고정 히스토리 창 피처(r011 v2), _008과 같은 3분 continuation 트리거, 시가 갭의
      TP/SL 우선 처리, 데이터셋 태그에 생성 설정 해시 + params.json 불일치 시 증분 생성 거부.
    impact: sim (v1 데이터셋과 별도 폴더)
    compatibility: backward-compatible
- [2026-10-27] type=fix owner=claude
    summary: 장중 실행 시 오늘 폴더(daily.csv 없음)를 최신 폴더로 잡아 빈 거래대금 패널을 캐시 -> KeyError 'amount'.
      daily.csv가 있는 가장 최근 폴더 사용 + 빈 패널은 캐시하지 않고 오류.
    impact: sim
    compatibility: backward-compatible
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
import r019_platform as r019  # noqa: E402  [2026-11-10] Linux/Windows file locks

import r001_define_config as cfg  # noqa: E402
from r008_strategy_v2 import krx_tick_size  # noqa: E402
from r011_edge_ai import (  # noqa: E402
    DEFAULT_CRASH_OPEN_GAP_PCT, FEATURE_HISTORY_BARS, FEATURE_NAMES, FEATURE_VERSION, MIN_SESSION_BARS, vwap_feature_table, vwap_features,
    build_strategy_config, completed_3min, compute_features, compute_market_features, daily_features_from_frame,
    fast_indicators, feature_frames, find_prev_data_dir, history_window_start,
    hybrid_trigger_with_context, is_market_crash_open, prev_close_from_daily, session_raw_1min,
)

DATA_ROOT = Path(cfg.RUNTIME_DATA_DIR)
EDGE_AI_DIR = Path(getattr(cfg, "EDGE_AI_DIR", Path(cfg.RUNTIME_ROOT) / "edge_ai"))
FEE_RATE = 0.00015
SELL_TAX_RATE = 0.0020
ENTRY_START = pd.Timestamp("09:05").time()
ENTRY_END = pd.Timestamp("14:50").time()
FORCE_EXIT = pd.Timestamp("15:15").time()
TRIGGER_CACHE_BARS = 200   # r003 1m cache cap (_merge_bar_frame) - the live trigger never sees more history
GEN_PARAM_KEYS = (
    "tp", "sl", "horizon", "slip_ticks", "min_gap", "min_turnover", "min_price", "max_codes",
    "crash_open_gap_pct", "crash_open_sl_pct",
)


# [2026-12-06] only until g062 has written its first choice (exit_choice.json) - the labels come from that walk-forward choice
DEFAULT_LABEL = {"tp": 2.0, "sl": 1.77, "horizon": 400}
EXIT_CHOICE_FILE = EDGE_AI_DIR / "exit_choice.json"


def exit_choice(role: str) -> dict:
    try:
        ch = json.loads(EXIT_CHOICE_FILE.read_text(encoding="utf-8")).get(role) or {}
    except (OSError, ValueError, AttributeError):
        return {}
    return ch if isinstance(ch, dict) else {}


def chosen_label(role: str, *, choice: dict | None = None) -> dict:
    """The exits g062 chose for a role, or DEFAULT_LABEL when there is no usable choice."""
    try:
        ch = exit_choice(role) if choice is None else choice
        out = {k: float(ch[k]) for k in ("tp", "sl", "horizon")}
        if not all(math.isfinite(v) and v > 0 for v in out.values()):
            raise ValueError
    except (ValueError, TypeError, KeyError):
        out = dict(DEFAULT_LABEL)
    out["horizon"] = int(round(out["horizon"]))
    return out


def gate_label() -> dict:
    """[2026-12-06] the filter model's label (g013 default, g014 --role gate)"""
    return chosen_label("gate")


def live_label(config=cfg) -> dict:
    """[2026-11-27] The exits the Edge AI trades use (--live-label, g014 --role trade). [2026-12-06] g062's "trade" choice -
    the app's EDGE_ONLY_TP_PCT / SL_PCT / HORIZON_MIN are no longer read (user 2026-12-06). `config` is kept for callers."""
    return chosen_label("trade")


def generation_params(args) -> dict:
    """Every setting that changes event selection or labels (worker/date/run options excluded)."""
    out = {}
    for k in GEN_PARAM_KEYS:
        if hasattr(args, k):
            out[k] = getattr(args, k)
        elif k == "crash_open_gap_pct":
            out[k] = float(getattr(cfg, "EDGE_CRASH_OPEN_GAP_PCT", DEFAULT_CRASH_OPEN_GAP_PCT))
        elif k == "crash_open_sl_pct":
            out[k] = float(getattr(cfg, "EDGE_CRASH_OPEN_SL_PCT", 1.5))
    out.update({"feature_version": FEATURE_VERSION, "feature_history_bars": FEATURE_HISTORY_BARS,
                "trigger_cache_bars": TRIGGER_CACHE_BARS})
    if getattr(args, "events_digest", None):  # [2026-12-03] only with --events-file (older tags unchanged)
        out["events"] = args.events_digest
    return out


def dataset_tag(args) -> str:
    digest = hashlib.md5(json.dumps(generation_params(args), sort_keys=True).encode()).hexdigest()[:6]
    return f"v{FEATURE_VERSION}_tp{args.tp:g}_sl{args.sl:g}_h{args.horizon}_{digest}"


# ---------------------------------------------------------------------------
# data loading
# ---------------------------------------------------------------------------

def load_minute_bars(path: Path) -> pd.DataFrame | None:
    """g001 10s file -> real 1m bars with minute-END labels (g003 _causal_minute_frames equivalent)."""
    try:
        raw = pd.read_csv(path, encoding="utf-8-sig", usecols=lambda c: c in
                          ("datetime", "open", "high", "low", "close", "volume", "raw_bar"))
    except Exception:
        return None
    if raw.empty:
        return None
    raw.index = pd.to_datetime(raw.pop("datetime"), errors="coerce")
    raw = raw[raw.index.notna()]
    m = raw[raw.index.second == 0]
    if "raw_bar" in m.columns:
        m = m[pd.to_numeric(m["raw_bar"], errors="coerce") == 1]
    m = m[["open", "high", "low", "close", "volume"]].apply(pd.to_numeric, errors="coerce").dropna(
        subset=["open", "high", "low", "close"])
    m = m[m[["open", "high", "low", "close"]].min(axis=1) > 0]
    if len(m) < 2:
        return None
    gaps = raw.index.to_series().diff().dropna().dt.total_seconds()
    step = float(gaps.median()) if not gaps.empty else 60.0
    m_gaps = m.index.to_series().diff().dropna().dt.total_seconds()
    expansion = max(1.0, round(float(m_gaps.median()) / step)) if step > 0 and not m_gaps.empty else 1.0
    m = m.copy()
    m["volume"] = m["volume"].fillna(0.0) * expansion
    m.index = m.index + pd.Timedelta(1, "min")
    return m


def turnover_panel(latest_dir: Path, cache_path: Path) -> pd.DataFrame:
    """date x code daily turnover (amount) panel from the newest folder's daily.csv files (cached)."""
    if cache_path.exists() and cache_path.stat().st_mtime > latest_dir.stat().st_mtime:
        return load_panel(cache_path)
    rows = {}
    closes = {}
    for f in latest_dir.glob("*_daily.csv"):
        code = f.name.split("_", 1)[0]
        try:
            d = pd.read_csv(f, encoding="utf-8-sig", usecols=["date", "close", "amount"], dtype={"date": str})
        except Exception:
            continue
        d["date"] = d["date"].str.slice(0, 8)
        rows[code] = pd.to_numeric(d.set_index("date")["amount"], errors="coerce")
        closes[code] = pd.to_numeric(d.set_index("date")["close"], errors="coerce")
    if not rows:
        raise RuntimeError(f"no *_daily.csv in {latest_dir} - refusing to cache an empty turnover panel")
    amount = pd.DataFrame(rows).sort_index()
    close = pd.DataFrame(closes).sort_index()
    panel = pd.concat({"amount": amount, "close": close}, axis=1)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(cache_path)
    return panel


def load_panel(cache_path: Path) -> pd.DataFrame:
    panel = pd.read_csv(cache_path, header=[0, 1], index_col=0)
    panel.index = panel.index.astype(str)
    return panel


def universe_for(trade_date: str, panel: pd.DataFrame, args) -> list[str]:
    amount = panel["amount"]
    close = panel["close"]
    hist = amount[amount.index.astype(str) < trade_date].tail(20)
    if len(hist) < 10:
        return []
    avg = hist.mean()
    last_close = close[close.index.astype(str) < trade_date].iloc[-1]
    ok = (avg >= args.min_turnover) & (last_close >= args.min_price)
    codes = sorted(c for c in avg.index[ok.fillna(False)] if str(c).isdigit() and str(c).endswith("0"))
    if args.max_codes and len(codes) > args.max_codes:
        seed = int(hashlib.md5(trade_date.encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        codes = sorted(rng.choice(codes, size=args.max_codes, replace=False).tolist())
    prev_dir = find_prev_data_dir(DATA_ROOT, trade_date)
    if prev_dir is not None:
        picks = prev_dir / f"_{prev_dir.name}_picks.txt"
        if picks.exists():
            for line in picks.read_text(encoding="utf-8-sig").splitlines():
                code = line.split(",", 1)[0].strip()
                if code.isdigit() and code not in codes:
                    codes.append(code)
    return codes


# ---------------------------------------------------------------------------
# labels
# ---------------------------------------------------------------------------

def triple_barrier(o, h, l, c, times, i: int, args) -> dict | None:
    """Entry at open of bar i+1 (+slip ticks). Returns label dict or None if no next bar."""
    n = len(c)
    if i + 1 >= n:
        return None
    raw_entry = o[i + 1]
    tick = krx_tick_size(raw_entry)
    entry = raw_entry + args.slip_ticks * tick
    tp = entry * (1 + args.tp / 100.0)
    sl = entry * (1 - args.sl / 100.0)
    exit_px, reason, j_exit = None, "time", None
    last = min(n - 1, i + args.horizon)
    mfe, mae = 0.0, 0.0
    for j in range(i + 1, last + 1):
        bar_open = entry if j == i + 1 else o[j]
        mfe = max(mfe, h[j] / entry - 1)
        mae = min(mae, l[j] / entry - 1)
        # the open is the first print of the bar: a gap beyond a barrier exits there, before any intrabar path
        if bar_open >= tp:
            exit_px, reason, j_exit = bar_open, "tp", j
            break
        if bar_open <= sl:
            exit_px, reason, j_exit = bar_open, "sl", j
            break
        if l[j] <= sl:  # open between the barriers: stop first on ambiguous bars
            exit_px, reason, j_exit = sl, "sl", j
            break
        if h[j] >= tp:
            exit_px, reason, j_exit = tp, "tp", j
            break
        if times[j] >= FORCE_EXIT:
            exit_px, reason, j_exit = c[j], "eod", j
            break
    if exit_px is None:
        j_exit = last
        exit_px = c[last]
    exit_px = exit_px - args.slip_ticks * krx_tick_size(exit_px)
    cost = entry * FEE_RATE + exit_px * (FEE_RATE + SELL_TAX_RATE)
    net = (exit_px - entry - cost) / entry
    out = {"entry_px": entry, "exit_px": exit_px, "exit_reason": reason, "hold_bars": j_exit - i,
           "net_ret": net * 100.0, "y": int(net > 0), "mfe_pct": mfe * 100.0, "mae_pct": mae * 100.0}
    out.update(run_up(o, h, l, times, i, entry, sl, args.tp))
    for k in (10, 30, 60):
        out[f"fwd_{k}"] = (c[min(n - 1, i + k)] / entry - 1) * 100.0
    return out


def run_up(o, h, l, times, i: int, entry: float, sl: float, tp_pct: float) -> dict:
    """[2026-11-12] Rise after the entry with only the stop in force (no take profit, no time limit): the highest high
    from bar i+1 until the stop is touched or FORCE_EXIT. The bar that touches the stop does not count (conservative:
    the order inside a bar is unknown). run_tp_bars = bars until +tp_pct was first reached (-1 = never)."""
    n = len(h)
    best, stopped, tp_bars = 0.0, 0, -1
    target = entry * (1 + tp_pct / 100.0)
    for j in range(i + 1, n):
        bar_open = entry if j == i + 1 else o[j]
        if bar_open <= sl or l[j] <= sl:
            stopped = 1
            break
        best = max(best, h[j] / entry - 1)
        if tp_bars < 0 and h[j] >= target:
            tp_bars = j - i
        if times[j] >= FORCE_EXIT:
            break
    return {"run_mfe_pct": best * 100.0, "run_stopped": stopped, "run_tp_bars": tp_bars, "y_tp": int(tp_bars >= 0)}


# ---------------------------------------------------------------------------
# per day
# ---------------------------------------------------------------------------

def _read_daily(path: Path | None) -> pd.DataFrame | None:
    if path is None:
        return None
    try:
        return pd.read_csv(path, encoding="utf-8-sig", dtype={"date": str})
    except Exception:
        return None


def _index_dir(path: Path | None, suffix: str) -> dict[str, Path]:
    """code -> file for one data folder (one listdir instead of a glob per code)."""
    if path is None or not path.is_dir():
        return {}
    out: dict[str, Path] = {}
    for name in sorted(os.listdir(path)):
        if name.endswith(suffix) and not name.startswith("_"):
            out.setdefault(name.split("_", 1)[0], path / name)
    return out


def offline_feature_frames(raw: pd.DataFrame, m1_full: pd.DataFrame, m3_full: pd.DataFrame | None, i: int):
    """r011.feature_frames(raw.iloc[:i+1]) - reuses the whole-session frames while the history window still
    starts at the first bar (indicators are causal, verified by tests), recomputes once it slides."""
    now = raw.index[i]
    start = history_window_start(now)
    if start < raw.index[0]:
        return None
    if start == raw.index[0]:
        return m1_full.iloc[: i + 1], (m3_full[m3_full.index <= now] if m3_full is not None else None)
    return feature_frames(raw.iloc[: i + 1])


def load_entry_events(path: str, trade_date: str) -> dict[str, dict[str, str]]:
    """[2026-12-03] --events-file: code -> {bar end label 'YYYY-MM-DD HH:MM:SS': trigger text} of one day.
    CSV columns date, code, ts (1m bar END label, as the dataset ts) and optional trigger."""
    df = pd.read_csv(path, dtype={"date": str, "code": str})
    df = df[df["date"] == trade_date]
    out: dict[str, dict[str, str]] = {}
    for r in df.itertuples(index=False):
        out.setdefault(str(r.code).zfill(6), {})[str(r.ts)] = str(getattr(r, "trigger", "external"))
    return out


def _load_etf_context(trade_date: str, minute_files: dict[str, Path],
                      daily_files: dict[str, Path]) -> tuple[dict[str, pd.DataFrame], dict[str, float]]:
    etf_map = dict(getattr(cfg, "MARKET_REGIME_ETF", {"KOSPI": "069500", "KOSDAQ": "229200"}))
    frames: dict[str, pd.DataFrame] = {}
    prevs: dict[str, float] = {}
    for mkt, raw_code in etf_map.items():
        etf_code = str(raw_code).zfill(6)
        bars = load_minute_bars(minute_files[etf_code]) if etf_code in minute_files else None
        raw = session_raw_1min(bars, pd.Timestamp(trade_date))
        if raw is not None and not raw.empty:
            frames[mkt] = raw
        pc = prev_close_from_daily(_read_daily(daily_files.get(etf_code)), trade_date)
        if np.isfinite(pc) and pc > 0:
            prevs[mkt] = pc
    return frames, prevs


def _effective_label_args(args, mkt_feats: dict[str, float] | None):
    crash_gap = float(getattr(args, "crash_open_gap_pct", getattr(cfg, "EDGE_CRASH_OPEN_GAP_PCT", DEFAULT_CRASH_OPEN_GAP_PCT)) or 0.0)
    crash_sl = float(getattr(args, "crash_open_sl_pct", getattr(cfg, "EDGE_CRASH_OPEN_SL_PCT", 1.5)) or 0.0)
    if crash_sl > 0 and is_market_crash_open(mkt_feats, crash_gap):
        return SimpleNamespace(**{**vars(args), "sl": min(float(args.sl), crash_sl)})
    return args


def build_symbol_day(code: str, trade_date: str, minute_file: Path | None, daily_file: Path | None,
                     config, args, entries: dict[str, str] | None = None,
                     etf_frames: dict[str, pd.DataFrame] | None = None,
                     etf_prev_closes: dict[str, float] | None = None) -> list[dict]:
    if minute_file is None:
        return []
    bars = load_minute_bars(minute_file)
    raw = session_raw_1min(bars, pd.Timestamp(trade_date))
    if raw is None or len(raw) < MIN_SESSION_BARS + 2:
        return []
    m1 = fast_indicators(raw)  # whole-session indicators (== r002.calculate_indicators): trigger detection
    m3_all = completed_3min(m1)
    daily = _read_daily(daily_file)
    daily_feats = daily_features_from_frame(daily, trade_date)
    prev_close = prev_close_from_daily(daily, trade_date)
    o = m1["open"].to_numpy(float)
    h = m1["high"].to_numpy(float)
    l = m1["low"].to_numpy(float)
    c = m1["close"].to_numpy(float)
    v = m1["volume"].to_numpy(float)
    mid = m1["BB_MIDDLE"].to_numpy(float)
    times = m1.index.time
    day_open = o[0]
    cum_pv = np.cumsum(c * v)
    cum_v = np.cumsum(v)
    vw_table = vwap_feature_table(l, c, v)     # [2026-12-31] r011 VWAP_FEATURE_NAMES of every bar
    events = []
    last_event = -10**9
    for i in range(MIN_SESSION_BARS - 1, len(m1) - 1):
        t = times[i]
        now = m1.index[i]
        if entries is not None:
            # [2026-12-03] external entry moments (--events-file): the given bars replace the hybrid trigger;
            # the trigger is still evaluated for its context features
            reason = entries.get(now.strftime("%Y-%m-%d %H:%M:%S"))
            if reason is None or t < ENTRY_START or t > ENTRY_END:
                continue
            info: dict = {}
            hybrid_trigger_with_context(m1.iloc[max(0, i + 1 - TRIGGER_CACHE_BARS): i + 1],
                                        m3_all[m3_all.index <= now] if m3_all is not None else None, float(c[i]), info)
        else:
            if t < ENTRY_START or t > ENTRY_END or i - last_event < args.min_gap:
                continue
            # every trigger path needs close above the 1m BB mid (r001 HYBRID_1MIN_CONTINUATION_REQUIRE_ABOVE_MID)
            if not c[i] > mid[i]:
                continue
            win = m1.iloc[max(0, i + 1 - TRIGGER_CACHE_BARS): i + 1]
            info = {}
            ok, reason = hybrid_trigger_with_context(
                win, m3_all[m3_all.index <= now] if m3_all is not None else None, float(c[i]), info)
            if not ok:
                continue
        crash_gap = float(getattr(args, "crash_open_gap_pct", getattr(cfg, "EDGE_CRASH_OPEN_GAP_PCT", DEFAULT_CRASH_OPEN_GAP_PCT)) or 0.0)
        mkt_feats = (compute_market_features(etf_frames, etf_prev_closes, trade_date, now, crash_gap_pct=crash_gap or DEFAULT_CRASH_OPEN_GAP_PCT)
                     if etf_frames else None)
        label = triple_barrier(o, h, l, c, times, i, _effective_label_args(args, mkt_feats))
        if label is None:
            continue
        frames = offline_feature_frames(raw, m1, m3_all, i)
        if frames is None:
            continue
        vwap = cum_pv[i] / cum_v[i] if cum_v[i] > 0 else float("nan")
        feats = compute_features(frames[0], frames[1], now, float(c[i]), prev_close, day_open, vwap, daily_feats,
                                 config, trigger_info=info, market_feats=mkt_feats,
                                 vwap_feats={k: x[i] for k, x in vw_table.items()})
        rec = {"date": trade_date, "code": code, "ts": now.strftime("%Y-%m-%d %H:%M:%S"), "price": c[i],
               "trigger": reason}
        rec.update(feats)
        rec.update(label)
        events.append(rec)
        last_event = i
    return events


LABEL_COLUMNS = ("entry_px", "exit_px", "exit_reason", "hold_bars", "net_ret", "y", "mfe_pct", "mae_pct", "fwd_10", "fwd_30",
                 "fwd_60", "run_mfe_pct", "run_stopped", "run_tp_bars", "y_tp")


def donor_file(trade_date: str, args) -> Path | None:
    """[2026-12-06] events_D of another dataset tag made with the same generation settings except tp / sl / horizon (so the
    same entries and features): a label change then needs no feature computation."""
    want = {k: v for k, v in generation_params(args).items() if k not in ("tp", "sl", "horizon")}
    me = dataset_tag(args)
    root = EDGE_AI_DIR / "dataset"
    try:
        dirs = sorted((d for d in root.iterdir() if d.is_dir() and d.name != me and d.name.startswith(f"v{FEATURE_VERSION}_")),
                      key=lambda d: d.stat().st_mtime, reverse=True)
    except OSError:
        return None
    for d in dirs:
        f = d / f"events_{trade_date}.csv.gz"
        if not f.exists():
            continue
        try:
            got = json.loads((d / "params.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if all(got.get(k) == v for k, v in want.items()):
            return f
    return None


def relabel_day(donor: Path, trade_date: str, args, out_path: Path, started: float) -> tuple[str, int, float]:
    """[2026-12-06] the donor day's events with labels for this tag's exits (g013.triple_barrier / run_up on the day's bars)"""
    day_dir = DATA_ROOT / trade_date
    source_before = _source_state(day_dir)
    df = pd.read_csv(donor, dtype={"date": str, "code": str})
    minute_files = _index_dir(day_dir, "_10s.txt")
    keep = np.zeros(len(df), bool)
    labels: dict[str, list] = {c: [None] * len(df) for c in LABEL_COLUMNS}
    for code, sub in df.groupby("code"):
        f = minute_files.get(str(code).zfill(6)) or minute_files.get(code)
        bars = load_minute_bars(f) if f else None
        raw = session_raw_1min(bars, pd.Timestamp(trade_date)) if bars is not None else None
        if raw is None:
            continue
        idx = {t.strftime("%Y-%m-%d %H:%M:%S"): k for k, t in enumerate(raw.index)}
        o, h, l, c = (raw[col].to_numpy(float) for col in ("open", "high", "low", "close"))
        times = raw.index.time
        for row, ts in zip(sub.index, sub["ts"]):
            i = idx.get(ts)
            lab = triple_barrier(o, h, l, c, times, i, args) if i is not None else None
            if lab is None:
                continue
            keep[row] = True
            for col in LABEL_COLUMNS:
                labels[col][row] = lab.get(col)
    for col in LABEL_COLUMNS:
        df[col] = labels[col]
    df = df[keep]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.gz")
    df.to_csv(tmp, index=False, compression="gzip")
    if _g001_collecting(day_dir) or _source_state(day_dir) != source_before:
        tmp.unlink(missing_ok=True)
        print(f"[WARN] {trade_date}: g001 changed the source while relabelling - not saved", flush=True)
        return trade_date, -1, time.time() - started
    os.replace(tmp, out_path)
    return trade_date, len(df), time.time() - started


def build_live_day(trade_date: str, args) -> int:
    src = EDGE_AI_DIR / "live" / f"edge_ai_{trade_date}.jsonl"
    if not src.exists():
        return 0
    recs = []
    for line in src.read_text(encoding="utf-8").splitlines():
        try:
            recs.append(json.loads(line))
        except ValueError:
            continue
    seen: set[tuple[str, str]] = set()
    first = []
    for r in recs:
        key = (str(r.get("code", "")).zfill(6), str(r.get("bar")))
        if r.get("prob") is None or key in seen:
            continue
        seen.add(key)
        first.append(r)
    if not first:
        return 0
    config = build_strategy_config(cfg)
    minute_files = _index_dir(DATA_ROOT / trade_date, "_10s.txt")
    daily_files = _index_dir(find_prev_data_dir(DATA_ROOT, trade_date), "_daily.csv")
    etf_frames, etf_prev_closes = _load_etf_context(trade_date, minute_files, daily_files)
    rows = []
    cache: dict[str, tuple] = {}
    for r in first:
        code = str(r["code"]).zfill(6)
        if code not in cache:
            bars = load_minute_bars(minute_files[code]) if code in minute_files else None
            raw = session_raw_1min(bars, pd.Timestamp(trade_date))
            m1 = fast_indicators(raw) if raw is not None else None
            daily = _read_daily(daily_files.get(code))
            prev_close = prev_close_from_daily(daily, trade_date)
            cache[code] = (raw, m1, completed_3min(m1) if m1 is not None else None,
                           daily_features_from_frame(daily, trade_date), prev_close)
        raw, m1, m3_all, daily_feats, prev_close = cache[code]
        out = {"date": trade_date, "code": code, "ts": r.get("ts"), "bar": r.get("bar"), "price": r.get("price"),
               "prob": r.get("prob"), "threshold": r.get("threshold"), "allow": r.get("allow"),
               "enforced": r.get("enforced"), "model_id": r.get("model_id")}
        out.update({f"live_{k}": v for k, v in (r.get("features") or {}).items()})
        if m1 is not None:
            pos = m1.index.get_indexer([pd.Timestamp(r.get("bar"))])[0]
            if pos >= 0:
                o, h, l, c = (m1[k].to_numpy(float) for k in ("open", "high", "low", "close"))
                v = m1["volume"].to_numpy(float)
                now = m1.index[pos]
                crash_gap = float(getattr(args, "crash_open_gap_pct", getattr(cfg, "EDGE_CRASH_OPEN_GAP_PCT", DEFAULT_CRASH_OPEN_GAP_PCT)) or 0.0)
                mkt_feats = (compute_market_features(etf_frames, etf_prev_closes, trade_date, now, crash_gap_pct=crash_gap or DEFAULT_CRASH_OPEN_GAP_PCT)
                             if etf_frames else None)
                label = triple_barrier(o, h, l, c, m1.index.time, pos, _effective_label_args(args, mkt_feats))
                if label is not None:
                    out.update(label)
                price = float(r.get("price") or c[pos])
                vwap = float(np.sum(c[: pos + 1] * v[: pos + 1]) / max(np.sum(v[: pos + 1]), 1e-9))
                info: dict = {}
                hybrid_trigger_with_context(m1.iloc[max(0, pos + 1 - TRIGGER_CACHE_BARS): pos + 1],
                                            m3_all[m3_all.index <= now] if m3_all is not None else None, price, info)
                frames = offline_feature_frames(raw, m1, m3_all, pos)
                if frames is not None:
                    off = compute_features(frames[0], frames[1], now, price, prev_close, o[0], vwap, daily_feats,
                                           config, trigger_info=info, market_feats=mkt_feats,
                                           vwap_feats=vwap_features(raw.iloc[: pos + 1]))
                    out.update({f"off_{k}": val for k, val in off.items()})
        rows.append(out)
    out_dir = EDGE_AI_DIR / "live_labeled" / dataset_tag(args)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / f"live_{trade_date}.csv.gz", index=False, compression="gzip")
    return len(rows)


def build_day(task) -> tuple[str, int, float]:
    trade_date, args_dict = task
    args = argparse.Namespace(**args_dict)
    started = time.time()
    out_dir = EDGE_AI_DIR / "dataset" / dataset_tag(args)
    out_path = out_dir / f"events_{trade_date}.csv.gz"
    config = build_strategy_config(cfg)
    panel = load_panel(EDGE_AI_DIR / "cache" / "turnover_panel.csv")
    events = load_entry_events(args.events_file, trade_date) if getattr(args, "events_file", None) else None
    donor = donor_file(trade_date, args) if events is None else None
    if donor is not None:  # [2026-12-06] same events and features, other exits: only the labels are computed again
        return relabel_day(donor, trade_date, args, out_path, started)
    codes = sorted(events) if events is not None else universe_for(trade_date, panel, args)
    gap = coverage_gap(trade_date, codes)
    if gap:  # [2026-12-06] a partial g001 day without every universe code: not saved (retried on the next run)
        print(f"[WARN] {trade_date}: {gap} - not saved", flush=True)
        return trade_date, -1, time.time() - started
    day_dir = DATA_ROOT / trade_date
    source_before = _source_state(day_dir)
    prev_dir = find_prev_data_dir(DATA_ROOT, trade_date)
    minute_files = _index_dir(day_dir, "_10s.txt")
    daily_files = _index_dir(prev_dir, "_daily.csv")
    etf_frames, etf_prev_closes = _load_etf_context(trade_date, minute_files, daily_files)
    rows: list[dict] = []
    for code in codes:
        try:
            rows.extend(build_symbol_day(code, trade_date, minute_files.get(code), daily_files.get(code), config, args,
                                         events.get(code) if events is not None else None,
                                         etf_frames=etf_frames, etf_prev_closes=etf_prev_closes))
        except Exception as exc:  # one bad file must not kill the day
            print(f"[WARN] {trade_date} {code}: {exc}", flush=True)
    cols = ["date", "code", "ts", "price", "trigger", *FEATURE_NAMES, "entry_px", "exit_px", "exit_reason",
            "hold_bars", "net_ret", "y", "mfe_pct", "mae_pct", "fwd_10", "fwd_30", "fwd_60",
            "run_mfe_pct", "run_stopped", "run_tp_bars", "y_tp"]
    df = pd.DataFrame(rows, columns=cols)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.gz")
    df.to_csv(tmp, index=False, compression="gzip")
    if _g001_collecting(day_dir) or _source_state(day_dir) != source_before:
        tmp.unlink(missing_ok=True)  # g001 rewrote the day while it was read - retry on the next run
        print(f"[WARN] {trade_date}: g001 changed the source while building - not saved", flush=True)
        return trade_date, -1, time.time() - started
    os.replace(tmp, out_path)
    return trade_date, len(df), time.time() - started


G001_DONE_MARKER = "_g001_done.json"
G001_MARKER_REQUIRED_FROM = "20261103"  # g001 writes the marker since 2026-11-02; older days never have one


def _g001_marker(day_dir: Path | None) -> dict | None:
    """[2026-12-06] g001's _g001_done.json of a folder (None when absent / unreadable)."""
    if day_dir is None:
        return None
    try:
        info = json.loads((day_dir / G001_DONE_MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return info if isinstance(info, dict) else None


def _partial_codes(day_dir: Path | None) -> set[str] | None:
    """[2026-12-06] the requested codes of a g001 --codes-file day (scope=codes), None for any other folder."""
    info = _g001_marker(day_dir)
    if not info or info.get("scope") != "codes":
        return None
    return {str(c).zfill(6) for c in info.get("codes") or []}


def latest_panel_dir() -> Path:
    """Newest folder that already has daily.csv (today's folder may only hold today_buys.txt mid-session).
    [2026-12-06] a partial (--codes-file) folder is skipped: its few daily.csv files would shrink the turnover panel."""
    return next(d for d in sorted((d for d in DATA_ROOT.iterdir() if d.is_dir() and d.name.isdigit()), reverse=True)
                if _partial_codes(d) is None and any(d.glob("*_daily.csv")))


def coverage_gap(trade_date: str, codes: list[str]) -> str | None:
    """[2026-12-06] why a day built from partial g001 folders would miss universe codes (None = complete)."""
    for label, folder in (("day", DATA_ROOT / trade_date), ("previous folder", find_prev_data_dir(DATA_ROOT, trade_date))):
        have = _partial_codes(folder)
        if have is None:
            continue
        missing = sorted(set(codes) - have)
        if missing:
            return (f"{label} {folder.name} is a partial g001 day without {len(missing)} universe code(s) "
                    f"({', '.join(missing[:5])}{' ...' if len(missing) > 5 else ''}) - collect it fully or again with --edge-codes")
    return None


def next_trading_day(ymd: str) -> str:
    """[2026-12-06] the next weekday that r014 does not list as closed."""
    from datetime import datetime, timedelta

    try:
        from r014_market_calendar import session_hours
    except Exception:  # noqa: BLE001
        session_hours = None
    d = datetime.strptime(ymd, "%Y%m%d")
    for _ in range(20):
        d += timedelta(days=1)
        if d.weekday() < 5 and (session_hours is None or session_hours(d) is not None):
            break
    return d.strftime("%Y%m%d")


def edge_codes(trade_date: str, args) -> list[str]:
    """[2026-12-06] codes a partial g001 run of trade_date must collect: its own universe, plus the next trading day's
    (that day's features read the daily.csv of this folder)."""
    panel = turnover_panel(latest_panel_dir(), EDGE_AI_DIR / "cache" / "turnover_panel.csv")
    return sorted(set(universe_for(trade_date, panel, args)) | set(universe_for(next_trading_day(trade_date), panel, args)))


def _g001_finished(day_dir: Path) -> tuple[bool, str]:
    """(finished, reason). From G001_MARKER_REQUIRED_FROM a day needs g001's done marker with failed == 0.
    [2026-12-06] a partial g001 day (scope=codes) is finished too (reason "codes"); build_day checks its codes."""
    if _g001_collecting(day_dir):
        return False, "g001 is collecting this day (.g001.lock held)"
    if day_dir.name < G001_MARKER_REQUIRED_FROM:
        return True, "legacy"
    marker = day_dir / G001_DONE_MARKER
    try:
        info = json.loads(marker.read_text(encoding="utf-8"))
    except OSError:
        return False, "g001 not finished (no done marker)"
    except ValueError:
        return False, "g001 done marker is not valid JSON"
    if not isinstance(info, dict) or info.get("scope") not in ("full", "codes"):
        return False, "g001 done marker is not from a full-universe run"
    failed = info.get("failed")
    if not isinstance(failed, int) or isinstance(failed, bool) or failed < 0:
        return False, f"g001 done marker has invalid failed={failed!r}"
    if failed:
        return False, f"g001 finished with {failed} failed symbol(s) - rerun g001"
    return True, "codes" if info.get("scope") == "codes" else "ok"


def _source_state(day_dir: Path) -> tuple:
    """(done-marker mtime, newest 10s mtime, 10s file count) - changes when g001 deletes/rewrites the day."""
    marker = day_dir / G001_DONE_MARKER
    try:
        mtimes = [e.stat().st_mtime_ns for e in os.scandir(day_dir) if e.name.endswith("_10s.txt")]
    except OSError:
        mtimes = []
    return (marker.stat().st_mtime_ns if marker.exists() else None, max(mtimes, default=None), len(mtimes))


def is_archived(day_dir: Path) -> bool:
    """[2026-12-07] g063 packed the day's raw files into _archive_D.tar.gz (its manifest _archive_D.json is the mark)"""
    return (day_dir / f"_archive_{day_dir.name}.json").exists()


def _g001_collecting(day_dir: Path) -> bool:
    """True while a g001 run holds the date folder lock (g001 DATE_LOCK_FILE)."""
    return r019.is_locked(day_dir / ".g001.lock")  # [2026-11-10] r019 (Windows has no shared flock)


def _day_settled(day_dir: Path, settle_minutes: int, verbose: bool = False) -> bool:
    """True when g001 finished the day (see _g001_finished) and no 10s file was modified in the last settle_minutes."""
    finished, reason = _g001_finished(day_dir)
    if not finished:
        if verbose:
            print(f"  skip {day_dir.name}: {reason}", flush=True)
        return False
    try:
        newest = max((e.stat().st_mtime for e in os.scandir(day_dir) if e.name.endswith("_10s.txt")), default=None)
    except OSError:
        return False
    if reason in ("ok", "codes") and newest is not None:
        # [2026-11-10] g001 writes the done marker after the last 10s file. If no 10s file is newer than the marker
        # (lock already released), the day is complete - no settle wait. Otherwise postclose (g001 -> g013 a minute
        # later) silently skipped the day it had just collected. A file rewritten after the marker still waits.
        try:
            if newest <= (day_dir / G001_DONE_MARKER).stat().st_mtime:
                return True
        except OSError:
            return False
    if newest is None:
        if verbose:
            print(f"  skip {day_dir.name}: no _10s files", flush=True)
        return False
    if time.time() - newest < settle_minutes * 60:
        if verbose:
            print(f"  skip {day_dir.name}: newest 10s file younger than {settle_minutes} min", flush=True)
        return False
    return True


def main() -> None:
    p = argparse.ArgumentParser(description="Build Edge AI meta-label dataset from runtime/data")
    p.add_argument("--dates", nargs="*", help="YYYYMMDD list (default: every data folder)")
    p.add_argument("--rebuild", action="store_true", help="rebuild days that already have a file")
    p.add_argument("--workers", type=int, default=3)
    lab = gate_label()  # [2026-12-06] g062's choice for the filter model
    p.add_argument("--tp", type=float, default=lab["tp"], help="take-profit barrier %% (default: g062 exit choice)")
    # [2026-11-12] defaults follow the manual-sell regime (r001 AUTO_SELL_MODE="stop_only"): the only automatic exit is the
    # stop at -2% net (about -1.77% in price) and nothing is sold by time, so the label watches until FORCE_EXIT (15:15).
    # Old label: --sl 1.7 --horizon 60.
    p.add_argument("--sl", type=float, default=lab["sl"], help="stop-loss barrier %% (default: g062 exit choice)")
    p.add_argument("--horizon", type=int, default=lab["horizon"], help="time barrier in 1m bars (default: g062 exit choice)")
    p.add_argument("--crash-open-gap-pct", type=float,
                   default=float(getattr(cfg, "EDGE_CRASH_OPEN_GAP_PCT", DEFAULT_CRASH_OPEN_GAP_PCT)),
                   help="index open-gap %% for mkt_crash_open and crash-open stop-loss label")
    p.add_argument("--crash-open-sl-pct", type=float,
                   default=float(getattr(cfg, "EDGE_CRASH_OPEN_SL_PCT", 1.5)),
                   help="effective stop-loss %% barrier on crash-open days (0 = use --sl unchanged)")
    p.add_argument("--live-label", action="store_true",
                   help="[2026-11-27] --tp / --sl / --horizon = the exits the Edge AI trades use now (live_label) - trade model dataset")
    p.add_argument("--slip-ticks", type=int, default=1)
    p.add_argument("--min-gap", type=int, default=5, help="min bars between events of one code")
    p.add_argument("--min-turnover", type=float, default=3e9, help="20d avg turnover KRW")
    p.add_argument("--min-price", type=float, default=1000)
    p.add_argument("--max-codes", type=int, default=150, help="per-day random sample size (0 = all)")
    p.add_argument("--live", action="store_true", help="also label live shadow records (edge_ai/live/*.jsonl)")
    p.add_argument("--settle-minutes", type=int, default=30,
                   help="skip a day whose newest 10s file is younger than this (g001 still collecting)")
    p.add_argument("--events-file", default=None,
                   help="[2026-12-03] CSV date,code,ts[,trigger]: label only these entry bars (ts = 1m bar end label) "
                        "instead of the hybrid trigger - entry-definition experiments. Its content hash goes into the tag")
    p.add_argument("--edge-codes", default=None, metavar="YYYYMMDD",
                   help="[2026-12-06] write the codes a partial g001 run of this date needs (see --out) and exit")
    p.add_argument("--out", default=None, help="--edge-codes: output file (one code per line)")
    args = p.parse_args()
    if args.edge_codes:
        if not args.out:
            raise SystemExit("--edge-codes needs --out")
        codes = edge_codes(args.edge_codes, args)
        if not codes:
            raise SystemExit(f"no Edge AI universe for {args.edge_codes} (turnover panel has under 10 earlier days)")
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text("".join(f"{c}\n" for c in codes), encoding="utf-8")
        print(f"edge codes {args.edge_codes} (+ next trading day {next_trading_day(args.edge_codes)}): {len(codes)} -> {args.out}",
              flush=True)
        return
    args.events_digest = None
    if args.events_file:
        args.events_file = str(Path(args.events_file).resolve())
        args.events_digest = hashlib.md5(Path(args.events_file).read_bytes()).hexdigest()[:8]
    if args.live_label:
        lab = live_label()
        args.tp, args.sl, args.horizon = lab["tp"], lab["sl"], lab["horizon"]
        print(f"live label: +{args.tp:g}% / -{args.sl:g}% / {args.horizon} bars", flush=True)
    del args.live_label   # not a generation setting (the tag is made of tp / sl / horizon), and not sent to the workers

    days = sorted(d.name for d in DATA_ROOT.iterdir() if d.is_dir() and d.name.isdigit() and len(d.name) == 8)
    if args.dates:
        days = [d for d in days if d in set(args.dates)]
    out_dir = EDGE_AI_DIR / "dataset" / dataset_tag(args)
    if not args.rebuild:
        days = [d for d in days if not (out_dir / f"events_{d}.csv.gz").exists()]
    archived = [d for d in days if is_archived(DATA_ROOT / d)]   # [2026-12-07] g063 packed the day's raw files
    if archived:
        print(f"  skip {len(archived)} archived day(s) {archived[0]}~{archived[-1]} (g063 --restore to use them)", flush=True)
        days = [d for d in days if d not in set(archived)]
    days = [d for d in days if _day_settled(DATA_ROOT / d, args.settle_minutes, verbose=True)]
    if args.live:
        for d in sorted(p.name.split("_")[-1].split(".")[0] for p in (EDGE_AI_DIR / "live").glob("edge_ai_*.jsonl")):
            if args.dates and d not in set(args.dates):
                continue
            if _day_settled(DATA_ROOT / d, args.settle_minutes):
                print(f"  live {d}: {build_live_day(d, args)} labeled signals", flush=True)
    if not days:
        print("nothing to build")
        return
    turnover_panel(latest_panel_dir(), EDGE_AI_DIR / "cache" / "turnover_panel.csv")
    out_dir.mkdir(parents=True, exist_ok=True)
    params_path = out_dir / "params.json"
    params = generation_params(args)
    if params_path.exists():
        old = json.loads(params_path.read_text(encoding="utf-8"))
        if {k: old.get(k) for k in params} != params:
            raise SystemExit(f"{params_path} differs from current generation settings - refusing to mix datasets")
    else:
        params_path.write_text(json.dumps(params, indent=2, default=str), encoding="utf-8")
    tasks = [(d, {k: v for k, v in vars(args).items() if k != "dates"}) for d in days]
    print(f"building {len(days)} day(s) -> {out_dir} (workers={args.workers})", flush=True)
    with Pool(max(1, args.workers)) as pool:
        for trade_date, n, sec in pool.imap_unordered(build_day, tasks):
            print(f"  {trade_date}: {n} events ({sec:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
