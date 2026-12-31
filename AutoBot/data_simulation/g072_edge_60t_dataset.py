# -*- coding: utf-8 -*-
"""Edge AI 60-tick dataset (user decision 2026-12-23: "Edge AI 도 60틱으로 전체 수정, 60틱으로 학습").

The same events / features / labels as g013 (r011 compute_features, hybrid trigger + 3m context, triple barrier), but the bars
are the COMPLETED 60-tick bars of g011's KRX tick files (runtime/data/ticks/<D>/<code>.csv), built by r009 TickBarBuilder exactly
like the live feed (r041.split_bars: session-edge bars dropped, index = the moment the bar was KNOWN complete, rounded up to the
second - no look-ahead).

Differences from g013 (all needed because a 60-tick bar has no fixed length):
  - universe of D = the codes g011 collected that day (at most 40, mostly the watch list: a selected sample, not the market)
  - time barrier = --horizon-min minutes after the entry bar (g013: --horizon 1-minute bars)
  - events whose last INVALID_LOOKBACK bars hold an invalid bar (missed prints across a boundary) are skipped - live r041
    refuses to judge those bars too
  - daily features / prev close: as g013 (runtime/data folders). The market (ETF 1m) context is read as g013 does for the
    crash-open stop-loss label, but [2026-12-23] (user) the market FEATURES (r011 MARKET_FEATURE_NAMES) are written empty
    (NaN = never used by the model) unless --market-features on: on 36 days they made the paired OOS ranking worse
    (AUC 0.603 vs 0.618 without them, the 1-minute basis on the same sample likewise 0.613 vs 0.641)

Output: <runtime>/edge_ai_60t/dataset/<tag>/events_YYYYMMDD.csv.gz + params.json (bar_basis "60t"). Train with g073.

Run:
  python data_simulation/g072_edge_60t_dataset.py                 # every tick day not built yet (today only after 15:40)
  python data_simulation/g072_edge_60t_dataset.py --dates 20261222 --rebuild
  python data_simulation/g072_edge_60t_dataset.py --market-features on      # with the market features (own dataset tag)

Update log:
- [2026-12-31] type=feat owner=claude
    summary: (사용자 edge-paper-dual-policy-20261231) VWAP 특징 7개 포함 (r011 v4)
    impact: 학습 데이터
- [2026-12-23] type=feat owner=claude
    summary: (사용자 결정 (c)) --market-features off|on (기본 off) - 시장 피처 5개를 비워(NaN) 저장, 모델이 쓰지 않음. ETF 문맥은 그대로 읽어
             급락 개장 손절 축소 라벨은 유지. off 면 generation_params 에 market_features "off" (새 태그), on 은 종전 태그 그대로.
             default_tag() = 기본 옵션의 태그 (g073 이 --tag 없을 때 씀).
    impact: sim (edge_ai_60t 데이터셋 / 모델)
    compatibility: backward-compatible (--market-features on = 종전 데이터셋 / 태그)
- [2026-12-23] type=fix owner=claude
    summary: (Antigravity P1) 시장 (ETF) 1분 문맥을 g013 원래 1분봉 로더로 읽음 - 종전엔 build_day 가 g013.load_minute_bars 를 60틱 틱 파서로
             먼저 바꿔 끼워 g013._load_etf_context 가 *_10s.txt 를 못 읽어 mkt_* 피처 전부 NaN, 급락 개장 손절 축소 라벨도 미적용.
             generation_params 에 market_context "etf_1m" -> 새 태그 폴더 (예전 NaN 데이터셋과 섞이지 않음).
             build_day 가 끝나면 g013.load_minute_bars / triple_barrier 를 원래대로 되돌림 (재검토 P3).
    impact: sim (edge_ai_60t 데이터셋 / 모델)
    compatibility: backward-compatible
- [2026-12-23] type=feat owner=claude
    summary: 신규 - Edge AI 60틱봉 학습 데이터셋 (g013 과 같은 피처 / 라벨 함수, 봉만 60틱, 시간 장벽은 분 단위).
    impact: sim (edge_ai_60t 폴더, 기존 edge_ai 데이터셋 / 모델 무변경)
    compatibility: backward-compatible
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timedelta, date as _date
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "live_trading"))
import g013_edge_ai_dataset as g013  # noqa: E402
import r001_define_config as cfg  # noqa: E402
import r041_tick_basis as r041  # noqa: E402
from r009_tick_bars import build_tick_bars, iter_tick_file  # noqa: E402
from r011_edge_ai import (FEATURE_NAMES, FEATURE_VERSION, MARKET_FEATURE_NAMES, build_strategy_config,  # noqa: E402
                          find_prev_data_dir, is_fund_product)

BAR_TICKS = 60
DATA_ROOT = Path(cfg.RUNTIME_DATA_DIR)
TICK_ROOT = Path(getattr(cfg, "TICK_DATA_DIR", DATA_ROOT / "ticks"))
OUT_ROOT = Path(cfg.RUNTIME_ROOT) / "edge_ai_60t"
INVALID_LOOKBACK = r041.INVALID_LOOKBACK
DAY_END = "235959"


def load_60t_bars(path: Path) -> pd.DataFrame | None:
    """g011 KRX tick file -> the day's completed regular-session 60-tick bars (OHLCV + invalid), index = available_at"""
    code = path.stem
    try:
        ticks = list(iter_tick_file(path))
    except Exception:
        return None
    if not ticks:
        return None
    b = build_tick_bars(ticks, code, BAR_TICKS)
    day = ticks[-1].ts.date()
    day_f, _warm = r041.split_bars(b.bars, datetime.combine(day, datetime.strptime(DAY_END, "%H%M%S").time()))
    if day_f is None or len(day_f) < 2:
        return None
    out = day_f[["open", "high", "low", "close", "volume", "invalid"]].copy()
    out = out[out[["open", "high", "low", "close"]].min(axis=1) > 0]
    out.index = pd.DatetimeIndex(out.index).tz_localize(None) if getattr(out.index, "tz", None) else out.index
    return out


def _time_barrier(orig):
    """g013.triple_barrier with the time limit in minutes (args.horizon_min) instead of bars"""
    def tb(o, h, l, c, times, i, args):
        lim = (datetime.combine(_date(2000, 1, 1), times[i]) + timedelta(minutes=float(args.horizon_min))).time()
        j = i + 1
        while j < len(times) and times[j] <= lim:
            j += 1
        k = max(1, j - 1 - i)
        return orig(o, h, l, c, times, i, SimpleNamespace(**{**vars(args), "horizon": k}))
    return tb


_INVALID: dict = {}
_ORIG_LOAD = g013.load_minute_bars   # g013's own 1-minute loader (import time, before build_day swaps in _loader)


def _loader(path):
    """g013.load_minute_bars replacement: 60-tick bars; their invalid flags are kept aside for the event filter"""
    bars = load_60t_bars(Path(path))
    if bars is None:
        return None
    _INVALID[str(path)] = bars["invalid"]
    return bars[["open", "high", "low", "close", "volume"]]


def market_features_on(args) -> bool:
    """[2026-12-23] (user) --market-features: off (default) = the market feature columns are written empty"""
    return str(getattr(args, "market_features", "off")) == "on"


def generation_params(args) -> dict:
    out = {"bar_basis": "60t", "bar_ticks": BAR_TICKS, "tp": args.tp, "sl": args.sl, "horizon_min": args.horizon_min,
           "slip_ticks": args.slip_ticks, "min_gap": args.min_gap, "feature_version": FEATURE_VERSION,
           "feature_history_bars": g013.FEATURE_HISTORY_BARS, "trigger_cache_bars": g013.TRIGGER_CACHE_BARS,
           "invalid_lookback": INVALID_LOOKBACK,
           "market_context": "etf_1m",   # [2026-12-23] (Antigravity P1) ETF context from the g001 1-minute files (new dataset tag)
           "crash_open_gap_pct": float(getattr(cfg, "EDGE_CRASH_OPEN_GAP_PCT", 2.0)),
           "crash_open_sl_pct": float(getattr(cfg, "EDGE_CRASH_OPEN_SL_PCT", 1.5))}
    if not market_features_on(args):
        out["market_features"] = "off"   # [2026-12-23] (user) its own tag; "on" keeps the tag of the datasets built before
    return out


def dataset_tag(args) -> str:
    digest = hashlib.md5(json.dumps(generation_params(args), sort_keys=True).encode()).hexdigest()[:6]
    return f"v{FEATURE_VERSION}_t60_tp{args.tp:g}_sl{args.sl:g}_m{args.horizon_min:g}_{digest}"


def tick_days() -> list[str]:
    if not TICK_ROOT.is_dir():
        return []
    return sorted(d.name for d in TICK_ROOT.iterdir() if d.is_dir() and d.name.isdigit() and len(d.name) == 8)


def build_day(task) -> tuple[str, int, float]:
    trade_date, a = task
    args = argparse.Namespace(**a)
    started = time.time()
    g013.triple_barrier = _time_barrier(_ORIG_TB)
    try:
        return _build_day(trade_date, args, started)
    finally:
        # (Antigravity re-review P3) g013 as it was: a caller in this process that uses g013 afterwards gets its own functions
        g013.load_minute_bars = _ORIG_LOAD
        g013.triple_barrier = _ORIG_TB


def _build_day(trade_date: str, args, started: float) -> tuple[str, int, float]:
    out_dir = OUT_ROOT / "dataset" / dataset_tag(args)
    out_path = out_dir / f"events_{trade_date}.csv.gz"
    config = build_strategy_config(cfg)
    day_ticks = TICK_ROOT / trade_date
    tick_files = {p.stem: p for p in day_ticks.glob("*.csv") if p.stem.isdigit()}
    day_dir = DATA_ROOT / trade_date
    prev_dir = find_prev_data_dir(DATA_ROOT, trade_date)
    minute_files = g013._index_dir(day_dir, "_10s.txt") if day_dir.is_dir() else {}
    daily_files = g013._index_dir(prev_dir, "_daily.csv")
    # (Antigravity P1) the market (ETF) context is the g001 1-minute files (*_10s.txt), as live r022 reads it: g013's own loader
    # (a worker's earlier day left _loader in place), then the symbols' 60-tick bars
    g013.load_minute_bars = _ORIG_LOAD
    etf_frames, etf_prev_closes = g013._load_etf_context(trade_date, minute_files, daily_files) if minute_files else ({}, {})
    g013.load_minute_bars = _loader
    rows: list[dict] = []
    for code, path in sorted(tick_files.items()):
        try:
            ev = g013.build_symbol_day(code, trade_date, path, daily_files.get(code), config, args, None,
                                       etf_frames=etf_frames or None, etf_prev_closes=etf_prev_closes or None)
            inv = _INVALID.pop(str(path), None)
            if inv is not None and ev:
                flags = inv.astype(bool)
                keep = []
                for e in ev:
                    t = pd.Timestamp(e["ts"])
                    recent = flags[flags.index <= t].iloc[-INVALID_LOOKBACK:]
                    if not bool(recent.any()):
                        keep.append(e)
                ev = keep
            rows.extend(ev)
        except Exception as exc:
            print(f"[WARN] {trade_date} {code}: {type(exc).__name__}: {exc}", flush=True)
    cols = ["date", "code", "ts", "price", "trigger", *FEATURE_NAMES, *g013.LABEL_COLUMNS]
    df = pd.DataFrame(rows, columns=cols)
    if not market_features_on(args):
        # [2026-12-23] (user) no market features: empty columns (the labels above already used the market context)
        df[list(MARKET_FEATURE_NAMES)] = float("nan")
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.gz")
    df.to_csv(tmp, index=False, compression="gzip")
    os.replace(tmp, out_path)
    return trade_date, len(df), time.time() - started


_ORIG_TB = g013.triple_barrier


def build_parser() -> argparse.ArgumentParser:
    lab = g013.chosen_label("trade")
    p = argparse.ArgumentParser(description="Edge AI dataset on 60-tick bars (g011 tick files)")
    p.add_argument("--dates", nargs="*")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--tp", type=float, default=float(lab["tp"]))
    p.add_argument("--sl", type=float, default=float(lab["sl"]))
    p.add_argument("--horizon-min", type=float, default=float(lab["horizon"]), help="time barrier in minutes")
    p.add_argument("--slip-ticks", type=int, default=1)
    p.add_argument("--min-gap", type=int, default=5, help="min bars between events of one code")
    p.add_argument("--market-features", choices=("off", "on"), default="off",
                   help="off (default, user 2026-12-23): the market feature columns empty - the model does not use them")
    return p


def default_tag() -> str:
    """[2026-12-23] the dataset tag of the default options (g073 trains it when no --tag is given)"""
    args = build_parser().parse_args([])
    args.horizon = 0
    return dataset_tag(args)


def main() -> None:
    args = build_parser().parse_args()
    args.horizon = 0  # unused (time barrier in minutes)
    tag = dataset_tag(args)
    out_dir = OUT_ROOT / "dataset" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "params.json").write_text(json.dumps({**generation_params(args), "target": "y"}, indent=1), encoding="utf-8")
    choice = g013.EDGE_AI_DIR / "exit_choice.json"
    if choice.exists() and not (OUT_ROOT / "exit_choice.json").exists():
        (OUT_ROOT / "exit_choice.json").write_text(choice.read_text(encoding="utf-8"), encoding="utf-8")
    days = args.dates or tick_days()
    today = datetime.now().strftime("%Y%m%d")
    if not args.dates and datetime.now().strftime("%H%M") < "1540":
        days = [d for d in days if d != today]
    todo = [d for d in days if args.rebuild or not (out_dir / f"events_{d}.csv.gz").exists()]
    print(f"tag {tag}: {len(todo)} day(s) to build", flush=True)
    a = vars(args)
    with Pool(max(1, args.workers)) as pool:
        for d, n, s in pool.imap_unordered(build_day, [(d, a) for d in todo]):
            print(f"{d}: {n} events ({s:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
