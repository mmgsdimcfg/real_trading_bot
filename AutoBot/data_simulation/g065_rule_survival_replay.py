# -*- coding: utf-8 -*-
"""G065 rule trading survival replay (규칙 매매 존폐 판정 재생).

Question: does rule trading, executed the way r003 executes it today, earn a positive net expectancy after costs?
Pre-registered verdict (rule condition review 2026-12-09: Antigravity design, Codex agreed, Antigravity review round 1).
Primary candidate = extended (the live variant); normal = reference only. HOLD period, base case:
  GO           active days G >= 6 AND n >= 20 AND day-block bootstrap 95 % lower bound > 0 AND day-mean t 95 % lower
               bound > 0 (df = G - 1)
  UNDECIDABLE  G < 6 or n < 20; or the bootstrap bound > 0 but the t bound <= 0; or HOLD mean > 0 with the bootstrap
               bound <= 0 while ALL passes both bounds
  NO-GO        otherwise -> stopping REAL rule orders is recommended. The decision itself stays the user's.

Live execution replayed for every g003 entry (live_trade_plan, called inside g003 through G003_EXIT_ENGINE=r024):
  gates      r005 _021 spread (<= MAX_ENTRY_SPREAD_TICKS on the newest print's quote) and _025 thin ask book (total
             ask < 0.5 x total bid; days without the totals pass) at the signal - g003 models neither
  flow wait  r003 _poll_flow_waits / r032: polled every second from the signal with r032.read_flow on the prints
             received so far; order at the first 'flow' or at the deadline ('timeout'); dropped at the 15:20 cutoff
  buy legs   r003 place_buy_order: market leg (BUY_SPLIT_MARKET_RATIO) at the best ask, limit leg at the best bid,
             re-priced after BUY_ORDER_REPRICE_AFTER_SECONDS (fresh bid -> ask -> market), given up above the chase
             cap. A resting bid fills on a print below it, or once the sell volume printed at it covers the queue
             ahead (bidp_rsqn1 where the file has it; else only a print below it)
  exits      r027 LiveExitManager (memory only, its tick tail = the prints received by the replay clock) asked once
             per r003 turn of the symbol: G065_TURN_S (default 120 s = median per-symbol turn since 11-30), first
             look one turn after the signal. Every order is a KRX market sell filled at the best bid of the newest
             print; orders 15:20 ~ 15:30 fill at the closing auction price. NXT-tradeable holdings skip the
             engine's 15:15 force exit (r003 _wire_force_off) and stay to the NXT after-market: net stop
             -AUTO_SELL_STOP_NET_PCT per turn (r006 _s04), 19:59:50 close at the best bid (no NXT prints that
             day -> the KRX close, flagged). Other holdings still open at 15:20 go to the closing auction.
Approximated or not replayed (reviews round 2; the report repeats it): the BUY evaluation runs every 10 s (g003; live
once per symbol turn plus the same-turn _022 re-check - so NO-GO is the stronger reading and GO only a conditional
pass); g003 books the planned buy at the signal (cash / position / caps up to ~90 s early) and the plan's sells at
their times (a fill it cannot book is counted per day; the report uses the plan); a KRX sell fills whole at the best
bid of the newest print (no depth, trade lock or partial fill); the second limit re-price (at the ask) fills at once,
partial fills of a resting bid and fills between a cancel request and its confirmation are left out; the flow wait
reads the prints received in the last 30 s (live: the raw file tail); the 19:59:50 NXT close fills at the best bid;
the daily-loss gate order dependence of g003; the venue routing (SOR) of the sells.

Stages
  run       g003 day simulation per (variant, day) with G003_EXIT_ENGINE=r024 (entries = g003, r005 parity; the
            position cap / cooldown / re-entry rules see the replayed exit times)
  baseline  the same code / day, K random entry moments (time of day from the strategy entries of the same period on
            other days - the one embargo day uses its own -, +-120 s, at least 300 s from every strategy signal of
            that code, a print within 60 s and the entry gates passed then) through the same execution
  turn      the strategy entries again with another exit turn length (pre-registered: 10 s = the design target,
            180 s / 210 s = slow live turns)
  report    net per trade (fee 0.015 % both sides + tax 0.20 % = 0.23 % round trip, from the run's snapshot), fill
            sensitivity, DEV 60 % / 1-day embargo / HOLD, day-block bootstrap + day-mean t, baseline pairs, turn
            sensitivity, diagnostics for ALL and HOLD, pre-registered verdict. Every day result is re-checked against
            the current sources, the run's overrides snapshot / environment and the tick file sizes: a mismatch makes
            the variant INVALID (no verdict)

Universe per day: the RULE_TARGET_CODES in force at that day's 09:00 (config/live_overrides_history.jsonl) when a list was
set, else every code with a tick file (the triple trigger needs the tick feed: a code without ticks was never bought live).

  python g065_rule_survival_replay.py run [--variants normal extended] [--dates D ...] [--workers 6] [--run main]
  python g065_rule_survival_replay.py baseline [--k 5] [--workers 6]
  python g065_rule_survival_replay.py turn --turn-s 10|180|210 [--workers 6]
  python g065_rule_survival_replay.py report
Output: <runtime>/data/sim/g065/<run>/

Update log:
- [2026-12-09] type=feat owner=claude
    summary: 신규 - 규칙 매매 존폐 판정 재생. 실전 실행 그대로: 진입 게이트(_021 스프레드 / _025 매도 잔량) -> 60초 체결 흐름
      대기(r032) -> 시장가 + 매수1호가 지정가 분할 매수(재주문 추격) -> r027 실전 청산 관리자를 r003 턴 주기(기본 120초)로
      판정, 시장가 매도는 매수1호가 체결, NXT 종목 보유분은 애프터마켓 순손실 손절 / 19:59:50 청산. 같은 종목 무작위 시각
      기준선(같은 기간 시각 풀, 진입 게이트 통과 시각만), 청산 턴 민감도(10 / 180 / 210초), 시간순 DEV / HOLD, 날짜 단위
      부트스트랩 + 일평균 t 하한, 사전 등록 3분 판정. 보고 시 코드 / 설정 스냅샷 / 틱 파일 크기를 다시 확인해 다르면 판정 안 함
    impact: sim only
    compatibility: backward-compatible
"""
from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import math
import multiprocessing
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, time as dt_time, timedelta
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "live_trading"))
sys.path.insert(0, str(HERE))

import r026_exit_shadow as r026  # noqa: E402
import r027_exit_live as r027  # noqa: E402
import r032_buy_flow_wait as r032  # noqa: E402
from r001_define_config import (  # noqa: E402
    AFTERNOON_NXT_FORCE_EXIT, AUTO_SELL_STOP_NET_PCT, BUY_ORDER_REPRICE_AFTER_SECONDS, BUY_ORDER_REPRICE_MAX_ATTEMPTS,
    BUY_ORDER_REPRICE_MAX_CHASE_PCT, BUY_SPLIT_MARKET_RATIO, DAY_CLOSE_ENABLED, ENABLE_BUY_SPLIT_MARKET_LIMIT,
    ENABLE_NXT_SESSION, ENABLE_NXT_TRADING, ENABLE_SPREAD_GATE, EXIT_ENGINE_CONFIG, LIVE_OVERRIDES_PATH,
    MAX_ENTRY_SPREAD_TICKS, ORDER_STATUS_POLL_INTERVAL_SECONDS, REGULAR_END, REGULAR_FORCE_EXIT,
    REGULAR_NEW_ENTRY_CUTOFF, REGULAR_START, RULE_BUY_FLOW_L1IMB_MIN, RULE_BUY_FLOW_OFI10_MIN,
    RULE_BUY_FLOW_STALE_SECONDS, RULE_BUY_FLOW_WAIT_SECONDS, RULE_NXT_TRADING, RUNTIME_DATA_DIR, RUNTIME_ROOT,
    SELL_ORDER_REPRICE_AFTER_SECONDS, TICK_DATA_DIR,
)
from r002_strategy_core_shared import is_regular_new_entry_blocked_time, is_rule_regular_buy_closed  # noqa: E402
from r006_sell_conditions import net_pnl_pct  # noqa: E402
from r008_strategy_v2 import krx_tick_size  # noqa: E402
from r009_tick_bars import parse_tick_row  # noqa: E402
from r024_adaptive_exit import ExitConfig, tick_down, tick_up  # noqa: E402
from g032_adaptive_exit_replay import ReplayTail  # noqa: E402

LIVE_CFG = ExitConfig.from_mapping(dict(EXIT_ENGINE_CONFIG or {}))   # the live engine's config (r003 builds it the same way)
FEE = LIVE_CFG.fee_pct / 100.0
TAX = LIVE_CFG.tax_pct / 100.0
OUT_ROOT = RUNTIME_DATA_DIR / "sim" / "g065"
HISTORY_PATH = RUNTIME_ROOT / "config" / "live_overrides_history.jsonl"
VARIANTS = ("normal", "extended")
PRIMARY = "extended"
DEV_SHARE = 0.6
EMBARGO_DAYS = 1
BOOT_N = 10000
SEED = 20261209
MIN_DAYS, MIN_N = 6, 20          # pre-registered sample floor (Antigravity round 1)
ASK_SANITY = 1.03                # a quote more than 3 % away from the print is treated as missing (bad quote)
TURN_S = float(os.environ.get("G065_TURN_S", "") or 120.0)
FLOW_WAIT_ON = str(os.environ.get("G065_FLOW_WAIT", "1")).strip() not in ("0", "off", "false", "")
FLOW_POLL_S = 1.0                # r003 polls the waits at every symbol step (~1 s apart)
FLOW_ROWS = 1500                 # rows handed to r032.read_flow (its own tail read is 256 KB ~ 1300 rows)
CONFIRM_S = float(ORDER_STATUS_POLL_INTERVAL_SECONDS)   # a fill shows in the account at the next status poll
THIN_ASK_RATIO = 0.5             # r005 _025
EPS = 1e-9
_MGR_DIR = Path(tempfile.gettempdir()) / "g065_exit_mgr"


# ---------------------------------------------------------------------------
# tick data
# ---------------------------------------------------------------------------

def _num(v) -> float | None:
    try:
        s = str(v).strip()
        return float(s) if s else None
    except (TypeError, ValueError):
        return None


@dataclass
class DayData:
    code: str
    header: list
    ticks: list        # r009 Tick, receive order
    keys: list         # receive time of each print
    lines: list        # the raw row (for r032.read_flow)
    bidq: list         # bidp_rsqn1 or None
    ask_tot: list      # total_askp_rsqn or None
    bid_tot: list      # total_bidp_rsqn or None
    session: list      # "regular" / "close_auction" / ... ("" when the file has no session column)

    def k_at(self, t: datetime) -> int:
        return bisect.bisect_right(self.keys, t)


@dataclass
class Quote:
    price: float
    ask: float
    bid: float
    bidq: float | None
    ask_tot: float | None
    bid_tot: float | None
    recv: datetime


def _read_day(path: Path, code: str, only_session: str | None = None) -> DayData:
    items = []
    header: list = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None) or []
            if header and header[0].startswith("﻿"):
                header[0] = header[0][1:]
            idx = {h: i for i, h in enumerate(header)}
            for n, fields in enumerate(reader):
                if len(fields) != len(header):           # torn row (r009 iter_tick_file skips them too)
                    continue
                t = parse_tick_row(dict(zip(header, fields)))
                if t is None:
                    continue
                if only_session is not None:     # NXT file: some days also hold pre-market / day-session rows
                    sess = fields[idx["session"]].strip() if "session" in idx else ""
                    if (sess and sess != only_session) or (not sess and t.ts.time() < REGULAR_END):
                        continue
                g = (lambda name: _num(fields[idx[name]]) if name in idx else None)
                items.append((t.recv or t.ts, n, t, ",".join(fields), g("bidp_rsqn1"), g("total_askp_rsqn"),
                              g("total_bidp_rsqn"), fields[idx["session"]].strip() if "session" in idx else ""))
    items.sort(key=lambda x: (x[0], x[1]))
    return DayData(code, header, [x[2] for x in items], [x[0] for x in items], [x[3] for x in items],
                   [x[4] for x in items], [x[5] for x in items], [x[6] for x in items], [x[7] for x in items])


_DAY_CACHE: "OrderedDict[tuple[str, str, str], DayData]" = OrderedDict()
_DAY_CACHE_MAX = 6


def day_data(date_str: str, code: str, venue: str = "KRX") -> DayData:
    """The day's prints of one code in receive order (KRX file, or the NXT after-market file), cached per process."""
    key = (date_str, str(code).zfill(6), venue)
    hit = _DAY_CACHE.get(key)
    if hit is not None:
        _DAY_CACHE.move_to_end(key)
        return hit
    folder = TICK_DATA_DIR / date_str / ("nxt" if venue == "NXT" else "")
    dd = _read_day(folder / f"{key[1]}.csv", key[1], "post" if venue == "NXT" else None)
    _DAY_CACHE[key] = dd
    while len(_DAY_CACHE) > _DAY_CACHE_MAX:
        _DAY_CACHE.popitem(last=False)
    return dd


def quote_at(dd: DayData, t: datetime) -> Quote | None:
    """The newest print received by `t` with the quote it carried."""
    k = dd.k_at(t)
    if k == 0:
        return None
    i = k - 1
    tk = dd.ticks[i]
    return Quote(float(tk.price), float(tk.ask1 or 0.0), float(tk.bid1 or 0.0), dd.bidq[i], dd.ask_tot[i],
                 dd.bid_tot[i], dd.keys[i])


def buy_px(q: Quote) -> tuple[float, bool]:
    """Marketable buy: the best ask (never below the print); no / implausible ask -> print + 1 tick (fallback=True)."""
    if q.ask > 0 and q.price <= q.ask <= q.price * ASK_SANITY:
        return q.ask, False
    return float(tick_up(q.price)), True


def sell_px(q: Quote) -> tuple[float, bool]:
    """Market sell: the best bid (never above the print); no / implausible bid -> print - 1 tick (fallback=True)."""
    if q.bid > 0 and q.price / ASK_SANITY <= q.bid <= q.price:
        return q.bid, False
    return float(tick_down(q.price)), True


def close_auction_px(dd: DayData) -> tuple[float, datetime] | None:
    """The KRX closing auction print (session close_auction; a file without sessions: the first print stamped
    15:30 ~ 15:40 - later prints are the after-hours sessions)."""
    for i, t in enumerate(dd.ticks):
        if dd.session[i] == "close_auction" or (not dd.session[i] and REGULAR_END <= t.ts.time() < dt_time(15, 40)):
            return float(t.price), dd.keys[i]
    return None


# ---------------------------------------------------------------------------
# entry: gates, flow wait, buy legs
# ---------------------------------------------------------------------------

def entry_gate(q: Quote | None) -> tuple[str | None, float | None]:
    """r005 _021 spread gate and _025 thin-ask check on the quote at the signal. (reject reason or None, spread ticks)"""
    if q is None:
        return "NO_PRINT_BEFORE_SIGNAL", None
    ticks = None
    if q.bid > 0 and q.ask >= q.bid:
        ticks = (q.ask - q.bid) / krx_tick_size(q.bid)
    if ENABLE_SPREAD_GATE:
        if ticks is None:
            return "SPREAD_NO_QUOTE", None
        if ticks > MAX_ENTRY_SPREAD_TICKS + EPS:
            return "SPREAD_TOO_WIDE", ticks
    if q.ask_tot is not None and q.bid_tot is not None and q.bid_tot > 0 and q.ask_tot < q.bid_tot * THIN_ASK_RATIO:
        return "ORDERBOOK_ASK_THIN", ticks
    return None, ticks


_FLOW_TMP: Path | None = None


def _flow_snap(dd: DayData, now: datetime):
    """r032.read_flow on a file holding the prints received by `now` (the live reader, unchanged)."""
    global _FLOW_TMP
    if _FLOW_TMP is None:
        _FLOW_TMP = Path(tempfile.gettempdir()) / f"g065_flow_{os.getpid()}.csv"
    k = dd.k_at(now)
    lo = max(0, k - FLOW_ROWS)
    if k:   # the 10 s window is by exchange time before the newest print: rows received 30 s before it are plenty
        lo = max(lo, bisect.bisect_left(dd.keys, dd.keys[k - 1] - timedelta(seconds=30)))
    with open(_FLOW_TMP, "w", encoding="utf-8", newline="") as f:
        f.write(",".join(dd.header) + "\n")
        for line in dd.lines[lo:k]:
            f.write(line + "\n")
    return r032.read_flow(_FLOW_TMP)


def flow_wait(dd: DayData, signal_ts: datetime) -> tuple[datetime | None, str, int]:
    """When r003 sends the buy: (order time or None = dropped, why, checks)."""
    if not FLOW_WAIT_ON or float(RULE_BUY_FLOW_WAIT_SECONDS) <= 0:
        return signal_ts, "off", 0
    w = r032.FlowWait(code=dd.code, started=signal_ts,
                      deadline=signal_ts + timedelta(seconds=float(RULE_BUY_FLOW_WAIT_SECONDS)))
    now = signal_ts
    last_k, snap = -1, None
    while True:
        tt = now.time()
        if (tt >= REGULAR_NEW_ENTRY_CUTOFF or not (REGULAR_START <= tt <= REGULAR_END)
                or is_rule_regular_buy_closed(tt) or is_regular_new_entry_blocked_time(tt)):   # r003 is_new_entry_allowed
            return None, "entry_window_closed", w.checks
        k = dd.k_at(now)
        if k != last_k:                      # the same prints -> the same snapshot (only the staleness ages)
            snap, last_k = _flow_snap(dd, now), k
        w.checks += 1
        why = r032.decide(w, now, snap, True, RULE_BUY_FLOW_OFI10_MIN, RULE_BUY_FLOW_L1IMB_MIN,
                          RULE_BUY_FLOW_STALE_SECONDS)
        if why is not None:
            return now, why, w.checks
        now += timedelta(seconds=FLOW_POLL_S)


def _queue_ahead(dd: DayData, at: datetime, limit: float) -> float | None:
    """Shares ahead of a bid joined at `limit` at time `at`: the bid1 queue when we join it, 0 when we improve the bid,
    None (unknown -> only a print below fills) when the file has no queue or we sit below the best bid."""
    q = quote_at(dd, at)
    if q is None or q.bidq is None:
        return None
    if abs(q.bid - limit) < EPS:
        return float(q.bidq)
    if limit > q.bid:
        return 0.0
    return None


def _rest_fill(dd: DayData, start: datetime, until: datetime, limit: float, qty: int) -> datetime | None:
    """Receive time at which a resting buy at `limit` (joined at `start`) is filled by `until`, else None."""
    ahead = _queue_ahead(dd, start, limit)
    cum = 0.0
    i = dd.k_at(start)
    while i < len(dd.ticks) and dd.keys[i] <= until:
        t = dd.ticks[i]
        if t.price < limit - EPS:
            return dd.keys[i]
        if ahead is not None and abs(t.price - limit) < EPS and int(t.side) == 5:
            cum += float(t.qty)
            if cum >= ahead + qty:
                return dd.keys[i]
        i += 1
    return None


def limit_leg(dd: DayData, t0: datetime, qty: int) -> dict:
    """r003 split-buy limit leg: the best bid, then (after BUY_ORDER_REPRICE_AFTER_SECONDS unfilled, cancel seen at the
    next status poll) a fresh bid -> the ask -> market; given up when the next price is above the chase cap."""
    q0 = quote_at(dd, t0)
    limit = q0.bid if q0.bid > 0 else q0.price
    ref = limit
    sub, attempt, mode = t0, 0, "bid"
    while True:
        cross = quote_at(dd, sub)
        if cross is not None and cross.ask > 0 and limit >= cross.ask - EPS:
            return {"role": "limit", "qty": qty, "price": float(cross.ask), "ts": sub.isoformat(), "attempt": attempt,
                    "mode": mode}
        check = sub + timedelta(seconds=float(BUY_ORDER_REPRICE_AFTER_SECONDS))
        hit = _rest_fill(dd, sub, check, limit, qty)
        if hit is not None:
            return {"role": "limit", "qty": qty, "price": float(limit), "ts": hit.isoformat(), "attempt": attempt,
                    "mode": mode}
        if attempt >= int(BUY_ORDER_REPRICE_MAX_ATTEMPTS):
            return {"role": "limit", "qty": 0, "why": "max_attempts", "attempt": attempt}
        attempt += 1
        qr = quote_at(dd, check)
        cand = (qr.ask if attempt >= 2 else qr.bid) or qr.bid or qr.ask
        if ref > 0 and cand > ref * (1.0 + float(BUY_ORDER_REPRICE_MAX_CHASE_PCT) / 100.0) + EPS:
            return {"role": "limit", "qty": 0, "why": "chase_cap", "attempt": attempt, "cand": float(cand),
                    "ref": float(ref)}
        mode = "market" if attempt >= int(BUY_ORDER_REPRICE_MAX_ATTEMPTS) else ("ask" if attempt >= 2 else "bid")
        sub = check + timedelta(seconds=float(ORDER_STATUS_POLL_INTERVAL_SECONDS))
        qs = quote_at(dd, sub)
        if mode in ("ask", "market"):
            px, fb = buy_px(qs)
            return {"role": "limit", "qty": qty, "price": float(px), "ts": sub.isoformat(), "attempt": attempt,
                    "mode": mode, "ask_fallback": fb}
        limit = qs.bid if qs.bid > 0 else qs.price


def buy_legs(dd: DayData, t0: datetime, qty: int) -> list[dict]:
    """r003 place_buy_order for a rule entry: market leg + best-bid limit leg (one market order when qty < 2)."""
    q = quote_at(dd, t0)
    if ENABLE_BUY_SPLIT_MARKET_LIMIT and qty >= 2:
        m = max(1, min(int(round(qty * float(BUY_SPLIT_MARKET_RATIO))), qty - 1))
        specs = [("market", m), ("limit", qty - m)]
    elif ENABLE_BUY_SPLIT_MARKET_LIMIT:
        specs = [("market", qty)]
    else:
        specs = [("limit", qty)]
    out = []
    for role, n in specs:
        if role == "market":
            px, fb = buy_px(q)
            out.append({"role": "market", "qty": n, "price": float(px), "ts": t0.isoformat(), "ask_fallback": fb})
        else:
            out.append(limit_leg(dd, t0, n))
    return out


# ---------------------------------------------------------------------------
# exits: r027 LiveExitManager at the turn cadence
# ---------------------------------------------------------------------------

_ORIG_RVOL = r026.load_rvol_profile


@lru_cache(maxsize=512)
def _rvol_cached(data_dir: str, code: str, date_str: str):
    return _ORIG_RVOL(Path(data_dir), code, date_str)


def _rvol_profile(data_dir, code, date_str, *args, **kwargs):
    """r026 / r027 read up to 40 day folders per position for the relative-volume profile; the result depends only on
    (folder, code, date), so it is computed once per process."""
    if args or kwargs:
        return _ORIG_RVOL(data_dir, code, date_str, *args, **kwargs)
    return _rvol_cached(str(data_dir), str(code), str(date_str))


def _quiet(_msg: str) -> None:
    return None


class ReplayExitManager(r027.LiveExitManager):
    """The live manager in memory: no restore / state / decision files; an internal error raises (no silent fallback)."""

    def __init__(self, date_str: str, cfg: ExitConfig | None = None):
        self.trade_records: list[dict] = []
        super().__init__(TICK_DATA_DIR, RUNTIME_DATA_DIR, _MGR_DIR, date_str, _quiet, cfg or LIVE_CFG, cleanup=False,
                         async_profile=False)

    def _restore(self) -> None:
        return None

    def persist(self, now: datetime | None = None) -> None:
        return None

    def _decision(self, rec: dict, event: bool) -> None:
        return None

    def _write(self, path: Path, rec: dict) -> int:
        self.trade_records.append(rec)
        return 0

    def _error(self, where: str, exc: Exception) -> None:
        raise RuntimeError(f"r027 {where}: {type(exc).__name__}: {exc}") from exc


@contextmanager
def _replay_feed(feed: ReplayTail):
    """r027 builds its tick tail as TickFileTail(path) - during one replay that is the replay clock's tail."""
    saved = (r027.TickFileTail, r027.load_rvol_profile)
    r027.TickFileTail = lambda _path: feed
    r027.load_rvol_profile = _rvol_profile
    try:
        yield
    finally:
        r027.TickFileTail, r027.load_rvol_profile = saved


def force_off_for(nxt_tradeable: bool) -> bool:
    """r003 _wire_force_off for a rule holding: (not day close) or its day close is not the regular one."""
    nxt_on = bool(ENABLE_NXT_SESSION and ENABLE_NXT_TRADING and RULE_NXT_TRADING)
    close_at = AFTERNOON_NXT_FORCE_EXIT if (nxt_tradeable and nxt_on) else REGULAR_FORCE_EXIT
    return (not DAY_CLOSE_ENABLED) or close_at != REGULAR_FORCE_EXIT


def carried_to_nxt(nxt_tradeable: bool) -> bool:
    """r003 day_close_time: a rule holding of an NXT-tradeable symbol is closed at 19:59:50 in the NXT after-market
    (RULE_NXT_TRADING) instead of 15:20. DAY_CLOSE_ENABLED=False (overnight holding) is not replayed."""
    if not DAY_CLOSE_ENABLED:
        raise ValueError("DAY_CLOSE_ENABLED=False: overnight rule holdings are not replayed by g065")
    return bool(nxt_tradeable and ENABLE_NXT_SESSION and ENABLE_NXT_TRADING and RULE_NXT_TRADING)


def nxt_sell(nd: DayData, now: datetime) -> tuple[datetime, float, bool]:
    """r003 place_sell_order on NXT (no market orders there): a limit at the best ask, filled when a buyer prints at or
    above it within SELL_ORDER_REPRICE_AFTER_SECONDS; else cancelled at the next status poll and re-sent at the then
    best bid (marketable). Returns (fill time, price, fallback)."""
    q = quote_at(nd, now)
    if q is None:
        return now, 0.0, True
    limit = q.ask if q.ask > 0 else q.price
    until = now + timedelta(seconds=float(SELL_ORDER_REPRICE_AFTER_SECONDS))
    i = nd.k_at(now)
    while i < len(nd.ticks) and nd.keys[i] <= until:
        t = nd.ticks[i]
        if t.price > limit + EPS or (abs(t.price - limit) < EPS and int(t.side) == 1):
            return nd.keys[i], float(limit), False
        i += 1
    at_ = until + timedelta(seconds=float(ORDER_STATUS_POLL_INTERVAL_SECONDS))
    px, fb = sell_px(quote_at(nd, at_))
    return at_, px, fb


def turn_times(signal_ts: datetime, turn_s: float, after: datetime, until: datetime):
    k = 1
    while True:
        t = signal_ts + timedelta(seconds=turn_s * k)
        k += 1
        if t > until:
            return
        if t > after:
            yield t


def _fill(ts: datetime, qty: int, price: float, reason: str, kind: str, phase: str, fallback: bool = False) -> dict:
    return {"ts": ts.isoformat(), "qty": int(qty), "price": float(price), "reason": reason, "kind": kind,
            "phase": phase, "px_fallback": bool(fallback)}


def live_trade_plan(date_str: str, code: str, name: str, signal_ts: datetime, qty: int, nxt_tradeable: bool = False,
                    turn_s: float | None = None, cfg: ExitConfig | None = None) -> dict:
    """One rule entry as r003 executes it today (see the module doc). ok=False: no buy happened (gate / wait dropped /
    nothing filled) - the caller undoes the simulated buy. Fills are listed in time order."""
    code = str(code).zfill(6)
    turn = float(turn_s or TURN_S)
    dd = day_data(date_str, code)
    out: dict = {"turn_s": turn, "nxt_tradeable": bool(nxt_tradeable)}
    if qty <= 0:
        return {**out, "ok": False, "why": "QTY_ZERO", "fills": []}
    q_sig = quote_at(dd, signal_ts)
    gate, ticks = entry_gate(q_sig)
    out["signal_spread_ticks"] = ticks
    if gate:
        return {**out, "ok": False, "why": gate, "stage": "gate", "fills": []}
    t0, why, checks = flow_wait(dd, signal_ts)
    out.update({"flow": why, "flow_checks": checks})
    if t0 is None:
        return {**out, "ok": False, "why": "FLOW_WAIT_DROPPED", "stage": "flow", "fills": []}
    q0 = quote_at(dd, t0)
    legs = buy_legs(dd, t0, int(qty))
    got = [lg for lg in legs if lg["qty"] > 0]
    out.update({"order_ts": t0.isoformat(), "flow_wait_s": (t0 - signal_ts).total_seconds(), "legs": legs,
                "entry_last": q0.price, "entry_ask": q0.ask, "entry_bid": q0.bid,
                "entry_quote_age_s": (t0 - q0.recv).total_seconds(),
                "spread_ticks": ((q0.ask - q0.bid) / krx_tick_size(q0.bid)) if (q0.bid > 0 and q0.ask >= q0.bid) else None,
                "ask_fallback": any(lg.get("ask_fallback") for lg in legs)})
    if not got:
        return {**out, "ok": False, "why": "BUY_NOT_FILLED", "stage": "fill", "fills": []}
    qty_f = sum(lg["qty"] for lg in got)
    entry = sum(lg["qty"] * lg["price"] for lg in got) / qty_f
    legs_at = sorted((datetime.fromisoformat(lg["ts"]), lg["qty"], lg["price"]) for lg in got)
    out.update({"qty_filled": qty_f, "entry": entry})

    day = signal_ts.date()
    cont_end = datetime.combine(day, REGULAR_NEW_ENTRY_CUTOFF)      # 15:20 continuous trading ends
    reg_end = datetime.combine(day, REGULAR_END)                    # 15:30 closing auction
    carry = carried_to_nxt(nxt_tradeable)
    close = close_auction_px(dd)
    mgr = ReplayExitManager(date_str, cfg)
    mgr.engine.force_off = (lambda _c, _v=force_off_for(nxt_tradeable): _v)
    feed = ReplayTail(dd.ticks)
    fills: list[dict] = []
    sold = 0
    last_fill = None
    errors: list[str] = []
    first_in = legs_at[0][0] + timedelta(seconds=CONFIRM_S)
    decide_until = reg_end if carry else cont_end - timedelta(microseconds=1)
    holding_left = qty_f
    with _replay_feed(feed):
        for now in turn_times(signal_ts, turn, first_in - timedelta(microseconds=1), decide_until):
            in_acct = [(ts, n, p) for ts, n, p in legs_at if ts + timedelta(seconds=CONFIRM_S) <= now]
            pending_buy = len(in_acct) < len(legs_at)
            bought = sum(n for _, n, _ in in_acct)
            held = bought - sold
            if held <= 0:
                if pending_buy:
                    continue
                break
            avg = sum(n * p for _, n, p in in_acct) / bought
            feed.now = now
            q = quote_at(dd, now)
            pos = {"quantity": held, "buy_price": avg, "entry_buy_time": t0}
            try:
                order = mgr.decide(code, name, now, pos, None, q.price if q else None, {}, sell_fill=last_fill,
                                   sell_in_flight=False, buy_in_flight=pending_buy)
            except RuntimeError as exc:
                # r006 _x10: an engine error -> this turn falls back to the net stop (_s04) on the turn's price
                errors.append(f"{now:%H:%M:%S} {exc}"[:200])
                if q is not None and net_pnl_pct(avg, q.price) <= -float(AUTO_SELL_STOP_NET_PCT) + EPS:
                    if now < cont_end:
                        px, fb = sell_px(q)
                        fills.append(_fill(now, held, px, "NET_STOP_LOSS_ENGINE_ERROR", "STOP", "regular", fb))
                    else:
                        fills.append(_fill(reg_end, held, close[0] if close else q.price, "NET_STOP_LOSS_ENGINE_ERROR",
                                           "STOP", "close_auction", close is None))
                    sold += held
                    if now >= cont_end:
                        break                                        # in the auction until 15:30 (sell pending)
                continue
            if order is None:
                continue
            n = min(int(order.qty), held)
            mgr.submitted(order, True, False, now)
            sold += n
            if now < cont_end:
                px, fb = sell_px(q) if q else (float(tick_down(avg)), True)
                fills.append(_fill(now, n, px, order.reason, order.kind, "regular", fb))
                last_fill = {"reason": order.reason, "filled_qty": n, "at": now}
            else:
                # 15:20 ~ 15:30: the order rests in the closing auction - r003 sees it pending (no new engine order)
                # until it fills at 15:30, after which the after-market rules apply
                px = close[0] if close else (q.price if q else avg)
                fills.append(_fill(reg_end, n, px, order.reason, order.kind, "close_auction", close is None))
                break
        holding_left = qty_f - sold
        if holding_left > 0 and not carry:
            # r003 day close at 15:20 (REGULAR_FORCE_EXIT): the rest goes to the closing auction
            px = close[0] if close else (quote_at(dd, cont_end).price if quote_at(dd, cont_end) else entry)
            fills.append(_fill(reg_end, holding_left, px, "DAY_CLOSE_1520", "DAY_CLOSE", "close_auction", close is None))
            holding_left = 0
    out["nxt_carry"] = bool(holding_left > 0)
    out["nxt_fallback"] = False
    if holding_left > 0:
        avg = entry
        nd = day_data(date_str, code, "NXT")
        close_at = datetime.combine(day, AFTERNOON_NXT_FORCE_EXIT)
        if not nd.ticks:
            # no NXT after-market prints recorded that day: an assumption, flagged (report shows it / leaves it out)
            px = close[0] if close else entry
            fills.append(_fill(reg_end, holding_left, px, "NXT_NO_TICKS_KRX_CLOSE", "DAY_CLOSE", "close_auction", True))
            out["nxt_fallback"] = True
        else:
            done = False
            for now in turn_times(signal_ts, turn, reg_end, close_at - timedelta(microseconds=1)):
                q = quote_at(nd, now)
                if q is None or q.recv < reg_end:
                    continue                                         # no after-market print yet
                if net_pnl_pct(avg, q.price) <= -float(AUTO_SELL_STOP_NET_PCT) + EPS:   # r006 _s04 (stop_only path)
                    ts_, px, fb = nxt_sell(nd, now)
                    fills.append(_fill(ts_, holding_left, px, f"NET_STOP_LOSS_{float(AUTO_SELL_STOP_NET_PCT) * 100:.1f}PCT",
                                       "STOP", "nxt_post", fb))
                    done = True
                    break
            if not done:
                # 19:59:50 one-shot crossing limit (r001 AFTERNOON_NXT_FORCE_EXIT): filled at the best bid
                q = quote_at(nd, close_at)
                if q is None:
                    px, fb = (close[0] if close else entry), True
                else:
                    px, fb = sell_px(q)
                fills.append(_fill(close_at, holding_left, px, "DAY_CLOSE_NXT_1959", "DAY_CLOSE", "nxt_post", fb))
    rec = mgr.trade_records[-1] if mgr.trade_records else {}
    out.update({"ok": True, "fills": fills, "engine_errors": errors, "engine_reason": str(rec.get("reason", "")),
                "peak_pct": rec.get("peak_pct"), "engine_orders": len(rec.get("orders", []) or [])})
    return out


def net_pct(entry: float, fills: list[dict], entry_ticks: int = 0, exit_ticks: int = 0, costs: bool = True) -> float:
    """Net % of one round trip: buy fee on the cost, sell fee + tax on the proceeds. entry_ticks moves the entry up
    (> 0) or down (< 0), exit_ticks moves every exit down by that many ticks (fill sensitivity)."""
    if entry_ticks > 0:
        e = float(tick_up(entry, entry_ticks))
    elif entry_ticks < 0:
        e = float(tick_down(entry, -entry_ticks))
    else:
        e = float(entry)
    qty = sum(int(f["qty"]) for f in fills)
    if qty <= 0 or e <= 0:
        return float("nan")
    proceeds = sum(int(f["qty"]) * (tick_down(float(f["price"]), exit_ticks) if exit_ticks else float(f["price"]))
                   for f in fills)
    if not costs:
        return (proceeds / (e * qty) - 1.0) * 100.0
    return (proceeds * (1.0 - FEE - TAX) / (e * qty * (1.0 + FEE)) - 1.0) * 100.0


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

_HELPERS_MARK = "# helpers" + chr(10)

def _lower_priority() -> None:
    """Runs the calling process below normal priority, so a live r003 on the same host keeps its turn cadence."""
    try:
        if os.name == "nt":
            import ctypes
            k32 = ctypes.windll.kernel32
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)   # BELOW_NORMAL_PRIORITY_CLASS
        else:
            os.nice(10)
    except Exception:  # noqa: BLE001
        pass


def _spawn_kwargs() -> dict:
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)}
    return {"preexec_fn": lambda: os.nice(10)}


def tick_days(before: str) -> list[str]:
    days = []
    for p in sorted(TICK_DATA_DIR.iterdir()):
        if p.is_dir() and p.name.isdigit() and len(p.name) == 8 and p.name < before:
            if any(q.suffix == ".csv" for q in p.iterdir()):
                days.append(p.name)
    return days


def _target_changes() -> list[tuple[str, list]]:
    out = []
    if not HISTORY_PATH.exists():
        return out
    for line in HISTORY_PATH.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        ch = (rec.get("changes") or {}).get("RULE_TARGET_CODES")
        if isinstance(ch, dict) and "to" in ch:
            out.append((str(rec.get("ts", "")), list(ch.get("to") or [])))
    return sorted(out, key=lambda x: x[0])


def rule_universe(day: str, changes: list[tuple[str, list]]) -> tuple[list[str], str]:
    tick_codes = sorted(p.stem for p in (TICK_DATA_DIR / day).glob("*.csv") if len(p.stem) == 6)
    open_ts = f"{day[:4]}-{day[4:6]}-{day[6:]}T09:00:00"
    cur = None
    for ts, to in changes:
        if ts <= open_ts:
            cur = to
    if cur:
        return sorted(set(tick_codes) & {str(c).zfill(6) for c in cur}), "RULE_TARGET_CODES"
    return tick_codes, "tick_files"


def _write_overrides(run_dir: Path, variant: str) -> Path:
    data = json.loads(LIVE_OVERRIDES_PATH.read_text(encoding="utf-8"))
    ov = dict(data["overrides"] if isinstance(data, dict) and isinstance(data.get("overrides"), dict) else data)
    ov["RULE_TRADE_VARIANT"] = variant
    if variant == "normal":
        # [2026-12-25] the r001 literals are the Extended values and TRADE_MODE_LOCK turns "normal" into "extended": a normal replay
        # writes the archived normal values (a key the user's overrides set keeps that value, as before) and switches the lock off
        import r001_define_config as _r001
        ov["TRADE_MODE_LOCK"] = False
        for key, value in _r001._load_rule_normal_values().items():
            ov.setdefault(key, list(value) if isinstance(value, tuple) else value)
    path = run_dir / f"ov_{variant}.json"
    if path.exists():           # a run keeps the overrides it started with (resume = the same settings)
        return path
    path.write_text(json.dumps({"updated_at": datetime.now().isoformat(timespec="seconds"), "updated_by": "g065",
                                "source": str(LIVE_OVERRIDES_PATH), "overrides": ov}, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    return path


_DEP_RE = re.compile(r"^\s*(?:from|import)\s+([rg]\d{3}_\w+)", re.M)
_ENV_KEYS = ("AUTO_TRADING_RISK_PROFILE", "AUTO_TRADING_RUNTIME", "RISK_PROFILE", "ENTRY_TRIGGER_MODE_SIM")
_ENV_PREFIXES = ("G003_EXP_", "SIMULATE_")


def dep_files() -> list[Path]:
    """g003, this replay and every r0xx / g0xx module either imports (static import lines, transitively), plus the risk
    profiles r001 applies at import."""
    dirs = (HERE, HERE.parent / "live_trading")
    seen: dict[str, Path] = {}
    todo = [HERE / "g003_trade_simulate_by_date.py", HERE / "g065_rule_survival_replay.py"]
    while todo:
        p = todo.pop()
        if p.name in seen:
            continue
        seen[p.name] = p
        try:
            text = p.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        for mod in _DEP_RE.findall(text):
            for d in dirs:
                q = d / f"{mod}.py"
                if q.exists():
                    todo.append(q)
                    break
    profiles = sorted((HERE.parent / "live_trading" / "risk_profiles").glob("*.json"))
    return sorted(seen.values(), key=lambda p: p.name) + profiles


@lru_cache(maxsize=1)
def _g003_env_names() -> frozenset:
    text = (HERE / "g003_trade_simulate_by_date.py").read_text(encoding="utf-8-sig", errors="replace")
    return frozenset(re.findall(r'_env_(?:float|bool|int|str)\(\s*"([A-Z0-9_]+)"', text))


def run_env(environ=None) -> dict[str, str]:
    """The environment variables that change r001 / g003 results (risk profile, g003 experiments, every variable g003
    reads through its _env_* helpers - Codex round 3 #1)."""
    environ = os.environ if environ is None else environ
    names = _g003_env_names()
    return {k: str(environ[k]) for k in sorted(environ)
            if k in _ENV_KEYS or k in names or k.startswith(_ENV_PREFIXES)}


def config_hash(ov_path: Path, turn_s: float, flow: bool | None = None, env: dict | None = None) -> str:
    """What a result depends on besides the tick data: this module up to its helpers (= the replay; report / stage
    edits do not invalidate results), g003 and every module either imports, the risk profiles, the overrides snapshot,
    the turn length, the flow wait switch and the run's environment (Codex round 2 #10)."""
    h = hashlib.sha256()
    for p in dep_files():
        h.update(p.name.encode())
        if p.name == "g065_rule_survival_replay.py":
            h.update(p.read_text(encoding="utf-8").split(_HELPERS_MARK, 1)[0].encode())
        else:
            h.update(p.read_bytes())
    h.update(ov_path.read_bytes())
    h.update(f"turn={float(turn_s)} flow={FLOW_WAIT_ON if flow is None else bool(flow)}".encode())
    h.update(json.dumps(run_env() if env is None else env, sort_keys=True).encode())
    return h.hexdigest()[:16]


def day_input_id(day: str, codes: list[str]) -> str:
    """The day's inputs: the code list and the size of each KRX / NXT tick file (a re-collected day changes it)."""
    h = hashlib.sha256()
    for c in sorted(codes):
        h.update(c.encode())
        for p in (TICK_DATA_DIR / day / f"{c}.csv", TICK_DATA_DIR / day / "nxt" / f"{c}.csv"):
            try:
                h.update(str(p.stat().st_size).encode())
            except OSError:
                h.update(b"-")
    return h.hexdigest()[:16]


def run_hash(run_dir: Path, manifest: dict, variant: str, turn_s: float) -> str:
    """config_hash of one variant of a run, recomputed from the current sources (the run's snapshot / environment)."""
    return config_hash(run_dir / f"ov_{variant}.json", turn_s, bool(manifest.get("flow_wait", True)),
                       manifest.get("env") or {})


def load_jsonl(path: Path) -> list[dict]:
    """Records of a jsonl file; a line cut short by a killed writer is skipped."""
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def load_manifest(run_dir: Path) -> dict:
    return json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# stage: run
# ---------------------------------------------------------------------------

_MISS_RE = re.compile(r"could not book: (\d+)")


def _run_day(run_dir: Path, variant: str, day: str, codes: list[str], ov_path: Path, chash: str,
             turn_s: float) -> tuple[str, str, int, str]:
    vdir = run_dir / variant
    out = vdir / f"trades_{day}.jsonl"
    meta = vdir / f"trades_{day}.meta.json"
    input_id = day_input_id(day, codes)
    if out.exists() and meta.exists():
        m = json.loads(meta.read_text(encoding="utf-8"))
        if m.get("hash") == chash and m.get("input_id") == input_id:
            return variant, day, 0, "cached"
    out.unlink(missing_ok=True)
    meta.unlink(missing_ok=True)
    env = dict(os.environ)
    env.update({"AUTO_TRADING_LIVE_OVERRIDES": str(ov_path), "G003_EXIT_ENGINE": "r024", "G003_TRADES_JSONL": str(out),
                "G003_OUT_DIR": str(vdir / "g003"), "SIM_EXEC_MODEL": "instant", "G065_TURN_S": str(turn_s),
                "G065_FLOW_WAIT": "1" if FLOW_WAIT_ON else "0", "PYTHONIOENCODING": "utf-8"})
    cmd = [sys.executable, str(HERE / "g003_trade_simulate_by_date.py"), "--date", day, "--summary",
           "--capital", "1000000000", "--codes", *codes]
    err_path = vdir / "logs" / f"{day}.err"
    err_path.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now()
    with open(err_path, "w", encoding="utf-8") as err:
        rc = subprocess.run(cmd, cwd=str(HERE), env=env, stdout=subprocess.DEVNULL, stderr=err,
                            **_spawn_kwargs()).returncode
    secs = (datetime.now() - started).total_seconds()
    if rc == 0 and out.exists():
        err_text = err_path.read_text(encoding="utf-8", errors="replace")
        misses = sum(int(x) for x in _MISS_RE.findall(err_text))   # g003: plan fills its ledger could not book
        meta.write_text(json.dumps({"hash": chash, "input_id": input_id, "codes": len(codes), "ledger_misses": misses,
                                    "secs": round(secs), "done": datetime.now().isoformat(timespec="seconds")}),
                        encoding="utf-8")
        if not err_text.strip():
            err_path.unlink(missing_ok=True)
        return variant, day, rc, f"{secs:.0f}s" + (f" ledger misses {misses}" if misses else "")
    return variant, day, rc, f"FAILED after {secs:.0f}s (see {err_path})"


def stage_run(args) -> None:
    run_dir = OUT_ROOT / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    today = date.today().strftime("%Y%m%d")
    days = args.dates or tick_days(before=today)
    changes = _target_changes()
    mpath = run_dir / "manifest.json"
    manifest = load_manifest(run_dir) if mpath.exists() else {
        "created": datetime.now().isoformat(timespec="seconds"), "days": {}}
    env = run_env()
    ov = {v: _write_overrides(run_dir, v) for v in args.variants}
    hashes = {v: config_hash(ov[v], TURN_S, FLOW_WAIT_ON, env) for v in args.variants}
    plan = []
    for d in days:
        codes, source = rule_universe(d, changes)
        if not codes:
            continue
        manifest["days"][d] = {"codes": codes, "source": source}
        for v in args.variants:
            plan.append((v, d, codes))
    manifest.update({"variants": sorted(set(manifest.get("variants", [])) | set(args.variants)),
                     "hash": {**manifest.get("hash", {}), **hashes}, "env": env,
                     "turn_s": TURN_S, "flow_wait": FLOW_WAIT_ON, "fee_pct": LIVE_CFG.fee_pct,
                     "tax_pct": LIVE_CFG.tax_pct, "exit_cfg": "r027 LiveExitManager + EXIT_ENGINE_CONFIG (live)"})
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    for v in args.variants:
        (run_dir / v).mkdir(parents=True, exist_ok=True)
    print(f"g065 run {run_dir} | {len(days)} days x {args.variants} = {len(plan)} day runs | turn {TURN_S:g}s | "
          f"workers={args.workers}", flush=True)
    plan.sort(key=lambda x: (x[0] != PRIMARY, -len(x[2])))   # the primary variant first, big days first in each
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_day, run_dir, v, d, codes, ov[v], hashes[v], TURN_S) for v, d, codes in plan]
        for f in futs:
            v, d, rc, note = f.result()
            print(f"  {v:8s} {d} rc={rc} {note}", flush=True)


def day_status(run_dir: Path, manifest: dict, variant: str) -> tuple[list[str], list[str], dict[str, int]]:
    """(days without a result, days whose result no longer matches the current sources / snapshot / tick files,
    {day: plan fills g003 could not book}) of one variant."""
    chash = run_hash(run_dir, manifest, variant, float(manifest.get("turn_s", TURN_S)))
    vdir = run_dir / variant
    missing, stale, misses = [], [], {}
    for d, info in sorted(manifest["days"].items()):
        out, mp = vdir / f"trades_{d}.jsonl", vdir / f"trades_{d}.meta.json"
        if not out.exists() or not mp.exists():
            missing.append(d)
            continue
        meta = json.loads(mp.read_text(encoding="utf-8"))
        if meta.get("hash") != chash or meta.get("input_id") != day_input_id(d, info["codes"]):
            stale.append(d)
        if meta.get("ledger_misses"):
            misses[d] = int(meta["ledger_misses"])
    return missing, stale, misses


# ---------------------------------------------------------------------------
# stages: baseline / turn (standalone replays in worker processes)
# ---------------------------------------------------------------------------

BASE_SEP_S = 300.0      # a baseline moment stays this far from every strategy signal of the code that day
BASE_JITTER_S = 120.0
BASE_TRIES = 400


def _plan_job(job: dict) -> dict:
    try:
        plan = live_trade_plan(job["date"], job["code"], job["name"], datetime.fromisoformat(job["at"]),
                               int(job["qty"]), bool(job["nxt"]), float(job["turn_s"]))
    except Exception as exc:  # noqa: BLE001 - recorded, the report counts it
        plan = {"ok": False, "why": f"ERROR {type(exc).__name__}: {exc}", "fills": []}
    plan.update({"key": job["key"], "draw": job["draw"], "date": job["date"], "code": job["code"], "buy_ts": job["at"],
                 "qty": int(job["qty"]), "tag": job["tag"], "k": job.get("k"), "hash": job["hash"],
                 "signal_buy_ts": job.get("signal_buy_ts")})
    return plan


def strategy_trades(run_dir: Path, variant: str, days=None) -> list[dict]:
    """Every buy evaluation g003 handed to live_trade_plan (ok = bought) on the run's days (the manifest; a stray
    trades file of another day is never read - Codex round 3 #2)."""
    if days is None:
        days = sorted(load_manifest(run_dir)["days"])
    rows = []
    for d in sorted(days):
        rows.extend(r for r in load_jsonl(run_dir / variant / f"trades_{d}.jsonl") if r.get("date") == d)
    return rows


def results_id(run_dir: Path, manifest: dict, variant: str) -> str:
    """Fingerprint of the variant's day results (file contents): baseline / turn records made from other strategy
    results never count (Codex round 3 #4)."""
    h = hashlib.sha256()
    for d in sorted(manifest["days"]):
        p = run_dir / variant / f"trades_{d}.jsonl"
        h.update(d.encode())
        h.update(hashlib.sha256(p.read_bytes()).digest() if p.exists() else b"-")
    return h.hexdigest()[:12]


def derived_hash(run_dir: Path, manifest: dict, variant: str, turn_s: float) -> str:
    """The key of a baseline / turn record: the replay sources / settings at that turn length + the strategy results."""
    return f"{run_hash(run_dir, manifest, variant, turn_s)}-{results_id(run_dir, manifest, variant)}"


def _entry_time_ok(t: datetime) -> bool:
    """A rule buy may be sent then (r003 is_new_entry_allowed, regular session)."""
    tt = t.time()
    return (dt_time(9, 1) <= tt < REGULAR_NEW_ENTRY_CUTOFF and not is_rule_regular_buy_closed(tt)
            and not is_regular_new_entry_blocked_time(tt))


def baseline_draws(recs: list[dict], period_of: dict[str, str], k: int, seed: str) -> tuple[list[dict], int]:
    """K random entry moments per strategy trade (Antigravity / Codex round 2): the same code and day; the time of day
    from the strategy entries of the same period on other days (the period's own entries when it has only one day -
    the embargo), +-120 s; at least 300 s from every strategy signal of the code that day, bought or not; a print
    within 60 s and the entry gates (r005 _021 / _025) passed then - the strategy entries passed them too.
    Returns (draws, trades with fewer than k). The parent reads the gates with its own r001; the workers re-check."""
    ok = sorted((t for t in recs if t.get("ok")), key=lambda t: (t["date"], t["code"], t["buy_ts"]))
    pools: dict[str, list[tuple[str, dt_time]]] = defaultdict(list)
    sig: dict[tuple[str, str], list[datetime]] = defaultdict(list)
    for t in recs:
        sig[(t["date"], t["code"])].append(datetime.fromisoformat(t["buy_ts"]))
    for t in ok:
        pools[period_of.get(t["date"], "DEV")].append((t["date"], datetime.fromisoformat(t["buy_ts"]).time()))
    rng = random.Random(seed)
    draws: list[dict] = []
    short = 0
    for t in ok:
        day = datetime.fromisoformat(t["buy_ts"]).date()
        per = pools[period_of.get(t["date"], "DEV")]
        pool = [tod for d, tod in per if d != t["date"]] or [tod for _, tod in per]
        dd = day_data(t["date"], t["code"])
        got = 0
        for _ in range(BASE_TRIES):
            if got >= k or not pool:
                break
            cand = (datetime.combine(day, rng.choice(pool))
                    + timedelta(seconds=rng.uniform(-BASE_JITTER_S, BASE_JITTER_S))).replace(microsecond=0)
            if not _entry_time_ok(cand):
                continue
            if any(abs((cand - s).total_seconds()) <= BASE_SEP_S for s in sig[(t["date"], t["code"])]):
                continue
            q = quote_at(dd, cand)
            if q is None or (cand - q.recv).total_seconds() > 60.0 or entry_gate(q)[0] is not None:
                continue
            draws.append({"key": t["key"], "draw": got, "date": t["date"], "code": t["code"], "name": t.get("name", ""),
                          "at": cand.isoformat(), "qty": int(t["qty"]), "nxt": bool(t.get("nxt_tradeable")),
                          "signal_buy_ts": t["buy_ts"]})
            got += 1
        short += got < k
    return draws, short


def _current_records(out: Path, chash: str, k: int | None = None) -> list[dict]:
    """The records of `out` made with these sources / settings; a file with others is moved aside (never mixed)."""
    recs = load_jsonl(out)
    if recs and any(r.get("hash") != chash or (k is not None and r.get("k") != k) for r in recs):
        aside = out.with_name(f"{out.stem}.stale-{datetime.now():%Y%m%d%H%M%S}{out.suffix}")
        out.replace(aside)
        print(f"  {out.name}: made with other sources / settings -> moved to {aside.name}", flush=True)
        return []
    return recs


def _apply_run_env(run_dir: Path, manifest: dict, variant: str) -> None:
    """Spawned workers import r001 with the run's overrides snapshot and the run's environment."""
    for key in run_env():
        os.environ.pop(key, None)
    os.environ.update(manifest.get("env") or {})
    os.environ["AUTO_TRADING_LIVE_OVERRIDES"] = str(run_dir / f"ov_{variant}.json")
    os.environ["G065_FLOW_WAIT"] = "1" if manifest.get("flow_wait", True) else "0"


def _run_jobs(jobs: list[dict], out: Path, workers: int, run_dir: Path, manifest: dict, variant: str,
              label: str) -> None:
    jobs.sort(key=lambda j: (j["date"], j["code"], j["at"]))   # same day / code together: the tick cache is per process
    print(f"{variant}: {label} {len(jobs)} replays", flush=True)
    if not jobs:
        return
    _apply_run_env(run_dir, manifest, variant)
    with ProcessPoolExecutor(max_workers=workers, initializer=_lower_priority,
                             mp_context=multiprocessing.get_context("spawn")) as pool, \
            open(out, "a", encoding="utf-8") as fh:
        for n, rec in enumerate(pool.map(_plan_job, jobs, chunksize=4), 1):
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            if n % 100 == 0:
                fh.flush()
                print(f"  {variant} {label} {n}/{len(jobs)}", flush=True)


def _strategy_ready(run_dir: Path, manifest: dict, variant: str) -> bool:
    missing, stale, _ = day_status(run_dir, manifest, variant)
    if missing or stale:
        print(f"{variant}: day results missing {missing} / stale {stale} - run the run stage first", flush=True)
        return False
    return True


def stage_baseline(args) -> None:
    run_dir = OUT_ROOT / args.run
    manifest = load_manifest(run_dir)
    dev, emb, hold = split_days(sorted(manifest["days"]))
    period_of = {d: p for p, ds in (("DEV", dev), ("EMB", emb), ("HOLD", hold)) for d in ds}
    turn_s = float(manifest.get("turn_s", TURN_S))
    for v in args.variants:
        if not _strategy_ready(run_dir, manifest, v):
            continue
        recs = strategy_trades(run_dir, v, manifest["days"])
        n_ok = sum(1 for t in recs if t.get("ok"))
        if not n_ok:
            print(f"{v}: no trades", flush=True)
            continue
        chash = derived_hash(run_dir, manifest, v, turn_s)
        out = run_dir / v / "baseline.jsonl"
        done = {(r["key"], r["draw"]) for r in _current_records(out, chash, args.k)}
        # the gates / entry times of the draws are read with the run's r001 snapshot, not this process's settings
        _apply_run_env(run_dir, manifest, v)
        with ProcessPoolExecutor(max_workers=1, initializer=_lower_priority,
                                 mp_context=multiprocessing.get_context("spawn")) as one:
            draws, short = one.submit(baseline_draws, recs, period_of, args.k, f"{SEED}-{v}").result()
        jobs = [{**d, "tag": "baseline", "k": args.k, "hash": chash, "turn_s": turn_s}
                for d in draws if (d["key"], d["draw"]) not in done]
        (run_dir / v / "baseline.meta.json").write_text(json.dumps(
            {"hash": chash, "k": args.k, "trades": n_ok, "planned": len(draws), "short_trades": short,
             "made": datetime.now().isoformat(timespec="seconds")}), encoding="utf-8")
        print(f"{v}: {n_ok} trades x k={args.k}: {len(draws)} draws ({short} trades with fewer), "
              f"{len(jobs)} to replay", flush=True)
        _run_jobs(jobs, out, args.workers, run_dir, manifest, v, "baseline")


def stage_turn(args) -> None:
    run_dir = OUT_ROOT / args.run
    manifest = load_manifest(run_dir)
    for v in args.variants:
        if not _strategy_ready(run_dir, manifest, v):
            continue
        chash = derived_hash(run_dir, manifest, v, float(args.turn_s))
        out = run_dir / v / f"turn_{args.turn_s:g}.jsonl"
        done = {r["key"] for r in _current_records(out, chash)}
        jobs = [{"key": t["key"], "draw": 0, "date": t["date"], "code": t["code"], "name": t.get("name", ""),
                 "at": t["buy_ts"], "qty": int(t["qty"]), "nxt": bool(t.get("nxt_tradeable")), "tag": "turn",
                 "hash": chash, "turn_s": float(args.turn_s)}
                for t in strategy_trades(run_dir, v, manifest["days"]) if t.get("ok") and t["key"] not in done]
        _run_jobs(jobs, out, args.workers, run_dir, manifest, v, f"turn {args.turn_s:g}s")


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------

CASES = {   # name: (entry ticks, exit ticks, costs)
    "gross": (0, 0, False),
    "optimistic": (-1, 0, True),
    "base": (0, 0, True),
    "pessimistic": (1, 1, True),
}
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
         11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
         21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042}


def t975(df: int) -> float:
    """Two-sided 95 % t quantile: the table up to df 30, then the Cornish-Fisher expansion (error < 1e-3)."""
    if df <= 0:
        return float("nan")
    if df in _T975:
        return _T975[df]
    z = 1.959963984540054
    return z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)


def trade_net(t: dict, case: str) -> float:
    et, xt, costs = CASES[case]
    return net_pct(float(t["entry"]), t["fills"], et, xt, costs)


def day_bootstrap(by_day: dict[str, list[float]], days: list[str] | None = None, n: int = BOOT_N,
                  seed: int = SEED) -> tuple[float, float, float]:
    """Pooled mean per trade; CI from resampling whole days of the period (zero-trade days included - Codex #10).
    A resample without any trade has no mean and is left out (zero_resample_p gives its chance)."""
    days = list(days) if days is not None else list(by_day)
    sums = [sum(by_day.get(d, [])) for d in days]
    cnts = [len(by_day.get(d, [])) for d in days]
    if not days or sum(cnts) == 0:
        return float("nan"), float("nan"), float("nan")
    point = sum(sums) / sum(cnts)
    rng = random.Random(seed)
    stats = []
    for _ in range(n):
        s = c = 0.0
        for _ in days:
            i = rng.randrange(len(days))
            s += sums[i]
            c += cnts[i]
        if c:
            stats.append(s / c)
    stats.sort()
    m = len(stats)
    return point, stats[int(0.025 * m)], stats[max(0, int(0.975 * m) - 1)]


def zero_resample_p(by_day: dict[str, list[float]], days: list[str]) -> float:
    """Chance that one day resample holds no trade at all (left out of the bootstrap)."""
    if not days:
        return float("nan")
    zero = sum(1 for d in days if not by_day.get(d))
    return (zero / len(days)) ** len(days)


def day_mean_t(by_day: dict[str, list[float]]) -> tuple[float, float, float, int]:
    """Equal-weight mean of the active days' mean net, with its two-sided 95 % t interval (df = G - 1)."""
    means = [sum(v) / len(v) for v in by_day.values() if v]
    g = len(means)
    if g < 2:
        return (means[0] if means else float("nan")), float("nan"), float("nan"), g
    m = statistics.fmean(means)
    half = t975(g - 1) * statistics.stdev(means) / math.sqrt(g)
    return m, m - half, m + half, g


def g_eff(by_day: dict[str, list[float]]) -> float:
    ns = [len(v) for v in by_day.values() if v]
    return (sum(ns) ** 2 / sum(x * x for x in ns)) if ns else float("nan")


def split_days(days: list[str]) -> tuple[list[str], list[str], list[str]]:
    n_dev = int(round(len(days) * DEV_SHARE))
    return days[:n_dev], days[n_dev:n_dev + EMBARGO_DAYS], days[n_dev + EMBARGO_DAYS:]


def period_stats(trades: list[dict], days: list[str], case: str = "base") -> dict:
    """Net per trade of the trades on `days` (non-finite values are counted, never used - Codex round 2 #12)."""
    by_day: dict[str, list[float]] = defaultdict(list)
    dset = set(days)
    invalid = 0
    for t in trades:
        if t["date"] in dset:
            x = trade_net(t, case)
            if math.isfinite(x):
                by_day[t["date"]].append(x)
            else:
                invalid += 1
    vals = [x for xs in by_day.values() for x in xs]
    mean, lo, hi = day_bootstrap(by_day, days)
    tm, tlo, thi, g = day_mean_t(by_day)
    return {"n": len(vals), "days": g, "mean": mean, "lo": lo, "hi": hi, "t_mean": tm, "t_lo": tlo, "t_hi": thi,
            "g_eff": g_eff(by_day), "win": (sum(1 for x in vals if x > 0) / len(vals) * 100.0) if vals else float("nan"),
            "sum": sum(vals), "invalid": invalid, "zero_resample_p": zero_resample_p(by_day, days)}


def verdict(hold: dict, all_: dict) -> tuple[str, str]:
    """The pre-registered three-way rule (Antigravity round 1, item 5). Returns (verdict, why)."""
    n, g = hold["n"], hold["days"]
    if g < MIN_DAYS or n < MIN_N:
        return "UNDECIDABLE", "표본하한 미달"
    if not all(math.isfinite(hold[k]) for k in ("mean", "lo", "t_lo")):
        return "UNDECIDABLE", "통계값 비유한"
    blo, tlo = hold["lo"], hold["t_lo"]
    if blo > 0 and tlo > 0:
        return "GO", ""
    if blo > 0 and not tlo > 0:
        return "UNDECIDABLE", "부트스트랩·t 불일치"
    if hold["mean"] > 0 and not blo > 0 and all_["lo"] > 0 and all_["t_lo"] > 0:
        return "UNDECIDABLE", "HOLD 검정력 부족"
    return "NO-GO", ""


def verdict_text(v: str, why: str, h: dict, turn_s: float = 120.0, n_days: int | None = None,
                 n_hold: int | None = None) -> str:
    """The pre-registered wording (Antigravity round 2 #4 / #5): NO-GO is the stronger reading (the replay evaluates
    buys every 10 s, live once per turn), GO only a conditional pass."""
    cost = (2.0 * FEE + TAX) * 100.0
    span = f"{n_days}일(HOLD {n_hold}일)" if n_days else "짧은 기간"
    head = f"청산 {turn_s:g}초 턴 기준 HOLD(base, 비용 {cost:.2f}% 반영) n={h['n']}, 활성 {h['days']}일"
    if v == "GO":
        return (f"GO (조건부 - 매수 10초 평가 조건에서 상한 통과, 실주문 유지는 아래 관문 확인 뒤 결정, 최종 결정은 사용자): "
                f"{head}에서 평균 {_f(h['mean'])}%, 날짜-블록 부트스트랩 95% 하한 {_f(h['lo'])}%, 일평균 t 95% 하한 "
                f"{_f(h['t_lo'])}%로 사전 등록 기준을 충족했습니다. 단 재생 한계(매수 10초 평가 vs 실전 턴, 청산 "
                f"{turn_s:g}초 고정, 지정가 대기열 근사)와 {span} 표본 한계가 있으므로, 실주문 유지 전 pessimistic·느린 턴"
                f"(180/210초) 민감도·기준선 쌍대 차이, 11-30 이후 실전 진입 빈도와 재생 HOLD_TARGET_ONLY 일별 n의 일치 "
                f"여부, 실전 결함 수정 여부를 함께 확인하십시오.")
    if v == "NO-GO":
        return (f"NO-GO (실전 규칙 주문 중단 권고 - 최종 결정은 사용자): {head}에서 평균 {_f(h['mean'])}% (부트스트랩 "
                f"95% CI [{_f(h['lo'])}, {_f(h['hi'])}], 일평균 t 95% 하한 {_f(h['t_lo'])}%)로 양(+)의 순기대값이 "
                f"입증되지 않았습니다. 재생은 매수 신호를 10초마다 평가해 실전(종목 턴당 1회)보다 유리한 조건이므로 이 "
                f"결과는 현행 실전에 대해 더 강한 근거입니다. 현행 규칙 매매의 실주문 중단을 권고하며, 최종 운영 결정은 "
                f"사용자에게 있습니다.")
    return (f"UNDECIDABLE (판정 보류 - 추가 검증 전 실주문 중단 또는 모의 전환 권고, 최종 결정은 사용자): {head}, 평균 "
            f"{_f(h['mean'])}% (부트스트랩 하한 {_f(h['lo'])}%, 일평균 t 하한 {_f(h['t_lo'])}%)로 사전 등록 보류 "
            f"사유({why})로 인해 우위 유무를 단정할 수 없습니다. 우위가 입증되기 전까지 실주문 보류·모의 관찰을 권고하며, "
            f"최종 결정은 사용자에게 있습니다.")


# ---------------------------------------------------------------------------
# stage: report
# ---------------------------------------------------------------------------

def _finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def _f(x, nd: int = 3) -> str:
    return f"{x:+.{nd}f}" if _finite(x) else "-"


def _n1(x) -> str:
    return f"{x:.1f}" if _finite(x) else "-"


def _ci(c: tuple[float, float, float]) -> str:
    return f"{_f(c[0])} [{_f(c[1])}, {_f(c[2])}]"


def _pct(sorted_vals: list[float], q: float) -> float:
    return sorted_vals[min(len(sorted_vals) - 1, int(q * len(sorted_vals)))] if sorted_vals else float("nan")


def _span(ds: list[str]) -> str:
    return f"{len(ds)} ({ds[0][4:]}..{ds[-1][4:]})" if ds else "0"


def _clean(o):
    """JSON without NaN / Infinity (null instead)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def _row(name: str, case: str, s: dict) -> str:
    if not s["n"]:
        return f"| {name} | {case} | 0 | 0 | - | - | - | - | - |"
    bad = f" (invalid {s['invalid']})" if s.get("invalid") else ""
    return (f"| {name} | {case} | {s['n']}{bad} | {s['days']} | {_ci((s['mean'], s['lo'], s['hi']))} | "
            f"{_f(s['t_lo'])} | {_n1(s['g_eff'])} | {_n1(s['win'])} | {s['sum']:+.1f} |")


def _stat_txt(s: dict | None) -> str:
    if not s:
        return "(미실행)"
    return f"n={s['n']}, 활성 {s['days']}일, 평균 {_f(s['mean'])}% [{_f(s['lo'])}, {_f(s['hi'])}], t 하한 {_f(s['t_lo'])}%"


def _tick_header(day: str, codes: list[str]) -> list[str]:
    for c in codes:
        try:
            with open(TICK_DATA_DIR / day / f"{c}.csv", encoding="utf-8-sig") as f:
                return f.readline().strip().split(",")
        except OSError:
            continue
    return []


def data_notes(manifest: dict) -> list[str]:
    """Data limits for the report header (Antigravity round 2 #1-4): weekdays without ticks, partly collected days,
    days without the order book quantities (no _025 check, a resting bid fills only on a print below it)."""
    days = sorted(manifest["days"])
    if not days:
        return ["- (no days)"]
    first, last = (datetime.strptime(x, "%Y%m%d").date() for x in (days[0], days[-1]))
    gaps, d = [], first
    while d <= last:
        if d.weekday() < 5 and d.strftime("%Y%m%d") not in manifest["days"]:
            gaps.append(d.strftime("%m-%d"))
        d += timedelta(days=1)
    by_src: dict[str, list[int]] = defaultdict(list)
    for x in days:
        by_src[manifest["days"][x]["source"]].append(len(manifest["days"][x]["codes"]))
    med = {s: statistics.median(v) for s, v in by_src.items()}
    partial = [f"{x[4:6]}-{x[6:]} {len(manifest['days'][x]['codes'])}종목" for x in days
               if len(manifest["days"][x]["codes"]) < 0.5 * med[manifest["days"][x]["source"]]]
    no_q = [x for x in days if "bidp_rsqn1" not in _tick_header(x, manifest["days"][x]["codes"])]
    return [f"- 평일 결측일(틱 없음, 휴장 포함 가능): {', '.join(gaps) or '없음'} | 부분 수집일(같은 출처 중앙값의 절반 "
            f"미만): {', '.join(partial) or '없음'}",
            f"- 호가 잔량 열(bidp_rsqn1 / total_*) 없는 날 {len(no_q)}일"
            + (f" ({no_q[0][4:]}..{no_q[-1][4:]}): _025 매도 잔량 게이트는 통과 처리, 매수1호가 지정가는 그 아래 체결로만 "
               f"채움" if no_q else "")]


def diagnostics(recs: list[dict], trades: list[dict]) -> list[str]:
    """Entry / fill / exit diagnostics of one period (Antigravity round 2 #1-2, Codex round 2 #12)."""
    rej = Counter(str(r.get("why")) for r in recs if not r.get("ok"))
    flows = Counter(str(t.get("flow")) for t in trades)
    legs = Counter()
    for t in trades:
        for lg in t.get("legs", []):
            if lg.get("role") == "limit":
                legs[f"{lg.get('mode', 'bid')}_a{lg.get('attempt', 0)}" if lg.get("qty", 0) > 0
                     else f"gave_up_{lg.get('why')}"] += 1
    ages = sorted(float(t.get("entry_quote_age_s") or 0.0) for t in trades)
    waits = sorted(float(t.get("flow_wait_s") or 0.0) for t in trades)
    spreads = [float(t["spread_ticks"]) for t in trades if t.get("spread_ticks") is not None]
    wide = sum(1 for x in spreads if x > 2 + EPS)
    last_kind = Counter((t["fills"][-1]["reason"].split("(")[0][:40]) if t.get("fills") else "NONE" for t in trades)
    phases = Counter(f.get("phase", "?") for t in trades for f in t.get("fills", []))
    held = sorted((datetime.fromisoformat(t["fills"][-1]["ts"]) - datetime.fromisoformat(t["order_ts"])
                   ).total_seconds() / 60.0 for t in trades if t.get("fills") and t.get("order_ts"))
    eng_t = sum(1 for t in trades if t.get("engine_errors"))
    eng_n = sum(len(t.get("engine_errors") or []) for t in trades)
    unbalanced = sum(1 for t in trades if sum(int(f["qty"]) for f in t.get("fills", [])) != int(t.get("qty_filled") or 0))
    px_fb = sum(1 for t in trades if any(f.get("px_fallback") for f in t.get("fills", [])))
    errors = sum(1 for r in recs if str(r.get("why", "")).startswith("ERROR"))
    return [
        f"- buy evaluations {len(recs)}: bought {len(trades)}, not bought {dict(rej.most_common())}"
        + (f" | replay errors {errors}" if errors else ""),
        f"- flow wait: {dict(flows)} | wait s median {_n1(_pct(waits, 0.5))} p90 {_n1(_pct(waits, 0.9))}",
        f"- limit leg (mode_attempt / gave up): {dict(sorted(legs.items()))} | quote missing -> tick fallback "
        f"{sum(1 for t in trades if t.get('ask_fallback'))}",
        f"- entry quote age s median {_n1(_pct(ages, 0.5))} p90 {_n1(_pct(ages, 0.9))} | spread at order > 2 ticks "
        f"{wide} of {len(spreads)} ({(wide / len(spreads) * 100.0) if spreads else 0.0:.1f}%), no quote "
        f"{len(trades) - len(spreads)}",
        f"- exit fills by phase: {dict(phases)} | NXT carry {sum(1 for t in trades if t.get('nxt_carry'))}, of which "
        f"no NXT prints (KRX close assumed) {sum(1 for t in trades if t.get('nxt_fallback'))} | exit price fallback "
        f"{px_fb}",
        f"- engine errors (net stop fallback): {eng_t} trades / {eng_n} turns | fills != bought qty: {unbalanced}",
        f"- last exit reason: {dict(last_kind.most_common())}",
        f"- hold minutes (order -> last fill): median {_n1(_pct(held, 0.5))} p90 {_n1(_pct(held, 0.9))}",
    ]


_TURN_FILE = re.compile(r"^turn_(\d+(?:\.\d+)?)$")


def _report_variant(run_dir: Path, manifest: dict, v: str, periods, turn_main: float) -> tuple[dict, list[str]]:
    pmap = dict(periods)
    hold = pmap["HOLD"]
    vdir = run_dir / v
    missing, stale, misses = day_status(run_dir, manifest, v)
    recs = strategy_trades(run_dir, v, manifest["days"])
    trades = [t for t in recs if t.get("ok")]
    vs: dict = {"n": len(trades), "missing_days": missing, "stale_days": stale, "ledger_misses": misses,
                "periods": {}, "daily_n": dict(sorted(Counter(t["date"] for t in trades).items()))}
    out = [f"## {v}{' (primary)' if v == PRIMARY else ' (reference)'} - {len(trades)} trades"
           + (f" | MISSING {missing}" if missing else "") + (f" | STALE {stale}" if stale else "")
           + (f" | g003 ledger misses {misses}" if misses else ""), "",
           "| period | case | n | days | mean net/trade [boot 95%] | day-mean t lo | G_eff | win % | sum % |",
           "|---|---|---|---|---|---|---|---|---|"]
    for pname, pdays in periods:
        for case in CASES:
            s = period_stats(trades, pdays, case)
            vs["periods"].setdefault(pname, {})[case] = s
            out.append(_row(pname, case, s))
    for name, sub in (("HOLD spread<=2 at order (no quote left out)",
                       [t for t in trades if t.get("spread_ticks") is not None and t["spread_ticks"] <= 2 + EPS]),
                      ("HOLD without the no-NXT-print fallback", [t for t in trades if not t.get("nxt_fallback")]),
                      ("HOLD without engine errors", [t for t in trades if not t.get("engine_errors")])):
        s = period_stats(sub, hold)
        vs["periods"]["HOLD"][name] = s
        out.append(_row(name, "base", s))

    # baseline: the same code / day at random moments through the same execution
    chash = derived_hash(run_dir, manifest, v, turn_main)
    braw = load_jsonl(vdir / "baseline.jsonl")
    k_b = max((int(r.get("k") or 0) for r in braw if r.get("hash") == chash), default=0)
    uniq = {(r["key"], int(r["draw"])): r for r in braw                 # one record per draw id 0..k-1
            if r.get("hash") == chash and int(r.get("k") or 0) == k_b and 0 <= int(r.get("draw", -1)) < k_b}
    bcur = list(uniq.values())
    planned = Counter(r["key"] for r in bcur)
    okb: dict[str, list[float]] = defaultdict(list)
    for r in bcur:
        if r.get("ok"):
            x = trade_net(r, "base")
            if math.isfinite(x):
                okb[r["key"]].append(x)
    out += ["", f"baseline (random moments, same code / day, k={k_b}; records of other sources / settings ignored: "
                f"{len(braw) - len(bcur)})",
            "| period | strategy (base) | baseline (base) | strategy - baseline (paired) | trades matched / all | "
            "draws bought / replayed | paired, trades with all k bought |", "|---|---|---|---|---|---|---|"]
    for pname, pdays in periods:
        dset = set(pdays)
        s_d, b_d, d_d, c_d = (defaultdict(list) for _ in range(4))
        tot = n_pl = n_ok = 0
        for t in trades:
            if t["date"] not in dset:
                continue
            tot += 1
            n_pl += planned.get(t["key"], 0)
            bs = okb.get(t["key"], [])
            n_ok += len(bs)
            sv = trade_net(t, "base")
            if not bs or not math.isfinite(sv):
                continue
            bv = statistics.fmean(bs)
            s_d[t["date"]].append(sv)
            b_d[t["date"]].append(bv)
            d_d[t["date"]].append(sv - bv)
            if k_b and len(bs) == k_b:
                c_d[t["date"]].append(sv - bv)
        matched = sum(len(x) for x in s_d.values())
        if not matched:
            out.append(f"| {pname} | - | (no baseline) | - | 0 / {tot} | {n_ok} / {n_pl} | - |")
            continue
        cs, cb, cd, cc = (day_bootstrap(x, pdays) for x in (s_d, b_d, d_d, c_d))
        n_c = sum(len(x) for x in c_d.values())
        vs["periods"][pname]["baseline"] = {"strategy": cs, "baseline": cb, "diff": cd, "diff_complete_k": cc,
                                            "matched": matched, "trades": tot, "draws_ok": n_ok, "draws": n_pl,
                                            "complete_k": n_c, "k": k_b}
        out.append(f"| {pname} | {_ci(cs)} | {_ci(cb)} | {_ci(cd)} | {matched} / {tot} | {n_ok} / {n_pl} | "
                   f"{_ci(cc) if n_c else '-'} (n={n_c}) |")

    # exit turn sensitivity: the same entries, another turn length
    rows = [(turn_main, trades, "main")]
    for tp in vdir.glob("turn_*.jsonl"):
        m = _TURN_FILE.match(tp.stem)
        if not m:
            continue
        ts_ = float(m.group(1))
        raw = load_jsonl(tp)
        th = derived_hash(run_dir, manifest, v, ts_)
        cur = list({r["key"]: r for r in raw if r.get("hash") == th}.values())
        rows.append((ts_, [r for r in cur if r.get("ok")],
                     f"{len(raw) - len(cur)} stale / duplicate ignored" if len(cur) < len(raw) else ""))
    if len(rows) > 1:
        out += ["", "exit turn sensitivity (the same entries; base): n, mean [boot 95%], day-mean t lo",
                "| turn | " + " | ".join(pn for pn, _ in periods) + " | bought / strategy |",
                "|---|" + "---|" * (len(periods) + 1)]
        for ts_, recs_t, note in sorted(rows, key=lambda x: x[0]):
            cells = []
            for pn, pd_ in periods:
                st = period_stats(recs_t, pd_)
                vs.setdefault("turn", {}).setdefault(f"{ts_:g}", {})[pn] = st
                cells.append(f"n={st['n']} {_ci((st['mean'], st['lo'], st['hi']))} t {_f(st['t_lo'])}")
            out.append(f"| {ts_:g} s{' (main)' if note == 'main' else ''} | " + " | ".join(cells)
                       + f" | {len(recs_t)} / {len(trades)}{(' ' + note) if note not in ('', 'main') else ''} |")

    for label, pdays in (("ALL", pmap["ALL"]), ("HOLD", hold)):
        dset = set(pdays)
        out += ["", f"### diagnostics - {label}"] + diagnostics([r for r in recs if r["date"] in dset],
                                                               [t for t in trades if t["date"] in dset])
    per_day = []
    for d in pmap["ALL"]:
        xs = [x for x in (trade_net(t, "base") for t in trades if t["date"] == d) if math.isfinite(x)]
        if xs:
            per_day.append(f"{d[4:]} {statistics.fmean(xs):+.2f}/{len(xs)}")
    out += ["- per day (base mean / n): " + ", ".join(per_day), ""]
    return vs, out


def stage_report(args) -> None:
    global FEE, TAX
    run_dir = OUT_ROOT / args.run
    manifest = load_manifest(run_dir)
    FEE = float(manifest.get("fee_pct", LIVE_CFG.fee_pct)) / 100.0     # the run's costs (Codex round 2 #10)
    TAX = float(manifest.get("tax_pct", LIVE_CFG.tax_pct)) / 100.0
    turn_main = float(manifest.get("turn_s", TURN_S))
    all_days = sorted(manifest["days"])
    dev, emb, hold = split_days(all_days)
    target_hold = [d for d in hold if manifest["days"][d]["source"] == "RULE_TARGET_CODES"]
    periods = (("ALL", all_days), ("DEV", dev), ("HOLD", hold), ("HOLD_TARGET_ONLY", target_hold))
    lines = [f"# g065 rule survival replay - run {args.run}", "",
             f"- days {_span(all_days)} | DEV {_span(dev)} | embargo {emb} | HOLD {_span(hold)} | "
             f"HOLD_TARGET_ONLY {len(target_hold)}",
             f"- execution: exit turn {turn_main:g} s, flow wait {manifest.get('flow_wait')}, fee {FEE * 100:g}% x 2 + "
             f"tax {TAX * 100:g}% (round trip {(2 * FEE + TAX) * 100:.2f}%, the run's snapshot), bootstrap {BOOT_N} "
             f"day resamples, env {manifest.get('env') or {}}",
             "- universe: " + ", ".join(f"{d[4:]} {len(manifest['days'][d]['codes'])}"
                                         f"{'T' if manifest['days'][d]['source'] == 'RULE_TARGET_CODES' else ''}"
                                         for d in all_days) + "  (T = RULE_TARGET_CODES)",
             *data_notes(manifest),
             f"- 표본 한계: {len(all_days)}거래일, HOLD {len(hold)}일 (한 장세 구간). 판정과 운영 권고는 {PRIMARY}(주 후보)에만 "
             f"적용한다. 다른 조건값은 참고용이며 결과를 보고 갈아타지 않는다(사전 등록).", ""]
    summary: dict = {"days": all_days, "dev": dev, "embargo": emb, "hold": hold, "target_hold": target_hold,
                     "turn_s": turn_main, "fee_pct": FEE * 100.0, "tax_pct": TAX * 100.0, "variants": {}}
    order = sorted(manifest["variants"], key=lambda x: (x != PRIMARY, x))
    for v in order:
        vs, block = _report_variant(run_dir, manifest, v, periods, turn_main)
        summary["variants"][v] = vs
        lines += block
    lines += ["## 사전 등록 판정 (HOLD, base)", ""]
    for v in order:
        vs = summary["variants"][v]
        h, a = vs["periods"]["HOLD"]["base"], vs["periods"]["ALL"]["base"]
        if vs["missing_days"] or vs["stale_days"]:
            vs["verdict"] = "INVALID"
            lines.append(f"- {v}: INVALID - 결과 없는 날 {vs['missing_days']} / 현재 코드·설정·틱 파일과 다른 날 "
                         f"{vs['stale_days']} (판정하지 않음: run 단계를 다시 돌릴 것)")
            continue
        verd, why = verdict(h, a)
        vs["verdict"], vs["verdict_why"] = verd, why
        lines.append(f"- {v}{' (주 후보)' if v == PRIMARY else ' (참고)'}: "
                     + verdict_text(verd, why, h, turn_main, len(all_days), len(hold)))
    lines += ["", "### 사전 등록 해석 규칙 (Antigravity 2차 #4)",
              "- 재생은 매수 신호를 10초마다 평가한다(실전은 종목 턴당 1회 + 같은 턴 재확인). 진입 시점과 표본 수 모두 재생에 "
              "유리하므로 NO-GO는 현행 실전에 대해 더 강한 근거이고, GO는 '10초 매수 평가 조건부 상한 통과'로만 읽는다.",
              "- GO일 때 실주문 유지 전 필수 관문: (1) pessimistic, 느린 턴(180/210초), 기준선 쌍대 차이 확인 "
              "(2) 11-30..12-08 실전 r003 규칙 매수 건수·시각과 재생 HOLD_TARGET_ONLY 일별 n 대조.",
              "- 실전 대조 (Antigravity 3차): 비교 가능한 날은 12-02 / 12-03 / 12-04 / 12-08 이다(11-30, 12-01 은 _022 "
              "주기 결함, 12-07 은 09:35 규칙 매수 마감이 걸려 있었다). 그 4일 실전 규칙 매수 제출은 2 / 0 / 0 / 0 건이다. "
              "재생 n 이 이보다 크게 많으면: NO-GO 는 더 강해지고, GO 는 현행 실주문 유지 근거가 되지 못한다(10초 평가·"
              "재확인 없는 신호의 상한으로만 읽는다). UNDECIDABLE 은 실주문 보류 권고를 유지한다.",
              "- 판독 전 확인: HOLD 의 invalid, fills != bought qty, g003 장부 누락이 모두 0 이어야 한다."]
    p = summary["variants"].get(PRIMARY)
    if p and p.get("periods", {}).get("HOLD"):
        ph = p["periods"]["HOLD"]
        bl = ph.get("baseline")
        lines += ["", f"### 관문 확인 값 ({PRIMARY}, HOLD)"]
        if p.get("verdict") == "INVALID":
            lines.append("- 주 후보 결과가 INVALID 라 아래 값은 판독하지 않는다.")
        hold_set = set(hold)
        h_trades = [t for t in strategy_trades(run_dir, PRIMARY, manifest["days"]) if t.get("ok") and t["date"] in hold_set]
        lines += [f"- 무결성: invalid {ph['base'].get('invalid', 0)}, fills != bought qty "
                  f"{sum(1 for t in h_trades if sum(int(f['qty']) for f in t.get('fills', [])) != int(t.get('qty_filled') or 0))}, "
                  f"g003 장부 누락 {sum(n for d, n in p.get('ledger_misses', {}).items() if d in hold_set)}",
                  f"- HOLD_TARGET_ONLY (base): {_stat_txt(p['periods'].get('HOLD_TARGET_ONLY', {}).get('base'))}",
                  f"- pessimistic (진입 +1틱, 청산 -1틱): {_stat_txt(ph.get('pessimistic'))}"]
        for t_s in sorted({10.0, 180.0, 210.0} | {float(k) for k in p.get("turn", {})}):   # pre-registered turns
            if t_s != turn_main:
                lines.append(f"- 청산 턴 {t_s:g}초: {_stat_txt(p.get('turn', {}).get(f'{t_s:g}', {}).get('HOLD'))}")
        lines.append("- 기준선 쌍대 차이(전략 - 무작위 시각): "
                     + (f"{_ci(bl['diff'])} (매칭 {bl['matched']} / {bl['trades']})" if bl else "(미실행)"))
        lines.append("- 재생 HOLD_TARGET_ONLY 일별 n: "
                     + (", ".join(f"{d[4:]} {p['daily_n'].get(d, 0)}" for d in target_hold) or "(해당 날 없음)")
                     + " (실전 r003 규칙 매수 건수와 대조)")
    text = "\n".join(lines) + "\n"
    (run_dir / "report.md").write_text(text, encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(_clean(summary), ensure_ascii=False, indent=1, default=str,
                                                     allow_nan=False), encoding="utf-8")
    print(text)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):   # a cp1252 console cannot print the Korean report (and --help)
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("run", "baseline", "turn", "report"))
    ap.add_argument("--run", default="main", help="run folder under <runtime>/data/sim/g065")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--dates", nargs="*", help="YYYYMMDD (default: every tick day before today)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--k", type=int, default=5, help="baseline draws per strategy trade")
    ap.add_argument("--turn-s", type=float, default=10.0, help="turn stage: the other turn length (seconds)")
    args = ap.parse_args()
    _lower_priority()
    {"run": stage_run, "baseline": stage_baseline, "turn": stage_turn, "report": stage_report}[args.stage](args)


if __name__ == "__main__":
    main()
