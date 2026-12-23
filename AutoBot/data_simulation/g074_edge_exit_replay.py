# -*- coding: utf-8 -*-
"""g074_edge_exit_replay.py - replay the recorded Edge AI paper buys through the LIVE exit path (r022 _check_exit -> r037 tracker ->
r024 engine) on the day's tick files, with the current exit settings or a variant. No orders, research only.

Why (2026-12-23, user: 익절 / 손절 단계 % 빠르게 유동 조절, 매수 시점 세밀하게): every exit idea is compared on the SAME recorded buys and
the same prices against the current settings. This is step 1 of .ai-handoff/edge-dyn-exit-entry-20261223.md: the tool + the
baseline, checked against what the paper book really did on the days of the current settings.

How one recorded buy (edge_only_<D>.jsonl ENTRY) is replayed:
- a real r022.EdgeOnlyRunner restores that one ENTRY from a temp file (same restore as an r003 restart), with the exit arguments r003
  passes (adaptive_cfg = r024.adaptive_exit_config_for("edge"), extra_exits = r001 EDGE_EXIT_*, crash-open SL, time exit)
- the clock steps every --poll-s seconds (default 3 = r022 HELD_MULTI_S, the held multi-quote poll) from the buy to 15:19:59;
  at each step _check_exit(code, now, price) runs as in r003
- price at a step: the newest regular-session print RECEIVED by then (tick file recv_ts); without a tick file the newest 10 s bar
  close whose bar has ended (bar start + 10 s <= now) - as a REST quote would see it
- the tracker's tick window (r037 uses r026 TickFileTail on TICK_DATA_DIR) gets only the prints received by the replay clock - a
  symbol without a tick file has no tick window, exactly as live (the collector did not have it either)
- crash-open: the runner's own latch from the ENTRY record (mkt_open_gap_pct), evaluated once
- a position still open at 15:20 is closed at the 15:30 close (tick file close auction / 10 s bar), flagged "replay_close"
- --config '{"field": value}' = ExitConfig field overrides on top of the live config (also the crash-open variant)

Limits: the buys are the recorded ones (slots / no re-entry after a stop / a later exit freeing a slot are not replayed); the live
poll cadence varied (turns + multi quote) - a fixed step is an approximation; paper fills are the observed price (sl/trail -1 tick),
the same model the paper book uses.

Run:  python g074_edge_exit_replay.py --dates 20261222 20261223 [--config '{"time_stop_min": 60}'] [--poll-s 3] [--tag name]
Output: <runtime>/research/edge_exit_replay/<run>/trades.csv + summary.md (+ stdout)

Update log:
- [2026-12-23] type=feat owner=claude
    summary: 신규 - Edge AI 가상 매수를 실제 청산 경로 (r022 _check_exit / r037 / r024) 그대로 틱 파일로 재생, 실제 기록과 비교 (1단계 기준선).
    impact: research only
    compatibility: new file
"""
from __future__ import annotations

import argparse
import bisect
import csv
import dataclasses
import glob
import json
import sys
import tempfile
from collections import deque
from contextlib import contextmanager
from datetime import datetime, time as dt_time, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "live_trading"))

import pandas as pd  # noqa: E402

import r001_define_config as cfg  # noqa: E402
import r022_edge_only as r022  # noqa: E402
import r024_adaptive_exit as r024  # noqa: E402
import r037_paper_adaptive_exit as r037  # noqa: E402
from r009_tick_bars import iter_tick_file  # noqa: E402

FEED_END = dt_time(15, 19, 59)
OPEN = dt_time(9, 0)
CLOSE_PRINT = dt_time(15, 30)
CLOSE_PRINT_END = dt_time(15, 31)
SKIP = ("no_price", "out_of_session")          # buys left out of every comparison
_ORIG_CFG_FOR = r024.adaptive_exit_config_for
ORDER_KRW = float(cfg.order_limits_for("edge", live=False).get("order") or 1_000_000)
# the days run with the CURRENT exit settings (EDGE_EXIT_ENGINE_CONFIG 45 min, SL 3.0-3.5): replay accuracy is judged only there
CURRENT_DAYS = ("20261222", "20261223")


class _NoModel:
    """the replay never buys - only the restored position is judged"""
    meta = {"label": {}}

    def predict_with_meta(self, feats):  # pragma: no cover - never called
        return None, self.meta


class Clock:
    now: datetime | None = None


CLOCK = Clock()
_TICKS: dict[Path, list] = {}


def load_ticks(path: Path) -> list:
    """the day's prints of one tick file in receive order (cached)"""
    if path not in _TICKS:
        ticks = list(iter_tick_file(path)) if path.is_file() else []
        ticks.sort(key=lambda t: t.recv or t.ts)
        _TICKS[path] = ticks
    return _TICKS[path]


class ReplayTail:
    """drop-in for r026 TickFileTail inside r037: releases only the prints received by the replay clock"""

    def __init__(self, path: Path, *_a, **_k):
        self.ticks = load_ticks(Path(path))
        self.i = 0
        self.resets = 0

    def poll(self):
        out, now = [], CLOCK.now
        while self.i < len(self.ticks) and (self.ticks[self.i].recv or self.ticks[self.i].ts) <= now:
            out.append(self.ticks[self.i])
            self.i += 1
        return out


_ORIG_TAIL = r037.TickFileTail


@contextmanager
def _replay_patches():
    """(Codex 12-23 P2) the r037 / r024 patches exist only while a replay runs, then the originals are back (importing this
    module changes nothing)"""
    saved = (r037.TickFileTail, r037.PaperAdaptiveExitTracker.evaluate, r024.adaptive_exit_config_for)
    r037.TickFileTail = ReplayTail
    r037.PaperAdaptiveExitTracker.evaluate = _evaluate
    r024.adaptive_exit_config_for = _cfg_for
    try:
        yield
    finally:
        r037.TickFileTail, r037.PaperAdaptiveExitTracker.evaluate, r024.adaptive_exit_config_for = saved


def _with_overrides(base: r024.ExitConfig, overrides: dict) -> r024.ExitConfig:
    if not overrides:
        return base
    vals = {}
    for k, v in overrides.items():
        cur = getattr(base, k)          # unknown field -> AttributeError (a typo must not pass silently)
        vals[k] = tuple(tuple(x) if isinstance(x, list) else x for x in v) if isinstance(cur, tuple) else v
    out = dataclasses.replace(base, **vals)
    out.validate()
    return out


# ---- step 2 candidate rules (replay only - r024 / r037 are not changed; a rule with evidence is ported to r024 later) ----
# STATE belongs to the ONE position being replayed (replay_one resets it): the variant, the speed multiplier reached, the ticks
STATE: dict = {"variant": {}, "mult": 1.0, "ticks": [], "tick_keys": [], "holds": 0, "qhist": None, "crashes": 0}
_CFG_CACHE: dict = {}


def _scaled(base: r024.ExitConfig, m: float, scope: str) -> r024.ExitConfig:
    """speed tiers (user 12-23: 급등 종목은 익절 범위를 기준 대비 2 / 3 / 4배): TP ladder and / or trail widths x m"""
    if m <= 1.0:
        return base
    vals = {}
    if scope in ("all", "tp"):
        vals.update(tp_normal_pct=tuple(x * m for x in base.tp_normal_pct), tp_surge_pct=tuple(x * m for x in base.tp_surge_pct))
    if scope in ("all", "trail"):
        vals.update(w1_base=base.w1_base * m, w2_base=base.w2_base * m, w1_max=base.w1_max * m, w2_max=base.w2_max * m)
    out = dataclasses.replace(base, **vals)
    out.validate()
    return out


def _cfg_for(strategy="rule", cfg_mod=None, *, crash_open=False):
    v = STATE["variant"]
    sp = v.get("speed") or {}
    m = float(STATE["mult"]) if sp else 1.0
    key = (strategy, crash_open, json.dumps(v.get("config") or {}, sort_keys=True), m, sp.get("scope", "all"))
    if key not in _CFG_CACHE:
        base = _with_overrides(_ORIG_CFG_FOR(strategy, cfg_mod, crash_open=crash_open), v.get("config") or {})
        _CFG_CACHE[key] = _scaled(base, m, sp.get("scope", "all"))
    return _CFG_CACHE[key]


def install_variant(variant: dict) -> r024.ExitConfig:
    """r022 _check_exit asks r024.adaptive_exit_config_for("edge", crash_open=...) on every check: the variant answers there
    (_cfg_for, patched in only while replay_one runs)"""
    STATE.update(variant=dict(variant or {}), mult=1.0, ticks=[], tick_keys=[], holds=0, qhist=None, crashes=0)
    return _cfg_for("edge")


def install_config(overrides: dict) -> r024.ExitConfig:
    return install_variant({"config": overrides})


_ORIG_EVAL = r037.PaperAdaptiveExitTracker.evaluate


def _pullback_hold(tracker, act) -> bool:
    """user 12-23: 트레일링 익절도 완전히 꺾이는 것인지 잠시 눌림목인지. A trailing sell is held back while the retrace since the
    peak looks like a pullback: seller-initiated share of the volume since the peak < sell_share (prints received by now, >= min_n
    prints) and the retrace < cap_pp (pnl %p from the peak). Only with a tick file (as live: no ticks = no hold). The stop, the
    15:15 force exit and the time exits are untouched."""
    pb = STATE["variant"].get("pullback") or {}
    pp = tracker.positions.get(act.key)
    if not pb or pp is None or not STATE["ticks"] or "TRAIL" not in act.kind:
        return False
    st, now = pp.state, CLOCK.now
    if st.peak_ts is None:
        return False
    # (Codex round 2) only prints of the position's lifetime: a pre-entry print cannot anchor the peak or add volume
    t_in = getattr(st, "entry_ts", None)
    ticks = [t for t in STATE["ticks"] if t_in is None or (t.recv or t.ts) >= t_in]
    # (Codex 12-23 P2) the volume after the print that made the peak: r024 stamps peak_ts at the check, which can be after the
    # peak print - the last print at / above the peak price received by peak_ts starts the window (else peak_ts as before)
    first = None
    for i, t in enumerate(ticks):
        if (t.recv or t.ts) > st.peak_ts:
            break
        if t.price >= st.peak_price:
            first = i + 1
    buy = sell = n = 0
    for i, t in enumerate(ticks):
        r = t.recv or t.ts
        if r > now:
            break
        after = i >= first if first is not None else t.ts >= st.peak_ts.replace(microsecond=0)
        if after and t.side in (1, 5):
            n += 1
            if t.side == 5:
                sell += t.qty
            else:
                buy += t.qty
    if n < int(pb.get("min_n", 5)) or buy + sell <= 0:
        return False
    c = tracker.cfg
    drop = r024.pnl_pct(c, st.entry_price, st.peak_price) - r024.pnl_pct(c, st.entry_price, act.price)
    return sell / (buy + sell) < float(pb["sell_share"]) and drop < float(pb["cap_pp"])


def _unique_prints(ticks: list) -> list:
    """(agy 12-23 P3) a reconnect can write a print twice: a print whose day volume (acml_vol) does not grow is dropped from the
    pullback volume count (prints without acml_vol are kept)"""
    out, last = [], 0
    for t in ticks:
        av = int(getattr(t, "acml_vol", 0) or 0)
        if av > 0:
            if av <= last:
                continue
            last = av
        out.append(t)
    return out


def _crash_tighten(tracker, code: str, now: datetime) -> None:
    """step 3 (손절, user 12-23: 급락 종목은 손절 단계를 빠르게 축소): a losing position whose fall looks like a crash gets its stop
    raised to `off` %p under the current net pnl (r024's ratchet _raise, source CRASH - the AI tighten rule's form; off 0 = sell at
    the next check). Triggers (one per variant, decided on what is known at `now`):
      drop  - the quote fell d % from its highest quote of the last win_s seconds
      early - still within t_min minutes of the buy and pnl <= -x
      sell  - pnl <= -x and seller-initiated volume share of the last 60 s >= s (>= min_n prints; tick files only)"""
    cr = STATE["variant"].get("crash")
    if not cr:
        return
    key = tracker.by_code.get(str(code).zfill(6))
    pp = tracker.positions.get(key) if key else None
    hist = STATE["qhist"]
    if pp is None or not hist:
        return
    st, c = pp.state, tracker.cfg
    px = hist[-1][1]
    pnl = r024.pnl_pct(c, st.entry_price, px)
    if pnl >= 0:
        return
    kind = cr["kind"]
    if kind == "drop":
        win = float(cr["win_s"])
        hi = max(p for t, p in hist if (now - t).total_seconds() <= win)
        hit = (hi / px - 1.0) * 100.0 >= float(cr["d"])
    elif kind == "early":
        hit = (now - st.entry_ts).total_seconds() / 60.0 <= float(cr["t_min"]) and pnl <= -float(cr["x"])
    elif kind == "sell":
        ticks, keys = STATE["ticks"], STATE["tick_keys"]
        if pnl > -float(cr["x"]) or not ticks:
            return
        lo = bisect.bisect_left(keys, max(now - timedelta(seconds=60), st.entry_ts))
        hi_i = bisect.bisect_right(keys, now)
        buy = sell = n = 0
        for t in ticks[lo:hi_i]:
            if t.side in (1, 5):
                n += 1
                if t.side == 5:
                    sell += t.qty
                else:
                    buy += t.qty
        hit = n >= int(cr.get("min_n", 10)) and buy + sell > 0 and sell / (buy + sell) >= float(cr["s"])
    else:
        raise ValueError(f"unknown crash kind {kind!r}")
    if hit:
        lvl = r024.ceil_tick(r024.price_for_pnl(c, st.entry_price, pnl - float(cr.get("off", 0.3))))
        if r024.StopLoss._raise(st, lvl, "CRASH"):
            STATE["crashes"] += 1


def _evaluate(self, *a, **k):
    if STATE["variant"].get("crash") and a:
        _crash_tighten(self, a[0], CLOCK.now)
    act = _ORIG_EVAL(self, *a, **k)
    if act is not None and _pullback_hold(self, act):
        STATE["holds"] += 1
        return None
    return act


def update_speed(hist, now: datetime, px: float) -> None:
    """speed = rise from the lowest observed quote of the last win_s seconds (the quotes r037 already keeps for Edge); tier
    floor(rise / a) -> multiplier 1 + tier (max max_m), only ratchets up while the position is held"""
    sp = STATE["variant"].get("speed")
    if not sp:
        return
    if sp.get("static"):
        STATE["mult"] = float(sp["max_m"])
        return
    win = float(sp.get("win_s", 180))
    hist.append((now, px))
    while hist and (now - hist[0][0]).total_seconds() > win:
        hist.popleft()
    low = min(p for _, p in hist)
    rise = (px / low - 1.0) * 100.0 if low > 0 else 0.0
    m = 1.0 + min(float(sp.get("max_m", 4)) - 1.0, float(int(rise // float(sp["a"]))))
    STATE["mult"] = max(STATE["mult"], m)


class PriceFeed:
    """price an r003 quote would see at `now`: the newest regular print received, else the close of the newest ENDED minute bar.
    (Codex 12-23 P1) the raw rows (raw_bar 1) of the *_10s.txt files are KIS minute bars stamped at the minute START, and the
    10 s rows between them are filled in from that minute (look-ahead) - so a minute's close is released at its end (dt + 60 s)
    and the filled 10 s rows are not used."""

    def __init__(self, day: str, code: str):
        self.source = "none"
        path = Path(cfg.TICK_DATA_DIR) / day / f"{code}.csv"
        allt = load_ticks(path)
        ticks = [t for t in allt if t.price > 0 and OPEN <= t.ts.time() < dt_time(15, 20) and t.side != 3]
        self.close_px = None
        self.close_est = False
        if ticks:
            self.source = "tick"
            self.keys = [t.recv or t.ts for t in ticks]
            self.px = [t.price for t in ticks]
        # (Codex 12-23 P2) the closing auction print only (15:30:00 - 15:30:59), not a later after-hours print - also when the
        # file has no intraday print (Codex round 2)
        close = [t for t in allt if t.price > 0 and CLOSE_PRINT <= t.ts.time() < CLOSE_PRINT_END]
        self.close_px = close[0].price if close else None
        bars = self._bars(day, code)
        if bars is not None and len(bars):
            # (agy 12-23 P2) regular-session minutes only, as the tick path (no NX pre-market bar as the 09:00 price)
            tm = bars.dt.dt.time
            intra = bars[(tm >= OPEN) & (tm < dt_time(15, 20))]
            if self.source == "none" and len(intra):
                self.source = "1m"
                self.keys = [d + timedelta(seconds=60) for d in intra.dt]
                self.px = list(intra.close)
            if self.close_px is None:
                cb = bars[bars.dt.dt.time == CLOSE_PRINT]              # the 15:30 minute = the closing auction
                self.close_px = float(cb.close.iloc[-1]) if len(cb) else None

    @staticmethod
    def _bars(day: str, code: str):
        fs = glob.glob(str(Path(cfg.RUNTIME_DATA_DIR) / day / f"{code}_*_10s.txt"))
        if not fs:
            return None
        b = pd.read_csv(fs[0], encoding="utf-8-sig", usecols=["datetime", "close", "raw_bar"])
        b = b[b.raw_bar == 1].copy()
        b["dt"] = pd.to_datetime(b["datetime"])
        b["close"] = pd.to_numeric(b["close"], errors="coerce")
        return b.dropna(subset=["close"]).sort_values("dt").reset_index(drop=True)

    def at(self, now: datetime) -> float | None:
        if self.source == "none":
            return None
        k = bisect.bisect_right(self.keys, now)
        return float(self.px[k - 1]) if k else None


def load_day(path: Path) -> list[dict]:
    """ENTRY records of the day with their PARTIAL / EXIT records (in order per code)"""
    out, open_ = [], {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        code = str(r.get("code") or "")
        if r.get("event") == "ENTRY":
            t = {"entry": r, "partials": [], "exit": None}
            out.append(t)
            open_[code] = t
        elif r.get("event") == "PARTIAL" and code in open_:
            open_[code]["partials"].append(r)
        elif r.get("event") == "EXIT" and code in open_:
            open_.pop(code)["exit"] = r
    return out


def _krw(exit_rec: dict | None, partials: list[dict]) -> float | None:
    if exit_rec is None:
        return None
    return float(exit_rec.get("net_krw") or 0.0) + sum(float(p.get("net_krw") or 0.0) for p in partials)


def _tag(reason: str | None) -> str:
    return {"sl": "sl", "trail": "trail", "tp": "tp"}.get(str(reason), str(reason))


def replay_one(t: dict, day: str, poll_s: float, live_cfg: r024.ExitConfig | None = None, variant: dict | None = None) -> dict:
    """one recorded buy; variant None = the one installed (install_config / install_variant), else installed here.
    variant {"mode": "fixed", "tp": 6, "sl": 3.5} = r022's fixed tp / sl path (no engine, no time exit - the 12-14..17 rule)"""
    if variant is not None:
        live_cfg = install_variant(variant)
    elif live_cfg is None:
        live_cfg = _cfg_for("edge")
    STATE.update(mult=1.0, holds=0, crashes=0, qhist=deque())
    fixed = STATE["variant"].get("mode") == "fixed"
    e = dict(t["entry"])
    code = str(e["code"])
    feed = PriceFeed(day, code)
    STATE["ticks"] = _unique_prints(load_ticks(Path(cfg.TICK_DATA_DIR) / day / f"{code}.csv")) if feed.source == "tick" else []
    STATE["tick_keys"] = [x.recv or x.ts for x in STATE["ticks"]]
    if fixed:
        entry_px = float(e["entry"])
        e.update(tp_px=entry_px * (1 + float(STATE["variant"]["tp"]) / 100.0),
                 sl_px=entry_px * (1 - float(STATE["variant"]["sl"]) / 100.0))
        e.pop("base_sl_px", None)
        e.pop("trail", None)
    # buys before 12-17 have no qty: the current paper order amount is assumed (both columns), so KRW compares across days
    assumed = not int(e.get("qty") or 0)
    if assumed:
        e["qty"] = max(1, int(ORDER_KRW // float(e["entry"])))
    rec = {"date": day, "code": code, "name": e.get("name"), "buy_ts": e["ts"], "entry": float(e["entry"]),
           "qty": int(e["qty"]), "qty_assumed": assumed, "nxt": e.get("nxt") is True, "src": feed.source,
           "crash_open": bool(e.get("crash_open")), "mkt_gap": e.get("mkt_open_gap_pct")}
    buy_t = pd.Timestamp(e["ts"]).to_pydatetime().time()
    real = t["exit"]
    real_net = float(real["net_pct"]) if real else None
    real_krw = _krw(real, t["partials"])
    # (agy 12-23 P3) also when the EXIT has no net_krw (r022 _close_missed_one)
    if real_net is not None and (assumed or (real or {}).get("net_krw") is None):
        real_krw = round(float(e["entry"]) * int(e["qty"]) * real_net / 100.0, 2)
    rec.update(real_reason=_tag(real and real.get("reason")), real_fill=(real or {}).get("fill", ""),
               real_net=real_net, real_krw=real_krw,
               real_exit_ts=(real or {}).get("ts", ""), real_held=(real or {}).get("held_min"))
    # (agy 12-23 P2) buys outside 09:00 - 15:20 (NXT pre-market 08:00-08:50, 11-24..12-09) are not replayed: the engine exits
    # them only from 09:00 (their pre-market exits are not reproduced - a first 09:00 check time-stopped them all at once)
    if not (OPEN <= buy_t < dt_time(15, 20)):
        rec.update(rep_reason="out_of_session")
        return rec
    if feed.source == "none":
        rec.update(rep_reason="no_price")
        return rec
    with _replay_patches():
        _run_position(rec, e, code, day, poll_s, feed, fixed, live_cfg)
    return rec


def _run_position(rec: dict, e: dict, code: str, day: str, poll_s: float, feed: "PriceFeed", fixed: bool,
                  live_cfg: r024.ExitConfig) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / f"edge_only_{day}.jsonl").write_text(json.dumps(e, ensure_ascii=False) + "\n", encoding="utf-8")
        runner = r022.EdgeOnlyRunner(
            out, Path(cfg.RUNTIME_DATA_DIR), out, day, lambda m: None, None, model=_NoModel(),
            time_exit=False if fixed else bool(getattr(cfg, "EDGE_TIME_EXIT", False)),
            # (Codex 12-23 P2) the fixed rule is measured as it ran 12-14..17: no crash-open stop cap
            crash_open_gap_pct=0.0 if fixed else float(getattr(cfg, "EDGE_CRASH_OPEN_GAP_PCT", 0.0) or 0.0),
            crash_open_sl_pct=0.0 if fixed else float(getattr(cfg, "EDGE_CRASH_OPEN_SL_PCT", 0.0) or 0.0),
            adaptive_cfg=None if fixed else live_cfg,
            extra_exits={"tp": float(getattr(cfg, "EDGE_EXIT_TP_PCT", 0.0) or 0.0),
                         "sl": float(getattr(cfg, "EDGE_EXIT_SL_PCT", 0.0) or 0.0),
                         "horizon": float(getattr(cfg, "EDGE_EXIT_HORIZON_MIN", 0) or 0)},
            sell_mode="all")
        runner._adaptive_tick_dir = Path(cfg.TICK_DATA_DIR)
        runner._adaptive_data_dir = Path(cfg.RUNTIME_DATA_DIR)
        runner.day_close = True
        t0 = pd.Timestamp(e["ts"]).to_pydatetime()
        CLOCK.now = t0
        feats = runner._market_features(t0)          # the crash-open latch of the ENTRY record, once
        runner._market_features = lambda _now: feats
        now = t0 + timedelta(seconds=poll_s)
        end = datetime.combine(t0.date(), FEED_END)
        steps = 0
        hist: deque = deque()
        while now <= end and code in runner.positions:
            CLOCK.now = now
            px = feed.at(now)
            if px is not None and now.time() >= OPEN:
                update_speed(hist, now, px)
                qh = STATE["qhist"]                    # the quotes seen so far (step 3 crash triggers), last 5 minutes
                qh.append((now, px))
                while qh and (now - qh[0][0]).total_seconds() > 300:
                    qh.popleft()
                runner.positions[code]["last_px"] = px
                runner._check_exit(code, now, px)
                steps += 1
            now += timedelta(seconds=poll_s)
        if code in runner.positions:
            # the closing auction price; without one the last price known at 15:20, marked as an estimate
            # (Codex round 2) the estimate at 15:20:00 - the 15:19 minute and the prints of the last second count
            last = feed.close_px or feed.at(datetime.combine(t0.date(), dt_time(15, 20))) or float(e["entry"])
            runner._close(code, datetime.combine(t0.date(), CLOSE_PRINT), "close_regular", last,
                          fill="replay_close" if feed.close_px else "replay_close_est")
        recs = [json.loads(x) for x in (out / f"edge_only_{day}.jsonl").read_text(encoding="utf-8").splitlines()]
        # the runner's tracker keeps a background-free state; nothing else to close
    ex = next((r for r in recs if r.get("event") == "EXIT"), None)
    parts = [r for r in recs if r.get("event") == "PARTIAL"]
    rec.update(rep_reason=_tag(ex["reason"]), rep_fill=ex.get("fill", ""), rep_net=float(ex["net_pct"]),
               rep_krw=_krw(ex, parts), rep_exit_ts=ex["ts"], rep_held=ex.get("held_min"), rep_partials=len(parts),
               steps=steps, mult_max=STATE["mult"], pb_holds=STATE["holds"], crashes=STATE["crashes"])


def _stats(df: pd.DataFrame, net: str, krw: str) -> str:
    s = pd.to_numeric(df[net], errors="coerce").dropna()
    k = pd.to_numeric(df[krw], errors="coerce").dropna()
    if not len(s):
        return "| - | - | - | - | - |"
    return f"| {len(s)} | {(s > 0).mean() * 100:.0f}% | {s.mean():+.3f}% | {s.sum():+.1f}% | {k.sum():+,.0f} |"


def summarize(df: pd.DataFrame, title: str) -> str:
    lines = [f"# {title}", "",
             "가격: 틱 파일 (수신 시각 기준) / 없으면 1분봉 종가 (봉이 끝난 뒤, 12-23 Codex P1). 손익은 비용 (수수료 양쪽 + 매도세) 뒤, 부분 매도 포함.",
             f"KRW: 수량 기록 없는 매수 (12-17 전) 는 지금 가상 주문 금액 {ORDER_KRW:,.0f}원으로 가정 (실제 / 재생 같은 수량).",
             f"'실제' 는 그날 쓰던 청산 규칙의 결과 - 지금 설정으로 돈 날은 {', '.join(CURRENT_DAYS)} 뿐 (그 전 날은 '그때 규칙 vs 지금 설정').", "",
             "## 날짜별 실제 vs 재생", "",
             "| 날 | 구분 | 건수 | 이익 비율 | 건당 | 합계 | KRW |", "|---|---|---|---|---|---|---|"]
    ok = df[~df["rep_reason"].isin(SKIP)]
    for day, g in list(ok.groupby("date")) + [("전체", ok)]:
        for label, net, krw in (("실제", "real_net", "real_krw"), ("재생", "rep_net", "rep_krw")):
            lines.append(f"| {day} | {label} " + _stats(g, net, krw))
    both = ok.dropna(subset=["real_net", "rep_net"])
    both = both[both["date"].astype(str).isin(CURRENT_DAYS)]
    if len(both):
        d = both["rep_net"] - both["real_net"]
        same = ((both["rep_reason"] == both["real_reason"]) & (d.abs() <= 0.3)).sum()
        lines += ["", f"## 재생 정확도 (지금 설정으로 돈 날 {', '.join(CURRENT_DAYS)}, 같은 매수, 건별)", "",
                  f"- 같은 사유 + 순손익 차이 0.3%p 이내: {same}/{len(both)} ({same / len(both) * 100:.0f}%)",
                  f"- 재생 - 실제: 평균 {d.mean():+.3f}%p, 중앙 {d.median():+.3f}%p, 합계 {d.sum():+.1f}%p, "
                  f"|차이| > 1%p {int((d.abs() > 1).sum())}건"]
        for src, g in both.groupby("src"):
            dd = g["rep_net"] - g["real_net"]
            sm = ((g["rep_reason"] == g["real_reason"]) & (dd.abs() <= 0.3)).sum()
            lines.append(f"- 가격 {src}: {len(g)}건, 일치 {sm} ({sm / len(g) * 100:.0f}%), 차이 평균 {dd.mean():+.3f}%p")
        ct = pd.crosstab(both["real_reason"], both["rep_reason"])
        lines += ["", "사유 교차표 (행 = 실제, 열 = 재생):", "", "```", ct.to_string(), "```"]
    miss = df[df["rep_reason"] == "no_price"]
    if len(miss):
        lines += ["", f"- 가격 없음 (제외) {len(miss)}건: " + ", ".join(f"{r.date} {r.code}" for r in miss.itertuples())]
    pre = df[df["rep_reason"] == "out_of_session"]
    if len(pre):
        lines += ["", f"- 09:00 - 15:20 밖 매수 (제외, NXT 장전 등) {len(pre)}건: "
                  + ", ".join(f"{d} {n}" for d, n in pre.groupby("date").size().items())]
    return "\n".join(lines) + "\n"


def step2_variants() -> list[dict]:
    """step 2 (익절) candidates: the old fixed rule, plain wider exits (to tell 'speed' from 'just wider'), speed tiers
    x2/x3/x4 (user 12-23), pullback-vs-reversal hold, and two combinations. Few knobs; chosen only by walk-forward."""
    v = [{"name": "base"}, {"name": "fixed_6_3.5", "mode": "fixed", "tp": 6.0, "sl": 3.5}]
    for k in (1.5, 2.0):
        v.append({"name": f"wide_x{k:g}", "speed": {"static": True, "scope": "all", "max_m": k}})   # always x k from the buy
    for a in (1.0, 1.5, 2.0):
        for scope in ("all", "trail"):
            v.append({"name": f"speed_a{a:g}_{scope}", "speed": {"a": a, "scope": scope, "win_s": 180, "max_m": 4}})
    for share in (0.5, 0.6):
        for cap in (2.0, 3.0):
            v.append({"name": f"pb_s{share:g}_c{cap:g}", "pullback": {"sell_share": share, "cap_pp": cap, "min_n": 5}})
    for a, scope in ((1.5, "all"), (1.0, "trail")):
        v.append({"name": f"speed_a{a:g}_{scope}+pb_s0.5_c3", "speed": {"a": a, "scope": scope, "win_s": 180, "max_m": 4},
                  "pullback": {"sell_share": 0.5, "cap_pp": 3.0, "min_n": 5}})
    return v


def step3_variants() -> list[dict]:
    """step 3 (손절) candidates: plain tighter / wider stops (to tell 'crash speed' from 'just tighter'), crash-speed tighten
    (drop from the recent high), early-failure exit, seller-pressure tighten. Few knobs; chosen only by walk-forward."""
    v = [{"name": "base"}]
    for lo, hi in ((2.0, 2.5), (2.5, 3.0), (4.0, 4.5)):
        v.append({"name": f"sl_{lo:g}_{hi:g}", "config": {"sl_min_pct": lo, "sl_max_pct": hi}})
    for d in (1.0, 1.5):
        for win in (60, 180):
            v.append({"name": f"drop_d{d:g}_w{win}", "crash": {"kind": "drop", "d": d, "win_s": win, "off": 0.3}})
    v.append({"name": "drop_d1.5_w60_now", "crash": {"kind": "drop", "d": 1.5, "win_s": 60, "off": 0.0}})
    for x in (1.5, 2.0):
        v.append({"name": f"early_x{x:g}_t10", "crash": {"kind": "early", "x": x, "t_min": 10, "off": 0.0}})
    v.append({"name": "sell_s0.7_x1", "crash": {"kind": "sell", "s": 0.7, "x": 1.0, "min_n": 10, "off": 0.3}})
    return v


VARIANT_SETS = {"step2": step2_variants, "step3": step3_variants}


def _task(args) -> list[dict]:
    """one recorded buy through every variant (one process keeps one tick file in memory at a time)"""
    t, day, poll_s, variants = args
    out = []
    try:
        for v in variants:
            r = replay_one(t, day, poll_s, variant=v)
            r["variant"] = v["name"]
            out.append(r)
    finally:
        _TICKS.clear()
    return out


def walk_forward(df: pd.DataFrame, names: list[str], min_train: int, base: str = "base") -> tuple[list[str], dict]:
    """date walk-forward: for each test day the variant with the best net % sum on ALL EARLIER days (expanding window) is used;
    returns report lines and the per-day choice"""
    p = df.pivot_table(index="date", columns="variant", values="rep_net", aggfunc="sum").reindex(columns=names)
    k = df.pivot_table(index="date", columns="variant", values="rep_krw", aggfunc="sum").reindex(columns=names)
    days = sorted(p.index)
    lines = ["| 시험 날 | 고른 후보 (앞 날짜 합계 1위) | 고른 후보 | base | 차이 |", "|---|---|---|---|---|"]
    tot_wf = tot_base = krw_wf = krw_base = 0.0
    better = worse = 0
    choice = {}
    for i in range(min_train, len(days)):
        train = p.loc[days[:i]].sum()
        pick = str(train.idxmax())
        d = days[i]
        wf, b = float(p.loc[d, pick]), float(p.loc[d, base])
        choice[d] = pick
        tot_wf += wf
        tot_base += b
        krw_wf += float(k.loc[d, pick])
        krw_base += float(k.loc[d, base])
        better += wf > b + 1e-9
        worse += wf < b - 1e-9
        lines.append(f"| {d} | {pick} | {wf:+.1f}% | {b:+.1f}% | {wf - b:+.1f}%p |")
    lines += ["", f"- walk-forward 합계 {tot_wf:+.1f}% ({krw_wf:+,.0f}원) vs base {tot_base:+.1f}% ({krw_base:+,.0f}원), "
              f"차이 {tot_wf - tot_base:+.1f}%p, 좋아진 날 {better} / 나빠진 날 {worse} / 같음 {len(days) - min_train - better - worse}"]
    return lines, choice


def report_variants(df: pd.DataFrame, names: list[str], min_train: int, title: str) -> str:
    ok = df[~df["rep_reason"].isin(SKIP)]
    days = sorted(ok["date"].unique())
    if not days:                                   # (Codex round 2) nothing replayed: a report that says so
        return f"# {title}\n\n재생된 매수 없음 (전부 가격 없음 / 09:00 - 15:20 밖).\n"
    half = days[len(days) // 2]
    p = ok.pivot_table(index="date", columns="variant", values="rep_net", aggfunc="sum").reindex(columns=names)
    base = p["base"]
    lines = [f"# {title}", "",
             f"같은 매수 {ok[ok.variant == 'base'].shape[0]}건 x 후보 {len(names)}개, {len(days)}일. 손익은 비용 뒤, 부분 매도 포함. "
             f"KRW 는 수량 없는 날 {ORDER_KRW:,.0f}원 가정.",
             "주의: 후보 여러 개 중 전체 합계 1위는 우연히 좋을 수 있음 (다중 비교) - 판단은 아래 walk-forward 와 날짜별 일관성으로.", "",
             "## 후보별 (전체 날짜, 사후 비교)", "",
             f"| 후보 | 건당 | 합계 | KRW | base 대비 | 좋아진 날 / 나빠진 날 | 앞 절반 차이 (< {half}) | 뒤 절반 차이 "
             "| 가장 큰 날 빼면 (Copilot 12-23) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        g = ok[ok.variant == n]
        d = p[n] - base
        first, second = d[d.index < half].sum(), d[d.index >= half].sum()
        top = d.abs().idxmax() if len(d) and d.abs().max() > 1e-9 else None
        drop = f"{d.drop(top).sum():+.1f}%p (뺀 날 {top} {d[top]:+.1f})" if top is not None else "-"
        lines.append(f"| {n} | {g.rep_net.mean():+.3f}% | {g.rep_net.sum():+.1f}% | {g.rep_krw.sum():+,.0f} | "
                     f"{d.sum():+.1f}%p | {int((d > 1e-9).sum())} / {int((d < -1e-9).sum())} | {first:+.1f}%p | {second:+.1f}%p "
                     f"| {drop} |")
    wf_lines, _ = walk_forward(ok, names, min_train)
    lines += ["", f"## walk-forward (앞 날짜로 고르고 뒤 날짜로 시험, 처음 {min_train}일은 학습만)", ""] + wf_lines
    lines += ["", "## 날짜별 합계 (net %)", "", "```", p.round(1).T.to_string(), "```"]
    sp = ok[ok.variant.str.startswith("speed")]
    if len(sp):
        lines += ["", "## 속도 배수가 실제로 걸린 매수 (최대 배수별 건수)", "", "```",
                  sp.groupby(["variant", "mult_max"]).size().unstack(fill_value=0).to_string(), "```"]
    pb = ok[ok.variant.str.contains("pb_")]
    if len(pb):
        lines += ["", f"- 눌림 판정으로 트레일 매도를 미룬 매수: " + ", ".join(
            f"{n} {int((g.pb_holds > 0).sum())}건" for n, g in pb.groupby("variant"))]
    if "crashes" in ok.columns:
        cr = ok[pd.to_numeric(ok["crashes"], errors="coerce").fillna(0) > 0]
        if len(cr):
            lines += ["", "- 급락 판정으로 손절선을 올린 매수: " + ", ".join(
                f"{n} {len(g)}건" for n, g in cr.groupby("variant"))]
    return "\n".join(lines) + "\n"


def run_variants(a) -> None:
    from multiprocessing import Pool
    variants = (VARIANT_SETS[a.variants]() if a.variants in VARIANT_SETS
                else json.loads(Path(a.variants).read_text(encoding="utf-8")))
    names = [v["name"] for v in variants]
    if "base" not in names:
        raise SystemExit("variants need a 'base'")
    live_dir = Path(cfg.RUNTIME_DATA_DIR) / "live_runtime"
    tasks = [(t, day, a.poll_s, variants) for day in a.dates for t in load_day(live_dir / f"edge_only_{day}.jsonl")]
    rows = []
    with Pool(a.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_task, tasks, chunksize=1), 1):
            rows.extend(res)
            if i % 50 == 0:
                print(f"{i}/{len(tasks)}", flush=True)
    df = pd.DataFrame(rows)
    df["date"] = df["date"].astype(str)
    run = datetime.now().strftime("%Y%m%d_%H%M%S") + (f"_{a.tag}" if a.tag else "")
    out = Path(a.out) if a.out else Path(cfg.RUNTIME_ROOT) / "research" / "edge_exit_replay" / run
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "trades.csv", index=False, encoding="utf-8-sig")
    (out / "variants.json").write_text(json.dumps(variants, ensure_ascii=False, indent=1), encoding="utf-8")
    text = report_variants(df, names, a.min_train, f"Edge AI 청산 후보 비교 {a.dates[0]}~{a.dates[-1]} | poll {a.poll_s:g}s")
    (out / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"saved: {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dates", nargs="+", required=True)
    ap.add_argument("--config", default="{}", help="ExitConfig field overrides (JSON) on top of the live Edge config")
    ap.add_argument("--poll-s", type=float, default=float(r022.EdgeOnlyRunner.HELD_MULTI_S))
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=None)
    ap.add_argument("--variants", default=None,
                    help='"step2" / "step3" or a JSON file [{"name":..., "config"/"mode"/"speed"/"pullback"/"crash"}]')
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--min-train", type=int, default=5, help="walk-forward: first test day after this many days")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    if a.variants:
        return run_variants(a)
    overrides = json.loads(a.config)
    live_cfg = install_config(overrides)
    live_dir = Path(cfg.RUNTIME_DATA_DIR) / "live_runtime"
    rows = []
    for day in a.dates:
        for t in load_day(live_dir / f"edge_only_{day}.jsonl"):
            r = replay_one(t, day, a.poll_s, live_cfg)
            rows.append(r)
            print(f"{day} {r['code']} {r['src']:4s} real={r['real_reason']} {r['real_net']} | rep={r['rep_reason']} "
                  f"{r.get('rep_net')}", flush=True)
    df = pd.DataFrame(rows)
    run = datetime.now().strftime("%Y%m%d_%H%M%S") + (f"_{a.tag}" if a.tag else "")
    out = Path(a.out) if a.out else Path(cfg.RUNTIME_ROOT) / "research" / "edge_exit_replay" / run
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "trades.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    title = f"Edge AI 청산 재생 {' '.join(a.dates)} | poll {a.poll_s:g}s | config {json.dumps(overrides, ensure_ascii=False)}"
    text = summarize(df, title)
    (out / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
