# -*- coding: utf-8 -*-
"""Rule buy: wait for trade flow / best-level book before the order (user request 2026-12-06).

After a rule buy signal in the regular session r003 does not order at once. It keeps the signal for at most
r001 RULE_BUY_FLOW_WAIT_SECONDS and looks at the g011 tick file of the symbol (runtime/data/ticks/<D>/<code>.csv):

    ofi10 = (buy-initiated volume - sell-initiated volume) / (sum)   over the prints of the last 10 seconds (exchange time,
            ccld_dvsn 1 = buy, 5 = sell), counted back from the latest print
    l1imb = (bidp_rsqn1 - askp_rsqn1) / (sum)                         of the latest print (None when not recorded -> passes)

The order goes out at the first moment ofi10 >= RULE_BUY_FLOW_OFI10_MIN and l1imb >= RULE_BUY_FLOW_L1IMB_MIN, otherwise when the
wait ends (no skip). No tick file -> order at once (nothing to wait for). Latest print received longer ago than
RULE_BUY_FLOW_STALE_SECONDS -> no decision from it (the wait runs to its end).

Evidence: runtime/research/17_uptrend_scenario/r003_timing.txt (g003 rule buys of 25 dates re-priced on the ticks: "flow W60
ofi>=0.3 l1>=0.0 late" about +0.04 %p per trade in both the train and the test half).

Pure functions + a small state record: nothing here orders. r003 owns the waits (TradingAPI.buy_flow_waits) and the order.

Update log:
- [2026-12-06] type=feat owner=claude
    summary: new - read_flow / flow_ok / decide (rule buy 60 s trade-flow / L1 book wait, user request)
    impact: live (r003)
    compatibility: backward-compatible (r001 RULE_BUY_FLOW_WAIT_SECONDS=0 = off)
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

TAIL_BYTES = 256 * 1024          # the last 10 s of even a busy symbol fits (a row is ~200 bytes)
WINDOW_S = 10


@dataclass
class FlowSnap:
    ofi10: float                 # 0.0 when the window has no signed volume
    l1imb: float | None          # None = best-level sizes not recorded
    price: float                 # latest print
    trade_time: str              # HHMMSS of the latest print
    recv: datetime | None        # receive time of the latest print
    prints10: int                # prints in the 10 s window


@dataclass
class FlowWait:
    code: str
    started: datetime            # wall clock at the signal
    deadline: datetime
    payload: dict = field(default_factory=dict)   # what r003 needs to order / book the buy later
    checks: int = 0
    last_snap: FlowSnap | None = None


def _sec(hhmmss: str) -> int | None:
    s = str(hhmmss).strip().zfill(6)
    if len(s) != 6 or not s.isdigit():
        return None
    return int(s[:2]) * 3600 + int(s[2:4]) * 60 + int(s[4:6])


def _f(v) -> float:
    try:
        return float(str(v).strip() or 0)
    except ValueError:
        return 0.0


def _regular_print(r: dict) -> bool:
    if "session" in r and str(r.get("session") or "").strip() and str(r["session"]).strip() != "regular":
        return False
    hc = str(r.get("hour_cls_code", "0") or "0").strip()
    if hc not in ("0", "00", ""):
        return False                              # auctions / after-hours prints
    return _f(r.get("price")) > 0 and _sec(r.get("trade_time", "")) is not None


def read_flow(path: Path, tail_bytes: int = TAIL_BYTES) -> FlowSnap | None:
    """Flow state at the latest regular-session print of a g011 tick file, or None (no file / no usable print)."""
    try:
        with open(path, "rb") as f:
            header_raw = f.readline()
            size = os.fstat(f.fileno()).st_size
            start = max(len(header_raw), size - tail_bytes)
            f.seek(start)
            data = f.read(size - start)
    except OSError:
        return None
    header = next(csv.reader([header_raw.decode("utf-8-sig", errors="replace").strip()]), None)
    if not header:
        return None
    lines = data.split(b"\n")
    if start > len(header_raw):
        lines = lines[1:]                         # the first piece may be a partial row
    if lines and not data.endswith(b"\n"):
        lines = lines[:-1]                        # the writer is mid-row
    rows = []
    for raw in lines:
        line = raw.decode("utf-8", errors="replace").rstrip("\r")
        if not line:
            continue
        fields = next(csv.reader([line]), None)
        if not fields or len(fields) != len(header):
            continue
        r = dict(zip(header, fields))
        if _regular_print(r):
            rows.append(r)
    if not rows:
        return None
    last = rows[-1]
    t_ref = _sec(last["trade_time"])
    bv = sv = 0.0
    n = 0
    for r in reversed(rows):                      # file order = receive order; the window is by exchange time
        t = _sec(r["trade_time"])
        if t is None or t > t_ref:
            continue
        if t <= t_ref - WINDOW_S:
            break
        n += 1
        side = str(r.get("ccld_dvsn", "")).strip()
        if side == "1":
            bv += _f(r.get("cntg_vol"))
        elif side == "5":
            sv += _f(r.get("cntg_vol"))
    ofi = (bv - sv) / (bv + sv) if bv + sv > 0 else 0.0
    l1 = None
    if "askp_rsqn1" in last and "bidp_rsqn1" in last:
        aq, bq = _f(last.get("askp_rsqn1")), _f(last.get("bidp_rsqn1"))
        if aq + bq > 0:
            l1 = (bq - aq) / (aq + bq)
    recv = None
    try:
        rv = str(last.get("recv_ts") or "").strip()
        recv = datetime.fromisoformat(rv) if rv else None
        if recv is not None and recv.tzinfo is not None:
            recv = recv.astimezone().replace(tzinfo=None)
    except ValueError:
        recv = None
    return FlowSnap(ofi10=ofi, l1imb=l1, price=_f(last.get("price")), trade_time=str(last["trade_time"]).zfill(6),
                    recv=recv, prints10=n)


def flow_ok(snap: FlowSnap | None, ofi_min: float, l1_min: float) -> bool:
    if snap is None:
        return False
    if snap.ofi10 < float(ofi_min):
        return False
    return snap.l1imb is None or snap.l1imb >= float(l1_min)


def is_stale(snap: FlowSnap | None, now: datetime, stale_s: float) -> bool:
    if snap is None or snap.recv is None:
        return snap is None
    return (now - snap.recv).total_seconds() > float(stale_s)


def decide(w: FlowWait, now: datetime, snap: FlowSnap | None, file_exists: bool, ofi_min: float, l1_min: float,
           stale_s: float) -> str | None:
    """'flow' (condition met), 'timeout' (wait over), 'no_tick_file' (nothing to wait for) or None (keep waiting)."""
    if not file_exists:
        return "no_tick_file"
    if not is_stale(snap, now, stale_s) and flow_ok(snap, ofi_min, l1_min):
        return "flow"
    if now >= w.deadline:
        return "timeout"
    return None


def describe(snap: FlowSnap | None) -> str:
    if snap is None:
        return "체결 없음"
    l1 = "-" if snap.l1imb is None else f"{snap.l1imb:+.2f}"
    return f"10초 체결 {snap.ofi10:+.2f} ({snap.prints10}건) 1호가 잔량 {l1} 체결가 {snap.price:,.0f} @{snap.trade_time}"
