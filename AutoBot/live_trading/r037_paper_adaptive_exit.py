# -*- coding: utf-8 -*-
"""Shared r024 adaptive exit tracker for virtual/paper books (r033 rule paper, r022 edge paper, r029 vwap paper).

Each strategy creates its own tracker initialized with ``adaptive_exit_config_for(strategy)`` so
regular/surge split take-profit, peak trailing, escalating stops, time stop, and 15:15 force exits
evaluate identically to live r027 while settling synchronously against the caller's paper book.
"""
from __future__ import annotations

import json
import math
from collections import deque
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from r024_adaptive_exit import (
    AIAdjust,
    ExitConfig,
    ExitDecisionEngine,
    ExitIntent,
    ExitState,
    MarketSnapshot,
    pnl_pct,
)
from r025_exit_tick_feed import ExitTickWindow, RestQuote, RvolProfile
from r026_exit_shadow import TickFileTail, _json_default, _parse_ts, load_rvol_profile


@dataclass
class PaperAdaptiveAction:
    key: str
    code: str
    kind: str
    qty: int
    reason: str
    price: float
    all_remaining: bool
    intent: ExitIntent


class _PaperPos:
    def __init__(self, key: str, state: ExitState, tick_path: Path):
        self.key = key
        self.state = state
        self.window = ExitTickWindow(state.code)
        self.window.peak_from = state.entry_ts
        self.tail = TickFileTail(tick_path)
        self.rest: RestQuote | None = None
        self.profile: RvolProfile | None = None
        self.profile_loaded = False
        self.last_price = float(state.entry_price)
        self.surge_hold = False
        self.quotes = deque([(state.entry_ts, float(state.entry_price))])

    def to_dict(self) -> dict:
        return {"key": self.key, "state": self.state.to_dict(), "last_price": self.last_price, "surge_hold": self.surge_hold}


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, default=_json_default)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


class PaperAdaptiveExitTracker:
    """Synchronous per-strategy adapter wrapping r024.ExitDecisionEngine for paper trading."""

    def __init__(
        self,
        strategy: str,
        tick_dir: Path,
        data_dir: Path,
        out_dir: Path,
        date_str: str,
        cfg: ExitConfig,
        log: Callable[[str], None] | None = None,
        *,
        checkpoint_name: str = "",
        force_off: Callable[[str], bool] | None = None,
    ):
        self.strategy = str(strategy).strip().lower()
        self.tick_dir = Path(tick_dir)
        self.data_dir = Path(data_dir)
        self.out_dir = Path(out_dir)
        self.date_str = str(date_str)
        self.cfg = cfg
        self.log = log or (lambda _m: None)
        self.engine = ExitDecisionEngine(cfg)
        self.engine.force_off = force_off
        fname = checkpoint_name or f"paper_adaptive_{self.strategy}_{self.date_str}.json"
        self.ckpt_path = self.out_dir / fname
        self.positions: dict[str, _PaperPos] = {}
        self.by_code: dict[str, str] = {}
        self._load()

    @staticmethod
    def key_for(code: str, entry_ts: datetime) -> str:
        norm = str(code).zfill(6)
        return f"{norm}@{entry_ts.isoformat(timespec='seconds')}"

    def _load(self) -> None:
        if not self.ckpt_path.is_file():
            return
        try:
            raw = json.loads(self.ckpt_path.read_text(encoding="utf-8"))
        except Exception:
            return
        for row in raw.get("positions") or []:
            try:
                st = ExitState.from_dict(row["state"])
                key = str(row["key"])
                tp = self.tick_dir / self.date_str / f"{st.code}.csv"
                pp = _PaperPos(key, st, tp)
                pp.surge_hold = bool(row.get("surge_hold", False))
                pp.last_price = float(row.get("last_price") or st.entry_price)
                for t in pp.tail.poll():
                    pp.window.ingest(t)
                self.positions[key] = pp
                self.by_code[st.code] = key
            except Exception:
                continue

    def persist(self, now: datetime | None = None) -> None:
        try:
            payload = {
                "strategy": self.strategy,
                "date": self.date_str,
                "updated_at": (now or datetime.now()).isoformat(timespec="seconds"),
                "positions": [p.to_dict() for p in self.positions.values() if not p.state.closed and p.state.held_qty > 0],
            }
            _atomic_write_json(self.ckpt_path, payload)
        except Exception:
            pass

    def _ensure_pos(
        self,
        code: str,
        entry_price: float,
        held_qty: int,
        entry_ts: datetime,
        now: datetime,
        price: float | None = None,
        *,
        sold_qty: int = 0,
        peak_price: float | None = None,
    ) -> _PaperPos:
        norm = str(code).zfill(6)
        key = self.key_for(norm, entry_ts)
        old_key = self.by_code.get(norm)
        if old_key and old_key != key:
            self.positions.pop(old_key, None)
        pp = self.positions.get(key)
        if pp is None:
            q_init = max(int(held_qty), int(held_qty) + max(0, int(sold_qty)))
            rest_px = float(price if price and price > 0 else entry_price)
            st = self.engine.open_position(norm, float(entry_price), q_init, entry_ts, MarketSnapshot(ts=now, price=rest_px))
            if peak_price and float(peak_price) > st.peak_price:
                st.peak_price = float(peak_price)
            if sold_qty > 0:
                st.sold_qty = int(sold_qty)
                st.held_qty = int(held_qty)
            tp = self.tick_dir / self.date_str / f"{norm}.csv"
            pp = _PaperPos(key, st, tp)
            for t in pp.tail.poll():
                pp.window.ingest(t)
            self.positions[key] = pp
            self.by_code[norm] = key
            self.persist(now)
        elif pp.state.held_qty != int(held_qty) and pp.state.pending_qty == 0:
            pp.state = self.engine.sync_holding(pp.state, int(held_qty))
            if abs(pp.state.entry_price - float(entry_price)) > 1e-6 and int(held_qty) > 0:
                pp.state = self.engine.rebase_position(pp.state, float(entry_price), int(held_qty), now)
        return pp

    def evaluate(
        self,
        code: str,
        entry_price: float,
        entry_ts: datetime,
        held_qty: int,
        now: datetime,
        price: float | None,
        *,
        venue: str = "KRX",
        sold_qty: int = 0,
        peak_price: float | None = None,
        cfg_override: ExitConfig | None = None,
    ) -> PaperAdaptiveAction | None:
        if held_qty <= 0 or entry_price <= 0:
            return None
        norm = str(code).zfill(6)
        entry_dt = _parse_ts(entry_ts, now) or now
        if cfg_override is not None and cfg_override != self.cfg:
            self.cfg = cfg_override
            fo = self.engine.force_off
            self.engine = ExitDecisionEngine(cfg_override)
            self.engine.force_off = fo
        pp = self._ensure_pos(
            norm,
            float(entry_price),
            int(held_qty),
            entry_dt,
            now,
            price,
            sold_qty=sold_qty,
            peak_price=peak_price,
        )
        if not pp.profile_loaded:
            pp.profile_loaded = True
            pp.profile = load_rvol_profile(self.data_dir, norm, self.date_str)
        for t in pp.tail.poll():
            pp.window.ingest(t)
        if price is not None and math.isfinite(float(price)) and float(price) > 0:
            pp.rest = RestQuote(ts=now, price=float(price), vi_active=False, halted=False)
            pp.last_price = float(price)
        snap = pp.window.snapshot(now, pp.rest, pp.profile, venue)
        if snap.price <= 0:
            return None
        prev_peak = pp.state.peak_price
        prev_phase = pp.state.phase
        res = self.engine.step(pp.state, snap, now, AIAdjust.neutral("off"))
        pp.state = res.state
        # Edge paper only. Keep the existing stop, force and both trailing stages.
        # REST-only symbols have no tick-derived 3-minute return. Keep a rolling low.
        if self.strategy == "edge" and math.isfinite(snap.price) and snap.price > 0:
            while pp.quotes and (now - pp.quotes[0][0]).total_seconds() > 180:
                pp.quotes.popleft()
            while pp.quotes and pp.quotes[-1][1] >= snap.price:
                pp.quotes.pop()
            pp.quotes.append((now, snap.price))
        if self.strategy == "edge" and pp.state.trail_armed and pp.quotes:
            first, *_, last = self.cfg.tp_surge_pct
            peak = pnl_pct(self.cfg, pp.state.entry_price, pp.state.peak_price)
            rapid = pp.state.regime == "SURGE" or (snap.ret_3m_pct is not None and snap.ret_3m_pct >= first)
            rapid = rapid or snap.price >= pp.quotes[0][1] * (1 + first / 100)
            # A gap across the full surge ladder also qualifies without tick history.
            start = not pp.surge_hold and (peak >= last or (rapid and peak >= first))
            if start:
                pp.surge_hold = True
            if start or (pp.surge_hold and pp.state.peak_price > prev_peak):
                self.persist(now)
            if pp.surge_hold and res.intent is not None and res.intent.kind == "LADDER":
                return None
        if res.intent is None:
            if res.state.phase != prev_phase or res.log.get("sl_changes"):
                self.persist(now)
            return None
        intent = res.intent
        sell_qty = int(held_qty) if intent.all_remaining else min(int(held_qty), max(1, int(intent.qty)))
        return PaperAdaptiveAction(
            key=pp.key,
            code=norm,
            kind=intent.kind,
            qty=sell_qty,
            reason=f"ADAPTIVE_{intent.reason}",
            price=float(snap.price),
            all_remaining=(sell_qty >= int(held_qty)) or bool(intent.all_remaining),
            intent=intent,
        )

    def mark_filled(self, key: str, intent: ExitIntent, sell_qty: int, now: datetime) -> None:
        pp = self.positions.get(key)
        if pp is None:
            return
        st = self.engine.on_submitted(pp.state, intent, int(sell_qty), f"paper-{now:%H%M%S}", now)
        st = self.engine.on_fill(st, int(sell_qty))
        pp.state = st
        if st.closed or st.held_qty <= 0:
            self.positions.pop(key, None)
            if self.by_code.get(st.code) == key:
                self.by_code.pop(st.code, None)
        self.persist(now)

    def forget(self, code: str, entry_ts: datetime | None = None, now: datetime | None = None) -> None:
        norm = str(code).zfill(6)
        key = self.key_for(norm, entry_ts) if entry_ts is not None else self.by_code.get(norm)
        if key:
            self.positions.pop(key, None)
        if self.by_code.get(norm) == key:
            self.by_code.pop(norm, None)
        self.persist(now)
