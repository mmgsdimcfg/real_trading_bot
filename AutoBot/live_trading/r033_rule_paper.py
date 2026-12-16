"""Live virtual (paper) trading runner for the rule strategy (Normal / Extended).

Overview
- Mirrors real rule buy (`r005_buy_conditions`) and rule sell (`r006_sell_conditions`) decisions in
  real time without placing broker orders or touching real `TradingAPI` state / `r003` funnel logs.
- Writes `rule_<variant>_paper_<YYYYMMDD>.jsonl` (`BUY` / `SELL` records compatible with
  `g066_rule_paper_replay.py` and the desktop apps' `shared/ruleReplay.ts`) and atomic status snapshots
  `rule_<variant>_paper_status_<YYYYMMDD>.json`.
- Supports both standalone paper (`RULE_BUY_ENABLED=False`, `RULE_PAPER_MODE="paper"`) and parallel
  real+paper (`RULE_BUY_ENABLED=True`, `RULE_PAPER_MODE="paper"`).
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, time as dt_time
import json
import math
import os
from pathlib import Path
from typing import Any, Callable

import pandas as pd

import r001_define_config as r001
from r002_strategy_core_shared import krx_tick_size, update_live_price_cross_state
from r005_buy_conditions import BuyContext, BuyState, RiskState, check_buy_conditions, max_positions_full
from r006_sell_conditions import (
    BASIC_SELL_CONDITIONS,
    FRAME_FREE_SELL_FUNCS,
    MANUAL_SELL_CONDITIONS,
    SELL_CONDITIONS,
    STOP_ONLY_SELL_CONDITIONS,
    SellContext,
    SellState,
    _with_common_exit,
    auto_sell_mode,
    common_exit_values,
    evaluate_sell_conditions,
    exit_engine_mode,
)

TAG = "  [RULE PAPER  ]"
FILE_PREFIX = "rule"
STATUS_EVERY_S = 5.0
PRICE_FRESH_S = 180.0
REGULAR_CLOSE = dt_time(15, 20)
NXT_CLOSE = dt_time(19, 59, 50)


def _num(series: pd.Series, col: str) -> float:
    try:
        v = float(series.get(col, float("nan")))
        return v
    except (TypeError, ValueError):
        return float("nan")


def marketable_buy_fill(price: float) -> float:
    """Realistic paper buy fill price: live price + 1 KRX tick."""
    p = float(price)
    if not (math.isfinite(p) and p > 0):
        return 0.0
    return p + krx_tick_size(p)


def marketable_sell_fill(price: float) -> float:
    """Realistic paper sell fill price: live price - 1 KRX tick (respecting tick boundary)."""
    p = float(price)
    if not (math.isfinite(p) and p > 0):
        return 0.0
    tick = krx_tick_size(max(1.0, p - 1.0))
    return float(max(tick, p - tick))


def _norm_session(raw: object) -> str:
    """Normalize r003.classify_buy_session ('morning_nxt' / 'afternoon_nxt' / 'regular') to paper session keys."""
    s = str(raw or "").strip().lower()
    if s in ("morning_nxt", "nxt_pre"):
        return "nxt_pre"
    if s in ("afternoon_nxt", "nxt_after"):
        return "nxt_after"
    return "regular"


def _paper_sell_conditions():
    """Rule sell condition chain for virtual positions (never invokes live exit_live ledger)."""
    auto = auto_sell_mode()
    if auto == "stop_only":
        return STOP_ONLY_SELL_CONDITIONS
    if auto == "off":
        return MANUAL_SELL_CONDITIONS
    mode = str(getattr(r001, "TRADING_STRATEGY_MODE", "normal")).strip().lower()
    return _with_common_exit(BASIC_SELL_CONDITIONS if mode == "basic" else SELL_CONDITIONS)


def _finite(v: Any) -> float | None:
    """[2026-12-13] (Codex 6th / 7th re-review) a finite float of a ledger / status value, else None (1e309 -> inf, a huge int ->
    OverflowError, a bool)"""
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def _ledger_fill(rec: Any) -> tuple[str, str, float, int] | None:
    """[2026-12-13] (Codex 7th re-review) one ledger line as (code, action, price, qty), None when it is not a valid fill (not a
    record, a price / quantity that is not a finite positive number). The scan (open_codes_in) and the restore read every line the
    same way - was: the scan read qty with int() (1e309 -> OverflowError, rule paper off) and never looked at the price"""
    if not isinstance(rec, dict):
        return None
    # (Codex 8th re-review) a missing / empty code is not a fill (was: "" -> zfill -> "000000", a holding that does not exist)
    raw = str(rec.get("code") or "").strip()
    if not raw or not raw.isdigit():
        return None
    code = raw.zfill(6)
    price = _finite(rec.get("price") or 0.0)
    qty_f = _finite(rec.get("qty") or 0)
    if price is None or qty_f is None or price <= 0 or qty_f < 1 or qty_f > 1e12:
        return None
    return code, str(rec.get("action") or "").upper(), price, int(qty_f)


def open_codes_in(path: Path, strict: bool = False) -> set[str]:
    """Return symbol codes with an unclosed BUY quantity in a rule paper ledger.
    [2026-12-13] (Codex 4th re-review) strict: a ledger that exists but cannot be read raises OSError (not an empty book)."""
    if not path.is_file():
        return set()
    qty_by_code: dict[str, int] = {}
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            fill = _ledger_fill(rec)              # [2026-12-13 Codex] a null / list line, a bad price / quantity: not a fill
            if fill is None:
                continue
            code, action, _price, qty = fill
            if action == "BUY":
                qty_by_code[code] = qty_by_code.get(code, 0) + qty
            elif action == "SELL":
                rem = qty_by_code.get(code, 0) - qty
                if rem <= 0:
                    qty_by_code.pop(code, None)
                else:
                    qty_by_code[code] = rem
    except OSError:
        if strict:
            raise
        return set()
    return set(qty_by_code)


class _RulePaperApi:
    rule_paper = True
    """Isolated duck-typed TradingAPI implementation for virtual rule trading."""

    def __init__(self, runner: "RulePaperRunner", max_order_krw: float, cooldown_minutes: float) -> None:
        self._runner = runner
        self.max_order_krw = float(max_order_krw)
        self.cooldown_minutes = float(cooldown_minutes)
        self.positions: dict[str, dict[str, Any]] = {}
        self.live_state: dict[str, Any] = {"realized_pnl_krw": 0.0, "traded_today": set()}
        self.trade_lock_until: dict[str, datetime] = {}
        self.last_sell_fill_price: dict[str, float] = {}
        self.last_sell_confirm: dict[str, Any] = {}
        self.buy_flow_waits: dict[str, Any] = {}
        self.startup_position_codes: set[str] = set()

    def sells_bot_quantity_only(self) -> bool:
        return False

    def bot_quantity(self, code: str) -> int:
        pos = self.positions.get(str(code).zfill(6))
        return int(pos.get("quantity", 0) or 0) if pos else 0

    def get_open_positions(self) -> dict[str, dict[str, Any]]:
        return self.positions

    def get_pending_order(self, _code: str):
        return None

    def has_buy_exposure(self, code: str) -> bool:
        norm = str(code).zfill(6)
        pos = self.positions.get(norm)
        return pos is not None and int(pos.get("quantity", 0) or 0) > 0

    def _in_cooldown(self, code: str, now: datetime) -> bool:
        until = self.trade_lock_until.get(str(code).zfill(6))
        return until is not None and now < until

    def _mark_trade_lock(self, code: str, now: datetime) -> None:
        if self.cooldown_minutes > 0:
            from datetime import timedelta

            self.trade_lock_until[str(code).zfill(6)] = now + timedelta(minutes=self.cooldown_minutes)

    def _record_position_meta(self, _code: str, _pos: dict) -> None:
        return None

    def persist_live_state(self, **_kwargs) -> None:
        return None

    def get_affordable_buy_qty(self, _code: str, price: float, _now: datetime, _nxt_tradeable: bool) -> int:
        fill_px = marketable_buy_fill(price)
        if fill_px <= 0 or self.max_order_krw <= 0:
            return 0
        return int(self.max_order_krw // fill_px)

    def place_sell_order(
        self,
        code: str,
        qty: int,
        now: datetime,
        reason: str,
        nxt_tradeable: bool,
        price: float | None = None,
        code_name: str = "",
        market_order: bool = False,
    ) -> bool:
        del market_order
        return self._runner._sell_position(code, qty, now, reason, price=price, code_name=code_name, nxt_tradeable=nxt_tradeable)


class RulePaperRunner:
    """Real-time virtual trading engine for Normal/Extended rule strategies."""

    def __init__(
        self,
        out_dir: Path,
        date_str: str,
        variant: str,
        log: Callable[[str], None],
        config: Any,
        max_order_krw: float = 500_000.0,
        cooldown_minutes: float = 0.0,
        day_close: bool = True,
        close_only: bool = False,
        targets: frozenset[str] | None = None,
        nxt: bool = False,
        max_positions: int = 0,
        max_entries: int = 0,
        daily_loss_krw: float = 0.0,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.date_str = str(date_str)
        self.variant = "extended" if str(variant).strip().lower() == "extended" else "normal"
        self.log = log
        self.config = config
        self.day_close = bool(day_close)
        self.close_only = bool(close_only)
        self.targets = frozenset(targets) if targets else frozenset()
        self.max_positions = max(0, int(max_positions or 0))
        self.max_entries = max(0, int(max_entries or 0))
        self.daily_loss_krw = max(0.0, float(daily_loss_krw or 0.0))
        self._adaptive_tracker = None
        self._adaptive_disabled = False
        # [2026-12-13] (Codex re-review) symbols another rule paper book of the day still holds: no new paper buy of them here
        # (prices / cross state / stage still go on). A callable (RulePaperGroup: the other runners' positions) or None
        self.other_book_codes: Callable[[], set[str]] | None = None
        # [2026-12-13] (Codex re-review) the ledger exists but could not be read: its open positions are not in self.positions
        # (make_runner keeps the codes it scanned there from being bought again)
        self.restore_failed = False
        # [2026-12-13] (Codex 4th re-review) a book of the day could not be read at all (scan and restore): "" = buy as usual, else
        # no new paper buy until a retry reads it (make_runner; retried at most once a minute)
        self.entry_hold: Callable[[], str] | None = None
        self.nxt = bool(nxt)
        self.nxt_close = bool(nxt)
        self.entry_sessions: set[str] = {"regular"}
        self.tick_feed = None
        self.nxt_feed = None
        self.quote_source: Callable[[str], float | None] | None = None

        self.out_path = self.out_dir / f"{FILE_PREFIX}_{self.variant}_paper_{self.date_str}.jsonl"
        self.status_path = self.out_dir / f"{FILE_PREFIX}_{self.variant}_paper_status_{self.date_str}.json"

        self.api = _RulePaperApi(self, max_order_krw=max_order_krw, cooldown_minutes=cooldown_minutes)
        self.positions = self.api.positions  # alias matching r022/r029 interface (_paper_holds)
        self.risk = RiskState()
        self.hard_stop_today_codes: set[str] = set()
        self.traded_today: set[str] = set()
        self.api.live_state["traded_today"] = self.traded_today

        self.buy_state = BuyState(
            buy_confirm_state={},
            buy_trigger_age_state={},
            signal_buy_bar={},
            hard_stop_today_codes=self.hard_stop_today_codes,
            gap_blocked_codes=set(),
            traded_today=self.traded_today,
            tick_nofile_logged=set(),
        )
        self.sell_state = SellState(
            recent_price_samples={},
            trailing_sell_confirm_state={},
            post_buy_bb_drop_state={},
            breakeven_fail_state={},
            no_trend_exit_state={},
            atr_stop_confirm_state={},
            hard_stop_confirm_state={},
            signal_sell_bar={},
            hard_stop_today_codes=self.hard_stop_today_codes,
            basic_peak_protect_state={},
        )
        self.cross_state: dict[str, dict[str, object]] = {}
        self.sym_state: dict[str, dict[str, Any]] = {}
        self._last_seen: dict[str, tuple[float, datetime, bool]] = {}
        self._last_status_at = 0.0
        # (Codex 9th re-review) the skipped status write, logged once per streak; (11th re-review) the phase last warned about
        # ('pending' = the restore still pending, 'restored'), so the turn to a restored book with the write still failing is said too
        self._status_skip_warned = ""
        self._entries_count = 0
        self._exits_count = 0
        self._quote_next: dict[str, datetime] = {}

        self._restore()

    def _safe_log(self, msg: str) -> None:
        try:
            self.log(msg)
        except Exception:
            pass

    def _emit(self, rec: dict[str, Any]) -> bool:
        line = json.dumps(rec, ensure_ascii=False)
        try:
            need_nl = False
            if self.out_path.is_file() and self.out_path.stat().st_size > 0:
                with self.out_path.open("rb") as rb:
                    rb.seek(-1, os.SEEK_END)
                    need_nl = rb.read(1) != b"\n"
            with self.out_path.open("a", encoding="utf-8") as fh:
                if need_nl:
                    fh.write("\n")
                fh.write(line + "\n")
                fh.flush()
            return True
        except OSError as exc:
            self._safe_log(f"{TAG} write failed ({self.out_path}): {type(exc).__name__}: {exc}")
            return False

    _num = staticmethod(_finite)     # [2026-12-13] (Codex 6th re-review)

    def _restore(self) -> None:
        """Today's ledger (+ the status file's per-position state) back into this runner.
        [2026-12-13] (Codex 6th re-review) the whole state is built first and applied in one step: an error on the way (a bad
        value, an unreadable ledger) leaves the runner as it was (restore_failed, retried by make_runner), and a retry replaces -
        never adds to - what an earlier read gave. Prices / quantities / P&L that are not finite numbers are skipped"""
        try:
            st = self._read_restore()
        except Exception as exc:
            self._safe_log(f"{TAG} restore failed ({self.variant}): {type(exc).__name__}: {exc}")
            st = None
        if st is None:
            self.restore_failed = True
            return
        self._apply_restore(st)

    def _read_restore(self) -> dict[str, Any] | None:
        """the state of the ledger + status file, nothing applied; None = the ledger exists but could not be read"""
        num = self._num
        positions: dict[str, dict[str, Any]] = {}
        traded: set[str] = set()
        hard_stop: set[str] = set()
        last_sell: dict[str, float] = {}
        locks: dict[str, datetime] = {}
        realized = 0.0
        entries = exits = restored = 0
        if self.out_path.is_file():
            try:
                lines = self.out_path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError as exc:
                self._safe_log(f"{TAG} restore read failed: {type(exc).__name__}: {exc}")
                return None
            for line in lines:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                fill = _ledger_fill(rec)          # the same lines as open_codes_in (a bad price / quantity: skipped)
                if fill is None:
                    continue
                code, action, price, qty = fill
                try:
                    ts_dt = datetime.fromisoformat(str(rec.get("ts") or ""))
                except ValueError:
                    ts_dt = datetime.now()
                if action == "BUY":
                    cur = positions.get(code)
                    if cur is None:
                        positions[code] = {
                            "name": str(rec.get("name") or code),
                            "buy_price": price,
                            "quantity": qty,
                            "entry_quantity": qty,
                            "buy_time": ts_dt,
                            "highest_price": price,
                            "current_price": price,
                            "session": str(rec.get("session") or "regular"),
                            "nxt_tradeable": bool(rec.get("nxt", False)),
                        }
                    else:
                        old_q = int(cur.get("quantity", 0) or 0)
                        new_q = old_q + qty
                        cur["buy_price"] = (float(cur["buy_price"]) * old_q + price * qty) / new_q
                        cur["quantity"] = new_q
                        cur["entry_quantity"] = int(cur.get("entry_quantity", 0) or 0) + qty
                    traded.add(code)
                    entries += 1
                    restored += 1
                elif action == "SELL":
                    pos = positions.get(code)
                    if pos is not None:
                        rem = int(pos.get("quantity", 0) or 0) - qty
                        if rem <= 0:
                            positions.pop(code, None)
                            traded.discard(code)
                        else:
                            pos["quantity"] = rem
                    realized += num(rec.get("pnl_krw") or 0.0) or 0.0
                    last_sell[code] = price
                    reason = str(rec.get("reason") or "")
                    if "HARD_STOP" in reason or "NET_STOP" in reason or "ADAPTIVE_STOP" in reason:
                        hard_stop.add(code)
                    exits += 1
        if self.status_path.is_file():
            try:
                snap = json.loads(self.status_path.read_text(encoding="utf-8", errors="replace"))
            except OSError as exc:
                # [2026-12-13] (Codex 7th re-review) the status file is there but not readable now: not "no state" - the restore
                # fails (retried), so its highest prices / exit states are not dropped and then overwritten by write_status
                self._safe_log(f"{TAG} restore status read failed: {type(exc).__name__}: {exc}")
                return None
            except ValueError:
                snap = None                     # broken JSON: no state to keep (a retry would not read it better)
            if isinstance(snap, dict):
                pos_meta = snap.get("positions_state")
                if isinstance(pos_meta, dict):
                    for code, meta in pos_meta.items():
                        norm = str(code).zfill(6)
                        pos = positions.get(norm)
                        if pos is None or not isinstance(meta, dict):
                            continue
                        hp = num(meta.get("highest_price")) if isinstance(meta.get("highest_price"), (int, float)) else None
                        if hp is not None:
                            pos["highest_price"] = max(float(pos.get("highest_price", 0.0) or 0.0), hp)
                        eq = meta.get("entry_quantity")
                        if isinstance(eq, int) and not isinstance(eq, bool) and 0 < eq <= 10**12:
                            pos["entry_quantity"] = max(int(pos.get("entry_quantity", 0) or 0), eq)
                        for k, v in meta.items():
                            if k in ("name", "buy_price", "quantity", "buy_time", "highest_price", "entry_quantity"):
                                continue
                            if isinstance(v, (int, float)) and not isinstance(v, bool) and num(v) is None:
                                continue                # not a finite number (inf, a huge int)
                            if isinstance(v, (int, float, bool, str)):
                                pos[k] = v
                raw_locks = snap.get("trade_lock_until")
                if isinstance(raw_locks, dict):
                    for code, raw_until in raw_locks.items():
                        norm = str(code).zfill(6)
                        if not norm.isdigit():
                            continue
                        try:
                            locks[norm] = datetime.fromisoformat(str(raw_until))
                        except ValueError:
                            continue
        return {"positions": positions, "traded": traded, "hard_stop": hard_stop, "last_sell": last_sell, "locks": locks,
                "realized": realized, "entries": entries, "exits": exits, "restored": restored}

    def _apply_restore(self, st: dict[str, Any]) -> None:
        """apply a _read_restore state. The ledger is the book: its holdings / counts / P&L replace what this runner had; a holding
        only in memory (its ledger line could not be written) is kept, a kept holding's higher in-memory highest price too.
        The shared sets / dicts are changed in place (BuyState / SellState / the api hold them)"""
        new_pos: dict[str, dict[str, Any]] = st["positions"]
        for code, pos in self.positions.items():
            cur = new_pos.get(code)
            if cur is None:
                new_pos[code] = pos
                continue
            hp = self._num(pos.get("highest_price"))
            if hp is not None and hp > float(cur.get("highest_price", 0.0) or 0.0):
                cur["highest_price"] = hp
        self.positions.clear()
        self.positions.update(new_pos)
        self.traded_today.update(st["traded"])
        self.hard_stop_today_codes.update(st["hard_stop"])
        self.api.last_sell_fill_price.update(st["last_sell"])
        self.api.trade_lock_until.update(st["locks"])
        self.api.live_state["realized_pnl_krw"] = float(st["realized"])
        self._entries_count = int(st["entries"])
        self._exits_count = int(st["exits"])
        self.restore_failed = False         # (Antigravity 7th re-review) the read succeeded: said here, not by the caller
        if st["restored"] or self.positions:
            self._safe_log(
                f"{TAG} restored ({self.variant}) | entries={self._entries_count} exits={self._exits_count} "
                f"open={len(self.positions)}"
            )

    def _stage(self, code: str, name: str, price: float | None, stage: str, now: datetime) -> None:
        self.sym_state[code] = {
            "code": code,
            "name": name,
            "price": float(price) if price is not None else None,
            "stage": stage,
            "position": code in self.positions,
            "at": now.isoformat(timespec="seconds"),
        }

    def _open_position(self, buy_ctx: BuyContext, name: str) -> bool:
        code = buy_ctx.norm_code
        qty = int(buy_ctx.qty or 0)
        fill_px = marketable_buy_fill(buy_ctx.price)
        if fill_px <= 0:
            self.traded_today.discard(code)
            return False
        if qty <= 0 or self.api.max_order_krw <= 0:
            qty = self.api.get_affordable_buy_qty(code, buy_ctx.price, buy_ctx.current_dt, buy_ctx.nxt_tradeable)
        else:
            # Cap qty by fill_px using the same budget rule
            qty = min(qty, int(self.api.max_order_krw // fill_px))
        if qty <= 0:
            self.traded_today.discard(code)
            self.buy_state.signal_buy_bar.pop(code, None)
            return False
        if self.max_positions > 0 and len(self.positions) >= self.max_positions:
            self.traded_today.discard(code)
            self.buy_state.signal_buy_bar.pop(code, None)
            return False
        session = _norm_session(buy_ctx.session or buy_ctx.services.classify_buy_session(buy_ctx.current_dt))
        rec = {
            "date": self.date_str,
            "code": code,
            "name": name,
            "action": "BUY",
            "ts": buy_ctx.current_dt.isoformat(timespec="seconds"),
            "price": round(fill_px, 4) if fill_px % 1 else int(fill_px),
            "qty": qty,
            "reason": buy_ctx.buy_reason or "RULE_SIGNAL",
            "variant": self.variant,
            "source": "live_paper",
            "session": session,
            "nxt": bool(buy_ctx.nxt_tradeable),
        }
        if not self._emit(rec):
            self.traded_today.discard(code)
            self.buy_state.signal_buy_bar.pop(code, None)
            return False
        self.positions[code] = {
            "name": name,
            "buy_price": float(fill_px),
            "quantity": qty,
            "entry_quantity": qty,
            "buy_time": buy_ctx.current_dt,
            "highest_price": float(fill_px),
            "current_price": float(fill_px),
            "session": session,
            "nxt_tradeable": bool(buy_ctx.nxt_tradeable),
        }
        self.traded_today.add(code)
        self.buy_state.buy_confirm_state.pop(code, None)
        self.buy_state.buy_trigger_age_state.pop(code, None)
        self._entries_count += 1
        self._stage(code, name, fill_px, "bought", buy_ctx.current_dt)
        self.write_status(buy_ctx.current_dt, force=True)
        self._safe_log(
            f"{TAG} {code}_{name} ({self.variant}) | PAPER BUY qty={qty} price={fill_px:,.0f} "
            f"session={session} | {buy_ctx.buy_reason}"
        )
        return True

    def _sell_position(
        self,
        code: str,
        qty: int,
        now: datetime,
        reason: str,
        price: float | None = None,
        code_name: str = "",
        nxt_tradeable: bool = False,
        exact_price: bool = False,
    ) -> bool:
        norm = str(code).zfill(6)
        pos = self.positions.get(norm)
        if pos is None:
            return False
        held_qty = int(pos.get("quantity", 0) or 0)
        sell_qty = min(max(0, int(qty or 0)), held_qty)
        if sell_qty <= 0:
            return False
        raw_px = float(price if price is not None and price > 0 else pos.get("current_price") or pos["buy_price"])
        fill_px = raw_px if exact_price else marketable_sell_fill(raw_px)
        if fill_px <= 0:
            return False
        entry_px = float(pos["buy_price"])
        gross_krw = round((fill_px - entry_px) * sell_qty, 2)
        gross_pct = round(((fill_px / entry_px) - 1.0) * 100.0, 4) if entry_px > 0 else 0.0
        buy_time = pos.get("buy_time")
        buy_ts = buy_time.isoformat(timespec="seconds") if isinstance(buy_time, datetime) else ""
        name = code_name or str(pos.get("name") or norm)
        session = str(pos.get("session") or "regular")
        rec = {
            "date": self.date_str,
            "code": norm,
            "name": name,
            "action": "SELL",
            "ts": now.isoformat(timespec="seconds"),
            "price": round(fill_px, 4) if fill_px % 1 else int(fill_px),
            "qty": sell_qty,
            "buy_price": round(entry_px, 4) if entry_px % 1 else int(entry_px),
            "buy_ts": buy_ts,
            "pnl_krw": int(round(gross_krw)),
            "pnl_pct": gross_pct,
            "gross": True,
            "reason": str(reason or "RULE_PAPER_EXIT"),
            "variant": self.variant,
            "source": "live_paper",
            "session": session,
            "nxt": bool(pos.get("nxt_tradeable", nxt_tradeable)),
        }
        if not self._emit(rec):
            return False
        rem = held_qty - sell_qty
        self.api.last_sell_fill_price[norm] = float(fill_px)
        self.api.live_state["realized_pnl_krw"] = float(self.api.live_state.get("realized_pnl_krw", 0.0)) + gross_krw
        self._exits_count += 1
        if rem <= 0:
            self.positions.pop(norm, None)
            self.traded_today.discard(norm)
            if self._adaptive_tracker is not None:
                self._adaptive_tracker.forget(norm, buy_time if isinstance(buy_time, datetime) else None, now)
            self.buy_state.signal_buy_bar.pop(norm, None)
            self.api._mark_trade_lock(norm, now)
            self.sell_state.recent_price_samples.pop(norm, None)
            self.sell_state.post_buy_bb_drop_state.pop(norm, None)
            self.sell_state.breakeven_fail_state.pop(norm, None)
            self.sell_state.no_trend_exit_state.pop(norm, None)
            self.sell_state.atr_stop_confirm_state.pop(norm, None)
            self.sell_state.hard_stop_confirm_state.pop(norm, None)
            self.sell_state.trailing_sell_confirm_state.pop(norm, None)
            self.sell_state.basic_peak_protect_state.pop(norm, None)
            self._stage(norm, name, fill_px, "sold", now)
        else:
            pos["quantity"] = rem
            self._stage(norm, name, fill_px, "held", now)
        self.write_status(now, force=True)
        self._safe_log(
            f"{TAG} {norm}_{name} ({self.variant}) | PAPER SELL qty={sell_qty} price={fill_px:,.0f} "
            f"pnl={gross_krw:+,.0f}원 ({gross_pct:+.2f}%) | {reason}"
        )
        return True

    def _paper_buy_services(self, buy_services):
        return replace(
            buy_services,
            log=lambda _msg: None,
            record_gate_decision=None,
            fetch_orderbook_totals=lambda _code, _mkt: (None, None),
            fetch_bid_ask=None,
            fetch_prev_close=lambda _code, _dt, _nxt: None,
            fetch_day_ref_prices=lambda _code, _dt, _nxt: (None, None),
            tick_trigger=None,
            account_sync_age=None,
        )

    def _paper_sell_services(self, sell_services):
        return replace(sell_services, log=lambda _msg: None, record_gate_decision=None, exit_live=None,
                       trailing_scope=f"paper-{self.variant}")

    def _can_sell_now(self, now: datetime, session_checker) -> bool:
        if session_checker is None:
            return True
        try:
            if session_checker("rule", now):
                return True
        except Exception:
            pass
        # Allow if now is inside regular session when regular trading is in entry_sessions (or always for open regular holdings)
        return "regular" in self.entry_sessions and dt_time(9, 0) <= now.time() <= dt_time(15, 30)

    def on_symbol(
        self,
        code: str,
        name: str,
        now: datetime,
        frame: pd.DataFrame,
        buy_frame: pd.DataFrame,
        cur: pd.Series,
        bar_time: Any,
        price: float,
        price_source: str,
        nxt_tradeable: bool,
        buy_services,
        sell_services,
        allow_sell_now: bool = True,
    ) -> None:
        """Run one virtual rule evaluation cycle (sell if held, else buy if flat)."""
        norm = str(code).zfill(6)
        if price is None or not (math.isfinite(float(price)) and float(price) > 0):
            return
        px = float(price)
        self._last_seen[norm] = (px, now, bool(nxt_tradeable))
        buy_cur = buy_frame.iloc[-1] if buy_frame is not None and not buy_frame.empty else cur
        cross_info = update_live_price_cross_state(
            self.cross_state,
            norm,
            now,
            px,
            _num(buy_cur, "BB_MIDDLE"),
            self.config,
        )
        symbol_label = f"{norm}_{name}"
        pos = self.positions.get(norm)
        if pos is not None and int(pos.get("quantity", 0) or 0) > 0:
            self.buy_state.buy_confirm_state.pop(norm, None)
            self.buy_state.buy_trigger_age_state.pop(norm, None)
            if not allow_sell_now:
                self._stage(norm, name, px, "held_session_off", now)
                return
            sell_ctx = SellContext(
                code=norm,
                name=name,
                symbol_label=symbol_label,
                current_dt=now,
                nxt_tradeable=bool(nxt_tradeable),
                pos=pos,
                price=px,
                price_source=price_source,
                frame=frame,
                cur=cur,
                bar_time=bar_time,
                cross_info=cross_info,
                date_str=self.date_str,
                api=self.api,
                state=self.sell_state,
                risk=self.risk,
                services=self._paper_sell_services(sell_services),
            )
            self._evaluate_paper_sell(sell_ctx, px, price_source, now, bool(nxt_tradeable))
            if norm in self.positions:
                self._stage(norm, name, px, "held", now)
            return

        if self.close_only:
            return
        if self._paper_limit_hit(now):
            self._stage(norm, name, px, "limit", now)
            return
        # (Codex 5th re-review) the hold first: a retry that reads the other book now restores its holdings before the check below
        if self.entry_hold is not None:
            try:
                hold = self.entry_hold()
            except Exception:
                hold = "error"
            if hold:
                self._stage(norm, name, px, "entry_hold", now)        # a book of the day is not read yet: its holdings are unknown
                return
        if self.other_book_codes is not None:
            try:
                held_elsewhere = norm in self.other_book_codes()
            except Exception:
                held_elsewhere = False
            if held_elsewhere:
                self._stage(norm, name, px, "held_other_book", now)   # one paper exposure per symbol
                return
        if self.targets and norm not in self.targets:
            self._stage(norm, name, px, "not_target", now)
            return
        sess = _norm_session(buy_services.classify_buy_session(now))
        if self.entry_sessions and sess not in self.entry_sessions:
            self._stage(norm, name, px, "outside_session", now)
            return
        self.sell_state.trailing_sell_confirm_state.pop(norm, None)
        buy_ctx = BuyContext(
            code=norm,
            symbol_label=symbol_label,
            current_dt=now,
            nxt_tradeable=bool(nxt_tradeable),
            price=px,
            price_source=price_source,
            bar_time=bar_time,
            buy_frame=buy_frame,
            cross_info=cross_info,
            config=self.config,
            api=self.api,
            state=self.buy_state,
            risk=self.risk,
            services=self._paper_buy_services(buy_services),
        )
        dec = check_buy_conditions(buy_ctx)
        if dec.approved:
            self._open_position(buy_ctx, name)
        else:
            stage = dec.failed.func_name if dec.failed is not None else "rejected"
            self._stage(norm, name, px, stage, now)

    def on_symbol_no_frame(
        self,
        code: str,
        name: str,
        now: datetime,
        price: float,
        price_source: str,
        nxt_tradeable: bool,
        sell_services,
        allow_sell_now: bool = True,
    ) -> None:
        """Evaluate frame-free stops for a virtual position when 3-minute bars are missing."""
        norm = str(code).zfill(6)
        pos = self.positions.get(norm)
        if pos is None or int(pos.get("quantity", 0) or 0) <= 0 or not allow_sell_now:
            return
        if price is None or not (math.isfinite(float(price)) and float(price) > 0):
            return
        px = float(price)
        self._last_seen[norm] = (px, now, bool(nxt_tradeable))
        entry_px = float(pos["buy_price"])
        highest = max(float(pos.get("highest_price", 0.0) or 0.0), px)
        sell_ctx = SellContext(
            code=norm,
            name=name,
            symbol_label=f"{norm}_{name}",
            current_dt=now,
            nxt_tradeable=bool(nxt_tradeable),
            pos=pos,
            price=px,
            price_source=price_source,
            frame=None,
            cur=None,
            bar_time=None,
            cross_info={},
            date_str=self.date_str,
            api=self.api,
            state=self.sell_state,
            risk=self.risk,
            services=self._paper_sell_services(sell_services),
            highest_price=highest,
            peak_pnl_pct=(highest / entry_px - 1.0) if entry_px > 0 else 0.0,
            profit_giveback=((highest / entry_px - 1.0) - (px / entry_px - 1.0)) if entry_px > 0 else 0.0,
        )
        conds = tuple(c for c in _paper_sell_conditions() if c.func_name in FRAME_FREE_SELL_FUNCS)
        self._evaluate_paper_sell(sell_ctx, px, price_source, now, bool(nxt_tradeable), fallback_conds=conds)

    def _paper_limit_hit(self, now: datetime) -> bool:
        del now
        if self.max_positions > 0 and len(self.positions) >= self.max_positions:
            return True
        if self.max_entries > 0 and self._entries_count >= self.max_entries:
            return True
        if self.daily_loss_krw > 0:
            realized = float(self.api.live_state.get("realized_pnl_krw", 0.0) or 0.0)
            if realized <= -float(self.daily_loss_krw):
                return True
        return False

    def _get_adaptive_tracker(self):
        if self._adaptive_disabled or exit_engine_mode() != "live" or auto_sell_mode() != "all":
            return None
        if self._adaptive_tracker is not None:
            return self._adaptive_tracker
        try:
            from r024_adaptive_exit import adaptive_exit_config_for
            from r037_paper_adaptive_exit import PaperAdaptiveExitTracker

            cfg_ex = adaptive_exit_config_for("rule")
            tick_dir = Path(getattr(r001, "TICK_DATA_DIR", self.out_dir.parent / "ticks"))
            data_dir = Path(getattr(r001, "RUNTIME_DATA_DIR", self.out_dir.parent))
            self._adaptive_tracker = PaperAdaptiveExitTracker(
                "rule",
                tick_dir=tick_dir,
                data_dir=data_dir,
                out_dir=self.out_dir,
                date_str=self.date_str,
                cfg=cfg_ex,
                log=self._safe_log,
                checkpoint_name=f"rule_{self.variant}_adaptive_{self.date_str}.json",
                force_off=lambda c: (not self.day_close) or (bool(self.nxt_close) and bool((self.positions.get(c) or {}).get("nxt_tradeable", False))),
            )
        except Exception as exc:
            self._adaptive_disabled = True
            self._safe_log(f"{TAG} adaptive tracker init skipped ({self.variant}): {type(exc).__name__}: {exc}")
            return None
        return self._adaptive_tracker

    def _evaluate_paper_sell(
        self,
        sell_ctx: SellContext,
        px: float,
        price_source: str,
        now: datetime,
        nxt_tradeable: bool,
        fallback_conds=None,
    ) -> None:
        if auto_sell_mode() != "all" or exit_engine_mode() != "live":
            evaluate_sell_conditions(sell_ctx, conditions=fallback_conds or _paper_sell_conditions())
            return
        # Check extra bounds (RULE_EXIT_*) before adaptive engine
        common_conds = tuple(c for c in _with_common_exit(()) if c.func_name in ("_001_stale_live_price_guard", "_c03_common_exit_bounds"))
        dec = evaluate_sell_conditions(sell_ctx, conditions=common_conds)
        if dec.stopped_by is not None:
            return
        tracker = self._get_adaptive_tracker()
        regular = sell_ctx.services.is_regular_session(now) if sell_ctx.services.is_regular_session else True
        stale = sell_ctx.services.is_stale_live_price_source(price_source)
        if tracker is None or not regular:
            evaluate_sell_conditions(sell_ctx, conditions=fallback_conds or _paper_sell_conditions())
            return
        pos = sell_ctx.pos
        held_qty = int(pos.get("quantity", 0) or 0)
        entry_px = float(pos.get("buy_price", 0.0) or 0.0)
        entry_ts = pos.get("buy_time") if isinstance(pos.get("buy_time"), datetime) else now
        entry_init = int(pos.get("entry_quantity", held_qty) or held_qty)
        act = tracker.evaluate(
            sell_ctx.code,
            entry_px,
            entry_ts,
            held_qty,
            now,
            None if stale else px,
            venue="NXT" if (not regular and nxt_tradeable) else "KRX",
            sold_qty=max(0, entry_init - held_qty),
            peak_price=float(pos.get("highest_price") or entry_px),
        )
        if act is not None:
            if self._sell_position(sell_ctx.code, act.qty, now, act.reason, price=act.price, code_name=sell_ctx.name, nxt_tradeable=nxt_tradeable):
                tracker.mark_filled(act.key, act.qty, now)
                return
        # Outside frame-free conditions fallback is net stop if stale or error; adaptive handles regular session.

    def _feed_price(self, code: str, now: datetime, nxt_tradeable: bool) -> float | None:
        is_nxt_now = now.time() < dt_time(9, 0) or now.time() >= dt_time(15, 30)
        feed = self.nxt_feed if (is_nxt_now and nxt_tradeable) else self.tick_feed
        if feed is not None:
            last_print = getattr(feed, "last_print", None)
            if callable(last_print):
                try:
                    lp = last_print(code)
                    if lp and float(lp[0]) > 0:
                        lp_ts = lp[1] if len(lp) > 1 else None
                        if isinstance(lp_ts, datetime) and 0.0 <= (now - lp_ts).total_seconds() <= PRICE_FRESH_S:
                            return float(lp[0])
                except Exception:
                    pass
        last = self._last_seen.get(code)
        if last and (now - last[1]).total_seconds() <= PRICE_FRESH_S and last[0] > 0:
            return float(last[0])
        return None

    def poll_orphans(self, now: datetime, seen_at: datetime, sell_services, allow_sell_now: bool = True) -> None:
        """Evaluate frame-free stops for open virtual positions skipped during this turn."""
        if not allow_sell_now:
            return
        for code in list(self.positions):
            st = self.sym_state.get(code)
            at_str = st.get("at") if isinstance(st, dict) else None
            try:
                if at_str and datetime.fromisoformat(at_str) >= seen_at:
                    continue
            except ValueError:
                pass
            pos = self.positions.get(code)
            if pos is None:
                continue
            nxt = bool(pos.get("nxt_tradeable", False))
            px = self._feed_price(code, now, nxt)
            if px is None:
                continue
            self.on_symbol_no_frame(
                code,
                str(pos.get("name") or code),
                now,
                px,
                "tick_orphan",
                nxt,
                sell_services,
                allow_sell_now=allow_sell_now,
            )

    def _quote_price(self, code: str, now: datetime) -> float | None:
        src = self.quote_source
        if not callable(src):
            return None
        nxt_try = self._quote_next.get(code)
        if nxt_try is not None and now < nxt_try:
            return None
        try:
            px = src(code)
            if px is not None and float(px) > 0:
                self._quote_next.pop(code, None)
                return float(px)
        except Exception:
            pass
        from datetime import timedelta

        self._quote_next[code] = now + timedelta(seconds=60.0)
        return None

    def session_close(self, now: datetime, final: bool = False) -> int:
        """Close open virtual positions at session close (15:20 regular / 19:59:50 NXT)."""
        if not self.day_close:
            return 0
        closed = 0
        t = now.time()
        for code in list(self.positions):
            pos = self.positions.get(code)
            if pos is None:
                continue
            nxt_hold = bool(pos.get("nxt_tradeable", False)) and self.nxt_close
            due_time = NXT_CLOSE if nxt_hold else REGULAR_CLOSE
            if not final and t < due_time:
                continue
            reason = "RULE_PAPER_CLOSE_NXT" if nxt_hold else "RULE_PAPER_CLOSE_REGULAR"
            if final and t < due_time:
                reason = "RULE_PAPER_CLOSE_FINAL"
            px = self._feed_price(code, now, nxt_hold)
            if px is None and not nxt_hold:
                px = self._quote_price(code, now)
            if px is None:
                last = self._last_seen.get(code)
                px = float(last[0]) if last and last[0] > 0 else float(pos.get("current_price") or pos["buy_price"])
            qty = int(pos.get("quantity", 0) or 0)
            if self._sell_position(code, qty, now, reason, price=px, code_name=str(pos.get("name") or code), nxt_tradeable=nxt_hold):
                closed += 1
        return closed

    def write_status(self, now: datetime, force: bool = False) -> None:
        import time as _time

        mono = _time.monotonic()
        if not force and mono - self._last_status_at < STATUS_EVERY_S:
            return
        self._last_status_at = mono
        if self.restore_failed:
            # [2026-12-13] (Codex 6th re-review) the ledger is not read yet: an empty positions_state would overwrite the status
            # file's highest prices / exit states that the retry restores. (7th re-review) the last good file is kept as it is
            # (positions_state, counts, locks) and only the time / stages are written with restore_pending - the app says the book
            # is being read again, not "the bot stopped"; an old file that cannot be read now: nothing is written
            try:
                old = json.loads(self.status_path.read_text(encoding="utf-8", errors="replace")) if self.status_path.is_file() else {}
            except OSError as exc:
                # (Codex 9th re-review) said once in the log: the app shows the last status as stale, not "being read again"
                self._status_skip(exc)
                return
            except ValueError:
                old = {}
            pending = {**(old if isinstance(old, dict) else {}), "asof": now.isoformat(timespec="seconds"), "date": self.date_str,
                       "variant": self.variant, "close_only": self.close_only, "symbols": list(self.sym_state.values()),
                       "restore_pending": True}
            tmp = self.status_path.with_suffix(".tmp")
            try:
                tmp.write_text(json.dumps(pending, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, self.status_path)
                self._status_skip_warned = ""
            except OSError as exc:
                self._status_skip(exc)
            return
        positions_state: dict[str, dict[str, Any]] = {}
        for code, pos in self.positions.items():
            if not isinstance(pos, dict):
                continue
            meta: dict[str, Any] = {}
            for k, v in pos.items():
                if k in ("name", "buy_price", "quantity", "buy_time"):
                    continue
                if isinstance(v, (int, float, bool, str)) and v is not None:
                    if isinstance(v, float) and not math.isfinite(v):
                        continue
                    meta[k] = v
            if meta:
                positions_state[str(code).zfill(6)] = meta
        trade_lock_until = {
            str(code).zfill(6): dt.isoformat(timespec="seconds")
            for code, dt in self.api.trade_lock_until.items()
            if isinstance(dt, datetime)
        }
        payload = {
            "asof": now.isoformat(timespec="seconds"),
            "date": self.date_str,
            "variant": self.variant,
            "close_only": self.close_only,
            "open": len(self.positions),
            "entries": self._entries_count,
            "exits": self._exits_count,
            "realized_pnl_krw": round(float(self.api.live_state.get("realized_pnl_krw", 0.0)), 2),
            "symbols": list(self.sym_state.values()),
            "positions_state": positions_state,
            "trade_lock_until": trade_lock_until,
            "restore_pending": False,
        }
        tmp = self.status_path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.status_path)
            self._status_skip_warned = ""
        except OSError as exc:
            # (Codex / Antigravity 10th re-review) a failed write after the restore is logged too (once per streak): the app's
            # stale status says "로그 확인"
            self._status_skip(exc, restored=True)

    def _status_skip(self, exc: BaseException, restored: bool = False) -> None:
        """[2026-12-13] (Codex 9th re-review) the status file cannot be read / written: the app cannot show "being read again"
        (it shows the last status as stale) - said once in the log until a write succeeds. (10th re-review) also a write of a
        restored book, the log says which (the restore still pending or not). (11th re-review) once per phase of the streak:
        warned while pending, then restored with the write still failing = one more line"""
        phase = "restored" if restored else "pending"
        if self._status_skip_warned == phase:
            return
        self._status_skip_warned = phase
        if restored:
            self._safe_log(f"{TAG} {self.variant} 상태 파일을 쓰지 못함 - 앱에는 마지막 상태가 '오래됨'으로 보임 (장부는 복원됨, 매매는 계속): "
                           f"{type(exc).__name__}: {exc}")
            return
        self._safe_log(f"{TAG} {self.variant} 상태 파일을 읽거나 쓰지 못해 상태 기록을 건너뜀 - 앱에는 마지막 상태가 '오래됨'으로 보임, "
                       f"장부 복원은 1분마다 다시 시도: {type(exc).__name__}: {exc}")


def _strategy_config_from_cfg(cfg) -> Any:
    """Build r002.StrategyConfig from config module/object when caller does not supply SHARED_STRATEGY_CONFIG."""
    import r002_strategy_core_shared as r002

    g = lambda name, default: getattr(cfg, name, default)  # noqa: E731
    return r002.StrategyConfig(
        live_price_bb_buffer_pct=float(g("LIVE_PRICE_BB_BUFFER_PCT", 0.0)),
        live_price_cross_confirm_polls=int(g("LIVE_PRICE_CROSS_CONFIRM_POLLS", 2)),
        live_price_cross_confirm_seconds=float(g("LIVE_PRICE_CROSS_CONFIRM_SECONDS", 10.0)),
        live_price_down_cross_confirm_polls=int(g("LIVE_PRICE_DOWN_CROSS_CONFIRM_POLLS", 2)),
        live_price_down_cross_confirm_seconds=float(g("LIVE_PRICE_DOWN_CROSS_CONFIRM_SECONDS", 10.0)),
        stoch_overbought=float(g("STOCH_OVERBOUGHT", 80.0)),
        stop_loss_percent=float(g("STOP_LOSS_PERCENT", -0.02)),
        take_profit_percent=float(g("STAGED_TP1_PCT", 0.03)),
        enable_box_range_hold_tech_sell=bool(g("ENABLE_BOX_RANGE_HOLD_TECH_SELL", True)),
        box_range_hold_lookback_bars=int(g("BOX_RANGE_HOLD_LOOKBACK_BARS", 10)),
        box_range_hold_max_range_pct=float(g("BOX_RANGE_HOLD_MAX_RANGE_PCT", 0.015)),
        box_range_hold_max_bb_width_pct=float(g("BOX_RANGE_HOLD_MAX_BB_WIDTH_PCT", 0.03)),
        ma5_bb_down_cross_min_pnl=float(g("MA5_BB_DOWN_CROSS_MIN_PNL", 0.005)),
        ma5_bb_down_cross_immediate_pnl=float(g("MA5_BB_DOWN_CROSS_IMMEDIATE_PNL", -0.003)),
        ma5_bb_down_cross_immediate_score=int(g("MA5_BB_DOWN_CROSS_IMMEDIATE_SCORE", 2)),
        aux_sell_min_pnl_score2=float(g("AUX_SELL_MIN_PNL_SCORE2", 0.004)),
        aux_sell_min_pnl_score3=float(g("AUX_SELL_MIN_PNL_SCORE3", 0.001)),
        aux_sell_min_pnl_score4=float(g("AUX_SELL_MIN_PNL_SCORE4", -0.003)),
        bb_buy_score_threshold=int(g("BB_BUY_SCORE_THRESHOLD", 8)),
    )


class RulePaperGroup:
    """[2026-12-13] (Codex review) the day's rule paper books r003 runs together, as one runner: the current variant's runner first,
    then a close-only runner per other variant book that still holds open positions (the variant changed during the day).
    Reads go to the first runner (close_only, nxt, targets ...), attribute writes go to every runner (r003 sets the sessions, the
    targets and the quote source); a symbol reaches the extra runners only while they hold it.
    [2026-12-13] (Codex / Antigravity re-review) each runner's call is isolated (an error is logged, the next book still gets its
    exits / day close), and the first runner does not buy a symbol another book still holds (one paper exposure per symbol).
    [2026-12-13] (Codex 5th re-review) recover: make_runner's retry of a book that could not be read (restores its holdings into its
    runner, or adds a close-only runner for it) - run before every call, so the holdings get their exits without a new entry."""

    recover: Callable[..., Any] | None = None

    def __init__(self, runners: list["RulePaperRunner"], empty: dict[str, Any] | None = None,
                 log: Callable[[str], None] | None = None) -> None:
        object.__setattr__(self, "runners", list(runners))
        object.__setattr__(self, "_shared", {})     # what r003 set on the group (sessions, targets, quote source): for an added runner
        # [2026-12-13] (Codex 7th re-review) the group may start with no runner (the current book could not be built: retried) -
        # what r003 reads then (close_only / nxt / variant) comes from here
        object.__setattr__(self, "_empty", dict(empty or {}))
        object.__setattr__(self, "_log", log)
        # (re-review) the first runner keeps its prices / cross state / stages for these symbols - only its new buy is refused.
        # (5th re-review) the runners of now (recover may add one)
        if self.runners:
            first = self.runners[0]
            first.other_book_codes = lambda: {c for r in self.runners if r is not first for c in r.positions}

    def _safe_log(self, msg: str) -> None:
        if self.runners:
            self.runners[0]._safe_log(msg)
        elif self._log is not None:
            try:
                self._log(msg)
            except Exception:
                pass

    def _recover(self, force: bool = False) -> None:
        if self.recover is None:
            return
        try:
            self.recover(force)
        except Exception as exc:
            self._safe_log(f"{TAG} ledger retry error: {type(exc).__name__}: {exc}")

    def __getattr__(self, name: str):
        if name in ("runners", "_shared", "_empty", "_log"):    # not set yet (copy / pickle): no recursion through __getattr__
            raise AttributeError(name)
        if not self.runners:
            if name in self._shared:
                return self._shared[name]
            if name in self._empty:
                return self._empty[name]
            raise AttributeError(name)
        # (Antigravity 8th re-review) the current book not in a runner yet (built on a retry): close_only / nxt / variant are the
        # current book's (r003 picks the rule targets by close_only) - not the other book's close-only runner in front
        cur = self._empty.get("variant")
        if name in self._empty and cur is not None and not any(getattr(r, "variant", None) == cur for r in self.runners):
            return self._shared.get(name, self._empty[name])
        return getattr(self.runners[0], name)

    def __setattr__(self, name: str, value: Any) -> None:
        self._shared[name] = value
        for r in self.runners:
            setattr(r, name, value)

    def add_runner(self, runner: "RulePaperRunner", first: bool = False) -> None:
        """[2026-12-13] (5th re-review) a runner made later (a ledger read again): it gets what r003 already set on the group.
        (7th re-review) first: the current book's runner (built late) goes in front - the group's reads and new buys are its own"""
        for name, value in self._shared.items():
            setattr(runner, name, value)
        if first:
            self.runners.insert(0, runner)
        else:
            self.runners.append(runner)

    @property
    def positions(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for r in reversed(self.runners):
            out.update(r.positions)
        return out

    def _each(self, what: str, call) -> list:
        out = []
        for r in self.runners:
            try:
                out.append(call(r))
            except Exception as exc:
                r._safe_log(f"{TAG} {what} error ({r.variant}): {type(exc).__name__}: {exc}")
        return out

    def on_symbol(self, code: str, *args, **kwargs) -> None:
        self._recover()
        norm = str(code).zfill(6)
        for r in self.runners:
            if r is not self.runners[0] and norm not in r.positions:
                continue                        # the extra (close-only) books see only what they hold
            try:
                r.on_symbol(code, *args, **kwargs)
            except Exception as exc:
                r._safe_log(f"{TAG} {norm} on_symbol error ({r.variant}): {type(exc).__name__}: {exc}")

    def on_symbol_no_frame(self, code: str, *args, **kwargs) -> None:
        self._recover()
        norm = str(code).zfill(6)
        self._each("on_symbol_no_frame", lambda r: r.on_symbol_no_frame(code, *args, **kwargs) if norm in r.positions else None)

    def _feed_price(self, code: str, now: datetime, nxt_tradeable: bool) -> float | None:
        norm = str(code).zfill(6)
        for r in [x for x in self.runners if norm in x.positions] or self.runners[:1]:
            try:
                px = r._feed_price(code, now, nxt_tradeable)
            except Exception:
                px = None
            if px is not None:
                return px
        return None

    def poll_orphans(self, *args, **kwargs) -> None:
        self._recover()
        self._each("orphan poll", lambda r: r.poll_orphans(*args, **kwargs))

    def session_close(self, now: datetime, final: bool = False) -> int:
        self._recover(force=final)      # the day's last close: one more read now, so a readable book's holdings are closed too
        return sum(int(n or 0) for n in self._each("session close", lambda r: r.session_close(now, final=final)))

    def write_status(self, now: datetime, force: bool = False) -> None:
        self._recover()     # [2026-12-13] (Antigravity 6th re-review) like every other call
        self._each("write status", lambda r: r.write_status(now, force=force))


def make_runner(cfg, out_dir: Path, date_str: str, log: Callable[[str], None], confirm_delay_s: float = 2.0, nxt: bool = False, config: Any = None,
                live_on: bool | None = None):
    """Create live RulePaperRunner for r003, or None when disabled and no open positions remain.
    [2026-12-12] (user: 가상 or 실전, one of the two as the Edge AI trade) live_on (r003: rule buys on, RULE_BUY_ENABLED; None = r001
    RULE_BUY_ENABLED): RULE_PAPER_MODE "paper" with live rule orders on -> no new paper buys, today's open paper positions are
    only closed (close_only); none open -> None. Was (2026-12-11): 실전+가상 병행.
    [2026-12-13] (Codex review) the other variant's book of today with open positions gets a close-only runner too: both -> a
    RulePaperGroup (current first). Was: only a warning line, its positions had no runner."""
    try:
        strategy_mode = str(getattr(cfg, "TRADING_STRATEGY_MODE", "normal")).strip().lower()
        if strategy_mode == "edge":
            return None
        out_dir = Path(out_dir)
        variant = "extended" if str(getattr(cfg, "RULE_TRADE_VARIANT", "normal")).strip().lower() == "extended" else "normal"
        other_variant = "normal" if variant == "extended" else "extended"
        cur_path = out_dir / f"{FILE_PREFIX}_{variant}_paper_{date_str}.jsonl"
        other_path = out_dir / f"{FILE_PREFIX}_{other_variant}_paper_{date_str}.jsonl"

        def _scan(path: Path) -> set[str] | None:
            # [2026-12-13] (Codex 4th re-review) a ledger that cannot be read is not an empty book: None.
            # (7th re-review) any error of the scan - not the whole rule paper trade off
            try:
                return open_codes_in(path, strict=True)
            except Exception as exc:
                log(f"{TAG} {path.name} 읽기 실패 - 열린 가상 보유를 확인하지 못함: {type(exc).__name__}: {exc}")
                return None

        cur_scan, other_scan = _scan(cur_path), _scan(other_path)
        cur_open, other_open = cur_scan or set(), other_scan or set()
        mode = str(getattr(cfg, "RULE_PAPER_MODE", "off")).strip().lower()
        day_close = bool(getattr(cfg, "DAY_CLOSE_ENABLED", True))
        if live_on is None:
            live_on = bool(getattr(cfg, "RULE_BUY_ENABLED", True))
        if mode == "paper" and live_on:
            mode = "live"       # [2026-12-12] the real rule trade runs: the paper book only closes what it holds (not METHOD_OFF_HOLDS)
            log(f"{TAG} 규칙 실전 매매 켜짐 ({variant}) - 가상 신규 매수 없음 (가상 or 실전), 오늘 열린 가상 보유만 청산")
        buys = mode == "paper"
        if not buys and not cur_open and not other_open and cur_scan is not None and other_scan is not None:
            return None
        if mode == "off" and bool(getattr(cfg, "METHOD_OFF_HOLDS", False)):
            held = ", ".join(f"{v} {len(c)}종목" for v, c in ((variant, cur_open), (other_variant, other_open)) if c)
            log(f"{TAG} 규칙 가상 매매 꺼짐 - 열린 가상 보유도 청산하지 않음 (METHOD_OFF_HOLDS): {held}")
            return None
        if not buys and cur_open and mode != "live":   # [2026-12-13] live mode already logged its own close-only line above
            log(f"{TAG} rule paper off ({variant}) - closing today's open paper position(s) only")
        import r022_edge_only as r022

        def _build(v: str, close_only: bool) -> "RulePaperRunner":
            lim = r001.order_limits_for("rule", live=False, cfg=cfg)
            r = RulePaperRunner(
                out_dir=out_dir,
                date_str=date_str,
                variant=v,
                log=log,
                config=config if config is not None else _strategy_config_from_cfg(cfg),
                max_order_krw=float(lim.get("order") or getattr(cfg, "MAX_ORDER_AMOUNT_KRW", 500_000.0) or 500_000.0),
                cooldown_minutes=float(getattr(cfg, "TRADE_COOLDOWN_MINUTES", 0.0) or 0.0),
                day_close=day_close,
                close_only=close_only,
                nxt=bool(nxt),
                max_positions=int(lim.get("positions") or 0),
                max_entries=int(lim.get("entries") or 0),
                daily_loss_krw=float(lim.get("loss") or 0.0),
            )
            tick_dir = Path(getattr(cfg, "TICK_DATA_DIR", Path(out_dir).parent / "ticks")) / date_str
            r.tick_feed = r022.CollectorTickFeed(tick_dir, date_str, confirm_delay_s)
            r.nxt_feed = (
                r022.CollectorTickFeed(tick_dir / "nxt", date_str, confirm_delay_s, sessions=("pre", "regular", "post"))
                if r.nxt
                else None
            )
            return r

        runners: list[RulePaperRunner] = []
        # [2026-12-13] books whose holdings are not in a runner yet, retried (once a minute): variant -> {"path", "codes": the open
        # codes its scan found (None = not even scanned: the current book buys nothing new until then), "warned"}. The known codes
        # are not bought by the current book meanwhile (one paper exposure per symbol). (Codex re-review) a runner that could not be
        # built / could not read the ledger again; (Antigravity 6th re-review) such a scanned book is retried too - was: only a
        # book whose scan failed, a scanned one kept its codes blocked but its holdings never came back to a runner
        pending: dict[str, dict[str, Any]] = {}

        def _add_book(v: str, close_only: bool, scan: set[str] | None, path: Path) -> None:
            # [2026-12-13 Codex re-review] one book that cannot be opened does not take the other book down with it
            try:
                r = _build(v, close_only)
            except Exception as exc:
                log(f"{TAG} init failed ({v}), that book is not run: {type(exc).__name__}: {exc}")
                r = None
            if r is not None:
                runners.append(r)
            if r is None or r.restore_failed:
                if r is not None and scan:
                    # (Antigravity 10th re-review) the current book's own holdings: not "the other book's codes"
                    what = "현재 가상 장부를 복원하지 못함 - 열린 보유" if v == variant else "가상 장부를 다시 읽지 못함 - 열린 보유"
                    # (Codex / Antigravity 11th re-review) "not bought" only while the current book buys (close-only: nothing new anyway)
                    tail = "은 새로 사지 않음" if v != variant and buys else ""
                    log(f"{TAG} {v} {what} {len(scan)}종목{tail} ({','.join(sorted(scan))})")
                # (Codex 7th re-review) close_only: the book's own mode, for a runner built on a retry (the current book buys again)
                pending[v] = {"path": path, "codes": None if scan is None else set(scan), "warned": False, "close_only": close_only}

        if buys or cur_open or cur_scan is None:
            _add_book(variant, not buys, cur_scan, cur_path)
            if buys and runners:
                log(f"{TAG} paper mode enabled ({variant}, 가상 단독, 주문 없음) | out={runners[0].out_path}")
        # [2026-12-13] (Codex review) the variant changed during the day with the other book still open: that book gets its own
        # close-only runner (exits, orphan stops, day close), beside the current one - it is never left without a runner
        if other_open or other_scan is None:
            if other_open:
                log(f"{TAG} 조건값 변경 - 이전 조건값({other_variant}) 가상 장부의 열린 보유 {len(other_open)}종목은 청산만 "
                    f"({','.join(sorted(other_open))})")
            _add_book(other_variant, True, other_scan, other_path)
        if not runners and not pending:
            return None
        # (Codex 5th re-review) a book not read: always a group, so a retry can give its holdings a runner later.
        # (7th re-review) also with no runner at all (the current book could not be built: built on a retry)
        out = runners[0] if len(runners) == 1 and not pending else RulePaperGroup(
            runners, empty={"close_only": not buys, "nxt": bool(nxt), "variant": variant}, log=log)
        if pending:
            import time as _time

            group = out
            hold = {"next": 0.0}

            def _blocked() -> set[str]:
                return {c for p in pending.values() for c in (p["codes"] or ())}

            def _unscanned() -> bool:
                return any(p["codes"] is None for p in pending.values())

            def _wire(cur: "RulePaperRunner") -> None:
                # (Codex re-review) the current book does not buy what another runner holds, nor the known codes of a book not
                # in a runner yet; (4th re-review) nothing new while a book is not even scanned
                cur.other_book_codes = lambda: {c for r in group.runners if r is not cur for c in r.positions} | _blocked()
                if not cur.close_only:
                    # (Codex / Antigravity 8th re-review) also while its own ledger / status file is not restored (scanned, the
                    # status file not read): its positions / re-buy locks / hard stops are not known - nothing new
                    cur.entry_hold = lambda: "unread" if _recover() or cur.restore_failed else ""

            def _held() -> bool:
                """(Codex / Antigravity 9th re-review) every new buy of the current book is held: a book not even scanned, or the
                buying current book not restored yet (its runner restore_failed / no runner) - the start and resume logs say this"""
                return bool(buys) and (_unscanned() or variant in pending)

            names = ", ".join(sorted(pending))
            if _held():
                why = "가상 장부를 읽지 못해" if _unscanned() else f"현재 가상 장부({variant})를 아직 복원하지 못해"
                log(f"{TAG} {why} 신규 가상 매수 보류 ({names}) - 1분마다 다시 읽음")
            elif not buys:
                # (Codex 10th re-review) the current book buys nothing new anyway (close-only): the retry is for the exits only
                log(f"{TAG} 가상 장부의 열린 보유를 러너에 넣지 못함 ({names}) - 신규 가상 매수는 원래 없음(청산만), 청산 관리를 위해 1분마다 다시 읽음")
            else:
                log(f"{TAG} 가상 장부의 열린 보유를 러너에 넣지 못함 ({names}) - 그 종목은 매수 금지, 1분마다 다시 읽음")

            def _recover(force: bool = False) -> bool:
                """(Codex 4th / 5th re-review) run before every group call (a close-only first runner too): a pending book read again
                goes back to a runner - its runner restores the ledger, or a close-only runner is built for its holdings.
                True while a book's holdings are not known at all (not even scanned)"""
                if not pending:
                    return False
                mono = _time.monotonic()
                if not force and mono < hold["next"]:
                    return _unscanned()
                hold["next"] = mono + 60.0
                held0 = _held()
                for v, p in list(pending.items()):
                    try:
                        codes = open_codes_in(p["path"], strict=True)
                    except Exception:
                        # (Codex 7th re-review) a failed re-scan: what the book holds now is not known (not the old list)
                        p["codes"] = None
                        continue
                    p["codes"] = codes          # known now: these stay blocked until a runner holds them
                    r = next((x for x in group.runners if x.variant == v), None)
                    if r is not None:
                        r._restore()
                        if r.restore_failed:
                            continue
                    elif codes or (v == variant and not p["close_only"]):
                        # (Codex 7th re-review) the current book is built in its own mode (it buys again), also with nothing open
                        try:
                            r = _build(v, p["close_only"])
                        except Exception as exc:
                            # (Antigravity 6th re-review) no runner: the codes stay blocked and pending (tried again), not "managed"
                            if not p["warned"]:
                                p["warned"] = True
                                # (Codex / Antigravity 11th re-review) "매수 금지" only for another book's codes while the current
                                # book buys; close-only / the current book itself: the retry is for its holdings
                                # (Codex / Antigravity 12th re-review) the buying current book: the retry is to lift its hold
                                if v == variant and not p["close_only"]:
                                    what = f"현재 가상 장부 러너를 만들지 못함 - 신규 가상 매수 보류 (열린 보유 {len(codes)}종목)"
                                else:
                                    block = "은 매수 금지" if v != variant and buys else " 청산 관리를 위해"
                                    what = f"가상 장부 러너를 만들지 못함 - 열린 보유 {len(codes)}종목{block}"
                                log(f"{TAG} {v} {what}, 1분마다 다시 시도: {type(exc).__name__}: {exc}")
                            continue
                        if r.restore_failed:
                            continue
                        group.add_runner(r, first=v == variant)
                        if v == variant:
                            _wire(r)
                    del pending[v]
                    if v == variant:
                        # (Antigravity 10th re-review) the current book's own holdings are its positions again, not blocked codes
                        log(f"{TAG} {v} 가상 장부 다시 읽음 - 현재 장부 복원, 열린 보유 {len(codes)}종목")
                    else:
                        log(f"{TAG} {v} 가상 장부 다시 읽음 - 열린 보유 {len(codes)}종목 청산 관리"
                            + (" (그 보유는 신규 가상 매수 금지)" if buys else ""))
                # (Antigravity 7th re-review) "재개" only when the hold of a buying current book lifted; (Codex / Antigravity 9th
                # re-review) the hold as a whole, before vs after this pass: also the current book restored, or a book scanned
                # whose runner is still not restored (was: only a book that was unscanned and fully restored)
                if held0 and not _held() and any(x.variant == variant and not x.close_only for x in group.runners):
                    log(f"{TAG} 신규 가상 매수 재개 ({variant})")
                return _unscanned()

            object.__setattr__(group, "recover", _recover)
            cur0 = next((r for r in runners if r.variant == variant), None)
            if cur0 is not None:
                _wire(cur0)
        return out
    except Exception as exc:
        log(f"{TAG} init failed, rule paper disabled: {type(exc).__name__}: {exc}")
        return None


__all__ = ["RulePaperRunner", "RulePaperGroup", "make_runner", "open_codes_in", "TAG", "FILE_PREFIX", "marketable_buy_fill", "marketable_sell_fill"]
