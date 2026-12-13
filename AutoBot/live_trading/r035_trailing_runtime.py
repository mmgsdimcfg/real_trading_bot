"""Rule position adapter: quote/closed-bar sampling, durable state and order dispatch."""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
import time

import pandas as pd

from r012_prior_day_warmup import causal_minute_frames, find_code_txt_path_finest, read_ohlc_csv
from r034_trailing_exit import (
    DEFAULTS,
    TrailState,
    config_error,
    indicators,
    load_config,
    number,
    observe,
    read_status,
    stop_line,
    trigger,
)


def _time(value):
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def _record(row):
    return {key: number(value) for key, value in row.items()}


def _has_blocking_pending(api, code):
    """Return True if a sell/unknown pending order or hold should block another trailing sell."""
    if getattr(api, "holds_all", False):
        return True
    holds = getattr(api, "order_holds", None)
    if isinstance(holds, dict) and code in holds:
        return True
    get_pending = getattr(api, "get_pending_order", None)
    pending_order = get_pending(code) if callable(get_pending) else None
    if pending_order is not None:
        return str(pending_order.get("side", "")).lower() != "buy"
    has_pending = getattr(api, "has_pending_order", None)
    return bool(callable(has_pending) and has_pending(code))


@dataclass
class Position:
    token: str
    state: TrailState = field(default_factory=TrailState)
    partial_at: datetime | None = None
    partial_high: float = 0.0
    partial_low: float = 0.0
    submitting: bool = False


class TrailingRuntime:
    RETRY_SECONDS = 5

    def __init__(self, cfg, directory, data_dir, day, warmup, log):
        self.cfg, self.directory, self.data_dir, self.day = cfg, Path(directory), Path(data_dir), day
        self.warmup, self.log = warmup, log
        self.positions = {}
        self.rows = (read_status(directory, day) or {}).get("rows", {})
        self.last_write = None
        self.last_write_by_scope = {}
        self._lock = Lock()

    def _save(self, now, force=False, scope=None):
        last_write = self.last_write_by_scope.get(scope) if scope is not None else self.last_write
        if not force and last_write is not None and now - last_write < timedelta(seconds=3):
            return True
        payload = {"updated_at": now.isoformat(), "mode": self.cfg["mode"], "rows": dict(self.rows)}
        tmp = None
        try:
            with NamedTemporaryFile(dir=self.directory, encoding="utf-8", mode="w", delete=False) as file:
                tmp = Path(file.name)
                json.dump(payload, file, ensure_ascii=False, allow_nan=False)
                file.flush()
                os.fsync(file.fileno())
            target = self.directory / f"rule_trailing_{self.day}.json"
            for attempt in range(5):
                try:
                    os.replace(tmp, target)
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.02 * (attempt + 1))
            self.last_write = now
            if scope is not None:
                self.last_write_by_scope[scope] = now
            return True
        except OSError as exc:
            self.log(f"[RULE TRAIL] status save failed: {exc}")
            return False
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    def retain(self, live, paper, now):
        paper_by_scope = (
            isinstance(paper, dict)
            and any(isinstance(k, str) and k.startswith("paper-") for k in paper)
        )
        with self._lock:
            for key in list(self.rows):
                scope, _, code = key.partition(":")
                if scope == "live":
                    keep = code in live
                elif paper_by_scope:
                    keep = code in (paper.get(scope) or ())
                else:
                    keep = code in paper
                if not keep:
                    self.rows.pop(key, None)
                    self.positions.pop(key, None)
            self._save(now)

    def _frame(self, ctx, initial):
        cols = ["high", "low", "close"]
        cached = ctx.services.get_frame_1min(ctx.code, ctx.current_dt, ctx.nxt_tradeable)
        prior = self.warmup(ctx.code, ctx.current_dt)
        frames = [prior] if prior is not None else []
        if initial:
            path = find_code_txt_path_finest(self.data_dir / self.day, ctx.code)
            minute = causal_minute_frames(read_ohlc_csv(path)) if path is not None else None
            if minute is not None:
                frames.append(minute[1])
        if cached is not None:
            frames.append(cached)
        if not frames:
            return pd.DataFrame(columns=cols, index=pd.DatetimeIndex([]))
        bars = pd.concat([f[cols] for f in frames]).replace([float("inf"), float("-inf")], float("nan")).dropna()
        bars = bars[(bars > 0).all(axis=1) & (bars.high >= bars.close) & (bars.close >= bars.low)]
        bars = bars[~bars.index.duplicated(keep="last")].sort_index()
        return bars[bars.index <= pd.Timestamp(ctx.current_dt).floor("min")]

    def _position(self, key, token):
        old = self.rows.get(key)
        state = TrailState()
        if isinstance(old, dict) and old.get("token") == token and old.get("phase") in ("ARMED", "EXIT_TRIGGERED"):
            peak = number(old.get("peak"))
            if peak is not None and peak > 0:
                try:
                    submitted_qty = max(0, int(old.get("submitted_qty") or 0))
                except (TypeError, ValueError):
                    submitted_qty = 0
                state = TrailState(
                    phase=old["phase"],
                    peak=peak,
                    seen=_time(old.get("seen")),
                    below_since=_time(old.get("below_since")),
                    last_sample=_time(old.get("last_sample")),
                    sar_crossed=bool(old.get("sar_crossed", False)),
                    reason=str(old.get("reason") or ""),
                    retry_at=_time(old.get("retry_at")),
                    submitted_qty=submitted_qty,
                )
        return Position(token, state)

    def _log_order(self, ctx, scope, event, row):
        fname = f"rule_trailing_events_{self.day}.jsonl" if scope == "live" else f"rule_trailing_{scope}_events_{self.day}.jsonl"
        try:
            with (self.directory / fname).open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"event": event, **row}, ensure_ascii=False, allow_nan=False) + "\n")
        except OSError as exc:
            ctx.log(f"[RULE TRAIL] event write failed: {exc}")

    def _build_snapshot(self, token, scope, code, ctx, state, price, entry, now, row):
        return {
            "token": token,
            "book": scope,
            "code": code,
            "name": ctx.name,
            "phase": state.phase,
            "price": price,
            "entry": entry,
            "peak": state.peak or None,
            "line": stop_line(state, self.cfg, entry, row.get("atr")),
            "observed_at": now.isoformat(),
            "mode": self.cfg["mode"],
            "seen": state.seen.isoformat() if state.seen else None,
            "below_since": state.below_since.isoformat() if state.below_since else None,
            "last_sample": state.last_sample.isoformat() if state.last_sample else None,
            "sar_crossed": bool(state.sar_crossed),
            "retry_at": state.retry_at.isoformat() if state.retry_at else None,
            "reason": state.reason,
            "submitted_qty": state.submitted_qty,
            "indicators": row,
        }

    def step(self, ctx):
        """Called by the r003 sell scan (and its virtual broker). Blocking I/O runs outside self._lock."""
        price, entry = number(ctx.price), number(ctx.entry_price)
        if not price or price < 0 or not entry or entry < 0:
            return False
        now = ctx.current_dt
        scope = ctx.services.trailing_scope
        code = str(ctx.code).zfill(6)
        key = f"{scope}:{code}"
        raw_entry = ctx.pos.get("entry_buy_time") or ctx.pos.get("buy_time")
        buy = raw_entry if isinstance(raw_entry, datetime) and raw_entry <= now else None
        # Token uses entry time only so partial fills / pyramiding never reset ARMED -> HOLDING.
        token = buy.isoformat() if buy else "unknown"

        with self._lock:
            position = self.positions.get(key)
            if buy:
                initial = position is None or position.token != token
                if initial:
                    position = self.positions[key] = self._position(key, token)
            else:
                initial = position is None
                if initial:
                    position = self.positions[key] = Position(token)
            if position.submitting:
                return True
            state = position.state
            if ctx.price_source != "live" or ctx.services.is_stale_live_price_source(ctx.price_source):
                state.below_since = state.last_sample = None
                return False
            need_initial = initial

        bars = self._frame(ctx, need_initial)
        rows = indicators(bars, self.cfg["rsi_signal"])

        with self._lock:
            position = self.positions.get(key)
            if position is None:
                return False
            if position.submitting:
                return True
            state = position.state
            old_phase = state.phase
            last = bars.index[-1].to_pydatetime() if len(bars) else None
            cutoff = max(buy + timedelta(minutes=1) if buy else now, state.seen or datetime.min)
            unseen = bars[(bars.index >= cutoff) & (bars.index > (state.seen or datetime.min))]
            confirmed = self.cfg["timing"] == "confirmed"
            current_bar = last is not None and now - last < timedelta(minutes=1) and last in unseen.index
            was_armed = state.phase != "HOLDING"
            armed_before_latest = was_armed
            for t, bar in unseen.iterrows():
                if t == last:
                    armed_before_latest = state.phase != "HOLDING"
                observe(state, self.cfg, entry, bar.close, bar.high, _record(rows.loc[t]))
            if last is not None:
                state.seen = last

            if not confirmed:
                boundary = now.replace(second=0, microsecond=0) + timedelta(minutes=1)
                if position.partial_at != boundary:
                    position.partial_at, position.partial_high, position.partial_low = boundary, price, price
                else:
                    position.partial_high = max(position.partial_high, price)
                    position.partial_low = min(position.partial_low, price)
                bars.loc[boundary, ["high", "low", "close"]] = [position.partial_high, position.partial_low, price]
                rows = indicators(bars, self.cfg["rsi_signal"])
                observe(state, self.cfg, entry, price, position.partial_high, _record(rows.iloc[-1]))
            else:
                # Even in confirmed mode, Spec 1.1 tracks live price for arming & Highest_Price_Since_Buy;
                # only indicator-based exits stay gated on closed bars.
                latest_row = _record(rows.iloc[-1]) if len(rows) else {}
                observe(state, self.cfg, entry, price, None, {"upper": latest_row.get("upper")})

            row = _record(rows.iloc[-1]) if len(rows) else {}
            prev = _record(rows.iloc[-2]) if len(rows) > 1 else {}
            signal_price = row.get("price") if confirmed else price
            if state.phase == "ARMED":
                eligible = bool(current_bar and armed_before_latest) if confirmed else was_armed
                reason = trigger(state, self.cfg, entry, price, signal_price, row, prev, now, eligible=eligible)
            else:
                reason = ""

            qty = int(ctx.pos.get("quantity", 0) or 0)
            dispatch_reason = ""
            is_retry = False
            if qty > 0 and not (state.retry_at and now < state.retry_at):
                if state.phase == "ARMED" and reason:
                    dispatch_reason = reason
                elif state.phase == "EXIT_TRIGGERED" and state.submitted_qty > 0 and 0 < qty < state.submitted_qty:
                    dispatch_reason = state.reason or "RESIDUAL"
                    is_retry = True

            snapshot = self._build_snapshot(token, scope, code, ctx, state, price, entry, now, row)
            self.rows[key] = snapshot
            if not dispatch_reason:
                self._save(now, old_phase != state.phase, scope=scope)
                return False
            if _has_blocking_pending(ctx.api, code):
                self._save(now, old_phase != state.phase, scope=scope)
                return True

            position.submitting = True
            if not self._save(now, force=True, scope=scope):
                position.submitting = False
                return False

        accepted = False
        still_pending = False
        try:
            self._log_order(ctx, scope, "retry" if is_retry else "trigger", snapshot)
            accepted = bool(ctx.api.place_sell_order(
                code, qty, now, f"ARMED_TRAIL_{dispatch_reason}", ctx.nxt_tradeable,
                price=price, code_name=ctx.name, market_order=True,
            ))
        finally:
            still_pending = _has_blocking_pending(ctx.api, code)
            with self._lock:
                position.submitting = False
                if accepted or still_pending:
                    state.phase = "EXIT_TRIGGERED"
                    state.reason = dispatch_reason
                    state.submitted_qty = qty
                    state.retry_at = now + timedelta(seconds=self.RETRY_SECONDS)
                    snapshot = self._build_snapshot(token, scope, code, ctx, state, price, entry, now, row)
                    self.rows[key] = snapshot
                    self._save(now, force=True, scope=scope)
                else:
                    state.retry_at = now + timedelta(seconds=self.RETRY_SECONDS)
                    snapshot = self._build_snapshot(token, scope, code, ctx, state, price, entry, now, row)
                    self.rows[key] = snapshot
                    self._save(now, force=old_phase != state.phase, scope=scope)

        if accepted or still_pending:
            self._log_order(ctx, scope, "submitted" if accepted else "held_unknown", snapshot)
            return True
        self._log_order(ctx, scope, "not_confirmed", snapshot)
        return False
