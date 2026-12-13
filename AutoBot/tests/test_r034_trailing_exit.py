import json
import sys
import tempfile
import threading
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live_trading"))
import r006_sell_conditions as r006
from r034_trailing_exit import DEFAULTS, TrailState, indicators, observe, trigger
from r035_trailing_runtime import TrailingRuntime, read_status


NOW = datetime(2026, 12, 11, 10)


def _bars(rows, start=NOW - timedelta(minutes=40)):
    idx = pd.date_range(start, periods=len(rows), freq="1min")
    return pd.DataFrame(rows, index=idx)


class TrailingExitTest(unittest.TestCase):
    def test_holding_arm_trend_exit(self):
        state = TrailState()
        bad = {"ma5": 102, "macd": -1, "macd_signal": 0}
        observe(state, DEFAULTS, 100, 99, 99, bad)
        self.assertEqual(trigger(state, DEFAULTS, 100, 99, 99, bad, {}, NOW, eligible=True), "")
        observe(state, DEFAULTS, 100, 102, 103, {"rsi": 71})
        self.assertEqual(state.phase, "ARMED")
        observe(state, DEFAULTS, 100, 102.5, 102.5, {"rsi": 65})
        self.assertEqual(state.peak, 103)
        bad["ma5"] = 102.9
        self.assertEqual(trigger(state, DEFAULTS, 100, 102.5, 102.5, bad, {}, NOW, eligible=True), "STANDARD")

    def test_warmup_and_flat_prices(self):
        frame = pd.DataFrame({"close": [100.0] * 35, "high": [101.0] * 35, "low": [99.0] * 35})
        rows = indicators(frame, 6)
        self.assertTrue(pd.isna(rows.rsi.iloc[13]))
        self.assertEqual(rows.rsi.iloc[14], 50)
        self.assertTrue(pd.isna(rows.kijun.iloc[24]))
        self.assertEqual(rows.atr.iloc[13], 2)
        self.assertEqual(rows.upper.iloc[19], 100)

    def test_atr_and_cost_floor(self):
        cfg = {**DEFAULTS, "mode": "atr", "drawdown": 10}
        state = TrailState(phase="ARMED", peak=105)
        self.assertEqual(trigger(state, cfg, 100, 103.5, 103.5, {"atr": 1}, {}, NOW, eligible=True), "ATR")
        self.assertEqual(trigger(state, cfg, 100, 97, 97, {}, {}, NOW, eligible=False), "COST_FLOOR")

    def test_sustain_resets_after_recovery(self):
        cfg = {**DEFAULTS, "mode": "custom", "conditions": ["ma5"], "timing": "sustain"}
        state = TrailState(phase="ARMED", peak=103)
        for seconds, ma, expected in ((0, 103, ""), (1, 101, ""), (2, 103, ""), (4, 103, ""), (5, 103, "CUSTOM")):
            self.assertEqual(
                trigger(state, cfg, 100, 102, 102, {"ma5": ma}, {}, NOW + timedelta(seconds=seconds), eligible=True),
                expected,
            )

    def test_sustain_works_at_10s_poll_cadence(self):
        cfg = {**DEFAULTS, "mode": "custom", "conditions": ["ma5"], "timing": "sustain", "seconds": 3}
        state = TrailState(phase="ARMED", peak=103)
        self.assertEqual(trigger(state, cfg, 100, 102, 102, {"ma5": 103}, {}, NOW, eligible=True), "")
        self.assertEqual(
            trigger(state, cfg, 100, 102, 102, {"ma5": 103}, {}, NOW + timedelta(seconds=10), eligible=True),
            "CUSTOM",
        )

    def test_persistent_trigger_pending_no_duplicate_and_partial_fill(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = {**DEFAULTS, "timing": "tick"}
            calls = []
            pending = {}

            def submit(code, qty, *_args, **_kwargs):
                calls.append(qty)
                pending[code] = {"side": "sell"}
                return True

            api = SimpleNamespace(place_sell_order=submit, get_pending_order=pending.get)
            svc = SimpleNamespace(
                trailing_scope="live",
                get_frame_1min=lambda *_: None,
                is_stale_live_price_source=lambda _: False,
            )
            ctx = SimpleNamespace(
                code="005930", name="stock", pos={"buy_time": NOW, "quantity": 10}, entry_price=100,
                current_dt=NOW, price=103, price_source="live", nxt_tradeable=False,
                services=svc, api=api, log=lambda _: None,
            )
            make = lambda: TrailingRuntime(cfg, directory, directory, "20261211", lambda *_: None, ctx.log)
            manager = make()
            self.assertFalse(manager.step(ctx))
            ctx.price = 101
            ctx.current_dt += timedelta(seconds=1)
            self.assertTrue(manager.step(ctx))
            self.assertEqual(read_status(directory, "20261211")["rows"]["live:005930"]["phase"], "EXIT_TRIGGERED")

            # After restart while full qty still lags in pos cache and pending is cleared, do NOT double-sell.
            manager = make()
            pending.clear()
            ctx.current_dt += timedelta(seconds=6)
            self.assertFalse(manager.step(ctx))
            self.assertEqual(calls, [10])

            # Genuine partial fill left qty=4 (< submitted_qty=10): submit remaining 4.
            ctx.pos["quantity"] = 4
            self.assertTrue(manager.step(ctx))
            self.assertEqual(calls, [10, 4])

    def test_rejected_sell_keeps_armed_and_retries(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = {**DEFAULTS, "timing": "tick"}
            allow = [False]
            calls = []

            def submit(_code, qty, *_args, **_kwargs):
                calls.append(qty)
                return allow[0]

            api = SimpleNamespace(place_sell_order=submit, get_pending_order=lambda _c: None)
            svc = SimpleNamespace(
                trailing_scope="live",
                get_frame_1min=lambda *_: None,
                is_stale_live_price_source=lambda _: False,
            )
            ctx = SimpleNamespace(
                code="005930", name="stock", pos={"buy_time": NOW, "quantity": 10}, entry_price=100,
                current_dt=NOW, price=103, price_source="live", nxt_tradeable=False,
                services=svc, api=api, log=lambda _: None,
            )
            manager = TrailingRuntime(cfg, directory, directory, "20261211", lambda *_: None, ctx.log)
            self.assertFalse(manager.step(ctx))  # ARMED
            ctx.price = 101
            ctx.current_dt += timedelta(seconds=1)
            self.assertFalse(manager.step(ctx))  # Rejected (e.g. RULE_NXT_OFF)
            self.assertEqual(calls, [10])
            self.assertEqual(read_status(directory, "20261211")["rows"]["live:005930"]["phase"], "ARMED")

            allow[0] = True
            ctx.current_dt += timedelta(seconds=6)
            self.assertTrue(manager.step(ctx))
            self.assertEqual(calls, [10, 10])
            self.assertEqual(read_status(directory, "20261211")["rows"]["live:005930"]["phase"], "EXIT_TRIGGERED")

    def test_entry_price_change_does_not_revert_armed(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = {**DEFAULTS, "timing": "tick"}
            api = SimpleNamespace(place_sell_order=lambda *a, **k: False, get_pending_order=lambda _c: None)
            svc = SimpleNamespace(
                trailing_scope="live",
                get_frame_1min=lambda *_: None,
                is_stale_live_price_source=lambda _: False,
            )
            ctx = SimpleNamespace(
                code="005930", name="stock", pos={"buy_time": NOW, "quantity": 10}, entry_price=100.0,
                current_dt=NOW, price=103.0, price_source="live", nxt_tradeable=False,
                services=svc, api=api, log=lambda _: None,
            )
            manager = TrailingRuntime(cfg, directory, directory, "20261211", lambda *_: None, ctx.log)
            manager.step(ctx)
            self.assertEqual(read_status(directory, "20261211")["rows"]["live:005930"]["phase"], "ARMED")
            # Partial fill / pyramiding updates average entry_price
            ctx.entry_price = 101.25
            ctx.price = 101.5
            ctx.current_dt += timedelta(seconds=1)
            manager.step(ctx)
            row = read_status(directory, "20261211")["rows"]["live:005930"]
            self.assertEqual(row["phase"], "ARMED")
            self.assertEqual(row["peak"], 103.0)

    def test_confirmed_tracks_live_peak_and_immediate_drawdown(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = {**DEFAULTS, "timing": "confirmed", "drawdown": 1.2}
            calls = []
            bars = _bars([{"high": 100.5, "low": 99.5, "close": 100.0} for _ in range(30)], start=NOW - timedelta(minutes=29))
            api = SimpleNamespace(place_sell_order=lambda _c, q, *a, **k: calls.append(q) or True, get_pending_order=lambda _c: None)
            svc = SimpleNamespace(
                trailing_scope="live",
                get_frame_1min=lambda *_: bars,
                is_stale_live_price_source=lambda _: False,
            )
            ctx = SimpleNamespace(
                code="005930", name="stock", pos={"buy_time": NOW - timedelta(minutes=5), "quantity": 5}, entry_price=100.0,
                current_dt=NOW + timedelta(seconds=10), price=103.0, price_source="live", nxt_tradeable=False,
                services=svc, api=api, log=lambda _: None,
            )
            manager = TrailingRuntime(cfg, directory, directory, "20261211", lambda *_: None, ctx.log)
            self.assertFalse(manager.step(ctx))
            row = read_status(directory, "20261211")["rows"]["live:005930"]
            self.assertEqual(row["phase"], "ARMED")
            self.assertEqual(row["peak"], 103.0)

            # Same minute intrabar drop triggers DRAWDOWN immediately without waiting for bar close
            ctx.price = 101.0
            ctx.current_dt += timedelta(seconds=10)
            self.assertTrue(manager.step(ctx))
            self.assertEqual(calls, [5])

    def test_buy_pending_allows_sell_while_sell_pending_and_holds_block(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = {**DEFAULTS, "timing": "tick"}
            calls = []
            pending = {"005930": {"side": "buy"}}

            def submit(code, qty, *_a, **_k):
                calls.append(qty)
                pending[code] = {"side": "sell"}
                return True

            api = SimpleNamespace(
                place_sell_order=submit,
                get_pending_order=pending.get,
                has_pending_order=lambda c: c in pending,
                order_holds={},
                holds_all=False,
            )
            svc = SimpleNamespace(
                trailing_scope="live",
                get_frame_1min=lambda *_: None,
                is_stale_live_price_source=lambda _: False,
            )
            ctx = SimpleNamespace(
                code="005930", name="stock", pos={"buy_time": NOW, "quantity": 10}, entry_price=100,
                current_dt=NOW, price=103, price_source="live", nxt_tradeable=False,
                services=svc, api=api, log=lambda _: None,
            )
            manager = TrailingRuntime(cfg, directory, directory, "20261211", lambda *_: None, ctx.log)
            manager.step(ctx)  # ARMED
            ctx.price = 101
            ctx.current_dt += timedelta(seconds=1)
            self.assertTrue(manager.step(ctx))  # Buy pending does NOT block sell!
            self.assertEqual(calls, [10])

            # order_holds blocks even with no pending order
            calls.clear()
            pending.clear()
            api.order_holds["005930"] = {"side": "sell"}
            ctx.pos = {"buy_time": NOW + timedelta(minutes=2), "quantity": 10}
            ctx.price = 103
            ctx.current_dt += timedelta(minutes=2)
            manager.step(ctx)
            ctx.price = 101
            ctx.current_dt += timedelta(seconds=1)
            self.assertTrue(manager.step(ctx))  # Blocked -> True without placing sell
            self.assertEqual(calls, [])

    def test_sar_crossed_persists_across_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = {**DEFAULTS, "mode": "sar", "timing": "tick", "drawdown": 20, "cost": 0}
            # Construct closed bars with clear uptrend then cross below SAR on last bar
            rows_data = [{"high": 100 + i * 0.6, "low": 99 + i * 0.6, "close": 99.8 + i * 0.6} for i in range(30)]
            bars = _bars(rows_data, start=NOW - timedelta(minutes=29))
            computed = indicators(bars, 6)
            last_sar = float(computed["sar"].iloc[-1])

            calls = []
            api = SimpleNamespace(place_sell_order=lambda _c, q, *a, **k: calls.append(q) or True, get_pending_order=lambda _c: None)
            svc = SimpleNamespace(trailing_scope="live", get_frame_1min=lambda *_: bars.copy(), is_stale_live_price_source=lambda _: False)
            ctx = SimpleNamespace(
                code="005930", name="stock", pos={"buy_time": NOW - timedelta(minutes=20), "quantity": 3}, entry_price=100,
                current_dt=NOW, price=max(last_sar + 1.0, 118.0), price_source="live", nxt_tradeable=False,
                services=svc, api=api, log=lambda _: None,
            )
            m1 = TrailingRuntime(cfg, directory, directory, "20261211", lambda *_: None, ctx.log)
            m1.step(ctx)  # ARMED

            # Now price drops below SAR while prev bar was above SAR -> sar_crossed latched, wait: tick on minute+1
            ctx.current_dt = NOW + timedelta(minutes=1)
            bars2 = _bars(rows_data + [{"high": last_sar + 0.5, "low": last_sar - 2.0, "close": last_sar - 1.5}],
                          start=NOW - timedelta(minutes=29))
            svc.get_frame_1min = lambda *_: bars2.copy()
            # Evaluate manually via trigger first to confirm sar_crossed latched when prev > sar & price < sar,
            # then save state via runtime & reload.
            st = TrailState(phase="ARMED", peak=120, sar_crossed=True, seen=NOW)
            row_snap = {"token": (NOW - timedelta(minutes=20)).isoformat(), "book": "live", "code": "005930",
                        "phase": "ARMED", "peak": 120.0, "sar_crossed": True, "seen": NOW.isoformat()}
            Path(directory, "rule_trailing_20261211.json").write_text(
                json.dumps({"updated_at": NOW.isoformat(), "mode": "sar", "rows": {"live:005930": row_snap}}),
                encoding="utf-8",
            )
            m2 = TrailingRuntime(cfg, directory, directory, "20261211", lambda *_: None, ctx.log)
            pos = m2._position("live:005930", row_snap["token"])
            self.assertTrue(pos.state.sar_crossed)

    def test_overnight_gap_does_not_spike_atr(self):
        idx = pd.DatetimeIndex(
            [datetime(2026, 12, 10, 15, 16) + timedelta(minutes=i) for i in range(15)]
            + [datetime(2026, 12, 11, 9, 1) + timedelta(minutes=i) for i in range(5)]
        )
        closes = [100.0] * 15 + [120.0] * 5
        bars = pd.DataFrame({"high": [c + 1.0 for c in closes], "low": [c - 1.0 for c in closes], "close": closes}, index=idx)
        ind = indicators(bars, 6)
        self.assertAlmostEqual(float(ind["atr"].iloc[15]), 2.0, places=6)

    def test_step_and_retain_thread_safety_and_unlock_on_order(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = {**DEFAULTS, "timing": "tick"}
            lock_held_in_order = []

            def submit(_code, _qty, *_a, **_k):
                # Must NOT hold manager._lock while submitting broker order!
                lock_held_in_order.append(not manager._lock.acquire(blocking=False))
                if not lock_held_in_order[-1]:
                    manager._lock.release()
                return True

            api = SimpleNamespace(place_sell_order=submit, get_pending_order=lambda _c: None)
            svc = SimpleNamespace(trailing_scope="live", get_frame_1min=lambda *_: None, is_stale_live_price_source=lambda _: False)
            manager = TrailingRuntime(cfg, directory, directory, "20261211", lambda *_: None, lambda _: None)
            ctx_arm = SimpleNamespace(
                code="005930", name="stock", pos={"buy_time": NOW, "quantity": 10}, entry_price=100,
                current_dt=NOW, price=103, price_source="live", nxt_tradeable=False,
                services=svc, api=api, log=lambda _: None,
            )
            manager.step(ctx_arm)
            ctx_exit = SimpleNamespace(
                code="005930", name="stock", pos={"buy_time": NOW, "quantity": 10}, entry_price=100,
                current_dt=NOW + timedelta(seconds=1), price=101, price_source="live", nxt_tradeable=False,
                services=svc, api=api, log=lambda _: None,
            )
            self.assertTrue(manager.step(ctx_exit))
            self.assertEqual(lock_held_in_order, [False])

            errors = []

            def worker(i):
                try:
                    c = SimpleNamespace(
                        code=f"{i:06d}", name="s", pos={"buy_time": NOW, "quantity": 1}, entry_price=100,
                        current_dt=NOW + timedelta(seconds=i), price=102, price_source="live", nxt_tradeable=False,
                        services=svc, api=api, log=lambda _: None,
                    )
                    for _ in range(10):
                        manager.step(c)
                        manager.retain({"000001", "000002"}, {}, c.current_dt)
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(1, 5)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])

    def test_paper_scope_retain_and_event_log_isolation(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = {**DEFAULTS, "timing": "tick"}
            api = SimpleNamespace(place_sell_order=lambda *a, **k: True, get_pending_order=lambda _c: None)
            manager = TrailingRuntime(cfg, directory, directory, "20261211", lambda *_: None, lambda _: None)
            for scope, code in (("live", "005930"), ("paper-normal", "000660"), ("paper-extended", "000660")):
                svc = SimpleNamespace(trailing_scope=scope, get_frame_1min=lambda *_: None, is_stale_live_price_source=lambda _: False)
                ctx = SimpleNamespace(
                    code=code, name="s", pos={"buy_time": NOW, "quantity": 5}, entry_price=100,
                    current_dt=NOW, price=103, price_source="live", nxt_tradeable=False,
                    services=svc, api=api, log=lambda _: None,
                )
                manager.step(ctx)
                ctx.price = 101
                ctx.current_dt += timedelta(seconds=1)
                manager.step(ctx)

            self.assertTrue((Path(directory) / "rule_trailing_events_20261211.jsonl").is_file())
            self.assertTrue((Path(directory) / "rule_trailing_paper-normal_events_20261211.jsonl").is_file())
            self.assertTrue((Path(directory) / "rule_trailing_paper-extended_events_20261211.jsonl").is_file())

            # Close 000660 in paper-normal while paper-extended still holds it: only paper-normal is pruned
            manager.retain({"005930"}, {"paper-normal": set(), "paper-extended": {"000660"}}, NOW + timedelta(seconds=5))
            self.assertIn("live:005930", manager.rows)
            self.assertNotIn("paper-normal:000660", manager.rows)
            self.assertIn("paper-extended:000660", manager.rows)

    def test_r006_honors_explicit_conditions_and_reports_trailing_decision(self):
        trailing = SimpleNamespace(step=lambda _ctx: True)
        services = r006.SellServices(
            trailing=trailing,
            log=lambda _m: None,
            is_stale_live_price_source=lambda _s: False,
            sanitize_surge_ladder=lambda v: v,
            extract_aux_score_from_reason=lambda _r: 0,
            aux_min_pnl_for_score=lambda _s: 0.0,
            check_sell_condition=lambda *_a, **_k: (False, ""),
            classify_buy_session=lambda _dt: "regular",
            get_frame_1min=lambda *_a, **_k: None,
        )
        api = SimpleNamespace(startup_position_codes=set(), sells_bot_quantity_only=lambda: False)
        state = r006.SellState({}, {}, {}, {}, {}, {}, {}, {}, set())
        ctx = r006.SellContext(
            code="005930", name="삼성전자", symbol_label="005930_삼성전자",
            current_dt=NOW, nxt_tradeable=False, pos={"buy_price": 100.0, "quantity": 5},
            price=102.0, price_source="live", frame=None, cur=None, bar_time=None,
            cross_info={}, date_str="20261211", api=api, state=state,
            risk=r006.RiskState(), services=services,
        )
        with mock.patch.object(r006, "auto_sell_mode", return_value="all"), \
                mock.patch.object(r006, "TRADING_STRATEGY_MODE", "normal"):
            explicit = (r006.SellCondition(99, "custom_no", "EXIT", "custom", "", (), lambda _c: False),)
            self.assertIsNone(r006.evaluate_sell_conditions(ctx, explicit).stopped_by)
            dec = r006.evaluate_sell_conditions(ctx)
            self.assertIsNotNone(dec.stopped_by)
            self.assertEqual(dec.stopped_by.func_name, "_evaluate_armed_trailing")
            dec_no_frame = r006.evaluate_sell_without_frame(ctx)
            self.assertIsNotNone(dec_no_frame.stopped_by)
