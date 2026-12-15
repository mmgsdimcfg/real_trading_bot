# -*- coding: utf-8 -*-
"""TRADING_STRATEGY_MODE="edge" (Edge-AI-only real trading, 2026-11-12): condition lists per mode, the buy signal
(_e09: regular session, fresh 1m frame, trigger, probability cut, fail-closed) and the sell rules (_e10 / _e11 / _e12)."""
import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))

import r005_buy_conditions as r005  # noqa: E402
import r006_sell_conditions as r006  # noqa: E402
import r011_edge_ai as r011  # noqa: E402

NOW = datetime(2026, 11, 12, 10, 0, 5)
REAL_EDGE_MODEL_LABEL = r006.edge_model_label


def bars(n=60, start="2026-11-12 09:01", last_close=None) -> pd.DataFrame:
    """End-labeled 1m bars ending at the bar the bot expects at NOW (10:00), gently rising."""
    idx = pd.date_range(start, periods=n, freq="1min")
    c = 10000.0 + np.arange(n) * 10.0
    if last_close is not None:
        c[-1] = last_close
    return pd.DataFrame({"open": c - 5, "high": c + 10, "low": c - 10, "close": c, "volume": 1000.0}, index=idx)


class ModeListsTest(unittest.TestCase):
    def test_edge_lists_and_precedence(self):
        # AUTO_SELL_MODE="all": the strategy mode's own sell list (the manual-sell modes are covered by test_auto_sell_mode)
        with mock.patch.object(r006, "AUTO_SELL_MODE", "all"):
            with mock.patch.object(r005, "TRADING_STRATEGY_MODE", "edge"), mock.patch.object(r006, "TRADING_STRATEGY_MODE", "edge"):
                for trigger_mode in ("triple", "legacy"):                       # edge wins over the triple trigger mode
                    with mock.patch.object(r005, "ENTRY_TRIGGER_MODE", trigger_mode):
                        self.assertIs(r005.active_buy_conditions(), r005.EDGE_BUY_CONDITIONS)
                self.assertIs(r006.active_sell_conditions(), r006.EDGE_SELL_CONDITIONS)
            self.assertIsNot(r005.active_buy_conditions(), r005.EDGE_BUY_CONDITIONS)      # default stays normal
            with mock.patch.object(r006, "EXIT_ENGINE_MODE", "shadow"):   # [2026-11-15] "live" -> ADAPTIVE (test_r027)
                self.assertIs(r006.active_sell_conditions(), r006._with_common_exit(r006.SELL_CONDITIONS))  # [2026-11-25] + the common exit bounds

    def test_edge_buy_keeps_the_safety_conditions_and_drops_the_strategy_filters(self):
        funcs = [c.func_name for c in r005.EDGE_BUY_CONDITIONS]
        self.assertEqual(funcs[:8], [c.func_name for c in r005.BUY_CONDITIONS[:8]])   # _001.._008 unchanged, same order
        self.assertEqual(funcs[8], "_e09_edge_ai_signal")
        self.assertEqual(funcs[9:], ["_023_affordable_buy_qty", "_024_fresh_live_price", "_025_orderbook_ask_not_thin"])
        nos = [c.no for c in r005.EDGE_BUY_CONDITIONS]
        self.assertEqual(nos, sorted(nos))

    def test_edge_sell_list(self):
        self.assertEqual([c.func_name for c in r006.EDGE_SELL_CONDITIONS],
                         ["_001_stale_live_price_guard", "_002_update_position_tracking", "_e10_edge_take_profit",
                          "_e11_edge_stop_loss", "_e12_edge_time_exit"])
        nos = [c.no for c in r006.EDGE_SELL_CONDITIONS]
        self.assertEqual(nos, sorted(nos))

    def test_defaults_match_the_model_label(self):
        self.assertEqual((r006.EDGE_TP_PCT, r006.EDGE_SL_PCT, r006.EDGE_MAX_HOLD_MINUTES), (0.020, 0.017, 60))

    def test_entry_time_shadow_is_off_in_edge_mode(self):
        with mock.patch.object(r005, "TRADING_STRATEGY_MODE", "edge"):
            self.assertFalse(r005.evaluate_entry_time_shadow(SimpleNamespace(), "x"))


class BuySignalTest(unittest.TestCase):
    def ctx(self, frame=None, session="regular", price=10600.0):
        logs: list[str] = []
        services = SimpleNamespace(
            classify_buy_session=lambda now: session,
            get_frame_1min=lambda code, now, nxt: bars() if frame is None else frame,
            fetch_prev_close=mock.Mock(return_value=9900.0),
            fetch_day_ref_prices=mock.Mock(return_value=(9950.0, 10000.0)),
        )
        c = SimpleNamespace(code="010060", symbol_label="010060_OCI홀딩스", current_dt=NOW, nxt_tradeable=False, price=price,
                            prev_close=None, day_open=None, day_vwap=None, config=None, services=services, log=logs.append,
                            trigger_flag=None, steps_text=None, trigger_reason=None, trigger_info=None, buy_reason=None)
        return c, logs

    def run_signal(self, c, prob=0.6, threshold=0.45, trigger=(True, "1MIN_BB_MID_GOLDEN_CROSS_LOOKBACK"), reason="pass", promoted=True):
        gate = mock.Mock()
        gate.model.meta = {"promoted": promoted}
        gate.evaluate.return_value = r011.EdgeAIDecision(True, prob, threshold, True, reason)
        with mock.patch.object(r005, "_edge_mode_gate", return_value=gate), \
                mock.patch.object(r011, "hybrid_trigger_with_context", lambda *a, **k: trigger):
            return r005._e09_edge_ai_signal(c), gate

    def test_buys_when_trigger_and_probability_pass(self):
        c, _ = self.ctx()
        ok, gate = self.run_signal(c)
        self.assertTrue(ok)
        self.assertEqual((c.trigger_flag, c.trigger_reason), ("P", "EDGE_AI_SIGNAL"))
        self.assertIn("EDGE_AI_SIGNAL_p=0.600_thr=0.450_1MIN_BB_MID_GOLDEN_CROSS_LOOKBACK_bar=10:00", c.buy_reason)
        self.assertEqual((c.prev_close, c.day_open, c.day_vwap), (9900.0, 9950.0, 10000.0))     # fetched for the features
        self.assertEqual(gate.evaluate.call_args.kwargs["trigger_info"], c.trigger_info)

    def test_an_unpromoted_model_never_buys(self):
        # [2026-11-27] r001 EDGE_LIVE_REQUIRE_PROMOTED: the probability passes, the model did not pass g014's promotion check
        c, logs = self.ctx()
        ok, _ = self.run_signal(c, promoted=False)
        self.assertFalse(ok)
        self.assertIn("EDGE_SIGNAL_MODEL_NOT_PROMOTED_p=0.600_thr=0.450", logs[-1])
        self.assertEqual(c.trigger_flag, "-")
        c, logs = self.ctx()
        self.assertFalse(self.run_signal(c, prob=0.40, promoted=False)[0])
        self.assertIn("EDGE_SIGNAL_LOW_PROB", logs[-1])                     # the probability is judged first
        with mock.patch.object(r005, "_edge_require_promoted", return_value=False):
            c, _ = self.ctx()
            self.assertTrue(self.run_signal(c, promoted=False)[0])

    def test_tick_cost_filter(self):
        # [2026-12-08] (user) r001 EDGE_MAX_TICK_PCT: off at 0; on, a trigger bar whose tick is >= that % of the close is rejected
        import r001_define_config as cfg
        tick = r011.tick_cost_over(10000.0, 0.01)                                   # 10 won at 10,000 = 0.1 %
        self.assertAlmostEqual(tick, 0.1)
        self.assertIsNone(r011.tick_cost_over(10000.0, 0.0))
        self.assertIsNone(r011.tick_cost_over(10000.0, 0.11))
        self.assertIsNone(r011.tick_cost_over(0.0, 0.1))
        self.assertEqual(cfg.EDGE_MAX_TICK_PCT, 0.0)                               # default off
        with mock.patch.object(cfg, "EDGE_MAX_TICK_PCT", 0.05):
            c, logs = self.ctx()
            ok, gate = self.run_signal(c)
            self.assertFalse(ok)
            self.assertIn("EDGE_SIGNAL_TICK_COST_", logs[-1])
            gate.evaluate.assert_not_called()                                      # judged before the model
        with mock.patch.object(cfg, "EDGE_MAX_TICK_PCT", 0.5):
            c, _ = self.ctx()
            self.assertTrue(self.run_signal(c)[0])

    def test_low_probability_is_rejected(self):
        c, logs = self.ctx()
        ok, _ = self.run_signal(c, prob=0.40)
        self.assertFalse(ok)
        self.assertIn("EDGE_SIGNAL_LOW_PROB_p=0.400_LT_0.450", logs[-1])
        self.assertEqual(c.trigger_flag, "-")

    def test_no_model_or_no_probability_never_buys(self):
        c, logs = self.ctx()
        gate = mock.Mock()
        gate.evaluate.return_value = r011.EdgeAIDecision(True, None, None, False, "fail_open:no_model")   # the normal filter would pass
        with mock.patch.object(r005, "_edge_mode_gate", return_value=gate), \
                mock.patch.object(r011, "hybrid_trigger_with_context", lambda *a, **k: (True, "T")):
            self.assertFalse(r005._e09_edge_ai_signal(c))
        self.assertIn("EDGE_SIGNAL_NO_PROB_fail_open:no_model", logs[-1])

    def test_exception_never_buys(self):
        c, logs = self.ctx()
        with mock.patch.object(r005, "_edge_mode_gate", side_effect=RuntimeError("boom")), \
                mock.patch.object(r011, "hybrid_trigger_with_context", lambda *a, **k: (True, "T")):
            self.assertFalse(r005._e09_edge_ai_signal(c))
        self.assertIn("EDGE_SIGNAL_ERROR_RuntimeError: boom", logs[-1])

    def test_rejects_without_a_trigger_outside_the_regular_session_and_on_a_stale_frame(self):
        c, logs = self.ctx()
        ok, gate = self.run_signal(c, trigger=(False, "NO_CROSS"))
        self.assertFalse(ok)
        self.assertIn("EDGE_SIGNAL_NO_TRIGGER | NO_CROSS", logs[-1])
        gate.evaluate.assert_not_called()
        c, logs = self.ctx(session="nxt_pre")
        self.assertFalse(self.run_signal(c)[0])
        self.assertIn("EDGE_SIGNAL_REGULAR_SESSION_ONLY", logs[-1])
        c, logs = self.ctx(frame=bars(55))                                   # last bar 09:55, expected 10:00
        self.assertFalse(self.run_signal(c)[0])
        self.assertIn("EDGE_SIGNAL_1MIN_FRAME_STALE", logs[-1])
        c, logs = self.ctx(frame=None)
        c.services.get_frame_1min = lambda *a: None
        self.assertFalse(self.run_signal(c)[0])
        self.assertIn("EDGE_SIGNAL_1MIN_FRAME_UNAVAILABLE", logs[-1])

    def test_rejects_when_the_bar_or_the_live_price_is_below_the_1m_mid(self):
        c, logs = self.ctx(frame=bars(last_close=9000.0), price=9000.0)
        self.assertFalse(self.run_signal(c)[0])
        self.assertIn("EDGE_SIGNAL_NO_TRIGGER_BELOW_1MIN_MID", logs[-1])
        c, logs = self.ctx(price=10000.0)                                    # bar closed above the mid, live price fell under it
        self.assertFalse(self.run_signal(c)[0])
        self.assertIn("EDGE_SIGNAL_LIVE_BELOW_1MIN_MID", logs[-1])

    def test_the_gate_of_edge_mode_is_always_enforced_with_the_edge_cut(self):
        with mock.patch.object(r005, "_EDGE_MODE_GATE", None), mock.patch.object(r005, "EDGE_ONLY_MIN_PROB", 0.5):
            gate = r005._edge_mode_gate(None)
            self.assertEqual((gate.mode, gate.min_prob_override), ("gate", 0.5))
            self.assertIs(r005._edge_mode_gate(None), gate)


class _Api:
    def __init__(self, ok=True):
        self.orders, self.ok = [], ok

    def place_sell_order(self, code, qty, now, reason, nxt, price=None, code_name=None):
        self.orders.append((qty, reason))
        return self.ok


class SellRulesTest(unittest.TestCase):
    ENTRY = 10000.0

    def setUp(self):
        # [2026-12-06] the edge exits follow the model meta of the runtime; the tests use the fallback values unless they patch it
        p = mock.patch.object(r006, "edge_model_label", return_value=None)
        p.start()
        self.addCleanup(p.stop)

    def ctx(self, price, held_min=5.0, api=None):
        api = api or _Api()
        logs: list[str] = []
        c = SimpleNamespace(
            code="010060", name="OCI홀딩스", symbol_label="010060_OCI홀딩스", current_dt=NOW, nxt_tradeable=False,
            pos={"quantity": 7, "entry_quantity": 7, "buy_time": NOW - timedelta(minutes=held_min)}, price=price, api=api,
            date_str="20261112", log=logs.append, entry_price=self.ENTRY, pnl_pct=price / self.ENTRY - 1,
            peak_pnl_pct=max(0.0, price / self.ENTRY - 1), bar_time=None, state=SimpleNamespace(signal_sell_bar={}))
        return c, api, logs

    def test_exits_come_from_the_model_label(self):
        # [2026-12-06] the Edge AI exits = the label of the model in use (g062's choice, trained by g014); the app's EDGE_ONLY_*
        # values are gone. No readable meta -> EDGE_TP_PCT / EDGE_SL_PCT / EDGE_MAX_HOLD_MINUTES (safety value).
        self.assertEqual(r006.edge_exit_values(), (r006.EDGE_TP_PCT, r006.EDGE_SL_PCT, float(r006.EDGE_MAX_HOLD_MINUTES)))
        with mock.patch.object(r006, "edge_model_label", return_value={"tp": 1.5, "sl": 1.54, "horizon": 90.0}):
            self.assertEqual(r006.edge_exit_values(), (0.015, 0.0154, 90.0))
            c, api, _ = self.ctx(10149.0)
            self.assertFalse(r006._e10_edge_take_profit(c))
            c, api, _ = self.ctx(10150.0)
            self.assertTrue(r006._e10_edge_take_profit(c))
            self.assertEqual(api.orders, [(7, "EDGE_TP_1.5PCT")])
            c, api, _ = self.ctx(10000.0, held_min=91.0)
            with mock.patch.object(r006, "edge_time_exit_on", return_value=True):
                self.assertTrue(r006._e12_edge_time_exit(c))
            self.assertEqual(api.orders, [(7, "EDGE_TIME_90MIN")])
            c, api, _ = self.ctx(9847.0)                                     # -1.53%: kept
            self.assertFalse(r006._e11_edge_stop_loss(c))
            c, api, _ = self.ctx(9846.0)                                     # -1.54%
            self.assertTrue(r006._e11_edge_stop_loss(c))
            self.assertEqual(api.orders, [(7, "EDGE_SL_1.54PCT")])

    def test_model_label_reads_the_trade_meta_first(self):
        import json
        import tempfile

        import r001_define_config as r001
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "trade").mkdir()
            (base / "current_meta.json").write_text(json.dumps({"label": {"tp": 2, "sl": 1.77, "horizon": 400}}), encoding="utf-8")
            with mock.patch.object(r001, "EDGE_AI_DIR", base, create=True),                     mock.patch.dict(r006._EDGE_LABEL_CACHE, {"key": None, "label": None}):
                self.assertEqual(REAL_EDGE_MODEL_LABEL(), {"tp": 2.0, "sl": 1.77, "horizon": 400.0})
                (base / "trade" / "current_meta.json").write_text(json.dumps({"label": {"tp": 3, "sl": 1.27, "horizon": 300}}),
                                                                  encoding="utf-8")
                self.assertEqual(REAL_EDGE_MODEL_LABEL(), {"tp": 3.0, "sl": 1.27, "horizon": 300.0})
                (base / "trade" / "current_meta.json").write_text(json.dumps({"label": {"tp": 0, "sl": "x"}}), encoding="utf-8")
                self.assertIsNone(REAL_EDGE_MODEL_LABEL())

    def test_take_profit_sells_everything_at_two_percent(self):
        c, api, logs = self.ctx(10199.0)
        self.assertFalse(r006._e10_edge_take_profit(c))
        c, api, logs = self.ctx(10200.0)                                     # exactly +2.0% (float noise must not miss it)
        self.assertTrue(r006._e10_edge_take_profit(c))
        self.assertEqual(api.orders, [(7, "EDGE_TP_2.0PCT")])
        self.assertTrue(any("[SELL TRIGGER]" in m and "EDGE_TP_2.0PCT" in m for m in logs))

    def test_stop_loss_sells_everything_at_minus_one_point_seven(self):
        c, api, _ = self.ctx(9831.0)
        self.assertFalse(r006._e11_edge_stop_loss(c))
        c, api, _ = self.ctx(9830.0)
        self.assertTrue(r006._e11_edge_stop_loss(c))
        self.assertEqual(api.orders, [(7, "EDGE_SL_1.7PCT")])

    def test_time_exit_after_sixty_minutes(self):
        with mock.patch.object(r006, "edge_time_exit_on", return_value=True):
            c, api, _ = self.ctx(10050.0, held_min=59.5)
            self.assertFalse(r006._e12_edge_time_exit(c))
            c, api, _ = self.ctx(10050.0, held_min=60.0)
            self.assertTrue(r006._e12_edge_time_exit(c))
            self.assertEqual(api.orders, [(7, "EDGE_TIME_60MIN")])

    def test_time_exit_off_by_default(self):
        # [2026-12-08] (user) r001 EDGE_TIME_EXIT = False: no time exit, tp / sl / the close only
        import r001_define_config as cfg
        self.assertFalse(cfg.EDGE_TIME_EXIT)
        self.assertFalse(r006.edge_time_exit_on())
        c, api, _ = self.ctx(10050.0, held_min=600.0)
        self.assertFalse(r006._e12_edge_time_exit(c))
        self.assertEqual(api.orders, [])

    def test_a_failed_order_still_stops_the_tick_and_is_retried_next_tick(self):
        c, api, _ = self.ctx(10300.0, api=_Api(ok=False))
        self.assertTrue(r006._e10_edge_take_profit(c))
        self.assertTrue(r006._e10_edge_take_profit(c))
        self.assertEqual(len(api.orders), 2)

    def test_order_of_the_rules_inside_the_list(self):
        # a position that is both past its time limit and in profit beyond the target takes the profit rule first
        c, api, _ = self.ctx(10300.0, held_min=120.0)
        for cond in r006.EDGE_SELL_CONDITIONS[2:]:
            if cond.run(c):
                break
        self.assertEqual(api.orders, [(7, "EDGE_TP_2.0PCT")])


class PaperSkipTest(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_paper_runner_is_not_started_while_the_real_mode_is_edge(self):
        import r003_trade_live_execute as r003
        logs: list[str] = []
        with mock.patch.object(r003, "EDGE_ONLY_MODE", "paper"), mock.patch.object(r003, "TRADING_STRATEGY_MODE", "edge"), \
                mock.patch.object(r003, "log", logs.append), mock.patch.object(r003, "LIVE_RUNTIME_DIR", self.out):
            self.assertIsNone(r003._make_edge_only_runner("20261112"))
        self.assertIn("paper mode skipped", logs[-1])
        with mock.patch.object(r003, "EDGE_ONLY_MODE", "off"), mock.patch.object(r003, "LIVE_RUNTIME_DIR", self.out):
            self.assertIsNone(r003._make_edge_only_runner("20261112"))

    def test_paper_off_with_open_positions_starts_a_close_only_runner(self):
        # [2026-11-25] switching paper trading off must not strand today's open paper positions
        import json
        import r003_trade_live_execute as r003
        import r022_edge_only as r022
        f = self.out / "edge_only_20261112.jsonl"
        rows = [
            {"event": "ENTRY", "code": "010060", "ts": "2026-11-12T09:30:05", "entry": 10310, "tp_px": 10516, "sl_px": 10135, "horizon": 60},
            {"event": "ENTRY", "code": "010061", "ts": "2026-11-12T09:31:05", "entry": 10310, "tp_px": 10516, "sl_px": 10135, "horizon": 60},
            {"event": "EXIT", "code": "010061", "ts": "2026-11-12T09:40:05", "reason": "tp", "net_pct": 1.7},
        ]
        f.write_text("\n".join(json.dumps(x) for x in rows) + "\n", encoding="utf-8")
        self.assertEqual(r022.open_codes_in(f), {"010060"})
        self.assertEqual(r022.open_codes_in(self.out / "none.jsonl"), set())
        logs: list[str] = []
        import r001_define_config as cfg
        # [2026-12-02] METHOD_OFF_HOLDS False = the earlier behaviour (OFF still closes today's open paper positions)
        with mock.patch.object(r003, "EDGE_ONLY_MODE", "off"), mock.patch.object(r003, "LIVE_RUNTIME_DIR", self.out), \
                mock.patch.object(r003, "log", logs.append), mock.patch.object(r022.r011, "EdgeAIModel", mock.Mock()), \
                mock.patch.object(r003, "TRADING_STRATEGY_MODE", "normal"), mock.patch.object(cfg, "METHOD_OFF_HOLDS", False):
            runner = r003._make_edge_only_runner("20261112")
        # [2026-12-02] (user 2026-12-02: OFF = no buy and no sell) METHOD_OFF_HOLDS True: no close-only runner
        with mock.patch.object(r003, "EDGE_ONLY_MODE", "off"), mock.patch.object(r003, "LIVE_RUNTIME_DIR", self.out), \
                mock.patch.object(r003, "log", logs.append), mock.patch.object(r022.r011, "EdgeAIModel", mock.Mock()), \
                mock.patch.object(r003, "TRADING_STRATEGY_MODE", "normal"), mock.patch.object(cfg, "METHOD_OFF_HOLDS", True):
            self.assertIsNone(r003._make_edge_only_runner("20261112"))
        self.assertIsNotNone(runner)
        self.assertTrue(runner.close_only)
        self.assertEqual(sorted(runner.positions), ["010060"])
        self.assertTrue(any("closing today's 1 open paper position" in x for x in logs))


    def test_post_close_start_settles_today_before_the_off_guard(self):
        # [2026-12-15] (user: 가상은 항상 당일 정산, Codex 91) Edge AI off + METHOD_OFF_HOLDS, started after today's close: today's open
        # paper position is closed at today's close (the KRX quote without a tick file), no runner is made
        import json
        from datetime import datetime as _dt
        import r003_trade_live_execute as r003
        import r022_edge_only as r022
        import r001_define_config as cfg

        class _Now(_dt):
            @classmethod
            def now(cls, tz=None):
                return _dt(2026, 11, 12, 20, 30)

        f = self.out / "edge_only_20261112.jsonl"
        f.write_text(json.dumps({"event": "ENTRY", "code": "010060", "ts": "2026-11-12T09:30:05", "entry": 10310, "tp_px": 10516,
                                 "sl_px": 10135, "horizon": 60}) + "\n", encoding="utf-8")
        with mock.patch.object(r003, "EDGE_ONLY_MODE", "off"), mock.patch.object(r003, "LIVE_RUNTIME_DIR", self.out), \
                mock.patch.object(r003, "log", lambda m: None), mock.patch.object(r003, "TRADING_STRATEGY_MODE", "normal"), \
                mock.patch.object(cfg, "METHOD_OFF_HOLDS", True), mock.patch.object(cfg, "TICK_DATA_DIR", self.out / "ticks"), \
                mock.patch.object(r003, "_krx_quote_for_paper", lambda c: 10450.0), mock.patch.object(r022, "datetime", _Now):
            self.assertIsNone(r003._make_edge_only_runner("20261112"))
        ex = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if '"EXIT"' in x]
        self.assertEqual([(r["reason"], r["exit"], r["fill"]) for r in ex], [("close_missed", 10450.0, "quote")])


    def test_books_without_a_runner_close_when_the_close_passes_in_the_loop(self):
        # [2026-12-15] (Codex 92) started intraday with the method off (METHOD_OFF_HOLDS: no runner): nothing before 15:32, closed
        # once the loop passes it (no restart); a book with a runner is left to it; the 15:30 final end waits for 15:32
        import json
        from datetime import datetime as _dt
        import r003_trade_live_execute as r003
        import r022_edge_only as r022
        import r001_define_config as cfg
        clock = {"now": _dt(2026, 11, 12, 14, 0)}

        class _Now(_dt):
            @classmethod
            def now(cls, tz=None):
                return clock["now"]

        def entry(code):
            return json.dumps({"event": "ENTRY", "code": code, "ts": "2026-11-12T09:30:05", "entry": 10310, "nxt": False}) + "\n"

        (self.out / "edge_only_20261112.jsonl").write_text(entry("010060"), encoding="utf-8")
        (self.out / "vwap_paper_20261112.jsonl").write_text(entry("010061"), encoding="utf-8")
        slept: list[float] = []

        def sleep(s):
            slept.append(s)
            clock["now"] = clock["now"] + __import__("datetime").timedelta(seconds=s)

        with mock.patch.object(r003, "LIVE_RUNTIME_DIR", self.out), mock.patch.object(r003, "log", lambda m: None), \
                mock.patch.object(cfg, "TICK_DATA_DIR", self.out / "ticks"), mock.patch.object(r003, "_paper_settle_at", {}), \
                mock.patch.object(r003, "_krx_quote_for_paper", lambda c: 10450.0), mock.patch.object(r022, "datetime", _Now), \
                mock.patch.object(r003, "datetime", _Now), mock.patch.object(r003.time, "sleep", sleep):
            self.assertEqual(r003._settle_paper_books_without_runner("20261112", None, None), 0)          # 14:00
            clock["now"] = _dt(2026, 11, 12, 15, 40)
            self.assertEqual(r003._settle_paper_books_without_runner("20261112", None, None), 0)          # within 60 s
            r003._paper_settle_at.clear()
            # the VWAP book has a runner: only the Edge AI book is settled here
            self.assertEqual(r003._settle_paper_books_without_runner("20261112", None, object()), 1)
            self.assertEqual(r022.open_codes_in(self.out / "edge_only_20261112.jsonl"), set())
            self.assertEqual(r022.open_codes_in(self.out / "vwap_paper_20261112.jsonl"), {"010061"})
            # final end at 15:30 (regular only): waits for 15:32, then closes
            clock["now"] = _dt(2026, 11, 12, 15, 30, 10)
            self.assertEqual(r003._settle_paper_books_without_runner("20261112", object(), None, final=True, wait_s=150.0), 1)
            self.assertEqual(len(slept), 1)
            self.assertTrue(110 <= slept[0] <= 112)
            self.assertEqual(r022.open_codes_in(self.out / "vwap_paper_20261112.jsonl"), set())


    def test_nxt_holding_without_runner_closes_at_the_regular_end_when_nxt_is_not_run(self):
        # [2026-12-15] (Codex 93) NXT sessions off, an NXT paper holding, no runner, 15:30 final end: one regular-close EXIT
        import json
        from datetime import datetime as _dt
        import r003_trade_live_execute as r003
        import r022_edge_only as r022
        import r001_define_config as cfg
        clock = {"now": _dt(2026, 11, 12, 15, 30, 5)}

        class _Now(_dt):
            @classmethod
            def now(cls, tz=None):
                return clock["now"]

        def sleep(s):
            clock["now"] = clock["now"] + __import__("datetime").timedelta(seconds=s)

        f = self.out / "edge_only_20261112.jsonl"
        f.write_text(json.dumps({"event": "ENTRY", "code": "010060", "ts": "2026-11-12T09:30:05", "entry": 10310, "nxt": True}) + "\n",
                     encoding="utf-8")
        d = self.out / "ticks" / "20261112"
        d.mkdir(parents=True)
        from test_r022_collector import DAY, HEADER, row
        (d / "010060.csv").write_text(HEADER + "\n" + row("010060", "153001", 10200, 1, 1, "close_auction").replace(DAY, "20261112")
                                      + "\n", encoding="utf-8")
        with mock.patch.object(r003, "LIVE_RUNTIME_DIR", self.out), mock.patch.object(r003, "log", lambda m: None), \
                mock.patch.object(cfg, "TICK_DATA_DIR", self.out / "ticks"), mock.patch.object(r003, "_paper_settle_at", {}), \
                mock.patch.object(r003, "ENABLE_NXT_SESSION", False), mock.patch.object(r003, "_krx_quote_for_paper", lambda c: None), \
                mock.patch.object(r022, "datetime", _Now), mock.patch.object(r003, "datetime", _Now), \
                mock.patch.object(r003.time, "sleep", sleep):
            self.assertEqual(r003._settle_paper_books_without_runner("20261112", None, object(), final=True, wait_s=150.0), 1)
        ex = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if '"EXIT"' in x]
        self.assertEqual(len(ex), 1)
        self.assertEqual((ex[0]["ts"], ex[0]["nxt"], ex[0]["exit"], ex[0]["fill"]), ("2026-11-12T15:20:00", False, 10200, "auction"))


    def test_paper_nxt_open_follows_the_after_market_switch_only(self):
        # [2026-12-15] (Codex 94) 프리 on / 애프터 off: NXT holdings are not kept to 19:59:50 (as the runner's nxt_close)
        import r003_trade_live_execute as r003
        with mock.patch.object(r003, "ENABLE_NXT_SESSION", True), mock.patch.object(r003, "nxt_trading_for", lambda m: False), \
                mock.patch.object(r003, "nxt_pre_trading_for", lambda m: True):
            self.assertFalse(r003._paper_nxt_open("edge"))
        with mock.patch.object(r003, "ENABLE_NXT_SESSION", True), mock.patch.object(r003, "nxt_trading_for", lambda m: True):
            self.assertTrue(r003._paper_nxt_open("edge"))
        with mock.patch.object(r003, "ENABLE_NXT_SESSION", False), mock.patch.object(r003, "nxt_trading_for", lambda m: True):
            self.assertFalse(r003._paper_nxt_open("edge"))


if __name__ == "__main__":
    unittest.main()
