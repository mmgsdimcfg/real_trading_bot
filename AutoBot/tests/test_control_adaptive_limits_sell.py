# -*- coding: utf-8 -*-
"""Focused tests for per-strategy adaptive exit config, live/paper order limits, and independent sell settings."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("AUTO_TRADING_LIVE_OVERRIDES", "0")

_LIVE_DIR = Path(__file__).resolve().parents[1] / "live_trading"
if str(_LIVE_DIR) not in sys.path:
    sys.path.insert(0, str(_LIVE_DIR))

import r001_define_config as r001  # noqa: E402
import r016_control as r016  # noqa: E402
import r024_adaptive_exit as r024  # noqa: E402
import r027_exit_live as r027  # noqa: E402
import r037_paper_adaptive_exit as r037  # noqa: E402
from types import SimpleNamespace
import r006_sell_conditions as r006
import r022_edge_only as r022  # noqa: E402
import r029_vwap_trade as r029  # noqa: E402
import r033_rule_paper as r033  # noqa: E402


class AdaptiveConfigAndValidationTests(unittest.TestCase):
    def test_adaptive_exit_config_for_each_strategy_and_crash_open_cap(self):
        with (
            patch.object(r001, "EDGE_ADAPTIVE_TP_NORMAL_1_PCT", 2.5),
            patch.object(r001, "EDGE_ADAPTIVE_TP_NORMAL_2_PCT", 3.5),
            patch.object(r001, "EDGE_ADAPTIVE_TP_NORMAL_3_PCT", 4.5),
            patch.object(r001, "EDGE_ADAPTIVE_SL_MIN_PCT", 1.8),
            patch.object(r001, "EDGE_ADAPTIVE_SL_MAX_PCT", 2.8),
            patch.object(r001, "EDGE_CRASH_OPEN_SL_PCT", 1.5),
            patch.object(r001, "VWAP_ADAPTIVE_TP_SURGE_1_PCT", 3.2),
            patch.object(r001, "VWAP_ADAPTIVE_TP_SURGE_2_PCT", 4.2),
            patch.object(r001, "VWAP_ADAPTIVE_TP_SURGE_3_PCT", 5.2),
        ):
            rule_cfg = r024.adaptive_exit_config_for("rule")
            self.assertEqual(rule_cfg.tp_normal_pct, (2.0, 3.0, 4.0))
            edge_cfg = r024.adaptive_exit_config_for("edge", crash_open=True)
            self.assertEqual(edge_cfg.tp_normal_pct, (2.5, 3.5, 4.5))
            self.assertAlmostEqual(edge_cfg.sl_min_pct, 1.5)
            self.assertAlmostEqual(edge_cfg.sl_max_pct, 1.5)
            vwap_cfg = r024.adaptive_exit_config_for("vwap")
            self.assertEqual(vwap_cfg.tp_surge_pct, (3.2, 4.2, 5.2))

    def test_r016_validate_strategy_settings_and_independent_sell_gates(self):
        bad_mono = r016.validate_strategy_settings(
            {"RULE_ADAPTIVE_TP_NORMAL_1_PCT": 4.0, "RULE_ADAPTIVE_TP_NORMAL_2_PCT": 3.0},
            {},
        )
        self.assertIn("RULE_ADAPTIVE_TP_NORMAL_1_PCT", bad_mono)
        self.assertIn("RULE_ADAPTIVE_TP_NORMAL_2_PCT", bad_mono)

        bad_sl = r016.validate_strategy_settings(
            {"EDGE_ADAPTIVE_SL_MIN_PCT": 3.0, "EDGE_ADAPTIVE_SL_MAX_PCT": 2.0},
            {},
        )
        self.assertIn("EDGE_ADAPTIVE_SL_MIN_PCT", bad_sl)

        zero_bounds_ok = r016.validate_strategy_settings(
            {"VWAP_TRADE_TP_PCT": 0.0, "VWAP_TRADE_SL_PCT": 0.0, "VWAP_TRADE_HORIZON_MIN": 0},
            {},
        )
        self.assertEqual(zero_bounds_ok, {})

        rej_edge = r016.validate_edge_live(
            paths=r016.default_paths(),
            accepted=            {"EDGE_AUTO_SELL_MODE": "stop_only"},
            overrides={"EDGE_LIVE_ORDERS": True, "EDGE_ONLY_MODE": "paper", "EDGE_AUTO_SELL_MODE": "all"},
        )
        self.assertIn("EDGE_AUTO_SELL_MODE", rej_edge)

        rej_vwap = r016.validate_vwap_live(
            {"VWAP_AUTO_SELL_MODE": "off"},
            {"VWAP_TRADE_LIVE_ORDERS": True, "VWAP_TRADE_MODE": "paper", "VWAP_AUTO_SELL_MODE": "all"},
        )
        self.assertIn("VWAP_AUTO_SELL_MODE", rej_vwap)

        # Changing rule's AUTO_SELL_MODE does NOT reject Edge/VWAP live
        self.assertEqual(
            r016.validate_edge_live({"AUTO_SELL_MODE": "off"}, {"EDGE_LIVE_ORDERS": True, "EDGE_ONLY_MODE": "paper", "EDGE_AUTO_SELL_MODE": "all"}, r016.default_paths()),
            {},
        )
        self.assertEqual(
            r016.validate_vwap_live({"AUTO_SELL_MODE": "off"}, {"VWAP_TRADE_LIVE_ORDERS": True, "VWAP_TRADE_MODE": "paper", "VWAP_AUTO_SELL_MODE": "all"}),
            {},
        )


class PaperAdaptiveAndLimitsTests(unittest.TestCase):
    def test_paper_adaptive_tracker_partial_tp_and_sl_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = r024.ExitConfig(
                tp_normal_pct=(2.0, 3.0, 4.0),
                tp_surge_pct=(3.0, 4.0, 5.0),
                sl_min_pct=1.2,
                sl_max_pct=2.0,
            )
            tracker = r037.PaperAdaptiveExitTracker("vwap", root / "ticks", root / "data", root / "out", "20261217", cfg)
            t0 = datetime(2026, 12, 17, 9, 10, 0)
            # +2.6% triggers first partial TP in normal regime
            act = tracker.evaluate("005930", 10000.0, t0, 10, datetime(2026, 12, 17, 9, 11, 0), 10260.0)
            self.assertIsNotNone(act)
            self.assertFalse(act.all_remaining)
            self.assertGreater(act.qty, 0)
            tracker.mark_filled(act.key, act.intent, act.qty, datetime(2026, 12, 17, 9, 11, 0))
            self.assertTrue(tracker.ckpt_path.is_file())

            # Hard stop loss below sl_max_pct on a fresh position closes all remaining shares
            t1 = datetime(2026, 12, 17, 9, 20, 0)
            sl_act = tracker.evaluate("000660", 10000.0, t1, 5, datetime(2026, 12, 17, 9, 21, 0), 9780.0)
            self.assertIsNotNone(sl_act)
            self.assertTrue(sl_act.all_remaining)
            self.assertEqual(sl_act.qty, 5)
            self.assertIn("STOP_INITIAL", sl_act.reason)

    def test_edge_and_vwap_paper_daily_loss_limit_blocks_new_buys(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            from test_r029_vwap_trade import P, NOW, bars, RISING, tick
            from test_r022_edge_only import FakeModel
            for runner in (
                r022.EdgeOnlyRunner(root, root, root, "20261127", print, None, model=FakeModel(0.6),
                                    min_prob=0.45, max_positions=3, max_entries=10, daily_loss_krw=10000),
                r029.VwapPaperRunner(root, "20261127", print, P, lambda *_: tick(), daily_loss_krw=10000),
            ):
                runner.daily_realized_krw = -10000
                with patch.object(runner, "_stage") as stage, patch.object(runner, "_check_entry") as enter:
                    runner.on_symbol("005930", "test", NOW, bars(RISING), 103.1)
                    stage.assert_any_call("005930", "limit")
                    enter.assert_not_called()

    def test_r016_paper_summary_reads_jsonl_with_partial_and_exit_net_krw(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "vwap_paper_20261217.jsonl"
            p.write_text(
                "\n".join(
                    [
                        '{"event":"ENTRY","ts":"2026-12-17T09:10:00","code":"005930","entry":10000,"qty":10}',
                        '{"event":"PARTIAL","ts":"2026-12-17T09:12:00","code":"005930","px":10250,"frac":0.3,"rem_qty":7,"net_krw":700}',
                        '{"event":"EXIT","ts":"2026-12-17T09:15:00","code":"005930","exit":10400,"net_pct":3.1,"net_krw":2500,"reason":"tp"}',
                    ]
                ),
                encoding="utf-8",
            )
            summary = r016._summarize_paper_ledger(p, is_rule=False)
            self.assertIsNotNone(summary)
            self.assertEqual(summary["held"], [])
            self.assertEqual(summary["today"]["entries"], 1)
            self.assertAlmostEqual(summary["today"]["realized"], 3200.0)


class LiveIndependenceAndRuleLimitsTests(unittest.TestCase):
    def test_rule_daily_count_and_last_order_guard(self):
        import r003_trade_live_execute as live
        with tempfile.TemporaryDirectory() as td, patch.object(live, "LIVE_RUNTIME_DIR", Path(td)), \
                patch.object(live, "LIVE_STATE_DIR", Path(td)), patch.object(live, "save_today_buy_codes"):
            live.save_live_state({"rule_entries_today": 5}, "20261217")
            self.assertEqual(live.load_live_state("20261217")["rule_entries_today"], 5)
            self.assertEqual(live.load_live_state("20261218").get("rule_entries_today", 0), 0)
        with patch.object(live, "TRADING_STRATEGY_MODE", "normal"), patch.object(r001, "RULE_LIVE_MAX_ENTRIES_PER_DAY", 5):
            for mode, entries in [("all", 5), ("stop_only", 0), ("off", 0), ("all", -1)]:
                api = SimpleNamespace(dry_run=False, live_state={"rule_entries_today": entries})
                with patch.object(live, "auto_sell_mode", return_value=mode):
                    self.assertFalse(live.TradingAPI.place_buy_order(api, "005930", 10000, 1, datetime.now(), False, "regular"))

    def test_r003_independent_sell_modes_scopes_day_close_and_r027_prefixes(self):
        import r003_trade_live_execute as r003  # noqa: E402
        import r005_buy_conditions as r005  # noqa: E402

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with (
                patch.object(r001, "AUTO_SELL_MODE", "off"),
                patch.object(r001, "EDGE_AUTO_SELL_MODE", "all"),
                patch.object(r001, "VWAP_AUTO_SELL_MODE", "stop_only"),
                patch.object(r001, "AUTO_SELL_SCOPE", "bot_only"),
                patch.object(r001, "EDGE_AUTO_SELL_SCOPE", "all"),
                patch.object(r001, "VWAP_AUTO_SELL_SCOPE", "bot_only"),
                patch.object(r001, "DAY_CLOSE_ENABLED", False),
                patch.object(r001, "EDGE_DAY_CLOSE_ENABLED", True),
                patch.object(r001, "VWAP_DAY_CLOSE_ENABLED", False),
                patch.object(r006, "AUTO_SELL_MODE", "off"),
                patch.object(r003, "EXIT_ENGINE_MODE", "live"),
                patch.object(r003, "LIVE_RUNTIME_DIR", root),
                patch.object(r003, "DAY_CLOSE_ENABLED", False),
            ):
                self.assertEqual(r003._side_sell_mode("rule"), "off")
                self.assertEqual(r003._side_sell_mode("edge"), "all")
                self.assertEqual(r003._side_sell_mode("vwap"), "stop_only")
                self.assertEqual(r003._side_sell_scope("edge"), "all")
                self.assertEqual(r003._side_sell_scope("vwap"), "bot_only")
                self.assertFalse(r003.day_close_on("rule"))
                self.assertTrue(r003.day_close_on("edge"))
                self.assertFalse(r003.day_close_on("vwap"))

                with patch.object(r001, "VWAP_AUTO_SELL_MODE", "all"):
                    mgrs = r003._make_side_exit_managers("20261217", {})
                self.assertEqual(set(mgrs.keys()), {"edge", "vwap"})
                self.assertEqual(mgrs["edge"].file_prefix, "exit_live_edge")
                self.assertEqual(mgrs["vwap"].file_prefix, "exit_live_vwap")
                self.assertIsInstance(mgrs["edge"], r027.LiveExitManager)

        # Rule live daily entry cap blocks once rule_entries_today reaches limit
        with (
            patch.object(r001, "MAX_OPEN_POSITIONS", 10),
            patch.object(r001, "RULE_LIVE_MAX_ENTRIES_PER_DAY", 5),
        ):
            ctx = SimpleNamespace(api=SimpleNamespace(live_state={"rule_entries_today": 5}),
                                  state=SimpleNamespace(traded_today=set()), norm_code="005930",
                                  symbol_label="test", log=lambda _: None)
            self.assertFalse(r005._008_max_open_positions(ctx))


if __name__ == "__main__":
    unittest.main()
