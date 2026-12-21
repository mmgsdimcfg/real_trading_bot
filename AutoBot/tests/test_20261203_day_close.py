# -*- coding: utf-8 -*-
"""[2026-12-03] the day's close follows 매매 시간 and 당일 청산 (user 2026-12-03): an NXT-tradeable side-strategy holding is closed at
19:59:50 (not 15:20) while orders go out in the NXT sessions, and watched / sold in the NXT session on NXT prices; DAY_CLOSE_ENABLED
False = no close at all (scheduled liquidation skipped, the side exits go on); the adaptive engine's 15:15 time exit follows it."""
from __future__ import annotations

import sys
import unittest
from datetime import datetime, time as dt_time, timedelta
from pathlib import Path
from unittest import mock

import pandas  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))
sys.path.insert(0, str(ROOT / "tests"))

try:
    import r003_trade_live_execute as r003  # noqa: E402
    import r024_adaptive_exit as r024  # noqa: E402
    import test_edge_live as tel  # noqa: E402
except ImportError:  # broker SDK missing on this machine
    r003 = None

D = datetime(2026, 11, 25)
at = lambda h, m, s=0: datetime.combine(D.date(), dt_time(h, m, s))   # noqa: E731


@unittest.skipIf(r003 is None, "r003 needs the broker SDK")
class DayCloseTest(unittest.TestCase):
    def setUp(self):
        tel.EdgeLiveTest.setUp(self)           # the same patched TradingAPI world as the edge live tests

    def tearDown(self):
        tel.EdgeLiveTest.tearDown(self)

    def manage(self, now, price=10_050.0, nxt=False, nxt_trading=True, day_close=True, edge_nxt=True):
        api = tel._api(tel.edge_state("005930", 10, 10_000), {"005930": {"quantity": 10, "buy_price": 10_000.0, "current_price": price}})
        r003._LAST_QUOTE_MKT["005930"] = "NX" if nxt else "J"           # where the price came from
        with mock.patch.object(r003, "fetch_live_price", return_value=price) as px, \
                mock.patch.object(r003, "auto_sell_mode", return_value="all"), \
                mock.patch.object(r003, "nxt_trading_enabled", return_value=nxt_trading), \
                mock.patch.object(r003, "EDGE_NXT_TRADING", edge_nxt), \
                mock.patch.object(__import__("r001_define_config"), "EDGE_DAY_CLOSE_ENABLED", day_close), \
                mock.patch.object(r003, "edge_exit_values", return_value=(0.02, 0.017, 6000.0)), \
                mock.patch.object(api, "_refresh_bot_fills", return_value=True), \
                mock.patch.object(api, "place_sell_order", return_value=True) as sell:
            r003._edge_live_manage(api, "005930", "삼성전자", now, nxt)
        r003._LAST_QUOTE_MKT.pop("005930", None)
        return sell, px

    def test_day_close_time(self):
        with mock.patch.object(r003, "nxt_trading_enabled", return_value=True):
            self.assertEqual(r003.day_close_time(True), r003.AFTERNOON_NXT_FORCE_EXIT)
            self.assertEqual(r003.day_close_time(False), r003.REGULAR_FORCE_EXIT)
        with mock.patch.object(r003, "nxt_trading_enabled", return_value=False):
            self.assertEqual(r003.day_close_time(True), r003.REGULAR_FORCE_EXIT)

    def test_regular_only_or_krx_symbol_closes_at_1520(self):
        sell, _ = self.manage(at(15, 20, 5), nxt=True, nxt_trading=False)
        self.assertEqual(sell.call_args[0][3], "EDGE_CLOSE_1520")
        sell, _ = self.manage(at(15, 20, 5), nxt=False, nxt_trading=True)
        self.assertEqual(sell.call_args[0][3], "EDGE_CLOSE_1520")

    def test_nxt_symbol_is_held_past_1520_and_closed_at_1959_on_nxt(self):
        sell, _ = self.manage(at(15, 20, 5), nxt=True)
        self.assertEqual(sell.call_count, 0)                                  # no 15:20 close, no other exit
        sell, px = self.manage(at(16, 30), price=9_700.0, nxt=True)          # after market: the stop loss on the NXT price
        self.assertEqual(sell.call_args[0][3], "EDGE_SL_1.70PCT")
        self.assertTrue(sell.call_args[0][4])                                  # an NXT order
        self.assertTrue(px.call_args[0][2])                                    # an NXT price
        sell, _ = self.manage(at(19, 59, 55), nxt=True)
        self.assertEqual(sell.call_args[0][3], "EDGE_CLOSE_1959")
        sell, _ = self.manage(at(16, 30), nxt=False)                           # a KRX-only symbol is not watched after the market
        self.assertEqual(sell.call_count, 0)

    def test_day_close_off_keeps_the_holding_and_its_exits(self):
        sell, _ = self.manage(at(15, 20, 5), day_close=False)
        self.assertEqual(sell.call_count, 0)
        sell, _ = self.manage(at(15, 20, 5), price=9_700.0, day_close=False)   # the stop loss still applies
        self.assertEqual(sell.call_args[0][3], "EDGE_SL_1.70PCT")

    def test_scheduled_liquidation_skipped_when_day_close_off(self):
        api = tel._api(tel.edge_state("000660", 0, 0), {"000660": {"quantity": 5, "buy_price": 100.0, "current_price": 101.0}})
        state: dict = {}
        with mock.patch.object(r003, "DAY_CLOSE_ENABLED", False), mock.patch.object(r003, "AUTO_SELL_MODE", "all"), \
                mock.patch.object(api, "place_sell_order", return_value=True) as sell:
            r003.run_scheduled_liquidations(at(15, 21), api, {"000660": False}, {"000660": "x"}, state, "20261125", {"000660"})
        self.assertEqual(sell.call_count, 0)
        self.assertTrue(state["day_close_off_logged"])


@unittest.skipIf(r003 is None, "r003 needs the broker SDK")
class CodexFixesTest(unittest.TestCase):
    """[2026-12-03 Codex review] the 19:59:50 close of a side holding, NXT prices for its price exits, the reprice cap, the 15:20 call"""

    def setUp(self):
        tel.EdgeLiveTest.setUp(self)

    def tearDown(self):
        tel.EdgeLiveTest.tearDown(self)

    def test_scheduler_closes_a_side_nxt_holding_at_1959_with_its_book_quantity(self):
        api = tel._api(tel.edge_state("005930", 4, 10_000, manual=6),
                       {"005930": {"quantity": 10, "buy_price": 10_000.0, "current_price": 10_100.0}})
        with mock.patch.object(r003, "DAY_CLOSE_ENABLED", True), mock.patch.object(r003, "AUTO_SELL_MODE", "all"), \
                mock.patch.object(r003, "nxt_trading_enabled", return_value=True), mock.patch.object(r003, "EDGE_NXT_TRADING", True), \
                mock.patch.object(r003, "fetch_live_price", return_value=10_100.0), \
                mock.patch.object(r003, "_fetch_bid_ask_price", return_value=(10_050.0, 10_100.0)), \
                mock.patch.object(r003, "datetime", wraps=datetime) as dtm, \
                mock.patch.object(api, "place_sell_order", return_value=True) as sell:
            dtm.now.return_value = at(19, 59, 51)
            r003.run_scheduled_liquidations(at(19, 59, 51), api, {"005930": True}, {}, {}, "20261125", set())
        args, kw = sell.call_args
        self.assertEqual((args[1], args[3], args[4], kw["strategy"]), (4, "EDGE_CLOSE_1959", True, r003.r023.EDGE))  # 4 = the book
        self.assertIsNotNone(kw["limit_price"])

    def test_auction_call_passes_the_nxt_flag(self):
        src = Path(r003.__file__).read_text(encoding="utf-8")
        self.assertIn("nxt_map[_ec] if _ec in nxt_map else is_nxt_tradeable(_ec)", src)

    def test_nxt_session_price_exit_needs_an_nxt_price(self):
        api = tel._api(tel.edge_state("005930", 10, 10_000), {"005930": {"quantity": 10, "buy_price": 10_000.0, "current_price": 9_700.0}})
        r003._LAST_QUOTE_MKT["005930"] = "J"                                    # the answer came from KRX = the KRX close
        with mock.patch.object(r003, "fetch_live_price", return_value=9_700.0), \
                mock.patch.object(r003, "auto_sell_mode", return_value="all"), \
                mock.patch.object(r003, "nxt_trading_enabled", return_value=True), \
                mock.patch.object(r003, "edge_exit_values", return_value=(0.02, 0.017, 6000.0)), \
                mock.patch.object(api, "_refresh_bot_fills", return_value=True), \
                mock.patch.object(api, "place_sell_order", return_value=True) as sell:
            r003._edge_live_manage(api, "005930", "삼성전자", at(16, 30), True)
        self.assertEqual(sell.call_count, 0)                                     # no stop loss on a KRX price after the market
        r003._LAST_QUOTE_MKT.pop("005930", None)

    def test_side_reprice_never_sells_more_than_the_book(self):
        api = tel._api(tel.edge_state("005930", 3, 10_000, manual=7),
                       {"005930": {"quantity": 10, "buy_price": 10_000.0}})
        pending = {"side": "sell", "strategy": r003.r023.EDGE, "quantity": 10, "reason": "EDGE_SL_1.70PCT", "order_no": "1"}
        api.pending_orders["005930"] = pending

        def sync(force=False):                       # [2026-12-21] a successful account read with today's counts (handover check)
            api._acct_seq = getattr(api, "_acct_seq", 0) + 1
            api._acct_today = api._listed_today = {"005930": (10, 0)}
        with mock.patch.object(api, "sync_positions_from_account", side_effect=sync), mock.patch.object(api, "sells_bot_quantity_only", return_value=False), \
                mock.patch.object(api, "_refresh_bot_fills", return_value=True), \
                mock.patch.object(r003, "get_order_spec", return_value={"exchange": "NXT"}), \
                mock.patch.object(r003, "_fetch_bid_ask_price", return_value=(9_800.0, 9_810.0)), \
                mock.patch.object(api, "_order_cash", return_value={"rt_cd": "0", "odno": "2"}) as order:
            api._resubmit_repriced_sell_order("005930", pending, at(16, 30))
        self.assertEqual(order.call_args.kwargs["ord_qty"], "3")


@unittest.skipIf(r003 is None, "r003 needs the broker SDK")
class ForceOffTest(unittest.TestCase):
    def test_engine_hook_and_wiring(self):
        eng = r024.ExitDecisionEngine()
        self.assertFalse(eng._force_skipped("005930"))                       # no hook: the 15:15 exit applies as before
        mgr = mock.Mock(engine=eng)
        r003._wire_force_off(mgr, lambda c: c == "005930")
        with mock.patch.object(r003, "nxt_trading_enabled", return_value=True), mock.patch.object(r003, "DAY_CLOSE_ENABLED", True):
            self.assertTrue(eng._force_skipped("005930"))                    # NXT symbol: closed at 19:59:50 instead
            self.assertFalse(eng._force_skipped("000660"))
        with mock.patch.object(r003, "nxt_trading_enabled", return_value=False), mock.patch.object(r003, "DAY_CLOSE_ENABLED", True):
            self.assertFalse(eng._force_skipped("005930"))                   # regular hours only: 15:15 as before
        with mock.patch.object(r003, "DAY_CLOSE_ENABLED", False):
            self.assertTrue(eng._force_skipped("000660"))                    # no day close at all
        eng.force_off = lambda c: 1 / 0
        self.assertFalse(eng._force_skipped("005930"))                       # an error keeps the time exit


if __name__ == "__main__":
    unittest.main()
