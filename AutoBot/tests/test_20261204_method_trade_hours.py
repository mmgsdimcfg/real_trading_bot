# -*- coding: utf-8 -*-
"""[2026-12-04] 매매 시간 per method (user 2026-12-04): r001 RULE_ / EDGE_ / VWAP_NXT_TRADING decide whether each method trades in the
NXT sessions - the rule new entries and closes, the side holdings' NXT exits and 19:59:50 close, the VWAP pre-market buy.
ENABLE_NXT_SESSION + ENABLE_NXT_TRADING stay the switch over all three."""
from __future__ import annotations

import sys
import unittest
from datetime import datetime, time as dt_time
from pathlib import Path
from unittest import mock

import pandas  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))
sys.path.insert(0, str(ROOT / "tests"))

import r001_define_config as r001  # noqa: E402

try:
    import r003_trade_live_execute as r003  # noqa: E402
    import test_edge_live as tel  # noqa: E402
except ImportError:  # broker SDK missing on this machine
    r003 = None

D = datetime(2026, 11, 25)
at = lambda h, m, s=0: datetime.combine(D.date(), dt_time(h, m, s))   # noqa: E731


def hours(rule=True, edge=False, vwap=False, session=True, trading=True):
    """r003's copies of the switches (r003 imports them from r001). [2026-12-09] a method on = 프리 and 애프터 both (the 12-04 meaning)"""
    return mock.patch.multiple(r003, ENABLE_NXT_SESSION=session, ENABLE_NXT_TRADING=trading,
                               RULE_NXT_TRADING=rule, EDGE_NXT_TRADING=edge, VWAP_NXT_TRADING=vwap,
                               RULE_NXT_PRE_TRADING=rule, EDGE_NXT_PRE_TRADING=edge, VWAP_NXT_PRE_TRADING=vwap)


class DefaultsTest(unittest.TestCase):
    def test_first_values_keep_todays_behaviour(self):
        # [2026-12-09] (user 2026-12-09) first values = 정규장 + 애프터 for every method (was: rule pre / after + regular, the
        # others regular only)
        for m in ("RULE", "EDGE", "VWAP"):
            self.assertTrue(getattr(r001, f"{m}_NXT_TRADING"), m)          # 애프터
            self.assertFalse(getattr(r001, f"{m}_NXT_PRE_TRADING"), m)     # 프리
            self.assertTrue(getattr(r001, f"{m}_REGULAR_TRADING"), m)      # 정규장
        self.assertTrue(hasattr(r001, "VWAP_LIVE_NXT_PRE"))      # kept so an old live_overrides.json still loads


@unittest.skipIf(r003 is None, "r003 needs the broker SDK")
class SwitchTest(unittest.TestCase):
    def test_nxt_trading_for_each_method(self):
        with hours(rule=True, edge=False, vwap=True):
            self.assertTrue(r003.nxt_trading_enabled())
            self.assertTrue(r003.nxt_trading_for("rule"))
            self.assertFalse(r003.nxt_trading_for("edge"))
            self.assertTrue(r003.nxt_trading_for("vwap"))
            self.assertTrue(r003.nxt_trading_for("unknown"))         # follows the rule strategy
        with hours(rule=False, edge=False, vwap=False):
            self.assertFalse(r003.nxt_trading_enabled())             # no method in the NXT sessions
        for session, trading in ((False, True), (True, False)):      # the switch over all three
            with hours(rule=True, edge=True, vwap=True, session=session, trading=trading):
                self.assertFalse(r003.nxt_trading_enabled())
                self.assertFalse(any(r003.nxt_trading_for(m) for m in ("rule", "edge", "vwap")))

    def test_day_close_time_follows_the_holding_method(self):
        with hours(rule=True, edge=False, vwap=True):
            self.assertEqual(r003.day_close_time(True), r003.AFTERNOON_NXT_FORCE_EXIT)            # rule (default)
            self.assertEqual(r003.day_close_time(True, "edge"), r003.REGULAR_FORCE_EXIT)
            self.assertEqual(r003.day_close_time(True, "vwap"), r003.AFTERNOON_NXT_FORCE_EXIT)
            self.assertEqual(r003.day_close_time(False, "vwap"), r003.REGULAR_FORCE_EXIT)         # KRX-only symbol
            self.assertFalse(r003.nxt_hold_session(at(16, 30), True, "edge"))
            self.assertTrue(r003.nxt_hold_session(at(16, 30), True, "vwap"))

    def test_rule_new_entries_in_the_nxt_sessions(self):
        with hours(rule=False, vwap=True):
            self.assertFalse(r003.is_new_entry_allowed(at(8, 20), True))
        with hours(rule=True, vwap=True):
            # [2026-12-09] RULE_NXT_NEW_ENTRY False (default): rule buys are regular-session only, RULE_NXT_TRADING or not
            with mock.patch.object(r003, "RULE_NXT_NEW_ENTRY", False):
                self.assertFalse(r003.is_new_entry_allowed(at(8, 20), True))
                self.assertFalse(r003.is_new_entry_allowed(at(16, 0), True))
                self.assertTrue(r003.is_new_entry_allowed(at(8, 20), True, r003.r023.VWAP))   # the side strategies keep theirs
            with mock.patch.object(r003, "RULE_NXT_NEW_ENTRY", True):
                self.assertTrue(r003.is_new_entry_allowed(at(8, 20), True))

    def test_side_entry_window_uses_its_own_hours(self):
        # [Codex review] r005 _001 asks is_new_entry_allowed: the side strategies are judged on their own 매매 시간
        with hours(rule=False, vwap=True):
            self.assertTrue(r003.is_new_entry_allowed(at(8, 20), True, r003.r023.VWAP))
            self.assertFalse(r003.is_new_entry_allowed(at(8, 20), True))
        with hours(rule=True, vwap=False):
            self.assertFalse(r003.is_new_entry_allowed(at(8, 20), True, r003.r023.VWAP))
        src = Path(r003.__file__).read_text(encoding="utf-8")
        self.assertIn("is_new_entry_allowed=lambda n, x: is_new_entry_allowed(n, x, strategy)", src)

    def test_vwap_pre_market_follows_the_vwap_hours_only(self):
        pre = at(8, 30)
        with hours(rule=True, vwap=False), mock.patch.object(r001, "VWAP_NXT_TRADING", False):
            self.assertFalse(r003._vwap_nxt_pre_now(r003.r023.VWAP, pre, True))   # rule NXT on does not open it
        with hours(rule=False, vwap=True), mock.patch.object(r001, "VWAP_NXT_TRADING", True):
            self.assertTrue(r003._vwap_nxt_pre_now(r003.r023.VWAP, pre, True))
            self.assertFalse(r003._vwap_nxt_pre_now(r003.r023.EDGE, pre, True))   # Edge AI live buys: regular session only


@unittest.skipIf(r003 is None, "r003 needs the broker SDK")
class SideHoldingTest(unittest.TestCase):
    def setUp(self):
        tel.EdgeLiveTest.setUp(self)

    def tearDown(self):
        tel.EdgeLiveTest.tearDown(self)

    def manage(self, now, edge_nxt, price=10_050.0):
        api = tel._api(tel.edge_state("005930", 10, 10_000), {"005930": {"quantity": 10, "buy_price": 10_000.0, "current_price": price}})
        r003._LAST_QUOTE_MKT["005930"] = "NX"
        with hours(rule=True, edge=edge_nxt), \
                mock.patch.object(r003, "fetch_live_price", return_value=price), \
                mock.patch.object(r003, "auto_sell_mode", return_value="all"), \
                mock.patch.object(r003, "DAY_CLOSE_ENABLED", True), \
                mock.patch.object(r003, "edge_exit_values", return_value=(0.02, 0.017, 6000.0)), \
                mock.patch.object(api, "_refresh_bot_fills", return_value=True), \
                mock.patch.object(api, "place_sell_order", return_value=True) as sell:
            r003._edge_live_manage(api, "005930", "삼성전자", now, True)
        r003._LAST_QUOTE_MKT.pop("005930", None)
        return sell

    def test_edge_regular_only_closes_an_nxt_symbol_at_1520(self):
        # the rule strategy trades the NXT sessions, Edge AI does not: its NXT-symbol holding closes at 15:20 on KRX
        sell = self.manage(at(15, 20, 5), edge_nxt=False)
        self.assertEqual(sell.call_args[0][3], "EDGE_CLOSE_1520")
        sell = self.manage(at(16, 30), edge_nxt=False, price=9_700.0)        # not watched after the market
        self.assertEqual(sell.call_count, 0)

    def test_edge_nxt_on_keeps_it_until_1959(self):
        sell = self.manage(at(15, 20, 5), edge_nxt=True)
        self.assertEqual(sell.call_count, 0)
        sell = self.manage(at(16, 30), edge_nxt=True, price=9_700.0)         # the stop loss on the NXT price
        self.assertEqual(sell.call_args[0][3], "EDGE_SL_1.70PCT")

    def test_1959_close_skips_a_method_that_does_not_trade_nxt(self):
        api = tel._api(tel.edge_state("005930", 4, 10_000), {"005930": {"quantity": 4, "buy_price": 10_000.0, "current_price": 10_100.0}})
        with hours(rule=True, edge=False), mock.patch.object(r003, "DAY_CLOSE_ENABLED", True), \
                mock.patch.object(r003, "AUTO_SELL_MODE", "all"), \
                mock.patch.object(r003, "fetch_live_price", return_value=10_100.0), \
                mock.patch.object(r003, "datetime", wraps=datetime) as dtm, \
                mock.patch.object(api, "place_sell_order", return_value=True) as sell:
            dtm.now.return_value = at(19, 59, 51)
            r003.run_scheduled_liquidations(at(19, 59, 51), api, {"005930": True}, {}, {}, "20261125", set())
        self.assertEqual(sell.call_count, 0)


@unittest.skipIf(r003 is None, "r003 needs the broker SDK")
class RuleCloseTest(unittest.TestCase):
    def setUp(self):
        tel.EdgeLiveTest.setUp(self)

    def tearDown(self):
        tel.EdgeLiveTest.tearDown(self)

    def close_1520(self, rule_nxt):
        api = tel._api(tel.edge_state("000660", 0, 0), {"000660": {"quantity": 5, "buy_price": 100.0, "current_price": 101.0}})
        with hours(rule=rule_nxt, edge=True, vwap=True), mock.patch.object(r003, "DAY_CLOSE_ENABLED", True), \
                mock.patch.object(r003, "AUTO_SELL_MODE", "all"), \
                mock.patch.object(r003, "_is_today_buy_position", return_value=True), \
                mock.patch.object(api, "has_pending_order", return_value=False), \
                mock.patch.object(api, "place_sell_order", return_value=True) as sell:
            r003.run_scheduled_liquidations(at(15, 20, 5), api, {"000660": True}, {"000660": "x"}, {}, "20261125", {"000660"})
        return sell

    def sell_after_market(self, rule_nxt, strategy=""):
        api = tel._api(tel.edge_state("005930", 5, 10_000), {"005930": {"quantity": 5, "buy_price": 10_000.0, "current_price": 10_100.0}})
        with hours(rule=rule_nxt, edge=True, vwap=True), \
                mock.patch.object(r003, "get_order_spec", return_value={"exchange": "NXT", "ord_dvsn": "00", "excg_id_dvsn_cd": "NXT"}), \
                mock.patch.object(api, "sells_bot_quantity_only", return_value=False), \
                mock.patch.object(api, "sync_positions_from_account"), mock.patch.object(api, "_in_cooldown", return_value=False), \
                mock.patch.object(r003, "_fetch_bid_ask_price", return_value=(10_050.0, 10_100.0)), \
                mock.patch.object(api, "_order_cash", return_value={"rt_cd": "1", "msg1": "test"}) as order,                 mock.patch.object(r003, "log") as lg:
            api.place_sell_order("005930", 5, at(16, 30), "X", True, price=10_100.0, strategy=strategy)
        self.order_calls = order.call_count                                   # never a real broker call in the test
        return any("RULE_NXT_OFF" in str(c.args[0]) for c in lg.call_args_list)

    def test_rule_sell_never_goes_to_nxt_when_rule_is_regular_only(self):
        # [Codex review] a missed 15:20 close seen after a restart in the after-market: no NXT order for the rule strategy
        self.assertTrue(self.sell_after_market(rule_nxt=False))                               # skipped before any order
        self.assertEqual(self.order_calls, 0)
        self.assertFalse(self.sell_after_market(rule_nxt=False, strategy=r003.r023.EDGE))     # Edge AI trades NXT
        self.assertFalse(self.sell_after_market(rule_nxt=True))

    def test_rule_regular_only_closes_its_nxt_symbol_at_1520(self):
        self.assertEqual(self.close_1520(rule_nxt=False).call_count, 1)    # even though Edge AI / VWAP trade the NXT sessions
        self.assertEqual(self.close_1520(rule_nxt=True).call_count, 0)     # deferred to the 19:59:50 NXT close


def sessions(m="vwap", pre=False, regular=True, after=True):
    """[2026-12-09] one method's 프리 / 정규장 / 애프터 (the other methods off) with the NXT switches over all three on"""
    up = m.upper()
    vals = {f"{x}_{k}": False for x in ("RULE", "EDGE", "VWAP") for k in ("NXT_TRADING", "NXT_PRE_TRADING")}
    vals.update({f"{x}_REGULAR_TRADING": True for x in ("RULE", "EDGE", "VWAP")})
    vals.update({f"{up}_NXT_PRE_TRADING": pre, f"{up}_REGULAR_TRADING": regular, f"{up}_NXT_TRADING": after})
    return mock.patch.multiple(r003, ENABLE_NXT_SESSION=True, ENABLE_NXT_TRADING=True, **vals)


@unittest.skipIf(r003 is None, "broker SDK missing")
class SessionSwitchTest(unittest.TestCase):
    """[2026-12-09] (user 2026-12-09) 매매 시간 = 프리 | 정규장 | 애프터 each: *_NXT_PRE_TRADING / *_REGULAR_TRADING / *_NXT_TRADING (= 애프터)"""

    def test_pre_and_after_are_separate(self):
        with sessions("vwap", pre=False, after=True):
            self.assertFalse(r003.nxt_session_trading_for("vwap", at(8, 20)))
            self.assertTrue(r003.nxt_session_trading_for("vwap", at(16, 0)))
            self.assertFalse(r003.nxt_session_trading_for("vwap", at(10, 0)))          # the regular session is not an NXT one
            self.assertFalse(r003.nxt_hold_session(at(8, 20), True, "vwap"))          # no pre-market sell either
            self.assertTrue(r003.nxt_hold_session(at(16, 0), True, "vwap"))
            self.assertEqual(r003.day_close_time(True, "vwap"), r003.AFTERNOON_NXT_FORCE_EXIT)
            self.assertFalse(r003.is_new_entry_allowed(at(8, 20), True, "vwap"))
            self.assertTrue(r003.is_new_entry_allowed(at(16, 0), True, "vwap"))
        with sessions("vwap", pre=True, after=False):
            self.assertTrue(r003.nxt_hold_session(at(8, 20), True, "vwap"))
            self.assertFalse(r003.nxt_hold_session(at(16, 0), True, "vwap"))
            self.assertEqual(r003.day_close_time(True, "vwap"), r003.REGULAR_FORCE_EXIT)   # no after-market: closed at 15:20
            self.assertTrue(r003.nxt_trading_enabled())                                # the pre-market alone keeps NXT orders on

    def test_regular_off_stops_new_buys_only(self):
        with sessions("vwap", regular=False):
            self.assertFalse(r003.is_new_entry_allowed(at(10, 0), True, "vwap"))
            self.assertTrue(r003.is_new_entry_allowed(at(10, 0), True, "edge"))        # the other methods keep theirs
            self.assertTrue(r003.regular_trading_for("edge"))
            # exits are not touched: the day close of a holding still follows 애프터
            self.assertEqual(r003.day_close_time(True, "vwap"), r003.AFTERNOON_NXT_FORCE_EXIT)
        with sessions("vwap", regular=True):
            self.assertTrue(r003.is_new_entry_allowed(at(10, 0), True, "vwap"))

    def test_start_log_text(self):
        with sessions("vwap", pre=False, regular=True, after=True):
            self.assertEqual(r003.trade_sessions_ko("vwap"), "정규장+애프터")
            self.assertEqual(r003.trade_sessions_ko("rule"), "정규장")
        with sessions("vwap", pre=False, regular=False, after=False):
            self.assertEqual(r003.trade_sessions_ko("vwap"), "없음")

    def test_paper_runner_follows_the_switches(self):
        class Fake:
            pass
        runner = Fake()
        with sessions("edge", pre=False, regular=True, after=True):
            r003._paper_trade_sessions(runner, "edge")
        self.assertEqual(runner.entry_sessions, {"regular", "nxt_after"})
        self.assertTrue(runner.nxt_close)
        import r022_edge_only as r022
        logs = []
        fake = Fake()
        fake.entry_sessions, fake.TRACE_STRATEGY, fake.log = {"regular"}, "edge", logs.append
        fake._stage = mock.Mock(side_effect=AssertionError("must not buy"))
        for _ in range(2):
            r022.EdgeOnlyRunner._open_position(fake, "005930", "삼성전자", at(8, 20), 70_000.0, "watch", "nxt_pre", 0.4, 0.3, "t")
        self.assertEqual(len(logs), 1)                    # one note per symbol and session
        self.assertIn("매매 시간 꺼짐", logs[0])


if __name__ == "__main__":
    unittest.main()
