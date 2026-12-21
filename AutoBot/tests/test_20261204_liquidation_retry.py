# -*- coding: utf-8 -*-
"""[2026-12-04] the scheduled day close (user 2026-12-04): (1) AUTO_SELL_MODE stop_only / off stops the rule holdings' close only -
the Edge AI / VWAP holdings are still closed at 19:59:50; (2) the 15:20 / 19:59:50 close is no longer one pass a day: what could not
be closed (a pending buy, a bad price, a refused order, a side buy rest cancelled first) is tried again until 15:30 / 20:00."""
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
    import test_edge_live as tel  # noqa: E402
except ImportError:  # broker SDK missing on this machine
    r003 = None

D = datetime(2026, 11, 25)
at = lambda h, m, s=0: datetime.combine(D.date(), dt_time(h, m, s))   # noqa: E731


def _api(positions, edge=()):
    api = mock.Mock()
    api.get_open_positions.return_value = positions
    api.has_pending_order.return_value = False
    api.pending_orders = {}
    api.trade_lock_until = {}
    api.is_edge_symbol.side_effect = lambda c: c in edge
    api.edge_codes.return_value = set(edge)
    api.edge_quantity.side_effect = lambda c: 4 if c in edge else 0
    api._fills = None
    return api


POS = {"quantity": 7, "buy_price": 10000.0, "current_price": 10100.0}


@unittest.skipIf(r003 is None, "r003 needs the broker SDK")
class LiquidationRetryTest(unittest.TestCase):
    def run_at(self, when, api, state, mode="all", rule_nxt=True, nxt_map=None, side_close=True, logs=None):
        logs = [] if logs is None else logs
        with mock.patch.multiple(r003, AUTO_SELL_MODE=mode, ENABLE_NXT_SESSION=True, ENABLE_NXT_TRADING=True, RULE_NXT_TRADING=rule_nxt,
                                 EDGE_NXT_TRADING=True, VWAP_NXT_TRADING=False, DAY_CLOSE_ENABLED=True), \
                mock.patch.object(r003, "log", logs.append), \
                mock.patch.object(r003, "_is_today_buy_position", return_value=True), \
                mock.patch.object(r003, "fetch_live_price", return_value=10100.0), \
                mock.patch.object(r003, "_fetch_bid_ask_price", return_value=(10080.0, 10110.0)), \
                mock.patch.object(r003, "_side_day_close_nxt", return_value=side_close) as side, \
                mock.patch.object(r003, "datetime", mock.Mock(wraps=datetime, now=mock.Mock(return_value=when))):
            r003.run_scheduled_liquidations(when, api, nxt_map if nxt_map is not None else {"010060": False}, {"010060": "x", "005930": "y"},
                                            state, "20261125", {"010060"})
        return side, logs

    # (1) AUTO_SELL_MODE stop_only / off
    def test_manual_sell_modes_still_close_the_side_holdings_at_1959(self):
        for mode in ("stop_only", "off"):
            api = _api({"010060": POS, "005930": POS}, edge={"005930"})
            state: dict = {}
            side, logs = self.run_at(at(19, 59, 51), api, state, mode=mode, nxt_map={"010060": True, "005930": True})
            self.assertEqual(side.call_count, 1)                    # the Edge AI / VWAP holding
            self.assertEqual(side.call_args[0][1], "005930")
            api.place_sell_order.assert_not_called()                # the rule holding is the user's to sell
            self.assertTrue(state["done_1959"])
            api15 = _api({"010060": POS})
            self.run_at(at(15, 20, 5), api15, {}, mode=mode)
            api15.place_sell_order.assert_not_called()              # no 15:20 rule close either

    def test_manual_sell_mode_waits_for_the_1959_close_only_with_side_holdings(self):
        with mock.patch.multiple(r003, AUTO_SELL_MODE="stop_only", ENABLE_NXT_SESSION=True, ENABLE_NXT_TRADING=True, DAY_CLOSE_ENABLED=True,
                                 EDGE_NXT_TRADING=False, RULE_NXT_TRADING=True):
            # the Edge AI holding's method is regular-only: no 19:59:50 close of it, nothing to wait for (Codex)
            self.assertFalse(r003._nxt_force_exit_pending(at(19, 59, 45), {}, _api({}, edge={"005930"})))
        with mock.patch.multiple(r003, AUTO_SELL_MODE="stop_only", ENABLE_NXT_SESSION=True, ENABLE_NXT_TRADING=True, DAY_CLOSE_ENABLED=True,
                                 EDGE_NXT_TRADING=True):
            self.assertTrue(r003._nxt_force_exit_pending(at(19, 59, 45), {}, _api({}, edge={"005930"})))
            self.assertFalse(r003._nxt_force_exit_pending(at(19, 59, 45), {}, _api({})))
            self.assertFalse(r003._nxt_force_exit_pending(at(19, 59, 45), {}))

    # (2) retries
    def test_1520_refused_order_is_retried_until_settled(self):
        api = _api({"010060": POS})
        api.place_sell_order.return_value = False
        state: dict = {}
        _, logs = self.run_at(at(15, 20, 1), api, state)
        self.assertFalse(state["done_1520"])
        self.assertEqual(state["retry_1520"], ["010060"])
        self.assertTrue(any("REG CLS RTRY" in m for m in logs))
        self.run_at(at(15, 20, 6), api, state)                      # within LIQ_RETRY_1520_SECONDS: no pass
        self.assertEqual(api.place_sell_order.call_count, 1)
        api.place_sell_order.return_value = True
        self.run_at(at(15, 20, 20), api, state)
        self.assertEqual(api.place_sell_order.call_count, 2)
        self.assertTrue(state["done_1520"])

    def test_1520_pending_buy_is_retried_pending_sell_is_settled(self):
        api = _api({"010060": POS})
        api.has_pending_order.return_value = True
        api.pending_orders = {"010060": {"side": "buy"}}
        state: dict = {}
        self.run_at(at(15, 20, 1), api, state)
        self.assertFalse(state["done_1520"])
        api.pending_orders = {"010060": {"side": "sell"}}
        self.run_at(at(15, 20, 20), api, state)
        self.assertTrue(state["done_1520"])
        api.place_sell_order.assert_not_called()

    def test_1520_gives_up_at_1530_and_names_what_is_left(self):
        api = _api({"010060": POS})
        api.place_sell_order.return_value = False
        state: dict = {}
        self.run_at(at(15, 29, 50), api, state)
        _, logs = self.run_at(at(15, 30, 10), api, state)
        self.assertTrue(state["done_1520"])
        self.assertEqual(api.place_sell_order.call_count, 1)        # no KRX order after 15:30
        self.assertTrue(any("REG CLS MISS" in m and "010060" in m for m in logs))

    def test_1959_side_close_is_retried_after_its_buy_rest_is_cancelled(self):
        api = _api({"005930": POS}, edge={"005930"})
        state: dict = {"date": D.date(), "done_1520": True, "done_1959": False}
        side, _ = self.run_at(at(19, 59, 51), api, state, nxt_map={"005930": True}, side_close=False)
        self.assertFalse(state["done_1959"])
        with mock.patch.multiple(r003, AUTO_SELL_MODE="all", ENABLE_NXT_SESSION=True, ENABLE_NXT_TRADING=True, DAY_CLOSE_ENABLED=True):
            self.assertTrue(r003._nxt_force_exit_pending(at(19, 59, 52), state, api))   # the scan keeps waiting for the retry
        side, _ = self.run_at(at(19, 59, 54), api, state, nxt_map={"005930": True}, side_close=True)
        self.assertEqual(side.call_count, 1)
        self.assertTrue(state["done_1959"])

    def test_1959_rule_refused_order_retried_then_given_up_at_2000(self):
        api = _api({"010060": POS})
        api.place_sell_order.return_value = False
        state: dict = {"date": D.date(), "done_1520": True, "done_1959": False}
        self.run_at(at(19, 59, 51), api, state, nxt_map={"010060": True})
        self.run_at(at(19, 59, 54), api, state, nxt_map={"010060": True})
        self.assertEqual(api.place_sell_order.call_count, 2)
        self.assertGreater(api.place_sell_order.call_args.kwargs["limit_price"], 0)
        _, logs = self.run_at(at(20, 0, 1), api, state, nxt_map={"010060": True})
        self.assertTrue(state["done_1959"])
        self.assertEqual(api.place_sell_order.call_count, 2)
        self.assertTrue(any("NXT CLS MISS" in m for m in logs))

    def test_deadline_ends_the_close_even_within_the_retry_gap(self):
        # [Codex] a failure at 19:59:59, the main loop's last call at 20:00:00 (< 2 s later): MISS is written
        api = _api({"010060": POS})
        api.place_sell_order.return_value = False
        state: dict = {"date": D.date(), "done_1520": True, "done_1959": False}
        self.run_at(at(19, 59, 59), api, state, nxt_map={"010060": True})
        _, logs = self.run_at(at(20, 0, 0), api, state, nxt_map={"010060": True})
        self.assertTrue(state["done_1959"])
        self.assertTrue(any("NXT CLS MISS" in m for m in logs))
        api15 = _api({"010060": POS})
        api15.place_sell_order.return_value = False
        st15: dict = {}
        self.run_at(at(15, 29, 55), api15, st15)
        _, logs = self.run_at(at(15, 30, 0), api15, st15)
        self.assertTrue(st15["done_1520"])
        self.assertTrue(any("REG CLS MISS" in m for m in logs))

    def test_close_orders_carry_the_session_end(self):
        api = _api({"010060": POS})
        api.place_sell_order.return_value = True
        self.run_at(at(15, 20, 1), api, {})
        self.assertEqual(api.place_sell_order.call_args.kwargs["deadline"], r003.REGULAR_END)
        api = _api({"010060": POS})
        self.run_at(at(19, 59, 51), api, {"date": D.date(), "done_1520": True, "done_1959": False}, nxt_map={"010060": True})
        self.assertEqual(api.place_sell_order.call_args.kwargs["deadline"], r003.AFTERNOON_NXT_END)

    def test_a_hold_decision_is_not_judged_again(self):
        # [Codex] 000660 holds (loss within the stop), 010060 is refused: the next pass retries 010060 only
        api = _api({"010060": POS, "000660": {"quantity": 3, "buy_price": 10000.0, "current_price": 9990.0}})
        api.place_sell_order.return_value = False
        state: dict = {}
        watch = {"010060": "x", "000660": "z"}
        for when, px in ((at(15, 20, 1), 9990.0), (at(15, 20, 20), 12000.0)):
            api.get_open_positions.return_value["000660"]["current_price"] = px
            with mock.patch.multiple(r003, AUTO_SELL_MODE="all", RULE_NXT_TRADING=True, DAY_CLOSE_ENABLED=True,
                                     SESSION_FORCE_CLOSE_ALL_AT_CUTOFF=False, ENABLE_SESSION_EXIT_HOLD_WITHIN_STOP=True),                     mock.patch.object(r003, "log"), mock.patch.object(r003, "_is_today_buy_position", return_value=True):
                r003.run_scheduled_liquidations(when, api, {}, watch, state, "20261125", {"010060", "000660"})
        sold = [c.args[0] for c in api.place_sell_order.call_args_list]
        self.assertEqual(sold, ["010060", "010060"])

    def test_open_buy_without_shares_keeps_the_close_open(self):
        # [Codex] a rule buy with no fill yet at 15:20: retried; once it fills, the holding is closed
        api = _api({})
        api.pending_orders = {"010060": {"side": "buy", "strategy": ""}}
        state: dict = {}
        self.run_at(at(15, 20, 1), api, state)
        self.assertFalse(state["done_1520"])
        api.pending_orders = {}
        api.get_open_positions.return_value = {"010060": POS}
        api.place_sell_order.return_value = True
        self.run_at(at(15, 20, 20), api, state)
        self.assertEqual(api.place_sell_order.call_count, 1)
        self.assertTrue(state["done_1520"])
        # 19:59:50: a side buy with no shares yet has its rest cancelled and is checked again
        api = _api({})
        pend = {"side": "buy", "strategy": r003.r023.EDGE}
        api.pending_orders = {"005930": pend}
        st: dict = {"date": D.date(), "done_1520": True, "done_1959": False}
        self.run_at(at(19, 59, 51), api, st, nxt_map={"005930": True})
        api._edge_cancel_buy.assert_called_once()
        self.assertFalse(st["done_1959"])

    def test_skip_lines_are_written_once(self):
        # 010060 is retried (refused order), 000660 is not today's buy: its skip line once, not every pass
        api = _api({"010060": POS, "000660": POS})
        api.place_sell_order.return_value = False
        state: dict = {}
        logs: list = []
        watch = {"010060": "x", "000660": "z"}
        for when in (at(15, 20, 1), at(15, 20, 20)):
            with mock.patch.multiple(r003, AUTO_SELL_MODE="all", RULE_NXT_TRADING=True, DAY_CLOSE_ENABLED=True),                     mock.patch.object(r003, "log", logs.append),                     mock.patch.object(r003, "_is_today_buy_position", side_effect=lambda c, *a: c == "010060"):
                r003.run_scheduled_liquidations(when, api, {}, watch, state, "20261125", {"010060"})
        self.assertEqual(sum("NOT_TODAY_BUY_POSITION" in m for m in logs), 1)
        self.assertEqual(sum("REG CLS RTRY" in m for m in logs), 2)
        self.assertEqual(api.place_sell_order.call_count, 2)


@unittest.skipIf(r003 is None, "r003 needs the broker SDK")
class SellDeadlineTest(unittest.TestCase):
    """[Codex 2026-12-04] the session end is checked on the wall clock right before the broker call"""

    def setUp(self):
        tel.EdgeLiveTest.setUp(self)

    def tearDown(self):
        tel.EdgeLiveTest.tearDown(self)

    def sell(self, wall):
        api = tel._api(tel.edge_state("000660", 0, 0), {"000660": {"quantity": 5, "buy_price": 100.0, "current_price": 101.0}})
        def sync(force=False):                       # [2026-12-21] a successful account read with today's counts
            api._acct_seq = getattr(api, "_acct_seq", 0) + 1
            api._acct_today = api._listed_today = {"000660": (5, 0)}
        with mock.patch.object(api, "sync_positions_from_account", side_effect=sync), mock.patch.object(api, "_in_cooldown", return_value=False),                 mock.patch.object(api, "sells_bot_quantity_only", return_value=False),                 mock.patch.object(api, "_refresh_bot_fills", return_value=True),                 mock.patch.object(r003, "get_order_spec", return_value={"exchange": "KRX", "ord_dvsn": "01", "excg_id_dvsn_cd": "KRX"}),                 mock.patch.object(api, "_order_cash", return_value={"rt_cd": "1", "msg1": "test"}) as order,                 mock.patch.object(r003, "datetime", mock.Mock(wraps=datetime, now=mock.Mock(return_value=wall))),                 mock.patch.object(r003, "log") as lg:
            api.place_sell_order("000660", 5, at(15, 29, 59), "REGULAR_CLOSE_X", False, price=101.0, deadline=r003.REGULAR_END)
        return order.call_count, [str(c.args[0]) for c in lg.call_args_list]

    def test_no_order_once_the_session_ended(self):
        calls, logs = self.sell(at(15, 30, 0, ))
        self.assertEqual(calls, 0)
        self.assertTrue(any("SELL MISS" in m for m in logs))
        calls, _ = self.sell(at(15, 29, 59))
        self.assertEqual(calls, 1)                                   # before the end: the order goes out (mocked)

if __name__ == "__main__":
    unittest.main()
