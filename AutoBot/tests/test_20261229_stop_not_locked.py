# -*- coding: utf-8 -*-
"""[2026-12-29] the engine's exit of a side holding is not refused by the 3-minute trade lock of its own buy. No broker call."""
from __future__ import annotations

import os
import sys
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("AUTO_TRADING_LIVE_OVERRIDES", "0")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))
sys.path.insert(0, str(ROOT / "tests"))

import r023_bot_holdings as r023  # noqa: E402
from test_20261229_side_held_poll import _state  # noqa: E402
from test_edge_live import NOW, _api, r003  # noqa: E402

CODE = "005930"


@unittest.skipIf(r003 is None, "r003 import failed (broker SDK not available)")
class StopNotLockedTest(unittest.TestCase):
    def setUp(self):
        self.api = _api(_state((CODE,)), {CODE: {"quantity": 10, "buy_price": 10_000.0, "current_price": 9_950.0}})
        self.mgr = mock.Mock()
        self.mgr.decide.return_value = SimpleNamespace(qty=10, reason="ADAPTIVE_STOP_INITIAL_-0.73PCT", kind="STOP")
        self.api._side_exit_mgrs = {r023.VWAP: self.mgr}

    def manage(self, **cash):
        def fresh(force=False):
            self.api._acct_seq = getattr(self.api, "_acct_seq", 0) + 1
            self.api._acct_today = {CODE: (10, 0)}
            self.api._listed_today = {CODE: (10, 0)}
        self.api.sync_positions_from_account = fresh
        with mock.patch.object(self.api, "_refresh_bot_fills", return_value=True), \
                mock.patch.object(self.api, "_handover_sell_ok", return_value=True), \
                mock.patch.object(self.api, "refresh_pending_orders"), mock.patch.object(self.api, "_save_fills"), \
                mock.patch.object(r003, "get_quote_status", return_value={}), \
                mock.patch.object(r003, "get_order_spec", return_value={"exchange": "KRX"}), \
                mock.patch.object(r003, "fetch_live_price", return_value=9_950.0), \
                mock.patch.object(r003, "auto_sell_mode", return_value="all"), \
                mock.patch.object(r003, "side_live_exits_off", return_value=False), \
                mock.patch.object(self.api, "_order_cash", **(cash or {"return_value": {"rt_cd": "0", "odno": "0000401"}})) as order:
            r003._edge_live_manage(self.api, CODE, "x", NOW)
        return order

    def test_a_stop_inside_the_buy_lock_goes_out_and_locks_again(self):
        self.api._mark_trade_lock(CODE, NOW - timedelta(minutes=2))
        self.assertTrue(self.api._in_cooldown(CODE, NOW))
        self.assertEqual(self.manage().call_count, 1)
        self.assertTrue(self.mgr.submitted.call_args[0][1])
        self.assertTrue(self.api._in_cooldown(CODE, NOW))                 # the sale's own lock (no buy right after it)

    def test_no_second_sell_while_one_is_open_and_none_beside_an_open_buy(self):
        for side in ("sell", "buy"):
            self.api.pending_orders[CODE] = {"side": side, "quantity": 10, "strategy": r023.VWAP, "submitted_at": NOW}
            self.api._mark_trade_lock(CODE, NOW - timedelta(minutes=2))
            with mock.patch.object(self.api, "_edge_cancel_buy"):
                self.assertEqual(self.manage().call_count, 0, side)
        self.mgr.decide.assert_not_called()

    def test_a_refused_sell_keeps_the_old_lock(self):
        self.api._mark_trade_lock(CODE, NOW - timedelta(minutes=2))
        old = self.api.trade_lock_until[CODE]
        self.assertEqual(self.manage(return_value={"rt_cd": "1", "msg1": "x"}).call_count, 1)
        self.assertEqual(self.api.trade_lock_until[CODE], old)

    def test_a_lost_answer_is_not_sent_again(self):
        self.api._mark_trade_lock(CODE, NOW - timedelta(minutes=2))
        self.assertEqual(self.manage(side_effect=ConnectionError("x")).call_count, 1)
        self.assertEqual(self.mgr.submitted.call_args[0][1:3], (False, True))
        self.assertEqual(self.manage().call_count, 0)                      # the unknown sell is still pending


if __name__ == "__main__":
    unittest.main()
