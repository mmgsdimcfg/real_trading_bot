"""[2026-12-14] A position sold outside the bot's sell path must stop counting toward MAX_OPEN_POSITIONS.

12-14: five VWAP symbols were sold directly (account 0), stayed in buy_inflight_codes, and open_position_count reported
open=10 max=10 with 5 real holdings - every rule buy was skipped from 10:14.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))

try:
    import r003_trade_live_execute as r003  # noqa: E402
    import r005_buy_conditions as r005  # noqa: E402
except Exception:  # broker SDK missing
    r003 = None


def _rows(holdings: dict[str, int]) -> pd.DataFrame:
    return pd.DataFrame([{"pdno": c, "hldg_qty": q, "pchs_avg_pric": 1000.0, "prpr": 1000.0, "prdt_name": f"S{c}",
                          "thdt_buyqty": q, "thdt_sll_qty": 0} for c, q in holdings.items()])


@unittest.skipIf(r003 is None, "r003 import failed")
class GoneInflightTest(unittest.TestCase):
    def _api(self, held: dict[str, int], pending=None, holds=None):
        api = object.__new__(r003.TradingAPI)
        api.positions = {c: {"quantity": q, "buy_price": 1000.0} for c, q in held.items()}
        api.pending_orders = pending or {}
        api.order_holds = holds or {}
        api.holds_all = False
        api.buy_inflight_codes = set(held)
        api.live_state = {"positions_meta": {}, "traded_today": set(held)}
        api._last_sync_at = None
        api.cano, api.acnt_prdt_cd = "0", "01"
        api._note_account_columns = lambda df: None
        api._apply_persisted_position_meta = lambda: None
        api._reconcile_pending_positions = lambda: None
        api._update_bot_ledger = lambda positions: None
        api._record_position_meta = lambda code, pos: None
        return api

    def _sync(self, api, holdings):
        with mock.patch.object(r003.dsf, "inquire_balance_rlz_pl", lambda **_: (_rows(holdings), None), create=True), \
                mock.patch.object(r003, "log", lambda *_: None):
            api.sync_positions_from_account(force=True)

    def test_a_directly_sold_symbol_leaves_the_open_count(self):
        api = self._api({"000001": 5, "000002": 3, "000003": 7})
        self.assertEqual(r005.open_position_count(api, api.live_state["traded_today"]), 3)
        self._sync(api, {"000001": 5})                 # 000002 / 000003 sold by hand: account 0
        self.assertEqual(api.buy_inflight_codes, {"000001"})
        self.assertEqual(r005.open_position_count(api, api.live_state["traded_today"]), 1)
        self.assertEqual(api.live_state["traded_today"], {"000001", "000002", "000003"})   # same-day re-buy rule unchanged

    def test_an_open_or_unresolved_order_keeps_the_symbol_counted(self):
        api = self._api({"000001": 5, "000002": 3, "000003": 7}, pending={"000002": {"side": "sell"}},
                        holds={"000003": {"side": "buy"}})
        self._sync(api, {"000001": 5})
        self.assertEqual(set(api.positions), {"000001"})   # the sync ran: the two left the account
        self.assertEqual(api.buy_inflight_codes, {"000001", "000002", "000003"})
        self.assertEqual(r005.open_position_count(api, api.live_state["traded_today"]), 3)

    def test_a_buy_in_flight_that_never_was_held_stays_counted(self):
        api = self._api({"000001": 5})
        api.buy_inflight_codes.add("000009")           # submitted, not yet in the account, no pending row yet
        api.live_state["traded_today"].add("000009")
        self._sync(api, {"000001": 5})
        self.assertEqual(set(api.positions), {"000001"})
        self.assertIn("000009", api.buy_inflight_codes)
        self.assertEqual(r005.open_position_count(api, api.live_state["traded_today"]), 2)

    def test_an_empty_account_answer_keeps_everything(self):
        api = self._api({"000001": 5, "000002": 3})
        self._sync(api, {})                           # empty answer: previous positions kept (existing rule)
        self.assertEqual(api.buy_inflight_codes, {"000001", "000002"})
        self.assertEqual(r005.open_position_count(api, api.live_state["traded_today"]), 2)


if __name__ == "__main__":
    unittest.main()
