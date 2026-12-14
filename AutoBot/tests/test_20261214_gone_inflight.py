"""[2026-12-14] A position sold outside the bot's sell path must stop counting toward MAX_OPEN_POSITIONS.

12-14: five VWAP symbols were sold directly (account 0), stayed in buy_inflight_codes, and open_position_count reported
open=10 max=10 with 5 real holdings - every rule buy was skipped from 10:14.
[Codex 49th] released only after 2 consecutive fresh account reads without the symbol and without an open / unresolved
order of it; a row that cannot be read counts as present; an order that ends later still lets it go.
[Codex 50th] only an explicit whole 0 is sold (a missing / fractional quantity is unsure); an unreadable row resets the count
but keeps watching; a symbol bought today that shows up in the account again is backed again.
[Codex 51st / 52nd] positions are read exactly as before (ledger / sell confirmation unchanged); an unsure row only keeps the
exposure watched; an unsure reappearance is backed and watched; the quantity for the watch is parsed exactly (Decimal); the
bot's real exit / buy submission entry points.
"""
from __future__ import annotations

import inspect
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))

try:
    import r003_trade_live_execute as r003  # noqa: E402
    import r005_buy_conditions as r005  # noqa: E402
except ModuleNotFoundError as _e:  # only the broker SDK may be missing; any other import error fails the run
    if _e.name not in ("kis_auth", "domestic_stock_functions"):
        raise
    r003 = None

MISSING = object()


def _rows(holdings: dict[str, object], avg: dict[str, object] | None = None) -> pd.DataFrame:
    avg = avg or {}
    rows = []
    for c, q in holdings.items():
        r = {"pdno": c, "hldg_qty": q, "pchs_avg_pric": avg.get(c, 1000.0), "prpr": 1000.0, "prdt_name": f"S{c}",
             "thdt_buyqty": 0, "thdt_sll_qty": 0}
        if q is MISSING:
            r.pop("hldg_qty")
        rows.append(r)
    return pd.DataFrame(rows)


@unittest.skipIf(r003 is None, "r003 import failed")
class GoneInflightTest(unittest.TestCase):
    def _api(self, held: dict[str, int], pending=None, holds=None, holds_all=False):
        api = object.__new__(r003.TradingAPI)
        api.positions = {c: {"quantity": q, "buy_price": 1000.0} for c, q in held.items()}
        api.pending_orders = pending if pending is not None else {}
        api.order_holds = holds if holds is not None else {}
        api.holds_all = holds_all
        api.buy_inflight_codes = set(held)
        api.startup_position_codes = set()
        api.live_state = {"positions_meta": {}, "traded_today": set(held)}
        api._last_sync_at = None
        api.cano, api.acnt_prdt_cd = "0", "01"
        api._note_account_columns = lambda df: None
        api._apply_persisted_position_meta = lambda: None
        api._reconcile_pending_positions = lambda: None
        api._update_bot_ledger = lambda positions: None
        api._record_position_meta = lambda code, pos: None
        return api

    def _sync(self, api, holdings, avg=None):
        logs: list[str] = []
        with mock.patch.object(r003.dsf, "inquire_balance_rlz_pl", lambda **_: (_rows(holdings, avg), None), create=True), \
                mock.patch.object(r003, "log", logs.append):
            api.sync_positions_from_account(force=True)
        self.assertFalse([x for x in logs if "sync failed" in x], logs)
        return logs

    def _open(self, api) -> int:
        return r005.open_position_count(api, api.live_state["traded_today"])

    def test_two_reads_without_a_directly_sold_symbol_release_it(self):
        api = self._api({"000001": 5, "000002": 3, "000003": 7})
        self.assertEqual(self._open(api), 3)
        self._sync(api, {"000001": 5})                 # 000002 / 000003 sold by hand
        self.assertEqual(set(api.positions), {"000001"})
        self.assertEqual(self._open(api), 3)           # one read is not enough
        logs = self._sync(api, {"000001": 5})
        self.assertEqual(api.buy_inflight_codes, {"000001"})
        self.assertEqual(self._open(api), 1)
        self.assertEqual(len([x for x in logs if "[EXPOSURE" in x]), 2)
        self.assertEqual(api.live_state["traded_today"], {"000001", "000002", "000003"})   # same-day re-buy rule unchanged
        self.assertEqual(api._gone_exposure_watch, {})

    def test_a_row_missing_once_is_not_released(self):
        api = self._api({"000001": 5, "000002": 3})
        self._sync(api, {"000001": 5})                 # 000002's row missing once
        self._sync(api, {"000001": 5, "000002": 3})    # back
        self._sync(api, {"000001": 5})                 # missing once more: the count starts over
        self.assertIn("000002", api.buy_inflight_codes)
        self.assertEqual(self._open(api), 2)

    def test_a_row_that_cannot_be_read_counts_as_present(self):
        api = self._api({"000001": 5, "000002": 3})
        for _ in range(3):
            self._sync(api, {"000001": 5, "000002": 3}, avg={"000002": 0.0})   # average price 0: not readable
        self.assertIn("000002", api.buy_inflight_codes)
        for _ in range(3):
            self._sync(api, {"000001": 5, "000002": "x"})                      # quantity not a number
        self.assertIn("000002", api.buy_inflight_codes)
        self.assertEqual(self._open(api), 2)

    def test_a_zero_quantity_row_is_a_sold_symbol(self):
        api = self._api({"000001": 5, "000002": 3})
        self._sync(api, {"000001": 5, "000002": 0})
        self._sync(api, {"000001": 5, "000002": 0})
        self.assertEqual(api.buy_inflight_codes, {"000001"})

    def test_an_open_order_holds_it_and_its_end_lets_it_go(self):
        api = self._api({"000001": 5, "000002": 3, "000003": 7}, pending={"000002": {"side": "sell"}},
                        holds={"000003": {"side": "buy"}})
        for _ in range(3):
            self._sync(api, {"000001": 5})
        self.assertEqual(set(api.positions), {"000001"})
        self.assertEqual(api.buy_inflight_codes, {"000001", "000002", "000003"})
        self.assertEqual(self._open(api), 3)
        api.pending_orders.clear()                     # the orders end after the symbols left the account
        api.order_holds.clear()
        self._sync(api, {"000001": 5})
        self.assertEqual(self._open(api), 3)
        self._sync(api, {"000001": 5})
        self.assertEqual(api.buy_inflight_codes, {"000001"})
        self.assertEqual(self._open(api), 1)

    def test_hold_all_keeps_everything_until_it_ends(self):
        api = self._api({"000001": 5, "000002": 3}, holds_all=True)
        for _ in range(3):
            self._sync(api, {"000001": 5})
        self.assertIn("000002", api.buy_inflight_codes)
        api.holds_all = False
        self._sync(api, {"000001": 5})
        self._sync(api, {"000001": 5})
        self.assertNotIn("000002", api.buy_inflight_codes)

    def test_a_buy_in_flight_that_never_was_held_stays_counted(self):
        api = self._api({"000001": 5})
        api.buy_inflight_codes.add("000009")           # submitted, not yet in the account, no pending row yet
        api.live_state["traded_today"].add("000009")
        for _ in range(3):
            self._sync(api, {"000001": 5})
        self.assertIn("000009", api.buy_inflight_codes)
        self.assertEqual(self._open(api), 2)

    def test_a_new_buy_seen_first_as_an_unsure_row_stays_counted(self):
        # [Codex 54th] filled, its pending closed by the fill ledger, the account row late / unreadable
        api = self._api({"000001": 5}, pending={"000009": {"side": "buy"}})
        api.buy_inflight_codes.add("000009")
        api.live_state["traded_today"].add("000009")
        self._sync(api, {"000001": 5, "000009": 3}, avg={"000009": 0.0})   # unsure row while the buy is pending
        api.pending_orders.clear()                                          # the fill closes the pending order
        for _ in range(3):
            self._sync(api, {"000001": 5})                                  # the row is late
        self.assertIn("000009", api.buy_inflight_codes)
        self.assertEqual(self._open(api), 2)
        self.assertEqual(api._gone_exposure_watch, {})

    def test_a_holding_from_before_today_keeps_its_exposure(self):
        # [Codex 55th] start-up holding (not traded_today): never released, so a misread row cannot open a second buy
        api = self._api({"000001": 5, "000007": 4})
        api.live_state["traded_today"].discard("000007")
        for _ in range(3):
            self._sync(api, {"000001": 5})
        self.assertIn("000007", api.buy_inflight_codes)
        self._sync(api, {"000001": 5, "000007": 4}, avg={"000007": 0.0})   # back as an unsure row
        self.assertTrue(api.has_buy_exposure("000007"))
        self.assertEqual(self._open(api), 1)                                # it never held a slot
        self.assertEqual(api._gone_exposure_watch, {})

    def test_a_symbol_the_bot_exits_itself_leaves_the_watch(self):
        api = self._api({"000001": 5, "000002": 3})
        self._sync(api, {"000001": 5})
        api.buy_inflight_codes.discard("000002")       # the bot's own full exit (pending path) cleared it meanwhile
        self._sync(api, {"000001": 5})
        self.assertEqual(api._gone_exposure_watch, {})

    def test_a_missing_or_fractional_quantity_is_not_zero(self):
        api = self._api({"000001": 5, "000002": 3})
        for _ in range(3):
            self._sync(api, {"000001": 5, "000002": MISSING})                  # pdno without hldg_qty
        self.assertIn("000002", api.buy_inflight_codes)
        for _ in range(3):
            self._sync(api, {"000001": 5, "000002": "2.5"})
        for _ in range(3):
            self._sync(api, {"000001": 5, "000002": ""})
        self.assertIn("000002", api.buy_inflight_codes)
        self.assertEqual(self._open(api), 2)

    def test_an_unreadable_row_then_two_misses_releases_it(self):
        api = self._api({"000001": 5, "000002": 3})
        self._sync(api, {"000001": 5, "000002": "bad"})    # positions as before (dropped); the exposure is watched at 0
        self.assertNotIn("000002", api.positions)
        self.assertEqual(api._gone_exposure_watch.get("000002"), 0)
        self.assertIn("000002", api.buy_inflight_codes)
        self._sync(api, {"000001": 5})
        self.assertIn("000002", api.buy_inflight_codes)
        self._sync(api, {"000001": 5})
        self.assertEqual(api.buy_inflight_codes, {"000001"})

    def test_a_reappearing_symbol_needs_two_misses_again(self):
        api = self._api({"000001": 5, "000002": 3})
        self._sync(api, {"000001": 5})
        self._sync(api, {"000001": 5})
        self.assertNotIn("000002", api.buy_inflight_codes)                  # released
        self._sync(api, {"000001": 5, "000002": 3})                         # back (bought again by hand / a late row)
        self.assertIn("000002", api.buy_inflight_codes)
        self._sync(api, {"000001": 5})                                      # one miss
        self.assertIn("000002", api.buy_inflight_codes)
        self.assertEqual(self._open(api), 2)
        self._sync(api, {"000001": 5})
        self.assertNotIn("000002", api.buy_inflight_codes)

    def test_a_row_missed_by_the_start_up_read_is_backed_when_it_shows(self):
        api = self._api({"000001": 5})
        api.live_state["traded_today"].add("000002")                        # bought earlier today, not in the first read
        self._sync(api, {"000001": 5, "000002": 3})
        self.assertIn("000002", api.buy_inflight_codes)
        self._sync(api, {"000001": 5})
        self.assertEqual(self._open(api), 2)                               # one miss does not free it

    def test_a_holding_not_bought_today_is_not_added(self):
        api = self._api({"000001": 5})
        self._sync(api, {"000001": 5, "005930": 19})                        # a long-term holding
        self.assertNotIn("005930", api.buy_inflight_codes)

    def test_empty_or_failed_reads_between_misses_keep_the_count(self):
        api = self._api({"000001": 5, "000002": 3})
        self._sync(api, {"000001": 5})
        self._sync(api, {})                                                 # empty answer: returns before the watch
        self.assertEqual(api._gone_exposure_watch.get("000002"), 1)
        self._sync(api, {"000001": 5})
        self.assertNotIn("000002", api.buy_inflight_codes)

    def test_positions_are_read_as_before_and_the_exposure_stays(self):
        api = self._api({"000001": 5, "000002": 3})
        for rows, avg in (({"000001": 5, "000002": 2}, {"000002": ""}), ({"000001": 5, "000002": "x"}, None),
                          ({"000001": 5, "000002": "1e-400"}, None), ({"000001": 5, "000002": MISSING}, None)):
            self._sync(api, rows, avg)
            self.assertNotIn("000002", api.positions)                       # dropped, as before this change
            self.assertIn("000002", api.buy_inflight_codes)
            self.assertEqual(self._open(api), 2)
        self._sync(api, {"000001": 5, "000002": "2.5"})                     # as before: int(float()) -> 2 shares
        self.assertEqual(api.positions["000002"]["quantity"], 2)

    def test_only_an_exact_zero_is_zero(self):
        z = r003.TradingAPI._exact_zero
        self.assertEqual([z(0), z("0"), z(" 0 "), z("0.0"), z(0.0)], [True] * 5)
        self.assertEqual([z(None), z(""), z("2.5"), z("1e-400"), z("-1"), z("nan"), z("inf"), z(True), z("x"),
                          z("1e10000000")], [False] * 10)

    def test_an_out_of_range_row_raises_as_before(self):
        # [Codex 53rd / 56th / 57th] as before this task the OverflowError propagates (the caller's order path stops there);
        # quick, and positions, the working sell, ledger / reconcile, the watch counts are untouched
        import time
        api = self._api({"000001": 5, "000002": 3, "000004": 2}, pending={"000002": {"side": "sell", "quantity": 3}})
        calls: list[str] = []
        api._reconcile_pending_positions = lambda: calls.append("reconcile")
        api._update_bot_ledger = lambda positions: calls.append("ledger")
        self._sync(api, {"000001": 5, "000002": 3})                         # 000004 missing once
        calls.clear()
        before = {c: dict(p) for c, p in api.positions.items()}
        last = api._last_sync_at
        logs: list[str] = []
        t0 = time.perf_counter()
        with mock.patch.object(r003.dsf, "inquire_balance_rlz_pl",
                               lambda **_: (_rows({"000001": 5, "000002": "1e10000000", "000003": 4}), None), create=True), \
                mock.patch.object(r003, "log", logs.append), self.assertRaises(OverflowError):
            api.sync_positions_from_account(force=True)
        self.assertLess(time.perf_counter() - t0, 2.0)
        self.assertEqual(api.positions, before)
        self.assertIn("000002", api.pending_orders)
        self.assertEqual(calls, [])
        self.assertIsNot(api._last_sync_at, last)                           # stamped before the rows, as before
        self.assertEqual(api._gone_exposure_watch, {"000004": 1})
        self._sync(api, {"000001": 5, "000002": 3})                         # the next good read: second miss
        self.assertNotIn("000004", api.buy_inflight_codes)

    def test_an_order_or_an_unsure_row_after_one_miss_restarts_the_count(self):
        for between in ("order", "unsure"):
            api = self._api({"000001": 5, "000002": 3})
            self._sync(api, {"000001": 5})                                  # miss 1
            if between == "order":
                api.pending_orders["000002"] = {"side": "sell"}
                self._sync(api, {"000001": 5})
                api.pending_orders.clear()
            else:
                self._sync(api, {"000001": 5, "000002": "x"})
            self._sync(api, {"000001": 5})                                  # miss 1 again (count restarted)
            self.assertIn("000002", api.buy_inflight_codes, between)
            self._sync(api, {"000001": 5})                                  # miss 2
            self.assertNotIn("000002", api.buy_inflight_codes, between)

    def test_a_released_symbol_back_as_an_unsure_row_is_backed(self):
        api = self._api({"000001": 5, "000002": 3})
        self._sync(api, {"000001": 5})
        self._sync(api, {"000001": 5})
        self.assertNotIn("000002", api.buy_inflight_codes)
        self._sync(api, {"000001": 5, "000002": 3}, avg={"000002": 0.0})   # back, average price not readable
        self.assertIn("000002", api.buy_inflight_codes)
        self.assertEqual(self._open(api), 2)
        self._sync(api, {"000001": 5})                                      # gone again: two misses free it again
        self.assertIn("000002", api.buy_inflight_codes)
        self._sync(api, {"000001": 5})
        self.assertNotIn("000002", api.buy_inflight_codes)
        self.assertEqual(self._open(api), 1)

    def test_the_bot_exit_path_clears_the_watch_and_a_late_row_does_not_back_it(self):
        api = self._api({"000001": 5, "000002": 2})
        api.env_dv, api.dry_run = "real", True
        api.live_state["reentry"] = {}
        api.trade_lock_until, api.last_sell_fill_price = {}, {}
        api.persist_live_state = lambda *a, **k: None
        api.positions["000002"]["buy_time"] = datetime(2026, 12, 14, 9, 30)
        api._gone_exposure_watch = {"000002": 1}
        pending = {"side": "sell", "quantity": 2, "pre_submit_qty": 2, "reason": "X", "buy_price": 1000.0,
                   "requested_price": 1010.0, "exchange": "KRX"}
        with mock.patch.object(r003, "log", lambda *_: None), mock.patch.object(r003, "_log_trade_block", lambda *a, **k: None):
            api._confirm_pending_sell("000002", pending, {"filled_qty": 2, "avg_price": 1010.0}, 0)
        self.assertNotIn("000002", api.buy_inflight_codes)
        self.assertNotIn("000002", api.live_state["traded_today"])
        self.assertEqual(api._gone_exposure_watch, {})
        self._sync(api, {"000001": 5, "000002": 2})                         # the account still shows the sold shares
        self.assertNotIn("000002", api.buy_inflight_codes)                  # not bought today any more: not backed
        self.assertIn("000002", api.positions)                              # (the holding check still sees the row)
        self._sync(api, {"000001": 5})
        self.assertEqual(self._open(api), 1)

    def test_a_buy_submission_starts_a_new_count(self):
        api = self._api({"000001": 5})
        api._gone_exposure_watch = {"000002": 1}
        api._mark_buy_inflight("2")
        self.assertIn("000002", api.buy_inflight_codes)
        self.assertEqual(api._gone_exposure_watch, {})
        self.assertIn("self._mark_buy_inflight(norm_code)", inspect.getsource(r003.TradingAPI.place_buy_order))

    def test_a_failed_read_between_misses_keeps_the_count(self):
        api = self._api({"000001": 5, "000002": 3})
        self._sync(api, {"000001": 5})

        def _boom(**_):
            raise RuntimeError("timeout")
        with mock.patch.object(r003.dsf, "inquire_balance_rlz_pl", _boom, create=True), mock.patch.object(r003, "log", lambda *_: None):
            api.sync_positions_from_account(force=True)
        self.assertEqual(api._gone_exposure_watch.get("000002"), 1)
        self._sync(api, {"000001": 5})
        self.assertNotIn("000002", api.buy_inflight_codes)

    def test_an_empty_account_answer_keeps_everything(self):
        api = self._api({"000001": 5, "000002": 3})
        for _ in range(3):
            self._sync(api, {})                       # empty answer: previous positions kept (existing rule)
        self.assertEqual(api.buy_inflight_codes, {"000001", "000002"})
        self.assertEqual(self._open(api), 2)



@unittest.skipIf(r003 is None, "r003 import failed")
class BuySubmitWatchTest(unittest.TestCase):
    """[Codex 58th] the real place_buy_order: at the broker call the symbol is already exposure and its old watch is gone."""
    NOW = datetime(2026, 11, 25, 10, 0, 0)

    def test_the_watch_is_cleared_before_the_broker_call(self):
        import r023_bot_holdings as r023
        api = object.__new__(r003.TradingAPI)
        api.env_dv, api.dry_run = "real", False
        api.cano, api.acnt_prdt_cd = "00000000", "01"
        api.live_state = {"positions_meta": {}, "traded_today": set()}
        api.positions, api.pending_orders, api.buy_inflight_codes = {}, {}, set()
        api.trade_lock_until, api.order_holds, api.holds_all, api.stopping = {}, {}, False, False
        api._submit_intents, api._holds_signature = {}, None
        api._bot_order_window, api.bot_ledger = {"buy": {}, "sell": {}}, {}
        api._fills, api._fills_broken, api._fills_dirty, api._fills_next_query = r023.new_fill_state(), False, False, None
        api.last_sell_fill_price, api.last_sell_confirm, api.startup_position_codes = {}, {}, set()
        api._gone_exposure_watch = {"005930": 1, "000002": 1}
        seen = []

        def order(**kw):
            seen.append(("005930" in api.buy_inflight_codes, dict(api._gone_exposure_watch)))
            return {"rt_cd": "0", "odno": "0000201", "krx_fwdg_ord_orgno": "91"}
        with tempfile.TemporaryDirectory() as t, \
                mock.patch.object(r003, "LIVE_RUNTIME_DIR", Path(t)), \
                mock.patch.object(r003, "_stop_requested", return_value=False), \
                mock.patch.object(r003, "log_trade"), mock.patch.object(r003, "_entry_note"), \
                mock.patch.object(r003, "_log_trade_event_banner"), mock.patch.object(r003, "log", lambda *_: None), \
                mock.patch.object(r003, "EDGE_ONLY_MODE", "paper"), mock.patch.object(r003, "TRADING_STRATEGY_MODE", "normal"), \
                mock.patch.object(r003, "RULE_BUY_ENABLED", True), mock.patch.object(r003, "EDGE_LIVE_ORDERS", True), \
                mock.patch.object(r003, "EDGE_LIVE_ORDER_KRW", 100_000), mock.patch.object(r003, "EDGE_LIVE_MAX_POSITIONS", 1), \
                mock.patch.object(r003, "EDGE_LIVE_MAX_ENTRIES_PER_DAY", 1), \
                mock.patch.object(r003, "EDGE_LIVE_DAILY_LOSS_KRW", 10_000), \
                mock.patch.object(r003, "_wall_now", return_value=self.NOW), \
                mock.patch.object(api, "get_affordable_buy_qty", return_value=50), \
                mock.patch.object(r003, "get_order_spec", return_value={"exchange": "KRX"}), \
                mock.patch.object(r003, "_fetch_bid_ask_price", return_value=(10_000.0, 10_050.0)), \
                mock.patch.object(api, "_order_cash", side_effect=order), mock.patch.object(api, "persist_live_state"):
            ok = api.place_buy_order("005930", 10_020.0, 50, self.NOW, False, "regular", buy_detail="EDGE_LIVE x",
                                     code_name="S", strategy=r023.EDGE)
        self.assertTrue(ok)
        self.assertEqual(seen, [(True, {"000002": 1})])                     # exposure on, its old watch gone, others kept


if __name__ == "__main__":
    unittest.main()
