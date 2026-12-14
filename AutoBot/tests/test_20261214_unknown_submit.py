# -*- coding: utf-8 -*-
"""[2026-12-14] (user 2026-12-14)
A. 340570 티앤엘 13:43:27: the VWAP time exit sold 19 shares, the order got no answer (UNKNOWN_ORDER_ERROR) but was accepted
   (order 13537300) and filled 1 / 16 / 2 - all three were recorded as "직접 매도" (out of the VWAP result and limits). The hold of a
   numberless submission now keeps what finding it needs (unknown_submits); the one order of the day's listing with the same symbol,
   side and quantity placed from 5 s before to UNKNOWN_SUBMIT_ADOPT_SECONDS after it is registered as the bot's.
B. the board said "신규 매수 중단" for 11 minutes after the block was over: r003 writes "신규 매수 재개 | <reason> 풀림", a new
   reason at once, per method; STOPPED_OUT_TODAY (one symbol's) is no longer a method-wide "신규 매수 중단".
No real broker: dsf calls are faked."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import pandas as pd

os.environ.setdefault("AUTO_TRADING_LIVE_OVERRIDES", "0")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))
import r023_bot_holdings as r023  # noqa: E402

try:
    import r003_trade_live_execute as r003  # noqa: E402
except Exception:  # broker SDK missing on this machine
    r003 = None

DAY = "20261214"
NOW = datetime(2026, 12, 14, 13, 43, 27)


class _FixedNow(datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW


def _api(holds=None):
    api = object.__new__(r003.TradingAPI)
    api.env_dv = "real"
    api.dry_run = False
    api.cano, api.acnt_prdt_cd = "00000000", "01"
    api.live_state = {"positions_meta": {}, "traded_today": set()}
    api.positions = {}
    api.pending_orders = {}
    api._bot_order_window = {"buy": {}, "sell": {}}
    api.stopping = False
    api._holds_signature = None
    api._holds_next_check = None
    api._holds_warned_at = {}
    api.order_holds = holds or {}
    api.holds_all = False
    api._submit_intents = {}
    api._fills_dirty = False
    api._fills_next_query = None
    return api


def _row(odno, side, qty, tot, tmd="134328", code="340570", orgn="", price=30250.0):
    return {"ord_dt": DAY, "odno": odno, "orgn_odno": orgn, "pdno": code, "sll_buy_dvsn_cd": "01" if side == "sell" else "02",
            "ord_qty": str(qty), "tot_ccld_qty": str(tot), "rmn_qty": str(qty - tot), "ord_tmd": tmd, "cncl_yn": "N",
            "avg_prvs": str(price), "ord_gno_brno": "06010"}


def _vwap_state():
    """the VWAP book holds 19 shares of 340570 bought at 30,200 (order 11402600)"""
    st = r023.new_fill_state()
    r023.register_order(st, DAY, "11402600", "340570", "buy", 19, "2026-12-14T11:40:26", strategy=r023.VWAP)
    r023.apply_fill_rows(st, [_row("11402600", "buy", 19, 19, tmd="114026", price=30200.0)], datetime(2026, 12, 14, 11, 41))
    return st


def _unknown_hold(qty=19, at="2026-12-14T13:43:27", strategy="vwap"):
    return {"340570": {"side": "sell", "order_nos": [], "quantity": qty, "qty_by_side": {"sell": qty}, "submitted_at": at,
                       "submission_unknown": True, "order_detail": {},
                       "unknown_submits": [{"side": "sell", "qty": qty, "submitted_at": at,
                                            **({"strategy": strategy} if strategy else {})}]}}


@unittest.skipIf(r003 is None, "r003 import failed (broker SDK not available)")
class UnknownSubmitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.patches = [mock.patch.object(r003, "LIVE_RUNTIME_DIR", self.dir),
                        mock.patch.object(r003, "_stop_requested", return_value=False)]
        for p in self.patches:
            p.start()
        self.logs: list = []
        self.lp = mock.patch.object(r003, "log", self.logs.append)
        self.lp.start()

    def tearDown(self):
        self.lp.stop()
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def test_a_sell_without_an_answer_keeps_what_finding_it_needs_and_survives_a_reload(self):
        api = _api()
        api._fills = _vwap_state()
        with mock.patch.object(r003, "datetime", _FixedNow), \
                mock.patch.object(r003.dsf, "order_cash", create=True, return_value=pd.DataFrame()):
            api._order_cash(pdno="340570", ord_dv="sell", ord_qty="19")
        u = api.order_holds["340570"]["unknown_submits"]
        self.assertEqual(u, [{"side": "sell", "qty": 19, "submitted_at": "2026-12-14T13:43:27", "strategy": "vwap"}])
        api.save_order_holds_if_changed(DAY, force=True)
        self.assertEqual(r003.load_order_holds(DAY)["340570"]["unknown_submits"], u)
        # a second numberless submission of the symbol is joined, not overwritten
        merged = r003._merge_hold_entries(api.order_holds, {"340570": {**_unknown_hold(5)["340570"]}})
        self.assertEqual([x["qty"] for x in merged["340570"]["unknown_submits"]], [19, 5])
        self.assertEqual([x["qty"] for x in api.order_holds["340570"]["unknown_submits"]], [19])   # not changed in place

    def test_an_accepted_submission_has_no_unknown_record(self):
        self.assertEqual(r003._unknown_submit({"side": "sell", "quantity": 3, "order_no": "0012", "state": "accepted"}), [])
        self.assertEqual(r003._unknown_submit({"side": "buy", "quantity": 3, "order_no": "", "state": "sent", "submitted_at": "x"}),
                         [{"side": "buy", "qty": 3, "submitted_at": "x"}])

    def test_340570_the_order_is_adopted_and_its_fills_are_the_vwap_strategys(self):
        api = _api(_unknown_hold())
        st = _vwap_state()
        rows = [_row("11402600", "buy", 19, 19, tmd="114026", price=30200.0), _row("13537300", "sell", 19, 0)]
        api._adopt_unknown_submits(st, rows, DAY)
        key = r023.fill_key(DAY, "13537300")
        self.assertEqual(st["registry"][key]["strategy"], r023.VWAP)
        self.assertEqual(st["registry"][key]["side"], "sell")
        hold = api.order_holds["340570"]
        self.assertEqual(hold["order_nos"], ["13537300"])
        self.assertEqual(hold["order_detail"]["13537300"]["strategy"], "vwap")
        self.assertEqual(api._unknown_sell_qty(hold), 0)            # no "assumed filled" deduction on top of its fills
        self.assertTrue(api._fills_dirty)
        self.assertTrue(any("봇 주문으로 등록" in x for x in self.logs))
        # its fills: 1, then 16 more, then the last 2 - the bot's sell, priced into the VWAP result, no hand-sale note
        for tot in (1, 17, 19):
            notes: list = []
            out = r023.apply_fill_rows(st, [rows[0], _row("13537300", "sell", 19, tot)], datetime(2026, 12, 14, 14), notes=notes)
            self.assertEqual(notes, [])
            self.assertTrue(all(side != "manual_sell" for _c, side, _d, _k in out))
        self.assertEqual(r023.edge_quantity(st, "340570", r023.VWAP), 0)
        self.assertEqual(r023.fill_bot_quantity(st, "340570"), 0)
        self.assertNotEqual(float(r023.edge_day(st, DAY, r023.VWAP).get("realized", 0.0)), 0.0)

    def test_without_it_the_same_fills_are_hand_sales(self):
        st = _vwap_state()
        notes: list = []
        out = r023.apply_fill_rows(st, [_row("11402600", "buy", 19, 19, tmd="114026"), _row("13537300", "sell", 19, 1)],
                                   datetime(2026, 12, 14, 14), notes=notes)
        self.assertIn("manual_sell", [side for _c, side, _d, _k in out])

    def test_nothing_is_adopted_when_it_does_not_match_exactly_one_order(self):
        cases = {
            "two candidates": [_row("13537300", "sell", 19, 0), _row("13537400", "sell", 19, 0, tmd="134330")],
            "placed after the window": [_row("13537300", "sell", 19, 0, tmd="134428")],
            "placed before it": [_row("13537300", "sell", 19, 0, tmd="134321")],
            "another quantity": [_row("13537300", "sell", 18, 0)],
            "a buy": [_row("13537300", "buy", 19, 0)],
            "another symbol": [_row("13537300", "sell", 19, 0, code="091580")],
            "a modify": [_row("13537300", "sell", 19, 0, orgn="13000000")],
        }
        for name, rows in cases.items():
            with self.subTest(name):
                api = _api(_unknown_hold())
                st = _vwap_state()
                api._adopt_unknown_submits(st, rows, DAY)
                self.assertNotIn(r023.fill_key(DAY, "13537300"), st["registry"])
                self.assertEqual(api.order_holds["340570"]["order_nos"], [])
                self.assertEqual(api._unknown_sell_qty(api.order_holds["340570"]), 19)
        # the ambiguity is said once
        self.logs.clear()
        api = _api(_unknown_hold())
        st = _vwap_state()
        for _ in range(3):
            api._adopt_unknown_submits(st, cases["two candidates"], DAY)
        self.assertEqual(sum("어느 것인지 몰라" in x for x in self.logs), 1)

    def test_a_registered_order_or_an_earlier_days_submission_is_left_alone(self):
        api = _api(_unknown_hold())
        st = _vwap_state()
        r023.register_order(st, DAY, "13537300", "340570", "sell", 19, "", strategy="")
        api._adopt_unknown_submits(st, [_row("13537300", "sell", 19, 0)], DAY)
        self.assertEqual(st["registry"][r023.fill_key(DAY, "13537300")].get("strategy"), None)
        self.assertEqual(api.order_holds["340570"]["order_nos"], [])
        api = _api(_unknown_hold(at="2026-12-11T13:43:27"))
        st = _vwap_state()
        api._adopt_unknown_submits(st, [_row("13537300", "sell", 19, 0)], DAY)
        self.assertNotIn(r023.fill_key(DAY, "13537300"), st["registry"])

    def test_two_submissions_of_one_symbol_take_two_orders(self):
        hold = _unknown_hold(19)
        hold["340570"]["unknown_submits"].append({"side": "sell", "qty": 19, "submitted_at": "2026-12-14T13:50:00", "strategy": "vwap"})
        api = _api(hold)
        st = _vwap_state()
        api._adopt_unknown_submits(st, [_row("13537300", "sell", 19, 0), _row("13600000", "sell", 19, 0, tmd="135001")], DAY)
        self.assertEqual(api.order_holds["340570"]["order_nos"], ["13537300", "13600000"])

    def test_fills_already_counted_by_hand_stay_and_are_said(self):
        api = _api(_unknown_hold())
        st = _vwap_state()
        r023.apply_fill_rows(st, [_row("13537300", "sell", 19, 1)], datetime(2026, 12, 14, 13, 55))
        api._adopt_unknown_submits(st, [_row("13537300", "sell", 19, 1)], DAY)
        self.assertIn(r023.fill_key(DAY, "13537300"), st["registry"])
        self.assertTrue(any("직접 체결로 반영된 1주는 그대로" in x for x in self.logs))
        out = r023.apply_fill_rows(st, [_row("13537300", "sell", 19, 17)], datetime(2026, 12, 14, 13, 57))
        self.assertEqual([(side, d) for _c, side, d, _k in out], [("sell", 16)])

    # ---- Codex 67 ----
    def test_a_numberless_buy_is_never_adopted(self):
        """a hand buy taken for the bot's would let bot_only sells sell the user's shares"""
        hold = {"340570": {"side": "buy", "order_nos": [], "quantity": 19, "qty_by_side": {"buy": 19}, "submission_unknown": True,
                           "order_detail": {}, "unknown_submits": [{"side": "buy", "qty": 19, "submitted_at": "2026-12-14T13:43:27",
                                                                    "strategy": "vwap"}]}}
        api = _api(hold)
        st = _vwap_state()
        api._adopt_unknown_submits(st, [_row("13537300", "buy", 19, 0)], DAY)
        self.assertNotIn(r023.fill_key(DAY, "13537300"), st["registry"])
        self.assertEqual(api.order_holds["340570"]["order_nos"], [])

    def test_the_pending_sell_of_the_same_submission_follows_the_adopted_order(self):
        api = _api(_unknown_hold())
        api.pending_orders = {"340570": {"side": "sell", "quantity": 19, "order_no": "", "submission_unknown": True,
                                         "unknown_since": NOW, "strategy": "vwap"}}
        api._adopt_unknown_submits(_vwap_state(), [_row("13537300", "sell", 19, 0)], DAY)
        self.assertEqual((api.pending_orders["340570"]["order_no"], api.pending_orders["340570"]["submission_unknown"]),
                         ("13537300", False))
        # another quantity: not that pending sell
        api = _api(_unknown_hold())
        api.pending_orders = {"340570": {"side": "sell", "quantity": 5, "order_no": "", "submission_unknown": True}}
        api._adopt_unknown_submits(_vwap_state(), [_row("13537300", "sell", 19, 0)], DAY)
        self.assertEqual(api.pending_orders["340570"]["order_no"], "")

    def test_a_hold_with_a_sell_not_found_yet_waits_three_minutes(self):
        api = _api(_unknown_hold())
        api._fills = _vwap_state()
        hold = api.order_holds["340570"]
        for t, done in ((datetime(2026, 12, 14, 13, 44, 0), False), (datetime(2026, 12, 14, 13, 46, 26), False),
                        (datetime(2026, 12, 14, 13, 46, 28), True)):
            class _T(datetime):
                @classmethod
                def now(cls, tz=None, _t=t):
                    return _t
            with mock.patch.object(r003, "datetime", _T):
                self.assertEqual(api._hold_orders_finished(hold), done, t)
        hold["unknown_submits"][0]["order_no"] = "13537300"      # found: its registry entry decides (not registered here)
        with mock.patch.object(r003, "datetime", _FixedNow):
            self.assertTrue(api._hold_orders_finished(hold))

    def test_the_unknown_sell_reconcile_takes_only_an_order_of_its_quantity(self):
        api = _api()
        pending = {"side": "sell", "quantity": 19, "order_no": "", "submission_unknown": True, "unknown_since": NOW,
                   "unknown_exclude_order_nos": [], "requested_price": 30250.0}
        df = pd.DataFrame([{**_row("13537300", "sell", 19, 0), "ord_unpr": "30250"},
                           {**_row("13540000", "sell", 5, 0, tmd="134400"), "ord_unpr": "30300"}])   # a newer hand sell of 5
        with mock.patch.object(r003.dsf, "inquire_daily_ccld", create=True, return_value=(df, None)):
            api._reconcile_unknown_sell("340570", pending, NOW)
        self.assertEqual((pending["order_no"], pending["submission_unknown"]), ("13537300", False))


@unittest.skipIf(r003 is None, "r003 import failed (broker SDK not available)")
class BuyResumeLineTest(unittest.TestCase):
    NOW = datetime(2026, 12, 14, 14, 10, 0)

    def _try(self, api, why, code="141000", logs=None):
        api.edge_live_block_reason.return_value = why
        with mock.patch.dict(r003._METHOD_TARGETS, {}), mock.patch.object(r003, "log", logs.append), \
                mock.patch.object(r003, "is_regular_session", return_value=True), \
                mock.patch.object(r003, "_get_or_refresh_1min_frame", return_value=None), \
                mock.patch.object(r003, "side_share_over_cap", return_value=None):
            return r003._edge_live_try_buy(api, {"enabled": True, "bar_seen": {}}, code, "비아트론", f"{code}_비아트론", self.NOW,
                                           False, 14100, "live", self.NOW, None, {}, set(), set(), set(), set(), None, None,
                                           {}, {}, strategy=r003.r023.VWAP)

    def _api(self):
        api = mock.Mock()
        api.is_edge_symbol.return_value = False
        api.has_pending_order.return_value = False
        api.buy_flow_waits = {}
        return api

    def test_block_repeat_change_and_resume(self):
        api, logs = self._api(), []
        self._try(api, "UNRESOLVED_ORDER_HOLD", logs=logs)
        self._try(api, "UNRESOLVED_ORDER_HOLD", logs=logs)              # the same reason: once in 10 minutes
        self._try(api, "MAX_POSITIONS_5/5", logs=logs)                  # another reason: at once
        self._try(api, "", logs=logs)                                   # over: one resume line
        self._try(api, "", logs=logs)
        self._try(api, "MAX_POSITIONS_5/5", logs=logs)                  # blocked again right after: said at once
        self.assertEqual([x.strip() for x in logs if "신규 매수" in x], [
            "[VWAP LIVE   ] 신규 매수 중단 | UNRESOLVED_ORDER_HOLD",
            "[VWAP LIVE   ] 신규 매수 중단 | MAX_POSITIONS_5/5",
            "[VWAP LIVE   ] 신규 매수 재개 | MAX_POSITIONS_5/5 풀림",
            "[VWAP LIVE   ] 신규 매수 중단 | MAX_POSITIONS_5/5",
        ])

    def test_no_resume_line_without_a_block_and_stopped_out_is_one_symbols(self):
        api, logs = self._api(), []
        self._try(api, "", logs=logs)
        self._try(api, "STOPPED_OUT_TODAY", code="340570", logs=logs)
        self._try(api, "", logs=logs)
        self.assertFalse(any("신규 매수" in x for x in logs))
        self.assertTrue(any("340570_비아트론 | 매수 안 함 | STOPPED_OUT_TODAY" in x for x in logs))

    def test_a_stopped_out_symbol_after_a_stop_still_writes_the_resume_line(self):
        """(Codex 67) STOPPED_OUT_TODAY means the method-wide checks passed"""
        api, logs = self._api(), []
        self._try(api, "UNRESOLVED_ORDER_HOLD", logs=logs)
        self._try(api, "STOPPED_OUT_TODAY", code="340570", logs=logs)
        self.assertEqual([x.strip() for x in logs if "신규 매수" in x],
                         ["[VWAP LIVE   ] 신규 매수 중단 | UNRESOLVED_ORDER_HOLD", "[VWAP LIVE   ] 신규 매수 재개 | UNRESOLVED_ORDER_HOLD 풀림"])
        self.assertTrue(any("매수 안 함 | STOPPED_OUT_TODAY" in x for x in logs))

    def test_edge_and_vwap_blocks_are_said_apart(self):
        api, logs = self._api(), []
        self._try(api, "DAILY_LOSS_-60,000/-50,000", logs=logs)
        api.edge_live_block_reason.return_value = "UNRESOLVED_ORDER_HOLD"
        with mock.patch.dict(r003._METHOD_TARGETS, {}), mock.patch.object(r003, "log", logs.append), \
                mock.patch.object(r003, "is_regular_session", return_value=True), \
                mock.patch.object(r003, "_get_or_refresh_1min_frame", return_value=None):
            r003._edge_live_try_buy(api, {"enabled": True, "bar_seen": {}}, "141000", "비아트론", "141000_비아트론", self.NOW,
                                    False, 14100, "live", self.NOW, None, {}, set(), set(), set(), set(), None, None,
                                    {}, {}, strategy=r003.r023.EDGE)
        self.assertEqual(sum("신규 매수 중단" in x for x in logs), 2)


if __name__ == "__main__":
    unittest.main()
