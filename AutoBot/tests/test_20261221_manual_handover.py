# -*- coding: utf-8 -*-
"""[2026-12-21] hand buy added to a bot position = the user takes the symbol over (user decision "직접 관리로 넘김"):
r023 apply_fill_rows(handover=True) / hand_over / handed_today / load / prune, r003 place_buy_order / place_sell_order refuse a
handed symbol and _refresh_bot_fills cancels the bot's open order of it. No broker call."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _test_env  # noqa: E402,F401  - the runtime guard before any production module (also when run alone)
import r023_bot_holdings as r023  # noqa: E402

try:
    from test_edge_live import _api, r003  # noqa: E402
except ImportError:  # broker SDK missing on this machine (anything else - e.g. the runtime guard's PermissionError - fails)
    r003 = None

DAY = "20261221"
NOW = datetime(2026, 12, 21, 10, 0, 0)
CODE = "304100"


def row(odno, side, ord_qty, tot, day=DAY, code=CODE, price=17_430):
    return {"ord_dt": day, "odno": odno, "orgn_odno": "", "pdno": code, "sll_buy_dvsn_cd": "01" if side == "sell" else "02",
            "ord_qty": str(ord_qty), "tot_ccld_qty": str(tot), "rmn_qty": str(ord_qty - tot), "cncl_yn": "",
            "rjct_qty": "0", "cncl_cfrm_qty": "0", "avg_prvs": str(price)}


def bot_bought(strategy="vwap"):
    """the bot's VWAP buy of 40 shares, applied; manual part known (0)"""
    st = r023.new_fill_state()
    r023.register_order(st, DAY, "0004293500", CODE, "buy", 40, strategy=strategy)
    rows = [row("0004293500", "buy", 40, 40)]
    r023.apply_fill_rows(st, rows, NOW, handover=True)
    st["codes"][CODE]["manual_qty"] = 0
    return st, rows


class LedgerHandover(unittest.TestCase):
    def test_a_hand_buy_on_a_bot_position_hands_the_bot_part_over(self):
        st, rows = bot_bought()
        self.assertEqual(r023.edge_quantity(st, CODE, r023.VWAP), 40)
        out = r023.apply_fill_rows(st, rows + [row("0007422300", "buy", 5, 5, price=17_200)], NOW, handover=True)
        self.assertIn((CODE, "handover", 40, f"{DAY}:7422300"), out)
        self.assertEqual(st["codes"][CODE], {"bot_qty": 0, "manual_qty": 45})
        self.assertEqual(r023.edge_quantity(st, CODE), 0)                       # the VWAP book is closed
        rec = st["handed"][CODE]
        self.assertEqual((rec["date"], rec["qty"], rec["strategy"], rec["key"]), (DAY, 40, "vwap", f"{DAY}:7422300"))
        self.assertAlmostEqual(rec["avg"], 17_430.0)
        self.assertTrue(r023.handed_today(st, CODE, DAY))
        self.assertFalse(r023.handed_today(st, CODE, "20261222"))
        # the same listing again: nothing more happens
        self.assertEqual(r023.apply_fill_rows(st, rows + [row("0007422300", "buy", 5, 5)], NOW, handover=True), [])

    def test_a_rule_position_is_handed_over_too(self):
        st, rows = bot_bought(strategy="")
        out = r023.apply_fill_rows(st, rows + [row("0007422300", "buy", 5, 5)], NOW, handover=True)
        self.assertIn((CODE, "handover", 40, f"{DAY}:7422300"), out)
        self.assertEqual(st["handed"][CODE]["strategy"], "rule")
        self.assertEqual(r023.fill_bot_quantity(st, CODE), 0)

    def test_off_keeps_the_old_behaviour(self):
        st, rows = bot_bought()
        out = r023.apply_fill_rows(st, rows + [row("0007422300", "buy", 5, 5)], NOW, handover=False)
        self.assertNotIn("handover", [o[1] for o in out])
        self.assertEqual(st["codes"][CODE], {"bot_qty": 40, "manual_qty": 5})
        self.assertEqual(r023.edge_quantity(st, CODE, r023.VWAP), 40)
        self.assertFalse(r023.handed_today(st, CODE, DAY))

    def test_a_bot_buy_and_a_hand_buy_in_one_listing_hand_nothing_over(self):
        # the listing has no fill times: the bot part was 0 before it, so the hand buy may have come first
        st = r023.new_fill_state()
        r023.register_order(st, DAY, "0004293500", CODE, "buy", 40, strategy="vwap")
        out = r023.apply_fill_rows(st, [row("0004293500", "buy", 40, 40), row("0007422300", "buy", 5, 5)], NOW, handover=True)
        self.assertNotIn("handover", [o[1] for o in out])
        self.assertEqual(r023.fill_bot_quantity(st, CODE), 40)

    def test_a_hand_buy_of_an_earlier_day_hands_nothing_over(self):
        st, rows = bot_bought()
        out = r023.apply_fill_rows(st, rows + [row("0007422300", "buy", 5, 5, day="20261218")], NOW, handover=True)
        self.assertNotIn("handover", [o[1] for o in out])
        self.assertEqual(r023.fill_bot_quantity(st, CODE), 40)

    def test_a_hand_sell_hands_nothing_over(self):
        st, rows = bot_bought()
        st["codes"][CODE]["manual_qty"] = 10
        out = r023.apply_fill_rows(st, rows + [row("0007422300", "sell", 5, 5)], NOW, handover=True)
        self.assertNotIn("handover", [o[1] for o in out])
        self.assertEqual(st["codes"][CODE], {"bot_qty": 40, "manual_qty": 5})

    def test_a_hand_buy_of_another_symbol_hands_nothing_over(self):
        st, rows = bot_bought()
        out = r023.apply_fill_rows(st, rows + [row("0007422300", "buy", 5, 5, code="059210")], NOW, handover=True)
        self.assertNotIn("handover", [o[1] for o in out])
        self.assertEqual(r023.fill_bot_quantity(st, CODE), 40)

    def test_the_record_survives_a_restart_and_lasts_its_day(self):
        st, rows = bot_bought()
        r023.apply_fill_rows(st, rows + [row("0007422300", "buy", 5, 5)], NOW, handover=True)
        with tempfile.TemporaryDirectory() as d:
            r023.save_fill_state(Path(d), st, NOW)
            back, status = r023.load_fill_state(Path(d))
        self.assertEqual(status, "ok")
        self.assertTrue(r023.handed_today(back, CODE, DAY))
        self.assertEqual(back["handed"][CODE]["qty"], 40)
        r023.prune_fill_state(back, DAY)
        self.assertTrue(r023.handed_today(back, CODE, DAY))
        r023.prune_fill_state(back, "20261222")
        self.assertFalse(r023.handed_today(back, CODE, "20261222"))   # the block was for its day
        self.assertIn(CODE, back["handed"])                          # the record stays for late fills of that day
        r023.prune_fill_state(back, "20270301")
        self.assertNotIn(CODE, back.get("handed") or {})

    def test_a_late_fill_seen_the_next_day_is_still_the_users(self):
        # [Codex] the 21st's bot buy filled more after the take-over; the listing shows it only on the 22nd
        st = r023.new_fill_state()
        r023.register_order(st, DAY, "0004293500", CODE, "buy", 40, strategy="vwap")
        r023.apply_fill_rows(st, [row("0004293500", "buy", 40, 20)], NOW, handover=True)
        st["codes"][CODE]["manual_qty"] = 0
        r023.apply_fill_rows(st, [row("0004293500", "buy", 40, 20), row("0007422300", "buy", 5, 5)], NOW, handover=True)
        nxt = datetime(2026, 12, 22, 9, 0, 0)
        r023.prune_fill_state(st, "20261222")
        out = r023.apply_fill_rows(st, [row("0004293500", "buy", 40, 40), row("0007422300", "buy", 5, 5)], nxt, handover=True)
        self.assertIn((CODE, "handover_late", 20, f"{DAY}:4293500"), out)
        self.assertEqual(st["codes"][CODE], {"bot_qty": 0, "manual_qty": 45})
        self.assertEqual(r023.edge_quantity(st, CODE), 0)
        # a bot buy of the 22nd is the bot's again
        r023.register_order(st, "20261222", "0001000000", CODE, "buy", 10, strategy="vwap")
        r023.apply_fill_rows(st, [row("0004293500", "buy", 40, 40), row("0007422300", "buy", 5, 5),
                                  row("0001000000", "buy", 10, 10, day="20261222")], nxt, handover=True)
        self.assertEqual(r023.fill_bot_quantity(st, CODE), 10)

    def test_a_late_fill_of_the_bots_buy_goes_to_the_user(self):
        # [Codex] the bot's buy order was still open when the user took over: its later fills are the user's too
        st = r023.new_fill_state()
        r023.register_order(st, DAY, "0004293500", CODE, "buy", 40, strategy="vwap")
        r023.apply_fill_rows(st, [row("0004293500", "buy", 40, 20)], NOW, handover=True)
        st["codes"][CODE]["manual_qty"] = 0
        listing = [row("0004293500", "buy", 40, 20), row("0007422300", "buy", 5, 5)]
        r023.apply_fill_rows(st, listing, NOW, handover=True)
        self.assertEqual(st["codes"][CODE], {"bot_qty": 0, "manual_qty": 25})
        out = r023.apply_fill_rows(st, [row("0004293500", "buy", 40, 30), row("0007422300", "buy", 5, 5)], NOW, handover=True)
        self.assertIn((CODE, "handover_late", 10, f"{DAY}:4293500"), out)
        self.assertEqual(st["codes"][CODE], {"bot_qty": 0, "manual_qty": 35})
        self.assertEqual(r023.edge_quantity(st, CODE), 0)
        self.assertEqual(st["handed"][CODE]["qty"], 30)
        # the order status path (apply_order_status) too, even with the switch off for new take-overs
        r023.apply_order_status(st, DAY, "0004293500", CODE, "buy", 40, 40, 0, 17_400.0, now=NOW)
        self.assertEqual(st["codes"][CODE], {"bot_qty": 0, "manual_qty": 45})
        self.assertEqual(r023.edge_quantity(st, CODE), 0)

    def test_an_earlier_days_late_bot_fill_seen_after_todays_takeover_goes_to_the_user(self):
        st = r023.new_fill_state()
        r023.register_order(st, "20261218", "0004000000", CODE, "buy", 40, strategy="vwap")
        old = [row("0004000000", "buy", 40, 20, day="20261218")]
        r023.apply_fill_rows(st, old, NOW, handover=True)
        st["codes"][CODE]["manual_qty"] = 0
        r023.apply_fill_rows(st, old + [row("0007422300", "buy", 5, 5)], NOW, handover=True)
        self.assertTrue(r023.handed_today(st, CODE, DAY))
        out = r023.apply_fill_rows(st, [row("0004000000", "buy", 40, 30, day="20261218"), row("0007422300", "buy", 5, 5)], NOW,
                                   handover=True)
        self.assertIn((CODE, "handover_late", 10, "20261218:4000000"), out)
        self.assertEqual(st["codes"][CODE], {"bot_qty": 0, "manual_qty": 35})

    def test_a_hand_sale_covered_by_rule_shares_makes_no_side_note(self):
        # [Codex] VWAP 40 + rule 60: a hand sale of 10 and a hand buy in one listing - the sale left 90 bot shares, more than the
        # VWAP book: no VWAP share was sold by hand (the take-over moves the rest afterwards)
        st = r023.new_fill_state()
        r023.register_order(st, DAY, "0004293500", CODE, "buy", 40, strategy="vwap")
        r023.register_order(st, DAY, "0004293600", CODE, "buy", 60)
        rows = [row("0004293500", "buy", 40, 40), row("0004293600", "buy", 60, 60)]
        r023.apply_fill_rows(st, rows, NOW, handover=True)
        st["codes"][CODE]["manual_qty"] = 0
        notes = []
        r023.apply_fill_rows(st, rows + [row("0007400000", "sell", 10, 10, price=17_000), row("0007422300", "buy", 5, 5)], NOW,
                             notes=notes, handover=True)
        self.assertEqual(notes, [])
        self.assertTrue(r023.handed_today(st, CODE, DAY))
        self.assertEqual(st["codes"][CODE], {"bot_qty": 0, "manual_qty": 95})

    def test_a_hand_sale_and_a_hand_buy_in_one_listing_keep_the_sale_note(self):
        # [Codex] the take-over must not close the side book before the hand-sale note reads its lots
        st, rows = bot_bought()
        notes = []
        r023.apply_fill_rows(st, rows + [row("0007400000", "sell", 10, 10, price=17_000), row("0007422300", "buy", 5, 5)], NOW,
                             notes=notes, handover=True)
        self.assertTrue(r023.handed_today(st, CODE, DAY))
        self.assertEqual(len(notes), 1)
        self.assertEqual((notes[0]["strategy"], notes[0]["qty"]), ("vwap", 10))
        self.assertAlmostEqual(notes[0]["cost"], 17_430.0)
        self.assertEqual(r023.edge_quantity(st, CODE), 0)

    def test_a_bot_sell_of_the_whole_part_in_the_same_listing_still_blocks_the_day(self):
        # [Codex] held 40, the bot sold 40 and the user bought 5 in one listing: nothing to hand over, the day is blocked anyway
        st, rows = bot_bought()
        r023.register_order(st, DAY, "0005000000", CODE, "sell", 40, strategy="vwap")
        out = r023.apply_fill_rows(st, rows + [row("0005000000", "sell", 40, 40), row("0007422300", "buy", 5, 5)], NOW,
                                   handover=True)
        self.assertIn((CODE, "handover", 0, f"{DAY}:7422300"), out)
        self.assertTrue(r023.handed_today(st, CODE, DAY))
        self.assertEqual(st["codes"][CODE], {"bot_qty": 0, "manual_qty": 5})

    def test_a_second_hand_buy_keeps_the_first_record(self):
        st, rows = bot_bought()
        listing = rows + [row("0007422300", "buy", 5, 5)]
        r023.apply_fill_rows(st, listing, NOW, handover=True)
        out = r023.apply_fill_rows(st, listing + [row("0007500000", "buy", 3, 3)], NOW, handover=True)
        self.assertNotIn("handover", [o[1] for o in out])
        rec = st["handed"][CODE]
        self.assertEqual((rec["qty"], rec["strategy"], rec["key"]), (40, "vwap", f"{DAY}:7422300"))
        self.assertEqual(st["codes"][CODE], {"bot_qty": 0, "manual_qty": 48})

    def test_a_malformed_record_makes_the_ledger_corrupt(self):
        import json
        st, rows = bot_bought()
        for bad in ([], {CODE: "x"}, {CODE: {"date": "", "qty": 1}}, {CODE: {"date": "2026-12-21"}},
                    {CODE: {"date": "20261232"}}, {CODE: {"date": DAY, "qty": float("inf")}},
                    {CODE: {"date": DAY, "avg": float("nan")}}, {CODE: {"date": DAY, "qty": -1}}):
            with tempfile.TemporaryDirectory() as d:
                r023.save_fill_state(Path(d), st, NOW)
                f = Path(d) / r023.FILL_LEDGER_FILENAME
                raw = json.loads(f.read_text(encoding="utf-8"))
                raw["handed"] = bad
                f.write_text(json.dumps(raw), encoding="utf-8")
                _back, status = r023.load_fill_state(Path(d))
            self.assertEqual(status, "corrupt", bad)

    def test_an_old_ledger_without_the_record_loads(self):
        st, _rows = bot_bought()
        with tempfile.TemporaryDirectory() as d:
            r023.save_fill_state(Path(d), st, NOW)
            back, status = r023.load_fill_state(Path(d))
        self.assertEqual(status, "ok")
        self.assertEqual(back["handed"], {})
        self.assertFalse(r023.handed_today(back, CODE, DAY))


@unittest.skipIf(r003 is None, "r003 needs the broker SDK")
class R003Handover(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._patches = [mock.patch.object(r003, "LIVE_RUNTIME_DIR", Path(self._tmp.name)),
                         mock.patch.object(r003, "log_trade"), mock.patch.object(r003, "_log_trade_event_banner")]
        for p in self._patches:
            p.start()
        st, rows = bot_bought()
        r023.apply_fill_rows(st, rows + [row("0007422300", "buy", 5, 5)], NOW, handover=True)
        self.st = st

    def tearDown(self):
        for p in reversed(self._patches):
            p.stop()
        self._tmp.cleanup()

    def test_no_buy_of_a_handed_symbol(self):
        api = _api(self.st)
        with mock.patch.object(r003, "log") as log:
            self.assertFalse(api.place_buy_order(CODE, 17_200.0, 5, NOW, False, "regular", strategy="vwap"))
        self.assertTrue(any("HANDED_TO_USER" in str(c.args[0]) for c in log.call_args_list))

    def test_no_sell_of_a_handed_symbol(self):
        api = _api(self.st, positions={CODE: {"quantity": 45, "avg_price": 17_390.0}})
        with mock.patch.object(api, "sync_positions_from_account"), mock.patch.object(r003, "log") as log, \
                mock.patch.object(r003.dsf, "order_cash", create=True) as order:
            self.assertFalse(api.place_sell_order(CODE, 45, NOW, "SL", False, strategy="vwap"))
        order.assert_not_called()
        self.assertTrue(any("HANDED_TO_USER" in str(c.args[0]) for c in log.call_args_list))

    def test_the_next_day_the_symbol_is_not_blocked(self):
        api = _api(self.st)
        self.assertTrue(api.handed_today(CODE, NOW))
        self.assertFalse(api.handed_today(CODE, datetime(2026, 12, 22, 9, 0, 0)))

    def test_the_listing_hands_over_and_cancels_the_bots_open_order(self):
        st, rows = bot_bought()
        api = _api(st)
        api.pending_orders = {CODE: {"side": "sell", "order_no": "0009999999", "order_org_no": "00950", "quantity": 40}}
        listing = rows + [row("0007422300", "buy", 5, 5)]
        with mock.patch.object(r003, "_fetch_ccld_rows", return_value=listing), mock.patch.object(r003, "log") as log, \
                mock.patch.object(api, "_cancel_for_stop") as cancel, \
                mock.patch.object(r003, "MANUAL_ADD_HANDOVER", True):
            self.assertTrue(api._refresh_bot_fills(NOW, force=True))
        self.assertEqual(r023.fill_bot_quantity(api._fills, CODE), 0)
        self.assertTrue(any("[HANDOVER" in str(c.args[0]) for c in log.call_args_list))
        cancel.assert_called_once()
        self.assertEqual(cancel.call_args.args[0], CODE)
        self.assertEqual(cancel.call_args.kwargs.get("why"), "직접 관리 전환")
        back, status = r023.load_fill_state(Path(self._tmp.name))   # stored before the cancel
        self.assertEqual(status, "ok")
        self.assertTrue(r023.handed_today(back, CODE, DAY))

    def test_a_failed_cancel_is_asked_again(self):
        # [Codex] not only when the take-over happens: every listing / pending poll, at most every 30 s per order
        from datetime import timedelta
        api = _api(self.st)
        api.pending_orders = {CODE: {"side": "sell", "order_no": "0009999999", "order_org_no": "00950", "quantity": 40}}
        with mock.patch.object(api, "_cancel_for_stop") as cancel, mock.patch.object(r003, "log"):
            api._cancel_handed_orders(NOW)
            api._cancel_handed_orders(NOW + timedelta(seconds=10))     # too soon
            api._cancel_handed_orders(NOW + timedelta(seconds=31))     # the first was rejected (no cancel_inflight): again
            api.pending_orders[CODE]["cancel_inflight"] = True
            api._cancel_handed_orders(NOW + timedelta(seconds=70))     # accepted: no more
            api._cancel_handed_orders(datetime(2026, 12, 22, 9, 0))    # another day: not handed
        self.assertEqual(cancel.call_count, 2)

    def test_order_cash_refuses_any_submission_of_a_handed_symbol(self):
        # [Codex] reprices / replacements / split legs go to _order_cash directly
        today = datetime.now().strftime("%Y%m%d")
        st = r023.new_fill_state()
        st["handed"] = {CODE: {"date": today, "at": "", "qty": 40, "key": "", "strategy": "vwap", "avg": 0.0}}
        api = _api(st)
        with mock.patch.object(r003, "log"), mock.patch.object(r003.dsf, "order_cash", create=True) as order:
            res = api._order_cash(pdno=CODE, ord_dv="sell", ord_qty="40")
        order.assert_not_called()
        self.assertEqual(res, dict(r003._ORDER_BLOCKED))

    def test_a_liquidation_sell_reads_the_listing_first(self):
        # [Codex] bypass_edge_cap (scheduled side liquidation) skipped the last listing: a hand buy the cached ledger has not
        # seen would be sold - the listing is read, the take-over found, nothing sold; no listing -> no sell
        for no_listing in (False, True):
            st, rows = bot_bought()
            api = _api(st, positions={CODE: {"quantity": 45, "avg_price": 17_390.0, "buy_price": 17_390.0}})
            fetched = None if no_listing else rows + [row("0007422300", "buy", 5, 5, day=datetime.now().strftime("%Y%m%d"))]
            def sync(force=False, api=api):
                api._acct_seq = getattr(api, "_acct_seq", 0) + 1
                api._acct_today = {CODE: (45, 0)}
            with mock.patch.object(api, "sync_positions_from_account", side_effect=sync), mock.patch.object(r003, "log") as log, \
                    mock.patch.object(r003, "_fetch_ccld_rows", return_value=fetched), \
                    mock.patch.object(r003, "MANUAL_ADD_HANDOVER", True), \
                    mock.patch.object(r003, "get_order_spec", return_value={"exchange": "KRX"}), \
                    mock.patch.object(api, "_in_cooldown", return_value=False), \
                    mock.patch.object(r003.dsf, "order_cash", create=True) as order:
                api.pending_orders = {}
                self.assertFalse(api.place_sell_order(CODE, 40, datetime.now(), "DAY_CLOSE", False, strategy="vwap",
                                                      bypass_edge_cap=True))
            order.assert_not_called()
            self.assertTrue(any(("HANDED_TO_USER" if fetched else "SELL HOLD") in str(c.args[0])
                                for c in log.call_args_list), fetched is None)

    def test_a_corrupt_ledger_holds_live_sells(self):
        api = _api(self.st, positions={CODE: {"quantity": 45, "avg_price": 17_390.0, "buy_price": 17_390.0}})
        api._fills = r023.new_fill_state()                 # the empty stand-in of a corrupt file
        api._fills_broken = True
        with mock.patch.object(api, "sync_positions_from_account"), mock.patch.object(r003, "log") as log, \
                mock.patch.object(r003, "MANUAL_ADD_HANDOVER", True), \
                mock.patch.object(r003, "get_order_spec", return_value={"exchange": "KRX"}), \
                mock.patch.object(api, "_in_cooldown", return_value=False), \
                mock.patch.object(api, "sells_bot_quantity_only", return_value=False), \
                mock.patch.object(r003.dsf, "order_cash", create=True) as order:
            api.pending_orders = {}
            self.assertFalse(api.place_sell_order(CODE, 40, datetime.now(), "SL", False))
        order.assert_not_called()
        self.assertTrue(any("장부 손상" in str(c.args[0]) for c in log.call_args_list))

    def test_an_account_buy_the_listing_does_not_show_holds_the_sell(self):
        # [Codex] the account counts 45 bought today, the listing 40: a hand buy not seen yet - held until the listing shows it
        from datetime import timedelta
        api = _api(r023.new_fill_state())
        api._acct_today = {CODE: (45, 0)}
        api._listed_today = {CODE: (40, 0)}
        with mock.patch.object(r003, "log") as log:
            self.assertFalse(api._listing_has_todays_buys(CODE, "SL"))
            api._buy_gap[CODE]["since"] -= timedelta(minutes=10)              # no time limit
            api._buy_gap[CODE]["logged"] -= timedelta(minutes=2)
            self.assertFalse(api._listing_has_todays_buys(CODE, "SL"))
            api._acct_today = {CODE: (48, 0)}                                 # another buy: a new gap, tracked anew
            self.assertFalse(api._listing_has_todays_buys(CODE, "SL"))
            self.assertEqual(api._buy_gap[CODE]["gap"], (48, 40))
            api._listed_today = {CODE: (48, 0)}
            self.assertTrue(api._listing_has_todays_buys(CODE, "SL"))
        self.assertNotIn(CODE, api._buy_gap)
        msgs = [str(c.args[0]) for c in log.call_args_list]
        self.assertTrue(any("직접 추가매수 확인 전 매도 보류" in m for m in msgs))
        self.assertTrue(any("10분째" in m for m in msgs))
        self.assertTrue(any("보류 해제" in m for m in msgs))

    def test_a_corrupt_ledger_blocks_every_live_submission(self):
        api = _api(r023.new_fill_state())
        api._fills_broken = True
        with mock.patch.object(r003, "log"), mock.patch.object(r003, "MANUAL_ADD_HANDOVER", True), \
                mock.patch.object(r003.dsf, "order_cash", create=True) as order:
            self.assertEqual(api._order_cash(pdno="005930", ord_dv="buy", ord_qty="1"), dict(r003._ORDER_BLOCKED))
            self.assertEqual(api._order_cash(pdno="005930", ord_dv="sell", ord_qty="1"), dict(r003._ORDER_BLOCKED))
        order.assert_not_called()

    def test_the_listing_fallback_takes_only_todays_registered_orders(self):
        today = DAY
        r023.register_order(self.st, DAY, "0004400000", CODE, "buy", 10, strategy="vwap")
        r023.register_order(self.st, "20261218", "0004400001", CODE, "buy", 10, strategy="vwap")
        api = _api(self.st)
        # a pending order the pending loop cannot cancel (no branch number): the listing row is used
        api.pending_orders = {CODE: {"side": "buy", "order_no": "0004400000", "order_org_no": "", "quantity": 10}}
        rows = [dict(row("0004400000", "buy", 10, 0), ord_gno_brno="06010"),
                dict(row("0004400001", "buy", 10, 0, day="20261218"), ord_gno_brno="06010"),   # an earlier day: no
                dict(row("0004400002", "sell", 10, 0), ord_gno_brno="06010")]                  # not registered: no
        api._fill_rows = rows
        with mock.patch.object(r003.dsf, "order_rvsecncl", create=True, return_value={"rt_cd": "0"}) as cncl, \
                mock.patch.object(r003, "_order_succeeded", return_value=True), mock.patch.object(r003, "log"):
            api._cancel_handed_orders(NOW)
        self.assertEqual([c.kwargs["orgn_odno"] for c in cncl.call_args_list], ["0004400000"])
        # a registered sell listed as a buy row (side mismatch): no
        r023.register_order(self.st, today, "0004400003", CODE, "sell", 10)
        api._fill_rows = [dict(row("0004400003", "buy", 10, 0), ord_gno_brno="06010")]
        api.pending_orders = {}
        with mock.patch.object(r003.dsf, "order_rvsecncl", create=True, return_value={"rt_cd": "0"}) as cncl, \
                mock.patch.object(r003, "_order_succeeded", return_value=True), mock.patch.object(r003, "log"):
            api._cancel_handed_orders(NOW.replace(minute=30))
        cncl.assert_not_called()

    def test_a_sell_replacement_gets_the_same_last_check(self):
        api = _api(self.st)
        ok, counts = [True], {CODE: (5, 0)}

        def sync(force=False):                       # a successful account read advances _acct_seq; a failed one does not
            if ok[0]:
                api._acct_seq = getattr(api, "_acct_seq", 0) + 1
                api._acct_today = dict(counts)
        with mock.patch.object(r003, "MANUAL_ADD_HANDOVER", True), mock.patch.object(r003, "log") as log, \
                mock.patch.object(api, "sync_positions_from_account", side_effect=sync), \
                mock.patch.object(api, "_refresh_bot_fills", return_value=True):
            msgs = lambda: [str(c.args[0]) for c in log.call_args_list]
            with mock.patch.object(r003, "datetime", mock.Mock(wraps=datetime, now=mock.Mock(return_value=NOW))):
                self.assertFalse(api._handover_sell_ok(CODE, "reprice"))            # handed over today
            self.assertTrue(any("HANDED_TO_USER" in m for m in msgs()))
            api._fills = r023.new_fill_state()
            api._listed_today = {}
            self.assertFalse(api._handover_sell_ok(CODE, "reprice"))                # a buy the listing does not show
            api._listed_today = {CODE: (5, 0)}
            self.assertTrue(api._handover_sell_ok(CODE, "reprice"))
            # [Codex] the forced account read failed: no sell on the old counts
            ok[0] = False
            self.assertFalse(api._handover_sell_ok(CODE, "reprice"))
            self.assertTrue(any("계좌 재조회 실패" in m for m in msgs()))
            # [Codex] the account row has no bought-today count for the symbol
            ok[0] = True
            counts.clear()
            self.assertFalse(api._handover_sell_ok(CODE, "reprice"))
            self.assertTrue(any("오늘 매수 수량을 알 수 없어" in m for m in msgs()))
            # fresh=True from a late check that went on with an OLD account read: read here, and it fails -> hold
            counts[CODE] = (5, 0)
            api._acct_today = dict(counts)
            api._late_acct_fresh, ok[0] = False, False
            self.assertFalse(api._handover_sell_ok(CODE, "reprice", fresh=True))
            api._late_acct_fresh = True                                             # a real fresh late read
            self.assertTrue(api._handover_sell_ok(CODE, "reprice", fresh=True))

    def test_an_earlier_days_late_fill_in_the_first_response_of_the_day_is_no_takeover(self):
        # [Codex] bot part 0; the day's first response shows a late fill of the 18th's bot order AND today's hand buy: the
        # earlier-day pass makes a bot part before today's pass - the bot held nothing before the response, no take-over
        st = r023.new_fill_state()
        r023.register_order(st, "20261218", "0004000000", CODE, "buy", 40, strategy="vwap")
        api = _api(st)
        rows = [row("0004000000", "buy", 40, 40, day="20261218"), row("0007422300", "buy", 5, 5)]
        with mock.patch.object(r003, "_fetch_ccld_rows", return_value=rows), mock.patch.object(r003, "log"), \
                mock.patch.object(r003, "MANUAL_ADD_HANDOVER", True):
            self.assertTrue(api._refresh_bot_fills(NOW, force=True))
        self.assertFalse(r023.handed_today(api._fills, CODE, DAY))
        self.assertEqual(r023.fill_bot_quantity(api._fills, CODE), 40)

    def test_an_open_bot_order_without_a_pending_record_is_cancelled_from_the_listing(self):
        # [Codex] a pyramiding buy whose pending record a sell replaced: still open at the broker, cancelled from its row
        r023.register_order(self.st, DAY, "0004400000", CODE, "buy", 10, strategy="vwap")
        api = _api(self.st)
        api.pending_orders = {CODE: {"side": "sell", "order_no": "0009999999", "order_org_no": "00950", "quantity": 40,
                                     "cancel_inflight": True}}
        open_buy = dict(row("0004400000", "buy", 10, 0), ord_gno_brno="06010", excg_id_dvsn_cd="KRX")
        done = dict(row("0004293500", "buy", 40, 40), ord_gno_brno="06010")
        api._fill_rows = [done, open_buy, dict(row("0007422300", "buy", 5, 5), ord_gno_brno="06010")]
        with mock.patch.object(r003.dsf, "order_rvsecncl", create=True, return_value={"rt_cd": "0"}) as cncl, \
                mock.patch.object(r003, "_order_succeeded", return_value=True), mock.patch.object(r003, "log"):
            api._cancel_handed_orders(NOW)
            api._cancel_handed_orders(NOW.replace(minute=5))      # accepted once: not asked again
        cncl.assert_called_once()
        kw = cncl.call_args.kwargs
        self.assertEqual((kw["orgn_odno"], kw["krx_fwdg_ord_orgno"], kw["ord_qty"]), ("0004400000", "06010", "10"))

    def test_switch_off_the_listing_keeps_the_bot_part(self):
        st, rows = bot_bought()
        api = _api(st)
        with mock.patch.object(r003, "_fetch_ccld_rows", return_value=rows + [row("0007422300", "buy", 5, 5)]), \
                mock.patch.object(r003, "log"), mock.patch.object(r003, "MANUAL_ADD_HANDOVER", False):
            self.assertTrue(api._refresh_bot_fills(NOW, force=True))
        self.assertEqual(r023.fill_bot_quantity(api._fills, CODE), 40)
        self.assertFalse(api.handed_today(CODE, NOW))



class RuntimeGuard(unittest.TestCase):
    """[Codex] the test runtime guard (_test_env audit hook), checked on a temporary root added to its roots: writes / moves (either
    side) / removes / truncation / new folders refused - also through _io.FileIO and functions captured before the guard - reads
    and an existing folder pass"""
    def setUp(self):
        import os
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "rt"
        (self.root / "sub").mkdir(parents=True)
        self.live = self.root / "ledger.json"
        self.live.write_text("{}", encoding="utf-8")
        self.out = Path(self._tmp.name) / "outside.json"
        self.out.write_text("{}", encoding="utf-8")
        self._entry = os.path.normcase(os.path.realpath(str(self.root)))
        _test_env.LIVE_ROOTS.append(self._entry)

    def tearDown(self):
        _test_env.LIVE_ROOTS.remove(self._entry)
        self._tmp.cleanup()

    def test_writes_moves_and_removes_are_refused(self):
        import _io
        import io
        import os
        import shutil
        captured_replace = os.replace                      # a reference taken before: the hook still sees it
        new = self.root / "new.json"
        for name, fn in (("open w", lambda: open(self.live, "w")), ("io.open a", lambda: io.open(self.live, "a")),
                         ("_io.FileIO", lambda: _io.FileIO(str(self.live), "w")),
                         ("os.open", lambda: os.open(str(new), os.O_WRONLY | os.O_CREAT)),
                         ("replace in", lambda: captured_replace(self.out, self.live)),
                         ("rename out", lambda: os.rename(self.live, self.out)),
                         ("replace out", lambda: os.replace(self.live, self.out)),
                         ("remove", lambda: os.remove(self.live)), ("unlink", lambda: os.unlink(self.live)),
                         ("rmdir", lambda: os.rmdir(self.root / "sub")), ("truncate", lambda: os.truncate(self.live, 0)),
                         ("copyfile", lambda: shutil.copyfile(self.out, new)), ("rmtree", lambda: shutil.rmtree(self.root / "sub")),
                         ("mkdir", lambda: os.mkdir(self.root / "d")), ("makedirs", lambda: os.makedirs(self.root / "d" / "x")),
                         ("write_text", lambda: self.live.write_text("x", encoding="utf-8"))):
            with self.assertRaises(PermissionError, msg=name):
                fn()
        self.assertEqual(self.live.read_text(encoding="utf-8"), "{}")
        self.assertTrue(self.out.exists() and (self.root / "sub").is_dir())
        self.assertFalse(new.exists() or (self.root / "d").exists())

    def test_reads_and_existing_folders_pass(self):
        import os
        self.assertEqual(self.live.read_text(encoding="utf-8"), "{}")
        os.makedirs(self.root / "sub", exist_ok=True)
        self.out.write_text("ok", encoding="utf-8")          # outside the roots: allowed

    def test_a_link_under_the_root_cannot_be_removed_or_moved(self):
        # [Codex] a link inside the root that points outside it: removing / moving the link changes the root
        import os
        target = Path(self._tmp.name) / "elsewhere.json"
        target.write_text("{}", encoding="utf-8")
        link = self.root / "link.json"
        try:
            _test_env.LIVE_ROOTS.remove(self._entry)    # make the link outside the guard
            try:
                os.symlink(target, link)
            finally:
                _test_env.LIVE_ROOTS.append(self._entry)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"no symlink here: {exc}")
        with self.assertRaises(PermissionError):
            os.remove(link)
        with self.assertRaises(PermissionError):
            os.rename(link, self.out)
        self.assertTrue(os.path.islink(link))

    def test_the_real_runtime_root_is_guarded(self):
        self.assertIn(os.path.normcase(str(_test_env.LIVE_RUNTIME_ROOT)), _test_env.LIVE_ROOTS)
        with self.assertRaises(PermissionError):
            open(_test_env.LIVE_RUNTIME_ROOT / "__guard_probe_never_written__.json", "w")


if __name__ == "__main__":
    unittest.main()
