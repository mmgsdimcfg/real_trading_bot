# -*- coding: utf-8 -*-
"""[2026-12-30] (user "지적사항 전부 수정해줘") what the three reviews of 12-30 found: order state (fills during a cancel, another order's row, a
sell while a buy is open, a late account answer), the price floor of every buy part, the account-wide limits (r043), the retry
time of a refused exit, the falling-chart gate of the rebound buy. The broker is a small order book; r003's own code runs."""
from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live_trading"))
import _test_env  # noqa: E402,F401
import r001_define_config as r001  # noqa: E402
import r003_trade_live_execute as r003  # noqa: E402
import r023_bot_holdings as r023  # noqa: E402
import r029_vwap_trade as r029  # noqa: E402
import r043_risk_guard as r043  # noqa: E402

DAY, C = "20261230", "005930"
NOW = datetime(2026, 12, 30, 10, 0, 0)


class Broker:
    """orders by number; a cancel is accepted, `late` more shares fill before it takes effect"""
    def __init__(self):
        self.orders, self.log, self.late, self.status_down = {}, [], {}, False
        self.bid, self.ask = 10_000.0, 10_010.0
        self.list_down = False

    def open_list(self):
        if self.list_down:
            return None
        return {(o["code"], "buy" if o["side"] == "02" else "sell") for o in self.orders.values() if o["open"]}

    def order_cash(self, **kw):
        no = str(100 + len(self.orders))
        self.orders[no] = {"side": "02" if kw["ord_dv"] == "buy" else "01", "qty": int(kw["ord_qty"]), "filled": 0, "open": True,
                           "px": float(kw["ord_unpr"] or 0) or self.ask, "code": kw["pdno"]}
        self.log.append((kw["ord_dv"], int(kw["ord_qty"]), kw["ord_unpr"], no))
        return {"rt_cd": "0", "odno": no.zfill(10), "krx_fwdg_ord_orgno": "91"}

    def order_rvsecncl(self, **kw):
        o = self.orders[str(kw["orgn_odno"]).lstrip("0")]
        o["filled"] += self.late.pop(str(kw["orgn_odno"]).lstrip("0"), 0)
        o["open"] = False
        self.log.append(("cancel", str(kw["orgn_odno"]).lstrip("0")))
        return {"rt_cd": "0", "odno": "999"}

    def inquire_daily_ccld(self, **kw):
        if self.status_down:
            raise RuntimeError("down")
        rows = [{"pdno": o["code"], "odno": no.zfill(10), "sll_buy_dvsn_cd": o["side"], "ord_qty": str(o["qty"]),
                 "tot_ccld_qty": str(o["filled"]), "rmn_qty": str(o["qty"] - o["filled"] if o["open"] else 0), "cncl_yn": "",
                 "avg_prvs": str(o["px"]), "ord_dt": DAY, "ord_tmd": "100000"} for no, o in self.orders.items()]
        return pd.DataFrame(rows), None


class Base(unittest.TestCase):
    def setUp(self):
        self.b = Broker()
        self.lines: list[str] = []
        self.mono = 1000.0
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        for p in (mock.patch.object(r003, "LIVE_RUNTIME_DIR", Path(d.name)), mock.patch.object(r003, "_stop_requested", return_value=False),
                  mock.patch.object(r003, "log", side_effect=lambda m, *a, **k: self.lines.append(str(m))),
                  mock.patch.object(r003, "log_trade"), mock.patch.object(r003, "_entry_note"), mock.patch.object(r003, "_log_trade_block"),
                  mock.patch.object(r003, "_log_buy_trade_block"), mock.patch.object(r003, "_log_trade_event_banner"),
                  mock.patch.object(r003, "get_order_spec", return_value={"exchange": "KRX", "ord_dvsn": "00"}),
                  mock.patch.object(r003, "is_nxt_tradeable", return_value=False),
                  mock.patch.object(r003, "_fetch_bid_ask_price", side_effect=lambda *_a: (self.b.bid, self.b.ask)),
                  mock.patch.object(r003.time, "monotonic", side_effect=lambda: self.mono),
                  mock.patch.object(r003, "is_new_entry_allowed", return_value=True),
                  mock.patch.object(r003.dsf, "order_cash", self.b.order_cash, create=True),
                  mock.patch.object(r003.dsf, "order_rvsecncl", self.b.order_rvsecncl, create=True),
                  mock.patch.object(r003.dsf, "inquire_daily_ccld", self.b.inquire_daily_ccld, create=True)):
            p.start()
            self.addCleanup(p.stop)
        self.api = self.make()

    def make(self):
        api = object.__new__(r003.TradingAPI)
        api.env_dv, api.dry_run, api.cano, api.acnt_prdt_cd = "real", False, "0", "01"
        api.positions, api.pending_orders, api.order_holds, api.trade_lock_until = {}, {}, {}, {}
        api.holds_all = api.stopping = False
        api._fills, api._fills_broken, api.bot_ledger = None, False, {}
        api.live_state = {"positions_meta": {}, "traded_today": set(), "rule_entries_today": 0}
        api.buy_inflight_codes, api.startup_position_codes = set(), set()
        api.last_sell_fill_price, api.last_sell_confirm = {}, {}
        api._last_pending_poll_at = None
        api._open_orders_at_broker = self.b.open_list
        api._last_sync_at = datetime.now()
        api.persist_live_state = lambda *a, **k: None
        api.sync_positions_from_account = lambda force=False: None
        api.get_affordable_buy_qty = lambda *a: 10_000
        api._record_position_meta = lambda *a: None
        return api

    def buy(self, code=C, qty=20, price=10_000.0, **kw):
        with mock.patch.object(r003, "_side_sell_mode", return_value="all"), mock.patch.object(r001, "RULE_LIVE_MAX_ENTRIES_PER_DAY", 50), \
                mock.patch.object(r003, "TRADING_STRATEGY_MODE", "normal"):
            return self.api.place_buy_order(code, price, qty, NOW, False, "regular", buy_detail="x", code_name="S", **kw)

    def poll(self, sec):
        self.mono += 6
        self.api._last_pending_poll_at = None
        self.api.refresh_pending_orders(NOW + timedelta(seconds=sec))


class OrderState(Base):
    def test_shares_filled_while_a_leg_is_cancelled_are_not_bought_twice(self):
        self.assertTrue(self.buy())
        (_, market, _, mno), (_, limit, _, lno) = self.b.log
        self.assertEqual(market + limit, 20)
        self.b.orders[mno].update(filled=market, open=False)
        self.poll(1)
        self.b.late[lno] = 4                                      # 4 fill after the last status, before the cancel
        self.poll(12)
        self.poll(18)                                             # the cancel is final: only the rest goes out again
        side, again, _, no2 = self.b.log[-1]
        self.assertEqual((side, again), ("buy", limit - 4))
        self.b.orders[no2].update(filled=again, open=False)
        self.api.positions = {C: {"quantity": 20, "buy_price": 10_000.0, "current_price": 10_000.0}}
        with mock.patch.object(self.api, "_confirm_pending_buy") as done:
            self.poll(24)
        self.assertEqual(done.call_args[0][3]["filled_qty"], 20)
        self.assertEqual(sum(o["filled"] for o in self.b.orders.values()), 20)

    def test_all_filled_during_the_cancel_sends_nothing(self):
        self.buy()
        (_, market, _, mno), (_, limit, _, lno) = self.b.log
        self.b.orders[mno].update(filled=market, open=False)
        self.b.late[lno] = limit
        self.poll(12)
        n = len(self.b.log)
        self.poll(18)
        self.assertEqual(len(self.b.log), n)

    def test_a_missing_order_row_is_not_replaced_by_another_order(self):
        self.b.orders["7"] = {"side": "02", "qty": 5, "filled": 5, "open": False, "px": 1.0, "code": C}       # an earlier buy of the day
        self.api.pending_orders[C] = {"side": "buy", "quantity": 3, "order_no": "55", "submitted_at": NOW, "pre_buy_qty": 5}
        self.api.positions = {C: {"quantity": 5, "buy_price": 1.0}}                                     # the old shares only
        self.poll(1)
        self.assertIn(C, self.api.pending_orders)
        self.assertIsNone(self.api._fetch_today_order_status(C, "sell", NOW, "7"))                       # the other side's number
        self.api.positions[C]["quantity"] = 8                      # the account shows all of it: confirmed without the row
        self.poll(40)
        self.assertNotIn(C, self.api.pending_orders)

    def test_a_stop_waits_for_the_rest_of_the_buy_and_keeps_its_record(self):
        self.buy()
        (_, market, _, mno), (_, limit, _, lno) = self.b.log
        self.b.orders[mno].update(filled=market, open=False)
        self.api.positions = {C: {"quantity": market, "buy_price": 10_000.0, "current_price": 9_700.0}}
        self.api.trade_lock_until.clear()
        sell = lambda: self.api.place_sell_order(C, self.api.positions[C]["quantity"], NOW, "STOP", False, price=9_700.0)  # noqa: E731
        with mock.patch.object(self.api, "_handover_sell_ok", return_value=True), \
                mock.patch.object(self.api, "sells_bot_quantity_only", return_value=False):
            self.assertFalse(sell())
            self.assertEqual(self.api.pending_orders[C]["side"], "buy")
            self.assertEqual(self.b.log[-1], ("cancel", lno))
            self.assertFalse(sell())                               # asked again: one cancel only
            self.assertEqual(sorted(x[1] for x in self.b.log if x[0] == "cancel"), sorted([mno, lno]))    # each order once
            self.poll(6)
            self.assertNotIn(C, self.api.pending_orders)            # the buy is confirmed with what it filled
            self.assertTrue(sell())
        self.assertEqual(self.b.log[-1][:2], ("sell", market))

    def test_a_dead_status_query_does_not_block_the_stop_for_good(self):
        self.buy()
        self.api.positions = {C: {"quantity": 10, "buy_price": 10_000.0, "current_price": 9_700.0}}
        self.api.trade_lock_until.clear()
        self.b.status_down = self.b.list_down = True
        with mock.patch.object(self.api, "_handover_sell_ok", return_value=True), \
                mock.patch.object(self.api, "sells_bot_quantity_only", return_value=False):
            sold = []
            for _ in range(8):
                sold.append(self.api.place_sell_order(C, 10, NOW, "STOP", False, price=9_700.0))
                self.mono += 5
                if sold[-1]:
                    break
        self.assertTrue(sold[-1])
        self.assertGreaterEqual(len(sold), 6)                      # 30 s after the accepted cancels, not before

    def test_the_part_sale_holds_against_a_late_account_answer(self):
        api = self.api
        api._acct_today = {C: (100, 0)}
        api.positions = {C: {"quantity": 100}}
        api._refresh_bot_fills = lambda *a, **k: True
        api._settle_part_sell(C, 70)
        self.assertEqual(api.positions[C]["quantity"], 70)
        late = {C: {"quantity": 100}}
        api._apply_sold_caps(late, {C: (100, 0)})                  # a later sync still answers the old count
        self.assertEqual(late[C]["quantity"], 70)
        api._apply_sold_caps({C: {"quantity": 70}}, {C: (100, 30)})  # one right answer, then an old one again
        late = {C: {"quantity": 100}}
        api._apply_sold_caps(late, {C: (100, 0)})
        self.assertEqual(late[C]["quantity"], 70)
        import json
        kept = json.loads(json.dumps(r003._serialize_live_state(api.live_state)))
        self.assertEqual(kept["sold_caps"][C]["qty"], 70)           # and over a restart
        more = {C: {"quantity": 90}}
        api._apply_sold_caps(more, {C: (120, 30)})
        self.assertEqual(more[C]["quantity"], 90)
        api._settle_part_sell(C, 60)
        grown = {C: {"quantity": 95}}
        api._apply_sold_caps(grown, {C: (999, 30)})                # a new buy of today is not hidden
        self.assertEqual(grown[C]["quantity"], 95)


    def test_a_buy_still_open_after_30_seconds_is_not_let_go(self):
        """(re-review P0) the cancel was taken, the broker still lists the order: cancelled again, no sell; after 90 s the stop goes out
        and the order is still followed: what it fills later is the bot's to sell"""
        self.buy()
        self.api.positions = {C: {"quantity": 10, "buy_price": 10_000.0, "current_price": 9_700.0}}
        self.b.order_rvsecncl = None
        cancels = []
        with mock.patch.object(r003.dsf, "order_rvsecncl", side_effect=lambda **k: cancels.append(k["orgn_odno"]) or {"rt_cd": "0"}), \
                mock.patch.object(self.api, "_handover_sell_ok", return_value=True), \
                mock.patch.object(self.api, "sells_bot_quantity_only", return_value=False):
            t0, sold = self.mono, False
            while not sold and self.mono - t0 < 200:
                self.api.trade_lock_until.clear()
                sold = self.api.place_sell_order(C, 10, NOW, "STOP", False, price=9_700.0)
                self.mono += 0 if sold else 5
            self.assertTrue(sold)
            self.assertGreaterEqual(self.mono - t0, 90)
            self.assertGreaterEqual(len(cancels), 4)
            self.assertEqual({r["no"] for r in self.api.live_state["stray_buys"][C]}, {x[3].zfill(10) for x in self.b.log[:2]})
            self.assertEqual(self.api.pending_orders[C]["side"], "sell")
            first = self.b.orders[self.b.log[0][3]]
            first.update(filled=first["qty"], open=False)
            self.b.orders[self.b.log[1][3]]["open"] = False
            self.api.live_state["traded_today"].clear()
            for _ in range(3):                                      # seen ended twice, but the sell is still out: kept
                self.mono += 10
                self.api._check_stray_buys(NOW)
            self.assertIn(C, self.api.live_state["stray_buys"])
            self.api._confirm_pending_sell(C, self.api.pending_orders[C], {"filled_qty": 10, "avg_price": 9_700.0}, 0)
            self.assertIn(C, self.api.live_state["traded_today"])   # (agy P0) its late shares stay the bot's of today
            self.mono += 10
            self.api._check_stray_buys(NOW)
        self.assertNotIn(C, self.api.live_state["stray_buys"])
        self.assertIn(C, self.api.live_state["traded_today"])

    def test_a_late_fill_nobody_can_read_keeps_its_owner(self):
        """(agy P0) no status row and no open order: let go after two looks and a read of the fills; the shares are the bot's of today"""
        self.api.live_state["stray_buys"] = {C: [{"no": "9", "org": "91", "qty": 5, "exchange": "KRX", "filled": 0}]}
        self.b.status_down = True
        self.api._refresh_bot_fills = mock.Mock(return_value=False)
        for _ in range(3):
            self.mono += 11
            self.api._check_stray_buys(NOW)
        self.assertIn(C, self.api.live_state["stray_buys"])         # the fills cannot be read: followed on
        self.api._refresh_bot_fills = mock.Mock(return_value=True)
        self.api._bot_held_qty = lambda c: 5
        self.mono += 11
        self.api._check_stray_buys(NOW)
        self.assertNotIn(C, self.api.live_state["stray_buys"])
        self.assertIn(C, self.api.live_state["traded_today"])

    def test_a_buy_being_stopped_is_not_ordered_again(self):
        """(agy P0) the second cancel attempt cleared cancel_inflight: the reprice path took the leg and bought again"""
        self.buy()
        (_, market, _, mno), (_, limit, _, lno) = self.b.log
        self.b.orders[mno].update(filled=market, open=False)
        self.api.positions = {C: {"quantity": market, "buy_price": 10_000.0, "current_price": 9_700.0}}
        n = len([x for x in self.b.log if x[0] == "buy"])
        with mock.patch.object(r003.dsf, "order_rvsecncl", side_effect=lambda **k: {"rt_cd": "0"}):       # taken, never carried out
            for i in range(20):
                p = self.api.pending_orders.get(C)
                if not p or not self.api._buy_open_before_sell(C, p, "STOP"):
                    break
                self.poll(6 * i)
            self.b.orders[lno]["open"] = False
            self.poll(200)
        self.assertEqual(len([x for x in self.b.log if x[0] == "buy"]), n)

    def test_a_day_close_waits_for_a_stray_buy_and_sells_its_late_shares(self):
        state, t = {"settled_1520": {C}}, datetime(2026, 12, 30, 15, 20, 1)
        self.api.live_state["stray_buys"] = {C: [{"no": "9"}]}
        with mock.patch.object(r003, "rule_off_holds", return_value=False), mock.patch.object(r003, "nxt_trading_for", return_value=False), \
                mock.patch.object(self.api, "is_edge_symbol", return_value=False), \
                mock.patch.object(r003, "_session_exit_plan", return_value=("sell", "CLOSE")), \
                mock.patch.object(self.api, "place_sell_order", return_value=True) as sell:
            run = lambda s: r003._close_1520_pass(t + timedelta(seconds=s), self.api, {}, {C: "S"}, state, DAY, {C})  # noqa: E731
            state["done_1520"] = False
            run(0)
            self.assertFalse(state["done_1520"])
            self.api.live_state["stray_buys"] = {}
            self.api.positions = {C: {"quantity": 5, "buy_price": 10_000.0, "current_price": 10_000.0}}
            run(60)
        self.assertEqual(sell.call_args[0][:2], (C, 5))
        self.assertTrue(state["done_1520"])

    def test_a_stray_buy_made_by_the_close_itself_keeps_it_open(self):
        """(agy P1) the pass gives up waiting for the buy, sells what the account shows by then, and is not over"""
        self.buy()
        state, t = {"done_1520": False}, datetime(2026, 12, 30, 15, 20, 1)
        self.api.positions = {C: {"quantity": 5, "buy_price": 10_000.0, "current_price": 10_000.0}}

        def grown(force=False):
            if force:
                self.api.positions = {C: {"quantity": 9, "buy_price": 10_000.0, "current_price": 10_000.0}}
        self.api.sync_positions_from_account = grown
        self.api.pending_orders[C]["sell_wait_first"] = self.mono - 91
        self.b.status_down = self.b.list_down = True
        with mock.patch.object(r003, "rule_off_holds", return_value=False), mock.patch.object(r003, "nxt_trading_for", return_value=False), \
                mock.patch.object(self.api, "is_edge_symbol", return_value=False), \
                mock.patch.object(r003, "_session_exit_plan", return_value=("sell", "CLOSE")), \
                mock.patch.object(self.api, "place_sell_order", return_value=True) as sell:
            r003._close_1520_pass(t, self.api, {}, {C: "S"}, state, DAY, {C})
            self.assertEqual(sell.call_args[0][:2], (C, 9))
            self.assertFalse(state["done_1520"])
            self.api.live_state["stray_buys"] = {}
            self.api.positions[C]["quantity"] = 3                   # filled after that sale
            r003._close_1520_pass(t + timedelta(seconds=60), self.api, {}, {C: "S"}, state, DAY, {C})
        self.assertEqual(sell.call_args[0][:2], (C, 3))
        self.assertTrue(state["done_1520"])

    def test_the_result_of_a_sale_nobody_followed(self):
        """(agy P1 / P2) a sell without a number beside a known buy; one failed query is asked again"""
        hold = {"side": "both", "order_detail": {"5": {"side": "buy", "date": DAY, "qty": 3}}, "submission_unknown": True,
                "qty_by_side": {"buy": 3, "sell": 4}, "order_nos": ["5"], "quantity": 7}
        self.assertTrue(self.api._note_hold_sales(C, hold, NOW))
        self.assertIs(self.api.live_state.pop("realized_unknown"), True)
        hold = {"side": "sell", "order_detail": {"6": {"side": "sell", "date": DAY, "qty": 3}}, "qty_by_side": {"sell": 3}}
        self.b.status_down = True
        self.assertEqual([self.api._note_hold_sales(C, hold, NOW) for _ in range(5)], [False] * 4 + [True])
        self.assertIs(self.api.live_state["realized_unknown"], True)

    def test_a_stray_buy_blocks_a_new_buy(self):
        self.api.live_state["stray_buys"] = {C: [{"no": "9", "org": "91", "qty": 5, "exchange": "KRX", "filled": 0}]}
        self.assertFalse(self.buy())
        self.assertTrue(any("STRAY_BUY_OPEN" in m for m in self.lines))

    def test_a_rule_sell_without_its_row_needs_the_broker_or_the_ledger(self):
        """(re-review P0) a sale by hand while the bot's sell is open"""
        p = {"side": "sell", "quantity": 10, "order_no": "77", "submitted_at": NOW, "pre_submit_qty": 10, "buy_price": 10_000.0}
        self.api.pending_orders[C] = p
        self.b.orders["77"] = {"side": "01", "qty": 10, "filled": 0, "open": True, "px": 1.0, "code": C}
        self.b.status_down = True
        self.poll(1)
        self.assertIn(C, self.api.pending_orders)
        self.b.list_down = True
        self.poll(60)
        self.assertIn(C, self.api.pending_orders)
        self.b.list_down, self.b.orders["77"]["open"] = False, False
        self.poll(200)
        self.assertIn(C, self.api.pending_orders)                   # (agy P1) not open is not yet sold: a minute, then the day's
        self.mono += 60                                             # result counts as unknown (no new buys)
        self.poll(260)
        self.assertNotIn(C, self.api.pending_orders)
        self.assertIs(self.api.live_state["realized_unknown"], True)

    def test_a_row_without_its_side_is_not_used(self):
        for side in ("", "00", "nan", "01"):
            self.b.orders = {"7": {"side": side, "qty": 5, "filled": 5, "open": False, "px": 1.0, "code": C}}
            self.assertIsNone(self.api._fetch_today_order_status(C, "buy", NOW, "7"), side)

    def test_the_day_close_cancels_the_rest_of_a_buy(self):
        self.buy()
        (_, market, _, mno), (_, limit, _, lno) = self.b.log
        self.b.orders[mno].update(filled=market, open=False)
        pos = {C: {"quantity": market, "buy_price": 10_000.0, "current_price": 10_000.0}}
        self.api.positions = pos
        state = {}
        t = datetime(2026, 12, 30, 15, 20, 1)
        with mock.patch.object(r003, "rule_off_holds", return_value=False), mock.patch.object(r003, "nxt_trading_for", return_value=False), \
                mock.patch.object(self.api, "is_edge_symbol", return_value=False), \
                mock.patch.object(self.api, "_handover_sell_ok", return_value=True), \
                mock.patch.object(self.api, "sells_bot_quantity_only", return_value=False), \
                mock.patch.object(r003, "_session_exit_plan", return_value=("sell", "CLOSE")):
            r003._close_1520_pass(t, self.api, {}, {C: "S"}, state, DAY, {C})
            self.assertIn(("cancel", lno), self.b.log)
            self.poll(6)
            r003._close_1520_pass(t + timedelta(seconds=60), self.api, {}, {C: "S"}, state, DAY, {C})
        self.assertEqual(self.b.log[-1][:2], ("sell", market))


class Floors(Base):
    def test_every_part_of_a_rule_buy_keeps_the_floor(self):
        self.assertFalse(self.buy(min_price=10_005.0))             # bid 10,000 < MA5 <= ask 10,010
        self.b.ask = None
        self.assertFalse(self.buy())                               # no ask: no market part either
        self.assertEqual(self.b.log, [])
        self.b.ask = 10_010.0
        for bid in (None, 0.0, 10_020.0):                          # (re-review P0) no bid / a bid over the ask
            self.b.bid = bid
            self.assertFalse(self.buy())
        self.assertEqual(self.b.log, [])
        self.b.bid = 10_000.0
        self.assertTrue(self.buy(min_price=9_990.0))
        self.b.bid, self.b.ask = 9_950.0, 9_960.0                  # falls under MA5 while the limit part rests
        self.poll(12)
        self.poll(18)
        self.assertEqual([x[0] for x in self.b.log], ["buy", "buy", "cancel"])   # cancelled, not sent again

    def test_the_market_part_stays_inside_the_money_limit(self):
        with mock.patch.object(r003, "MAX_ORDER_AMOUNT_KRW", 700_000):
            self.b.ask = 10_500.0
            self.assertTrue(self.buy(qty=70))
        self.assertLessEqual(sum(x[1] for x in self.b.log) * 10_500 * 1.005, 700_000)


class Guard(Base):
    def setUp(self):
        super().setUp()
        for k, v in dict(LIVE_RISK_GUARD=True, LIVE_TOTAL_DAILY_LOSS_KRW=100_000, LIVE_TOTAL_MAX_COST_KRW=3_500_000, MAX_OPEN_POSITIONS=10,
                         LIVE_LOSS_STREAK_STOP=3, LIVE_BUY_BURST_MAX=2, LIVE_BUY_BURST_SECONDS=300).items():
            p = mock.patch.object(r001, k, v)
            p.start()
            self.addCleanup(p.stop)
        self.px = {}
        p = mock.patch.object(r003, "fetch_live_price", side_effect=lambda c, *_a: self.px.get(c))
        p.start()
        self.addCleanup(p.stop)

    def hold(self, code, qty, cost, px):
        self.api.positions[code] = {"quantity": qty, "buy_price": cost}
        self.api.bot_ledger[code] = {"acct_qty": qty, "bot_qty": qty}
        self.px[code] = px

    def test_eight_signals_in_one_minute_buy_two(self):
        self.assertEqual([self.buy(f"{i:06d}") for i in range(1, 9)], [True, True] + [False] * 6)
        self.assertTrue(any("BUY_BURST_2/2" in m for m in self.lines))
        saved = r003._serialize_live_state(self.api.live_state)
        self.assertEqual(len(saved["live_buy_at"]), 2)             # a restart does not start the count again

    def test_the_loss_of_older_holdings_counts(self):
        self.hold("000001", 100, 10_000.0, 9_300.0)
        self.api.live_state["realized_pnl_krw"] = -20_000.0
        self.assertTrue(self.buy("000002"))
        self.api.live_state["realized_pnl_krw"] = -31_000.0
        self.assertFalse(self.buy("000003"))
        self.assertTrue(any("TOTAL_DAILY_LOSS_-101,000" in m for m in self.lines))

    def test_a_price_that_cannot_be_read_stops_buys(self):
        self.hold("000001", 1, 10_000.0, None)
        self.assertFalse(self.buy())
        self.assertTrue(any("HELD_PRICE_UNKNOWN" in m for m in self.lines))

    def test_an_error_stops_buys(self):
        with mock.patch.object(self.api, "_risk_state", side_effect=RuntimeError("x")):
            self.assertFalse(self.buy())

    def test_the_limit_is_checked_at_the_order_price_and_again_at_a_reorder(self):
        with mock.patch.object(r001, "LIVE_TOTAL_MAX_COST_KRW", 204_000):
            self.b.ask = 10_190.0                                  # 200,000 at the signal price, over the limit at the ask
            self.assertFalse(self.buy())
        self.b.ask = 10_010.0
        self.assertTrue(self.buy())
        self.poll(12)                                              # the limit part is cancelled for a re-order ...
        self.api.live_state["realized_pnl_krw"] = -100_000.0       # ... and the day's loss is reached meanwhile
        n = sum(x[0] == "buy" for x in self.b.log)
        self.poll(18)
        self.assertEqual(sum(x[0] == "buy" for x in self.b.log), n)
        self.assertTrue(any("재주문 안 함" in m and "TOTAL_DAILY_LOSS" in m for m in self.lines))

    def test_a_fill_the_account_does_not_show_yet_still_counts(self):
        st = r023.new_fill_state()
        st["codes"]["000001"] = {"bot_qty": 70, "manual_qty": 0}
        self.api._fills = st
        lim = r043.limits_from(r001)
        s = self.api._risk_state(NOW, C, lim)
        self.assertEqual([(h.code, h.qty, round(h.qty * h.cost)) for h in s.holdings], [("000001", 70, round(float(r003.MAX_ORDER_AMOUNT_KRW)))])
        # (agy P0) its buy is still followed: the filled shares are held, only the rest is reserved - nothing falls between the two
        self.api.pending_orders["000001"] = {"side": "buy", "quantity": 100, "pre_bot_qty": 0, "reserved_krw": 500_000.0}
        s = self.api._risk_state(NOW, C, lim)
        self.assertEqual((s.holdings[0].qty * s.holdings[0].cost, s.open_buys["000001"]), (350_000.0, 150_000.0))
        self.assertEqual(self.api._risk_state(NOW, "000001", lim).holdings[0].qty, 70)      # also for its own re-order
        self.api.pending_orders.clear()
        self.api.positions["000001"] = {"quantity": 30, "buy_price": 10_000.0}
        self.px["000001"] = 10_000.0
        self.assertEqual(self.api._risk_state(NOW, C, lim).holdings[0].qty, 70)

    def test_the_buy_time_is_on_disk_before_the_order(self):
        seen = []
        self.api.persist_live_state = lambda *a, **k: seen.append((len(self.b.log), len(self.api.live_state.get("live_buy_at") or [])))
        self.assertTrue(self.buy())
        self.assertEqual(seen[0], (0, 1))
        self.api.persist_live_state = mock.Mock(side_effect=OSError("disk full"))
        n = len(self.b.log)
        self.assertFalse(self.buy("000002"))
        self.assertEqual(len(self.b.log), n)

    def test_a_side_sale_only_in_the_ledger_adds_to_the_rule_loss(self):
        st = r023.new_fill_state()
        r023.edge_day(st, DAY, r023.VWAP)["realized"] = -60_000.0
        self.api._fills = st
        self.api.live_state.update(realized_pnl_krw=-50_000.0, realized_side_krw=0.0)
        self.assertEqual(self.api._risk_state(NOW, C, r043.limits_from(r001)).realized, -110_000.0)

    def test_a_broken_state_file_stops_buys(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.object(r003, "_live_state_path", return_value=Path(t) / "x.json") as path:
            self.assertEqual(r003.load_live_state(DAY)["realized_side_krw"], 0.0)
            path.return_value.write_text("{", encoding="utf-8")
            self.assertIs(r003.load_live_state(DAY)["realized_unknown"], True)
            for text in ("null", "[]", '{"sold_caps": [1]}', '{"stray_buys": 3}', '{"positions_meta": {"1": 5}}'):   # (agy P1)
                path.return_value.write_text(text, encoding="utf-8")
                self.assertIs(r003.load_live_state(DAY)["realized_unknown"], True, text)

    def test_a_gain_does_not_hide_a_loss_and_a_second_loss_counts(self):
        lim = r043.limits_from(r001)
        s = r043.State(realized=0.0, holdings=[r043.Holding("1", 1, 200_000.0, 80_000.0), r043.Holding("2", 1, 100_000.0, 150_000.0)])
        self.assertIn("TOTAL_DAILY_LOSS", r043.block_reason(s, lim, NOW, C, 1.0))
        book = {}
        self.assertEqual([r043.note_sell(book, C, -1.0, NOW + timedelta(seconds=i), entry=e) for i, e in enumerate("aabb")], [1, 1, 2, 2])

    def test_a_rule_holding_never_judged_is_late_after_a_minute(self):
        self.hold("000001", 1, 10_000.0, 10_000.0)
        self.api._rule_watch = lambda c, now: True
        with mock.patch.object(self.api, "edge_codes", return_value=set()):
            self.assertEqual(self.api._late_exits(NOW, {"000001"}), {"000001": 0.0})
            self.mono += 61
            self.assertEqual(self.api._late_exits(NOW, {"000001", "000002"}), {"000001": 61.0, "000002": 0.0})   # a new one starts now
            self.api._rule_watch = lambda c, now: False
            self.assertEqual(self.api._late_exits(NOW, {"000001"}), {})

    def test_money_and_places_over_every_method_and_day(self):
        self.hold("000001", 330, 10_000.0, 10_000.0)
        self.assertFalse(self.buy(qty=21))
        self.assertTrue(self.buy(qty=19))                          # reserved at the ask + the chase limit
        self.api.positions, self.api.bot_ledger = {}, {}
        self.api.live_state["live_buy_at"] = []
        for i in range(1, 11):
            self.hold(f"{i:06d}", 1, 1_000.0, 1_000.0)
        self.assertFalse(self.buy("000099"))
        self.assertTrue(any("TOTAL_POSITIONS_" in m for m in self.lines))

    def test_three_losing_sales_in_a_row_end_the_day(self):
        self.api._settle_part_sell = lambda *a: None

        def sale(code, px):
            self.api._confirm_pending_sell(code, {"quantity": 1, "buy_price": 10_000.0, "strategy": ""}, {"filled_qty": 1, "avg_price": px}, 0)
        for c, px in (("1", 9_800), ("2", 9_800), ("3", 10_300), ("4", 9_800), ("5", 9_800)):
            sale(c, px)
        self.assertEqual(self.api.live_state["loss_streak"]["n"], 2)
        sale("5", 9_700)                                           # the rest of the same position
        self.assertEqual(self.api.live_state["loss_streak"]["n"], 2)
        sale("6", 10_010)                                          # a gain smaller than the costs is a loss
        self.assertFalse(self.buy())
        self.assertTrue(any("LOSS_STREAK_3/3" in m for m in self.lines))

    def test_late_exit_checks_stop_buys(self):
        lim = r043.limits_from(r001)
        s = r043.State(realized=0.0, late_exits={"000001": 61.0})
        self.assertIn("EXIT_CHECK_LATE", r043.block_reason(s, lim, NOW, C, 1.0))
        s.late_exits["000001"] = 59.0
        self.assertEqual(r043.block_reason(s, lim, NOW, C, 1.0), "")
        with mock.patch.object(self.api, "edge_codes", return_value={"000001"}):
            self.assertEqual(self.api._late_exits(NOW, {"000001"}), {"000001": 0.0})
            self.mono += 70
            self.assertEqual(self.api._late_exits(NOW, {"000001"}), {"000001": 70.0})     # never judged since the start
            self.api.note_exit_judged("000001")
            self.assertEqual(self.api._late_exits(NOW, {"000001"}), {"000001": 0.0})

    def test_an_unreadable_limit_is_the_default_not_off(self):
        lim = r043.limits_from(SimpleNamespace(LIVE_TOTAL_DAILY_LOSS_KRW="x", LIVE_LOSS_STREAK_STOP=None, LIVE_BUY_BURST_MAX=-1))
        self.assertEqual((lim.daily_loss, lim.loss_streak, lim.burst_max, lim.on), (100_000, 3, 2, True))

    def test_no_stop_at_all_means_no_new_buy(self):
        with mock.patch.object(r001, "RULE_STOP_LOSS_ON", False):
            self.assertTrue(self.buy("000001"))                    # the last stop line stays
            with mock.patch.object(r001, "LAST_STOP_LOSS_PCT", 0):
                self.assertFalse(self.buy("000002"))


class Entries(unittest.TestCase):
    def test_the_rebound_buy_passes_the_falling_gate(self):
        idx = pd.date_range("2026-12-30 09:01", periods=40, freq="1min")
        c = [100 - 0.3 * i for i in range(39)] + [88.9]
        raw = pd.DataFrame({"open": [x - 0.05 for x in c], "high": c, "low": c, "close": c, "volume": 1.0}, index=idx)
        for gate, want in ((False, "signal"), (True, "no_trend")):
            p = r029.VwapParams(tick_trigger=False, rebound=True, trend_gate=gate)
            ok, stage, info = r029.vwap_signal(raw, 88.9, idx[-1] + timedelta(seconds=5), None, p, vwap=95.0)
            self.assertEqual(stage, want, info)

    def test_a_newer_minute_bar_ends_the_signal(self):
        guard = r003._vwap_1m_order_guard(pd.Timestamp("2026-12-30 10:00"))
        for t, ok in ((datetime(2026, 12, 30, 10, 0, 40), True), (datetime(2026, 12, 30, 10, 1, 10), False)):
            with mock.patch.object(r003, "_wall_now", return_value=t):
                self.assertIs(guard() is None, ok)

    def test_the_fast_lane_starts_with_the_lowest_tick_cost(self):
        px = {"000001": 5_000.0, "000002": 199_000.0}
        self.assertEqual(r003.vwap_fast_lane_codes(["000001", "000002", "000003"], {"000001", "000002", "000003"}, px),
                         ["000002", "000001", "000003"])

    def test_shipped_values(self):
        import re
        t = (Path(r001.__file__)).read_text(encoding="utf-8")
        for k, v in (("LIVE_RISK_GUARD", "True"), ("SIDE_COMMON_BUY_CONDITIONS", "True"), ("ENTRY_TREND_TODAY_BARS_ONLY", "True"),
                     ("HARD_STOP_BLOCK_REENTRY_TODAY", "True"), ("MANAGE_POSITIONS_OUTSIDE_WATCHLIST", "True"),
                     ("RULE_BUY_FLOW_TIMEOUT_BUY", "False"), ("MARKET_REGIME_FAIL_OPEN", "False"), ("LAST_STOP_LOSS_PCT", r"5\.0")):
            self.assertTrue(re.search(rf"^{k} = {v}\b", t, re.M), k)


class FixedExitRetry(unittest.TestCase):
    def test_a_refused_fixed_stop_waits_its_time_on_every_path(self):
        from test_20261229_side_held_poll import NOW as N2, _api, _state
        api = _api(_state((C,), r023.VWAP))
        api.positions = {C: {"quantity": 10, "buy_price": 10_000.0, "current_price": 9_000.0}}
        sent = []
        with mock.patch.object(r003, "fetch_live_price", return_value=9_000.0), mock.patch.object(r003, "log"), \
                mock.patch.object(r003, "side_live_exits_off", return_value=False), \
                mock.patch.object(r003, "_side_sell_mode", return_value="all"), mock.patch.object(r003, "is_nxt_tradeable", return_value=False), \
                mock.patch.object(api, "_refresh_bot_fills", return_value=True), mock.patch.object(api, "_save_fills"), \
                mock.patch.object(api, "place_sell_order", side_effect=lambda *a, **k: sent.append(a[3]) and False):
            r003._edge_live_manage(api, C, "x", N2)
            r003._edge_live_manage(api, C, "x", N2)
            self.assertEqual(len(sent), 1)
            api._exit_retry_at[C] = datetime.now() - timedelta(seconds=1)
            r003._edge_live_manage(api, C, "x", N2)
        self.assertEqual(len(sent), 2)


if __name__ == "__main__":
    unittest.main()
