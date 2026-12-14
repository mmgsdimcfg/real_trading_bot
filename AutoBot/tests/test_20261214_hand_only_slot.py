# -*- coding: utf-8 -*-
"""[2026-12-14] (user 2026-12-14 "직접 보유분 공통 보유 한도 제외") a symbol the account now holds by hand alone (the bot's part
sold) holds no MAX_OPEN_POSITIONS slot (r005 open_position_count + r003 TradingAPI.holds_only_hand_shares). The bot still does not
buy it again (has_buy_exposure), and every uncertain state keeps the slot counted. No broker call, no file outside a temp folder."""
from __future__ import annotations

import sys
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))

import r023_bot_holdings as r023  # noqa: E402

try:
    import r003_trade_live_execute as r003  # noqa: E402
    import r005_buy_conditions as r005  # noqa: E402
except ModuleNotFoundError as e:  # broker SDK missing on this machine
    if e.name not in ("kis_auth", "domestic_stock_functions"):
        raise
    r003 = r005 = None

DAY = "20261214"
NOW = datetime(2026, 12, 14, 12, 0, 0)
COSTS = (0.015, 0.20)
CODE = "354320"


def _row(odno, code, side, qty, px):
    return {"ord_dt": DAY, "odno": odno, "orgn_odno": "", "pdno": code, "sll_buy_dvsn_cd": "01" if side == "sell" else "02",
            "ord_qty": str(qty), "tot_ccld_qty": str(qty), "rmn_qty": "0", "cncl_yn": "", "rjct_qty": "0", "cncl_cfrm_qty": "0",
            "avg_prvs": str(px)}


def _ledger(bot_sold=True):
    """12-14 알멕: VWAP buys 11 (order 1), 3 bought by hand (order 9001, not the bot's), then VWAP sells its 11 (order 2)"""
    st = r023.new_fill_state()
    st["codes"][CODE] = {"bot_qty": 0, "manual_qty": 0}
    r023.register_order(st, DAY, "1", CODE, "buy", 11, NOW.isoformat(timespec="seconds"), strategy=r023.VWAP)
    r023.apply_fill_rows(st, [_row("1", CODE, "buy", 11, 53_600)], NOW, COSTS)
    r023.apply_fill_rows(st, [_row("9001", CODE, "buy", 3, 52_500)], NOW, COSTS)
    if bot_sold:
        r023.register_order(st, DAY, "2", CODE, "sell", 11, NOW.isoformat(timespec="seconds"), strategy=r023.VWAP)
        r023.apply_fill_rows(st, [_row("2", CODE, "sell", 11, 54_200)], NOW, COSTS)
    return st


def _api(fills, qty=3, traded=(CODE,)):
    api = object.__new__(r003.TradingAPI)
    api.env_dv, api.dry_run = "real", False
    api.positions = {CODE: {"quantity": qty, "buy_price": 52_500.0, "current_price": 54_000.0}} if qty else {}
    api.pending_orders = {}
    api.buy_inflight_codes = {CODE}             # the bot's own exit did not reach its full-exit cleanup (3 shares left)
    api.order_holds = {}
    api.holds_all = False
    api._submit_intents = {}
    api._bot_order_window = {"buy": {}, "sell": {}}
    api._fills = fills
    api._fills_broken = False
    api.live_state = {"traded_today": set(traded)}
    return api


@unittest.skipIf(r003 is None, "r003 import failed (broker SDK not available)")
class HandOnlySlotTest(unittest.TestCase):
    def test_the_ledger_after_the_12_14_case(self):
        st = _ledger()
        row = st["codes"][CODE]
        self.assertEqual((row["bot_qty"], row["manual_qty"]), (0, 3))
        self.assertFalse(r023.edge_codes(st, r023.VWAP))

    def test_a_symbol_held_by_hand_alone_holds_no_slot_and_is_not_bought_again(self):
        api = _api(_ledger())
        self.assertTrue(api.holds_only_hand_shares(CODE))
        self.assertEqual(r005.open_position_count(api, {CODE}), 0)
        self.assertTrue(api.has_buy_exposure(CODE))                                           # still never bought again
        others = {f"00000{i}" for i in range(1, 10)}                                          # 9 bot symbols + the hand-only one
        api.buy_inflight_codes |= others
        with mock.patch.object(r005, "MAX_OPEN_POSITIONS", 10), mock.patch.object(r005, "ENABLE_MAX_OPEN_POSITIONS_GATE", True):
            self.assertEqual(r005.max_positions_full(api, others | {CODE}), (False, 9, 10))
            api._fills["codes"][CODE]["bot_qty"] = 1                                          # not hand-only: the 10th slot
            self.assertEqual(r005.max_positions_full(api, others | {CODE}), (True, 10, 10))

    def test_the_bots_own_part_still_counts(self):
        api = _api(_ledger(bot_sold=False), qty=14)                                            # VWAP 11 + hand 3
        self.assertFalse(api.holds_only_hand_shares(CODE))
        self.assertEqual(r005.open_position_count(api, {CODE}), 1)

    def test_every_uncertain_state_keeps_the_slot(self):
        cases = {
            "open order": lambda a: a.pending_orders.update({CODE: {"side": "sell"}}),
            "order hold": lambda a: a.order_holds.update({CODE: {"side": "buy"}}),
            "hold all": lambda a: setattr(a, "holds_all", True),
            "submit intent": lambda a: a._submit_intents.update({"k": {"code": CODE, "side": "buy", "strategy": "rule"}}),
            "unfinished buy": lambda a: r023.register_order(a._fills, DAY, "3", CODE, "buy", 5),
            "baseline": lambda a: a._fills["registry"].update({"x": {"code": CODE, "side": "sell", "baseline": True}}),
            "hand rise waiting": lambda a: a._fills.setdefault("pending_up", {}).update({CODE: {"qty": 1, "date": DAY}}),
            "bot order window": lambda a: a._bot_order_window["buy"].update({CODE: 2}),
            "ledger broken": lambda a: setattr(a, "_fills_broken", True),
            "no ledger": lambda a: setattr(a, "_fills", None),
            "hand part unknown": lambda a: a._fills["codes"][CODE].update({"manual_qty": None}),
            "account differs": lambda a: a.positions[CODE].update({"quantity": 4}),
            "bot part left": lambda a: a._fills["codes"][CODE].update({"bot_qty": 1}),
        }
        for name, make in cases.items():
            with self.subTest(name):
                api = _api(_ledger())
                make(api)
                self.assertFalse(api.holds_only_hand_shares(CODE))
                self.assertEqual(r005.open_position_count(api, {CODE}), 1)

    def test_a_finished_registered_buy_of_another_symbol_does_not_matter(self):
        api = _api(_ledger())
        r023.register_order(api._fills, DAY, "4", "005930", "buy", 5)                         # open, but another symbol
        self.assertTrue(api.holds_only_hand_shares(CODE))

    def test_symbols_not_bought_today_and_stubs_are_as_before(self):
        api = _api(_ledger())
        self.assertEqual(r005.open_position_count(api, set()), 0)                             # not in traded_today: never counted
        stub = SimpleNamespace(has_buy_exposure=lambda c: True)                               # no holds_only_hand_shares
        self.assertEqual(r005.open_position_count(stub, {CODE, "005930"}), 2)
        broken = SimpleNamespace(has_buy_exposure=lambda c: True,
                                 holds_only_hand_shares=lambda c: (_ for _ in ()).throw(RuntimeError("x")))
        self.assertEqual(r005.open_position_count(broken, {CODE}), 1)                         # an error -> counted
        truthy = SimpleNamespace(has_buy_exposure=lambda c: True, holds_only_hand_shares=lambda c: 1)
        self.assertEqual(r005.open_position_count(truthy, {CODE}), 1)                         # only True excludes

    def test_the_hand_shares_sold_later_release_as_before(self):
        """after the hand shares are sold the account shows 0: the gone-exposure watch (12-14 morning fix) takes it from there"""
        api = _api(_ledger(), qty=0)
        self.assertFalse(api.holds_only_hand_shares(CODE))                                     # 0 in the account != hand 3
        self.assertEqual(r005.open_position_count(api, {CODE}), 1)                            # inflight until the 2 reads


if __name__ == "__main__":
    unittest.main()
