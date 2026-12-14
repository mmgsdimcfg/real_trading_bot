# -*- coding: utf-8 -*-
"""[2026-12-14] (user 2026-12-14 "직접 산 종목의 수량은 관여하지 않고 진행") shares bought by hand on a symbol a side strategy
(VWAP / Edge AI) holds no longer stop that strategy's new buys (was MIXED_HOLDING_<code>). The strategy still sells and prices
only its own fills; the mix is noted once a day per symbol. No broker call, no file outside a temp folder."""
from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))

import r023_bot_holdings as r023  # noqa: E402

try:
    import r003_trade_live_execute as r003  # noqa: E402
    import r001_define_config as r001  # noqa: E402
except ModuleNotFoundError as e:  # broker SDK missing on this machine
    if e.name not in ("kis_auth", "domestic_stock_functions"):
        raise
    r003 = r001 = None

DAY = "20261214"
NOW = datetime(2026, 12, 14, 10, 50, 0)
COSTS = (0.015, 0.20)


def _row(odno, code, qty, px):
    return {"ord_dt": DAY, "odno": odno, "orgn_odno": "", "pdno": code, "sll_buy_dvsn_cd": "02", "ord_qty": str(qty),
            "tot_ccld_qty": str(qty), "rmn_qty": "0", "cncl_yn": "", "rjct_qty": "0", "cncl_cfrm_qty": "0", "avg_prvs": str(px)}


def _state(strategy, code="354320", qty=11, px=53_600, manual=3):
    """a ledger in which `strategy` bought qty at px (order 1) and `manual` shares of the same symbol were bought by hand"""
    st = r023.new_fill_state()
    st["codes"][code] = {"bot_qty": 0, "manual_qty": manual}
    r023.register_order(st, DAY, "1", code, "buy", qty, NOW.isoformat(timespec="seconds"), strategy=strategy)
    r023.apply_fill_rows(st, [_row("1", code, qty, px)], NOW, COSTS)
    return st


def _api(fills):
    api = object.__new__(r003.TradingAPI)
    api.env_dv, api.dry_run = "real", False
    api.positions = {}
    api.pending_orders = {}
    api.order_holds = {}
    api.holds_all = False
    api.stopping = False
    api._submit_intents = {}
    api._fills = fills
    api._fills_broken = False
    return api


@unittest.skipIf(r003 is None, "r003 import failed (broker SDK not available)")
class MixedHoldingNoBlockTest(unittest.TestCase):
    def setUp(self):
        self.lines: list[str] = []
        self.patches = [mock.patch.object(r003, "_wall_now", return_value=NOW),
                        mock.patch.object(r003, "log", side_effect=lambda m, *a, **k: self.lines.append(str(m))),
                        mock.patch.object(r001, "VWAP_LIVE_MAX_POSITIONS", 5),
                        mock.patch.object(r001, "VWAP_LIVE_MAX_ENTRIES_PER_DAY", 20),
                        mock.patch.object(r001, "VWAP_LIVE_DAILY_LOSS_KRW", 50_000),
                        mock.patch.object(r003, "EDGE_LIVE_MAX_POSITIONS", 3),
                        mock.patch.object(r003, "EDGE_LIVE_MAX_ENTRIES_PER_DAY", 5),
                        mock.patch.object(r003, "EDGE_LIVE_DAILY_LOSS_KRW", 10_000)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()

    def _notes(self):
        return [m for m in self.lines if "직접 매수분 섞임" in m]

    def test_a_hand_buy_on_a_vwap_symbol_no_longer_stops_vwap_buys(self):
        api = _api(_state(r023.VWAP))
        self.assertEqual(r023.edge_quantity(api._fills, "354320", r023.VWAP), 11)
        self.assertEqual(api.edge_live_block_reason("005930", NOW, r023.VWAP), "")
        self.assertEqual(len(self._notes()), 1)
        self.assertIn("[VWAP LIVE   ]", self._notes()[0])
        self.assertIn("354320", self._notes()[0])
        self.assertNotIn("신규 매수 중단", self._notes()[0])       # the app reads that text as "blocked"
        self.assertEqual(api.edge_live_block_reason("005930", NOW, r023.VWAP), "")   # checked again before the order
        self.assertEqual(len(self._notes()), 1)                                       # noted once, not every check

    def test_a_hand_buy_on_an_edge_symbol_no_longer_stops_edge_buys(self):
        api = _api(_state(r023.EDGE, code="005930", qty=10, px=10_000, manual=2))
        self.assertEqual(api.edge_live_block_reason("000660", NOW), "")
        self.assertEqual(len(self._notes()), 1)
        self.assertIn("[EDGE LIVE   ]", self._notes()[0])

    def test_the_mixed_symbol_still_counts_for_the_limits(self):
        api = _api(_state(r023.VWAP))
        with mock.patch.object(r001, "VWAP_LIVE_MAX_POSITIONS", 1):
            self.assertEqual(api.edge_live_block_reason("005930", NOW, r023.VWAP), "MAX_POSITIONS_1/1")
        # [Codex 62nd] at the limit (default 1 for Edge / VWAP) the mix is still noted, and the note claims no buy decision
        self.assertEqual(len(self._notes()), 1)
        self.assertNotIn("신규 매수 계속", self._notes()[0])
        self.assertIn("섞여도 신규 매수를 막지 않음", self._notes()[0])
        api._fills_broken = True
        self.assertEqual(api.edge_live_block_reason("005930", NOW, r023.VWAP), "NO_FILL_LEDGER")

    def test_the_strategys_own_quantity_and_cost_leave_the_hand_shares_out(self):
        st = _state(r023.VWAP)
        self.assertEqual(r023.edge_quantity(st, "354320", r023.VWAP), 11)                      # account 14 = 11 + 3 by hand
        self.assertAlmostEqual(r023.edge_avg_price(st, "354320", r023.VWAP), 53_600.0)
        self.assertEqual(st["codes"]["354320"]["manual_qty"], 3)

    def test_no_note_without_hand_shares_or_for_the_other_strategy(self):
        api = _api(_state(r023.VWAP, manual=0))
        self.assertEqual(api.edge_live_block_reason("005930", NOW, r023.VWAP), "")
        self.assertEqual(self._notes(), [])
        api = _api(_state(r023.VWAP))                                                         # VWAP mixed, Edge checks
        self.assertEqual(api.edge_live_block_reason("005930", NOW, r023.EDGE), "")
        self.assertEqual(self._notes(), [])

    def test_noted_once_per_trading_day(self):
        """[Codex 60th] once per trading day, not once per 24 hours"""
        api = _api(_state(r023.VWAP))
        self.assertEqual(api.edge_live_block_reason("005930", NOW, r023.VWAP), "")
        later = NOW.replace(hour=14, minute=20)
        with mock.patch.object(r003, "_wall_now", return_value=later):
            self.assertEqual(api.edge_live_block_reason("005930", later, r023.VWAP), "")
        self.assertEqual(len(self._notes()), 1)
        next_day = NOW + timedelta(days=1, hours=-1)                                         # 09:50 the next day
        with mock.patch.object(r003, "_wall_now", return_value=next_day):
            self.assertEqual(api.edge_live_block_reason("005930", next_day, r023.VWAP), "")
        self.assertEqual(len(self._notes()), 2)

    def test_an_unconfirmed_hand_part_neither_blocks_nor_notes(self):
        api = _api(_state(r023.VWAP, manual=None))
        self.assertEqual(api.edge_live_block_reason("005930", NOW, r023.VWAP), "")
        self.assertEqual(self._notes(), [])

    def test_a_failing_note_does_not_change_the_answer_and_is_tried_again(self):
        """[Codex 61st] the real log fails once: the answer stays "", the next check writes the note"""
        api = _api(_state(r023.VWAP))
        calls = []

        def flaky(m, *a, **k):
            calls.append(str(m))
            if len(calls) == 1:
                raise RuntimeError("log")
            self.lines.append(str(m))
        with mock.patch.object(r003, "log", side_effect=flaky):
            self.assertEqual(api.edge_live_block_reason("005930", NOW, r023.VWAP), "")
            self.assertEqual(self._notes(), [])
            self.assertEqual(api.edge_live_block_reason("005930", NOW, r023.VWAP), "")
            self.assertEqual(len(self._notes()), 1)
            self.assertEqual(api.edge_live_block_reason("005930", NOW, r023.VWAP), "")
        self.assertEqual(len(self._notes()), 1)

    def test_the_day_of_the_note_is_the_checks_own_time_and_one_entry_per_symbol(self):
        """[Codex 61st] `now` (the time of the check, also the day's book) decides the day, not the wall clock; one entry per
        (strategy, symbol) whatever the number of days"""
        api = _api(_state(r023.VWAP))
        next_day = NOW + timedelta(days=1, hours=-1)
        with mock.patch.object(r003, "_wall_now", return_value=next_day):             # wall clock already on the next day
            self.assertEqual(api.edge_live_block_reason("005930", NOW, r023.VWAP), "")
            self.assertEqual(api.edge_live_block_reason("005930", NOW, r023.VWAP), "")
        self.assertEqual(len(self._notes()), 1)
        self.assertEqual(api._mixed_noted, {(r023.VWAP, "354320"): DAY})
        with mock.patch.object(r003, "_wall_now", return_value=next_day):
            self.assertEqual(api.edge_live_block_reason("005930", next_day, r023.VWAP), "")
        self.assertEqual(len(self._notes()), 2)
        self.assertEqual(api._mixed_noted, {(r023.VWAP, "354320"): next_day.strftime("%Y%m%d")})


@unittest.skipIf(r003 is None, "r003 import failed (broker SDK not available)")
class MixedHoldingBuyPathTest(unittest.TestCase):
    """[Codex 60th] the real place_buy_order (the order-time check) with VWAP holding 354320 mixed with 3 shares by hand: another
    symbol is ordered; 354320 itself is not bought again (the account holds it - has_buy_exposure, unchanged)."""

    def _api(self):
        api = _api(_state(r023.VWAP))
        api.cano, api.acnt_prdt_cd = "00000000", "01"
        api.live_state = {"positions_meta": {}, "traded_today": {"354320"}}
        api.positions = {"354320": {"quantity": 14, "buy_price": 53_400.0, "current_price": 53_500.0}}
        api.buy_inflight_codes = set()
        api.trade_lock_until = {}
        api._holds_signature = None
        api._bot_order_window = {"buy": {}, "sell": {}}
        api.bot_ledger = {}
        api._fills_dirty, api._fills_next_query = False, None
        api.last_sell_fill_price, api.last_sell_confirm, api.startup_position_codes = {}, {}, set()
        return api

    def _buy(self, api, code):
        lines, sent = [], []
        with tempfile.TemporaryDirectory() as t, \
                mock.patch.object(r003, "LIVE_RUNTIME_DIR", Path(t)), \
                mock.patch.object(r003, "_stop_requested", return_value=False), \
                mock.patch.object(r003, "log_trade"), mock.patch.object(r003, "_entry_note"), \
                mock.patch.object(r003, "_log_trade_event_banner"), \
                mock.patch.object(r003, "log", side_effect=lambda m, *a, **k: lines.append(str(m))), \
                mock.patch.object(r003, "TRADING_STRATEGY_MODE", "normal"), \
                mock.patch.object(r001, "VWAP_LIVE_ORDER_KRW", 600_000), mock.patch.object(r001, "VWAP_LIVE_MAX_POSITIONS", 5), \
                mock.patch.object(r001, "VWAP_LIVE_MAX_ENTRIES_PER_DAY", 20), \
                mock.patch.object(r001, "VWAP_LIVE_DAILY_LOSS_KRW", 50_000), \
                mock.patch.object(r003, "_wall_now", return_value=NOW), \
                mock.patch.object(api, "get_affordable_buy_qty", return_value=50), \
                mock.patch.object(r003, "get_order_spec", return_value={"exchange": "KRX"}), \
                mock.patch.object(r003, "_fetch_bid_ask_price", return_value=(10_000.0, 10_050.0)), \
                mock.patch.object(api, "_order_cash", side_effect=lambda **kw: sent.append(kw) or
                                  {"rt_cd": "0", "odno": "0000301", "krx_fwdg_ord_orgno": "91"}), \
                mock.patch.object(api, "persist_live_state"):
            ok = api.place_buy_order(code, 10_020.0, 50, NOW, False, "regular", buy_detail="VWAP_LIVE x", code_name="S",
                                     strategy=r023.VWAP)
        return ok, sent, lines

    def test_another_symbol_is_ordered_while_a_holding_is_mixed(self):
        ok, sent, lines = self._buy(self._api(), "005930")
        self.assertTrue(ok)
        self.assertEqual(len(sent), 1)
        self.assertFalse([m for m in lines if "MIXED_HOLDING" in m or "매수 안 함" in m])
        self.assertEqual(sum("직접 매수분 섞임" in m for m in lines), 1)

    def test_the_mixed_symbol_itself_is_not_bought_again(self):
        ok, sent, lines = self._buy(self._api(), "354320")
        self.assertFalse(ok)
        self.assertEqual(sent, [])
        self.assertTrue(any("BUY_EXPOSURE_ACTIVE" in m for m in lines))


if __name__ == "__main__":
    unittest.main()
