# -*- coding: utf-8 -*-
"""[2026-12-14] (user 2026-12-14 "직접 산 종목의 수량은 관여하지 않고 진행") shares bought by hand on a symbol a side strategy
(VWAP / Edge AI) holds no longer stop that strategy's new buys (was MIXED_HOLDING_<code>). The strategy still sells and prices
only its own fills; the mix is noted once a day per symbol. No broker call, no file outside a temp folder."""
from __future__ import annotations

import sys
import unittest
from datetime import datetime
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

    def test_the_block_reason_is_gone_from_the_source(self):
        src = Path(r003.__file__).read_text(encoding="utf-8")
        self.assertNotIn('return f"MIXED_HOLDING_', src)


if __name__ == "__main__":
    unittest.main()
