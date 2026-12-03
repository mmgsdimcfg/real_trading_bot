# -*- coding: utf-8 -*-
"""[2026-12-03] (user) a symbol whose one share costs more than the VWAP live per-order cap (min of VWAP_LIVE_ORDER_KRW and
MAX_ORDER_AMOUNT_KRW) is never bought: its new VWAP buy is not judged (r003 side_share_over_cap), one log line an hour."""
from __future__ import annotations

import os
import sys
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

os.environ.setdefault("AUTO_TRADING_LIVE_OVERRIDES", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live_trading"))
import r001_define_config as r001  # noqa: E402

try:
    import r003_trade_live_execute as r003  # noqa: E402
except Exception:  # broker SDK missing on this machine
    r003 = None


@unittest.skipIf(r003 is None, "r003 import failed (broker SDK not available)")
class OverCapTest(unittest.TestCase):
    NOW = datetime(2026, 12, 3, 10, 0, 0)

    def _caps(self, vwap=600_000, total=600_000):
        return mock.patch.object(r001, "VWAP_LIVE_ORDER_KRW", vwap), mock.patch.object(r003, "MAX_ORDER_AMOUNT_KRW", total)

    def test_the_cap_is_the_smaller_of_the_two_limits(self):
        a, b = self._caps(600_000, 1_000_000)
        with a, b:
            self.assertEqual(r003.side_share_over_cap(r003.r023.VWAP, 1_311_000), 600_000.0)
            self.assertEqual(r003.side_share_over_cap(r003.r023.VWAP, 700_000), 600_000.0)
            self.assertIsNone(r003.side_share_over_cap(r003.r023.VWAP, 573_000))
            self.assertIsNone(r003.side_share_over_cap(r003.r023.VWAP, 600_000))      # exactly one share fits
        a, b = self._caps(1_000_000, 500_000)
        with a, b:
            self.assertEqual(r003.side_share_over_cap(r003.r023.VWAP, 573_000), 500_000.0)

    def test_edge_bad_price_and_zero_cap_are_not_skipped(self):
        a, b = self._caps()
        with a, b:
            self.assertIsNone(r003.side_share_over_cap(r003.r023.EDGE, 1_311_000))      # only VWAP
            for p in (None, 0, -1, "x"):
                self.assertIsNone(r003.side_share_over_cap(r003.r023.VWAP, p))
        a, b = self._caps(0, 600_000)
        with a, b:
            self.assertIsNone(r003.side_share_over_cap(r003.r023.VWAP, 1_311_000))      # cap 0: left to the config check

    def _try(self, price, logs):
        api = mock.Mock()
        api.is_edge_symbol.return_value = False
        api.has_pending_order.return_value = False
        api.edge_live_block_reason.return_value = "STOP_HERE"       # the first thing after the price check
        a, b = self._caps()
        with a, b, mock.patch.dict(r003._METHOD_TARGETS, {}), mock.patch.object(r003, "log", logs.append), \
                mock.patch.object(r003, "is_regular_session", return_value=True):
            out = r003._edge_live_try_buy(api, {"enabled": True, "bar_seen": {}}, "207940", "삼성바이오로직스", "207940_삼성바이오",
                                          self.NOW, False, price, "live", self.NOW, None, {}, set(), set(), set(), set(), None, None,
                                          {}, {}, strategy=r003.r023.VWAP)
        return out, api

    def test_an_over_cap_symbol_is_not_judged(self):
        logs: list = []
        out, api = self._try(1_311_000.0, logs)
        self.assertFalse(out)
        api.edge_live_block_reason.assert_not_called()                # returned before the limits / conditions
        self.assertEqual(len(logs), 1)
        self.assertIn("신규 매수 평가 안 함", logs[0])
        self.assertIn("1회 한도 600,000원", logs[0])

    def test_the_note_repeats_only_after_an_hour_on_the_same_api(self):
        api = mock.Mock()
        logs: list = []
        with mock.patch.object(r003, "log", logs.append):
            for _ in range(5):
                r003._edge_note(api, "207940", "over_cap", "x", 3600.0)
        self.assertEqual(len(logs), 1)

    def test_a_buyable_symbol_goes_on(self):
        out, api = self._try(573_000.0, [])
        self.assertFalse(out)
        api.edge_live_block_reason.assert_called_once()


if __name__ == "__main__":
    unittest.main()
