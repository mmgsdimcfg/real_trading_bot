# -*- coding: utf-8 -*-
"""[2026-12-06] 규칙 매매 정규장 신규 매수 마감 RULE_REGULAR_NO_BUY_AFTER (사용자 승인 "v1 적용")."""
from __future__ import annotations

import os
import sys
import unittest
from datetime import datetime, time
from pathlib import Path
from unittest import mock

os.environ.setdefault("AUTO_TRADING_LIVE_OVERRIDES", "off")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))
sys.path.insert(0, str(ROOT / "data_simulation"))

import r001_define_config as r001  # noqa: E402
import r002_strategy_core_shared as r002  # noqa: E402


class TestRuleRegularNoBuyAfter(unittest.TestCase):
    def test_default_0935(self):
        self.assertEqual(r001.RULE_REGULAR_NO_BUY_AFTER, "0935")
        self.assertTrue(r001.live_override_key_allowed("RULE_REGULAR_NO_BUY_AFTER", r001.RULE_REGULAR_NO_BUY_AFTER))
        self.assertEqual(r002.rule_regular_no_buy_after_time(), time(9, 35))
        self.assertFalse(r002.is_rule_regular_buy_closed(time(9, 34, 59)))
        self.assertTrue(r002.is_rule_regular_buy_closed(time(9, 35)))
        self.assertTrue(r002.is_rule_regular_buy_closed(time(14, 0)))

    def test_off_and_invalid(self):
        for v in ("", "9:35x", "2500", None):
            with mock.patch.object(r002, "RULE_REGULAR_NO_BUY_AFTER", v):
                self.assertIsNone(r002.rule_regular_no_buy_after_time())
                self.assertFalse(r002.is_rule_regular_buy_closed(time(14, 0)))
        with mock.patch.object(r002, "RULE_REGULAR_NO_BUY_AFTER", "09:45"):
            self.assertEqual(r002.rule_regular_no_buy_after_time(), time(9, 45))


class TestR003EntryAllowed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import r003_trade_live_execute as r003
        cls.r003 = r003

    def test_rule_only(self):
        f = self.r003.is_new_entry_allowed
        d = datetime(2026, 12, 7, 9, 34, 59)
        self.assertTrue(f(d, False))
        late = datetime(2026, 12, 7, 10, 0)
        self.assertFalse(f(late, False))
        self.assertFalse(f(late, False, "rule"))
        # VWAP / Edge AI 매매는 자기 시간 규칙 그대로
        self.assertTrue(f(late, False, "vwap"))
        self.assertTrue(f(late, False, "edge"))
        with mock.patch.object(self.r003, "is_rule_regular_buy_closed", lambda t: False):
            self.assertTrue(f(late, False))


class TestG003Parity(unittest.TestCase):
    def test_g003(self):
        import pandas as pd
        import g003_trade_simulate_by_date as g003
        self.assertTrue(g003.is_new_entry_allowed(pd.Timestamp("2026-12-07 09:30"), False))
        self.assertFalse(g003.is_new_entry_allowed(pd.Timestamp("2026-12-07 09:35"), False))


if __name__ == "__main__":
    unittest.main()
