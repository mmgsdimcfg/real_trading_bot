# -*- coding: utf-8 -*-
"""[2026-12-08] (user) r003 _MinuteHistoryFetcher: KIS day 1m bars in the background for the Edge AI feature history"""
from __future__ import annotations

import os
import sys
import threading
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

os.environ.setdefault("AUTO_TRADING_LIVE_OVERRIDES", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live_trading"))

import r003_trade_live_execute as r003  # noqa: E402
import r018_kis_market as r018  # noqa: E402


class MinuteHistoryTest(unittest.TestCase):
    def test_first_ask_queues_then_the_bars_come_end_labeled(self):
        got = threading.Event()

        def minutes(code, d, client=None):
            got.set()
            return {"rows": [["090000", 1, 2, 0.5, 1.5, 10], ["090100", 1.5, 2, 1, 1.8, 5]]}
        f = r003._MinuteHistoryFetcher()
        now = datetime(2026, 12, 8, 10, 0, 0)
        with mock.patch.object(r018, "minutes", minutes):
            self.assertIsNone(f.get("005930", now))          # never blocks: queued
            self.assertTrue(got.wait(5))
            for _ in range(100):
                df = f.get("005930", now)
                if df is not None:
                    break
                threading.Event().wait(0.02)
        self.assertEqual([t.strftime("%H:%M") for t in df.index], ["09:01", "09:02"])
        self.assertEqual(df["close"].tolist(), [1.5, 1.8])

    def test_a_failure_waits_before_the_next_try(self):
        calls = []

        def boom(code, d, client=None):
            calls.append(code)
            raise RuntimeError("x")
        f = r003._MinuteHistoryFetcher()
        now = datetime(2026, 12, 8, 10, 0, 0)
        with mock.patch.object(r018, "minutes", boom), mock.patch.object(r003, "log", lambda m: None):
            f.get("005930", now)
            for _ in range(100):
                if calls and not f._pending:
                    break
                threading.Event().wait(0.02)
            self.assertIsNone(f.get("005930", now))
        self.assertEqual(calls, ["005930"])


if __name__ == "__main__":
    unittest.main()
