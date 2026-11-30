# -*- coding: utf-8 -*-
"""[2026-12-01] r003 market-day check: a KIS holiday API timeout no longer stops r003 on a trading day (user 2026-12-01) -
retries, then the r014 calendar decides; a fallback answer is not cached for the whole day."""
from __future__ import annotations

import contextlib
import io
import sys
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))

with contextlib.redirect_stdout(io.StringIO()):
    import r003_trade_live_execute as r003  # noqa: E402


class MarketDayTests(unittest.TestCase):
    def setUp(self):
        r003._MARKET_DAY_STATUS_CACHE.clear()
        r003._MARKET_DAY_FALLBACK.clear()
        self.sleep = mock.patch.object(r003.time, "sleep", lambda s: None)
        self.sleep.start()

    def tearDown(self):
        self.sleep.stop()
        r003._MARKET_DAY_STATUS_CACHE.clear()
        r003._MARKET_DAY_FALLBACK.clear()

    def _with(self, fn):
        return mock.patch.object(r003.dsf, "chk_holiday", fn, create=True)

    def test_a_timeout_then_an_answer_is_retried(self):
        calls = {"n": 0}

        def fn(bass_dt):
            calls["n"] += 1
            if calls["n"] == 1:
                raise TimeoutError("Read timed out")
            return pd.DataFrame([{"bass_dt": bass_dt, "opnd_yn": "Y"}])
        with self._with(fn):
            ok, msg = r003.get_market_day_status(datetime(2026, 12, 1, 8, 1))
        self.assertTrue(ok)
        self.assertIn("source=chk_holiday", msg)
        self.assertEqual(calls["n"], 2)

    def test_no_answer_uses_the_calendar_not_fail_closed(self):
        def fn(bass_dt):
            raise TimeoutError("Read timed out")
        with self._with(fn):
            ok, msg = r003.get_market_day_status(datetime(2026, 12, 1, 8, 1))     # a weekday not in the calendar
            self.assertTrue(ok)
            self.assertIn("source=calendar_fallback", msg)
            ok, msg = r003.get_market_day_status(datetime(2026, 12, 25, 8, 1))    # 성탄절 in r014_market_calendar.txt
            self.assertFalse(ok)
            self.assertIn("CLOSED | source=calendar_fallback", msg)
        # not kept for the day: after the recheck time the API answers
        self.assertNotIn("20261201", r003._MARKET_DAY_STATUS_CACHE)
        r003._MARKET_DAY_FALLBACK["20261201"] = (0.0, r003._MARKET_DAY_FALLBACK["20261201"][1])
        with self._with(lambda bass_dt: pd.DataFrame([{"bass_dt": bass_dt, "opnd_yn": "Y"}])):
            ok, msg = r003.get_market_day_status(datetime(2026, 12, 1, 8, 10))
        self.assertIn("source=chk_holiday", msg)

    def test_the_calendar_unreadable_too_still_fails_closed(self):
        def fn(bass_dt):
            raise TimeoutError("x")
        import r014_market_calendar as r014
        with self._with(fn), mock.patch.object(r014, "session_hours", side_effect=OSError("gone")), \
                mock.patch.object(r003, "MARKET_DAY_FAIL_CLOSED", True):
            ok, msg = r003.get_market_day_status(datetime(2026, 12, 1, 8, 1))
        self.assertFalse(ok)
        self.assertIn("fail_closed", msg)

    def test_the_api_closed_answer_is_kept(self):
        with self._with(lambda bass_dt: pd.DataFrame([{"bass_dt": bass_dt, "opnd_yn": "N"}])):
            ok, msg = r003.get_market_day_status(datetime(2026, 12, 2, 8, 1))
        self.assertFalse(ok)
        self.assertIn("20261202", r003._MARKET_DAY_STATUS_CACHE)


if __name__ == "__main__":
    unittest.main()
