# -*- coding: utf-8 -*-
"""[2026-12-30] (user "MA5 추세선이 우하향인데 왜 매수") r001 VWAP_ENTRY_TREND_GATE: the VWAP trend entry refuses a falling chart
(stage no_trend + trend_why) that only the rising 20-bar average let through. Real case: 125490 2026-12-30 09:21."""
from __future__ import annotations

import dataclasses
import re
import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
LIVE = Path(__file__).resolve().parents[1] / "live_trading"
sys.path.insert(0, str(LIVE))
import _test_env  # noqa: E402,F401  (first: pinned overrides + the live-runtime write guard)
import r029_vwap_trade as r029  # noqa: E402
import r041_tick_basis as r041  # noqa: E402

START = datetime(2026, 12, 30, 9, 1)
OLD = r029.VwapParams(tick_trigger=False)
GATE = dataclasses.replace(OLD, trend_gate=True)
RISE = [100.0 + 0.1 * i for i in range(17)]                     # 100.0 .. 101.6


def judge(closes, price=None, p=GATE, vwap=99.9):
    idx = pd.DatetimeIndex([START + timedelta(minutes=i) for i in range(len(closes))])
    raw = pd.DataFrame({"open": closes, "high": closes, "low": closes, "close": closes, "volume": 100.0}, index=idx)
    return r029.vwap_signal(raw, closes[-1] if price is None else price, idx[-1].to_pydatetime() + timedelta(seconds=5), None, p, vwap=vwap)


class TrendGate(unittest.TestCase):
    def test_falling_ma5_with_a_rising_middle_was_bought_and_is_refused_now(self):
        closes = RISE + [101.5, 101.3, 101.1, 100.8]
        ok, stage, info = judge(closes, p=dataclasses.replace(OLD, max_vwap_gap_pct=5.0))
        self.assertEqual((ok, stage, info["ma5_up"], info["bb_mid_up"]), (True, "signal", False, True))
        ok, stage, info = judge(closes, p=dataclasses.replace(GATE, max_vwap_gap_pct=5.0))
        self.assertEqual((ok, stage, info["trend_why"]), (False, "no_trend", "ma5_not_rising"))
        self.assertEqual(r029.trace_fields(stage, info)["trend_why"], "ma5_not_rising")

    def test_price_or_close_under_ma5_is_refused(self):
        up = RISE + [101.7, 101.8, 101.9, 102.0]                    # MA5 = 101.8
        p = dataclasses.replace(GATE, max_vwap_gap_pct=5.0)
        self.assertEqual(judge(up, p=p)[:2], (True, "signal"))
        self.assertEqual(judge(up, price=101.8, p=p)[:2], (True, "signal"))        # on MA5 = not under it
        self.assertEqual(judge(up, price=101.7, p=p)[2]["trend_why"], "below_ma5")
        dip = RISE + [102.0, 102.2, 102.4, 101.9]                                   # last close under a still rising MA5
        self.assertEqual(judge(dip, price=102.3, p=p)[2]["trend_why"], "below_ma5")

    def test_a_bounce_under_ma20_is_refused(self):
        fall = [103.0 - 0.15 * i for i in range(17)] + [100.5, 100.6, 100.7, 100.8]
        ok, stage, info = judge(fall)
        self.assertEqual((ok, stage, info["trend_why"]), (False, "no_trend", "ma5_below_ma20"))

    def test_unknown_values_are_refused(self):
        nan = float("nan")
        good = dict(close=10.0, price=10.0, ma5=9.0, ma5_prev=8.0, ma20=8.0)
        self.assertEqual(r029.falling_why(**good), "")
        for k in good:
            self.assertTrue(r029.falling_why(**{**good, k: nan}), k)

    def test_125490_at_0921(self):
        self.assertEqual(r029.falling_why(close=15550.0, price=15520.0, ma5=15606.0, ma5_prev=15624.0, ma20=15493.0), "ma5_not_rising")

    def test_60_tick_path_uses_the_same_gate(self):
        closes = RISE + [101.5, 101.3, 101.1, 100.8]
        idx = pd.DatetimeIndex([START + timedelta(minutes=i) for i in range(len(closes))])
        day = pd.DataFrame({"open": closes, "high": closes, "low": closes, "close": closes, "volume": 100.0, "vwap": 99.9}, index=idx)
        p = dataclasses.replace(GATE, bar_basis="60t", max_vwap_gap_pct=5.0)
        with mock.patch.object(r041, "frames", return_value=(day, None, "")), mock.patch.object(r041, "context", return_value={"shares": 1, "turnover": 1.0}), \
                mock.patch.object(r041, "round_ctx", return_value={}):
            self.assertEqual(r029.tick_vwap_signal("000001", 100.8, idx[-1].to_pydatetime() + timedelta(seconds=5), None, p)[:2], (False, "no_trend"))

    def test_config(self):
        self.assertTrue(re.search(r"^VWAP_ENTRY_TREND_GATE = True$", (LIVE / "r001_define_config.py").read_text(encoding="utf-8"), re.M))
        for v, want in ((True, True), (False, False), (None, True)):
            self.assertIs(r029.VwapParams.from_config(SimpleNamespace(VWAP_ENTRY_TREND_GATE=v, VWAP_BAR_BASIS="1m")).trend_gate, want)
        self.assertTrue(r029.VwapParams.from_config(SimpleNamespace(VWAP_BAR_BASIS="1m")).trend_gate)
        self.assertFalse(r029.VwapParams().trend_gate)


if __name__ == "__main__":
    unittest.main()
