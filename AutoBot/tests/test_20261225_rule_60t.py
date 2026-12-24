# -*- coding: utf-8 -*-
"""[2026-12-25] rule-60t (r001 RULE_BAR_BASIS "60t"): the triple trigger of r005 _009 judged on the day's 60-tick bars (r041 frames +
prior-day warm-up indicators) instead of the 1-minute frame; no usable 60-tick bars = reject; "1m" / legacy = the 1-minute path."""
from __future__ import annotations

import os
import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd

os.environ.setdefault("AUTO_TRADING_LIVE_OVERRIDES", "0")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))

import r005_buy_conditions as r005  # noqa: E402
import r041_tick_basis as r041  # noqa: E402

NOW = datetime(2026, 12, 26, 10, 0, 30)


def tick_frame(n: int, end: datetime, step_s: float = 20.0, start_price: float = 10_000.0, day=True) -> pd.DataFrame:
    idx = pd.DatetimeIndex([pd.Timestamp(end) - pd.Timedelta(seconds=step_s * (n - 1 - i)) for i in range(n)])
    px = [start_price + 10 * i for i in range(n)]
    return pd.DataFrame({"open": px, "high": [p + 10 for p in px], "low": [p - 10 for p in px], "close": [p + 5 for p in px],
                         "volume": [600.0] * n, "vwap": px, "acml_vol": [1000.0 * (i + 1) for i in range(n)],
                         "invalid": [False] * n}, index=idx)


def ctx_of():
    services = SimpleNamespace(get_frame_1min=mock.Mock(side_effect=AssertionError("1-minute fetch on the 60t basis")))
    return SimpleNamespace(code="005930", norm_code="005930", current_dt=NOW, price=10_300.0, triple_cross=False,
                           services=services, state=SimpleNamespace(buy_confirm_state={"005930": {"count": 1}}),
                           trigger_flag="-", steps_text="", rule_basis="1m")


class Rule60t(unittest.TestCase):
    def setUp(self):
        self.rejects: list[str] = []
        self.seen: list = []
        self.p = [mock.patch.object(r005, "_reject_hybrid", side_effect=lambda ctx, why: self.rejects.append(why)),
                  mock.patch.object(r005, "_steps_text", return_value="1min_trigger(-)"),
                  mock.patch.object(r005, "_008_triple_cross_trigger",
                                    side_effect=lambda ctx, frame: self.seen.append((ctx.rule_basis, frame)) or True),
                  mock.patch.object(r005, "ENTRY_TRIGGER_MODE", "triple")]
        for x in self.p:
            x.start()

    def tearDown(self):
        for x in self.p:
            x.stop()

    def test_the_trigger_gets_the_60t_frame_with_warmup_indicators(self):
        day = tick_frame(30, NOW - timedelta(seconds=5))
        warm = tick_frame(40, datetime(2026, 12, 24, 15, 19), start_price=9_000.0)
        calls = []

        def frames(code, now, stale, cfg=None):
            calls.append((code, now, stale))
            return day, warm, ""
        ctx = ctx_of()
        with mock.patch.dict(r005.__dict__, {"RULE_BAR_BASIS": "60t", "RULE_60T_BAR_STALE_SECONDS": 75.0}), \
                mock.patch.object(r041, "frames", side_effect=frames):
            self.assertTrue(r005._009_hybrid_1min_trigger(ctx))
        self.assertEqual(calls, [("005930", NOW, 75.0)])
        basis, frame = self.seen[0]
        self.assertEqual(basis, "60t")
        self.assertEqual(list(frame.index), list(day.index))
        for col in ("MA_5", "BB_MIDDLE", "MACD"):
            self.assertIn(col, frame.columns)
        # BB_MIDDLE (20) of the first day bar comes from the warm-up: the mean of the last 19 warm closes + its own close
        exp = (warm["close"].iloc[-19:].sum() + day["close"].iloc[0]) / 20
        self.assertAlmostEqual(float(frame["BB_MIDDLE"].iloc[0]), exp)
        self.assertEqual(self.rejects, [])
        ctx.services.get_frame_1min.assert_not_called()

    def test_no_usable_60t_bars_is_a_reject_without_the_1min_path(self):
        for answer, tag in (((None, None, "no_tick:no_file"), "no_tick:no_file"), ((None, None, "bar_stale_120s"), "bar_stale_120s"),
                            ((tick_frame(1, NOW), None, ""), "few_bars")):
            self.rejects.clear()
            ctx = ctx_of()
            with mock.patch.dict(r005.__dict__, {"RULE_BAR_BASIS": "60t"}), mock.patch.object(r041, "frames", return_value=answer):
                self.assertFalse(r005._009_hybrid_1min_trigger(ctx))
            self.assertEqual(self.rejects, [f"TRIPLE_CROSS_T60_FRAME_{tag}"])
            self.assertNotIn("005930", ctx.state.buy_confirm_state)
            self.assertEqual(self.seen, [])
        # frames raising is a reject too
        ctx = ctx_of()
        self.rejects.clear()
        with mock.patch.dict(r005.__dict__, {"RULE_BAR_BASIS": "60t"}), mock.patch.object(r041, "frames", side_effect=RuntimeError):
            self.assertFalse(r005._009_hybrid_1min_trigger(ctx))
        self.assertEqual(self.rejects, ["TRIPLE_CROSS_T60_FRAME_error_RuntimeError"])

    def test_1m_basis_and_legacy_mode_keep_the_1min_frame(self):
        m1 = tick_frame(30, NOW - timedelta(seconds=30), step_s=60.0)
        for basis, mode in (("1m", "triple"), ("bogus", "triple")):
            self.seen.clear()
            ctx = ctx_of()
            with mock.patch.dict(r005.__dict__, {"RULE_BAR_BASIS": basis}), \
                    mock.patch.object(r005, "_load_entry_frame_1min", return_value=m1), \
                    mock.patch.object(r041, "frames", side_effect=AssertionError("60t read")):
                self.assertTrue(r005._009_hybrid_1min_trigger(ctx))
            self.assertEqual(self.seen[0][0], "1m")
            self.assertIs(self.seen[0][1], m1)
        self.assertEqual(r005._basis_tag(SimpleNamespace(rule_basis="60t")), "@t60")
        self.assertEqual(r005._basis_tag(SimpleNamespace()), "")
        with mock.patch.dict(r005.__dict__, {"RULE_BAR_BASIS": " 60T "}):
            self.assertEqual(r005.rule_bar_basis(), "60t")

    def test_r001_default(self):
        import r001_define_config as r001
        self.assertEqual((r001.RULE_BAR_BASIS, r001.RULE_60T_BAR_STALE_SECONDS), ("1m", 90.0))   # off: the 12-25 replay was worse


if __name__ == "__main__":
    unittest.main()
