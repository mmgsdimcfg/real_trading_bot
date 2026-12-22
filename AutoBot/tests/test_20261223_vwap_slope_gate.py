# -*- coding: utf-8 -*-
"""[2026-12-23] (user "VWAP 틱봉이 하락중인 경우에는 매수 지양", vwap-exit-design-20261223) the VWAP 60t buy's slope gate (trend and rebound):
r029 tick_vwap_signal (60-tick regular-session path) refuses with stage vwap_falling when the exchange VWAP 30-minute slope
(r041 vwap_slope_pct) is not above VWAP_ENTRY_SLOPE_MIN_PCT, or is unknown. r001 VWAP_ENTRY_SLOPE_GATE / _MIN_PCT, r016 range.
The older fixtures run with the gate off (_test_env pinned values)."""
from __future__ import annotations

import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live_trading"))
import _test_env  # noqa: E402  (first: pinned overrides + the live-runtime write guard, before r001 loads)
import r001_define_config as r001  # noqa: E402
import r016_control as r016  # noqa: E402
import r029_vwap_trade as r029  # noqa: E402
import r041_tick_basis as r041  # noqa: E402
from test_r041_tick_basis import bar  # noqa: E402

NOW = datetime(2026, 12, 23, 10, 30, 5)


def day_frame(vwap_at, minutes=40):
    """one 60-tick bar per minute for `minutes` minutes ending at NOW; vwap_at(i) = the exchange VWAP at bar i"""
    bars = [bar(NOW - timedelta(minutes=minutes - 1 - i), close=100.0, vwap=vwap_at(i), acml=3000) for i in range(minutes)]
    return r041.bars_to_frame(bars)


def run(day, p):
    with mock.patch.object(r041, "frames", return_value=(day, None, "")), \
            mock.patch.object(r029, "vwap_signal", return_value=(True, "signal", {"entry": "rebound"})), \
            mock.patch.object(r041, "shares_of", return_value=1_000_000):
        return r029.tick_vwap_signal("000001", 100.0, NOW, None, p)


GATE = r029.VwapParams(bar_basis="60t", rebound=True, tick_trigger=False, slope_gate=True, slope_min=0.0)


class SlopeGate(unittest.TestCase):
    def test_rising_vwap_buys(self):
        ok, stage, info = run(day_frame(lambda i: 100.0 + 0.02 * i), GATE)
        self.assertEqual((ok, stage), (True, "signal"))
        self.assertGreater(info["vwap_slope"], 0)

    def test_falling_or_flat_vwap_is_refused(self):
        for f in (lambda i: 101.0 - 0.02 * i, lambda i: 100.0):
            ok, stage, info = run(day_frame(f), GATE)
            self.assertEqual((ok, stage), (False, "vwap_falling"))
            self.assertLessEqual(info["vwap_slope"], 0)

    def test_unknown_slope_is_refused(self):
        """fewer than 30 minutes of bars: no VWAP 30 minutes earlier -> nan -> no buy (fail-closed)"""
        day = day_frame(lambda i: 100.0 + 0.02 * i, minutes=10)
        self.assertNotEqual(r041.vwap_slope_pct(day), r041.vwap_slope_pct(day))       # nan
        self.assertEqual(run(day, GATE)[:2], (False, "vwap_falling"))

    def test_threshold_and_gate_off(self):
        rising_a_little = day_frame(lambda i: 100.0 + 0.001 * i)                          # ~ +0.03% in 30 minutes
        slope = r041.vwap_slope_pct(rising_a_little)
        self.assertTrue(0 < slope < 0.05)
        hi = r029.VwapParams(bar_basis="60t", rebound=True, tick_trigger=False, slope_gate=True, slope_min=0.05)
        self.assertEqual(run(rising_a_little, hi)[1], "vwap_falling")
        off = r029.VwapParams(bar_basis="60t", rebound=True, tick_trigger=False)          # dataclass default: gate off
        self.assertFalse(off.slope_gate)
        self.assertEqual(run(day_frame(lambda i: 101.0 - 0.02 * i), off)[:2], (True, "signal"))

    def test_checked_after_the_earlier_stages(self):
        """the signal / shares / turnover stages keep their order (the gate is the last check)"""
        fall = day_frame(lambda i: 101.0 - 0.02 * i)
        with mock.patch.object(r041, "frames", return_value=(fall, None, "")), \
                mock.patch.object(r029, "vwap_signal", return_value=(False, "no_oversold", {})), \
                mock.patch.object(r041, "shares_of", return_value=1_000_000):
            self.assertEqual(r029.tick_vwap_signal("000001", 100.0, NOW, None, GATE)[1], "no_oversold")
        low = r029.VwapParams(bar_basis="60t", rebound=True, tick_trigger=False, slope_gate=True, turnover_min=50.0)
        self.assertEqual(run(fall, low)[1], "low_turnover")

    def test_bad_slope_values_fail_closed(self):
        day = day_frame(lambda i: 100.0 + 0.02 * i)
        for bad in (None, True, "0.5", float("nan"), float("inf"), float("-inf")):
            ctx = {"turnover": 0.3, "shares": 1_000_000, "vwap_slope": bad, "above_vwap": 1.0}
            with mock.patch.object(r041, "context", return_value=ctx):
                self.assertEqual(run(day, GATE)[1], "vwap_falling", bad)

    def test_trend_mode_has_the_gate_too(self):
        """[agy P2] VWAP_REBOUND_ENTRY false (trend mode, live since 12-23 00:02) goes through the same 60t path"""
        trend = r029.VwapParams(bar_basis="60t", rebound=False, tick_trigger=False, slope_gate=True, slope_min=0.0)
        with mock.patch.object(r041, "frames", return_value=(day_frame(lambda i: 101.0 - 0.02 * i), None, "")), \
                mock.patch.object(r029, "vwap_signal", return_value=(True, "signal", {})) as sig, \
                mock.patch.object(r041, "shares_of", return_value=1_000_000):
            self.assertEqual(r029.tick_vwap_signal("000001", 100.0, NOW, None, trend)[:2], (False, "vwap_falling"))
        self.assertFalse(sig.call_args.args[4].rebound)
        self.assertEqual(run(day_frame(lambda i: 100.0 + 0.02 * i), trend)[:2], (True, "signal"))

    def test_the_trace_keeps_the_slope(self):
        """[agy P2] the timeline trace row carries the slope the refusal read"""
        ok, stage, info = run(day_frame(lambda i: 101.0 - 0.02 * i), GATE)
        row = r029.trace_fields(stage, info)
        self.assertEqual(row["stage"], "vwap_falling")
        self.assertLess(row["vwap_slope"], 0)


class Config(unittest.TestCase):
    def test_shipped_defaults_and_the_fixtures_pin(self):
        self.assertIs(_test_env.shipped_default("VWAP_ENTRY_SLOPE_GATE"), True)
        self.assertEqual(_test_env.shipped_default("VWAP_ENTRY_SLOPE_MIN_PCT"), 0.0)
        self.assertIs(r001.VWAP_ENTRY_SLOPE_GATE, False)                                   # the older fixtures: gate off

    def test_from_config(self):
        p = r029.VwapParams.from_config(SimpleNamespace(VWAP_ENTRY_SLOPE_GATE=True, VWAP_ENTRY_SLOPE_MIN_PCT=0.1))
        self.assertEqual((p.slope_gate, p.slope_min), (True, 0.1))
        p = r029.VwapParams.from_config(SimpleNamespace())
        self.assertEqual((p.slope_gate, p.slope_min), (False, 0.0))
        p = r029.VwapParams.from_config(SimpleNamespace(VWAP_ENTRY_SLOPE_GATE="true"))     # not a bool: off
        self.assertFalse(p.slope_gate)

    def test_r016_range(self):
        self.assertEqual(r016.VWAP_LIVE_RANGES["VWAP_ENTRY_SLOPE_MIN_PCT"], (-5.0, 5.0))
        for bad in (5.5, -6, True, "0"):
            self.assertIn("VWAP_ENTRY_SLOPE_MIN_PCT", r016.validate_vwap_live({"VWAP_ENTRY_SLOPE_MIN_PCT": bad}, {}), bad)
        for ok in (0, 0.0, -0.1, 5.0):
            self.assertNotIn("VWAP_ENTRY_SLOPE_MIN_PCT", r016.validate_vwap_live({"VWAP_ENTRY_SLOPE_MIN_PCT": ok}, {}), ok)

    def test_r016_set_the_gate_rollback(self):
        """[agy P2] `r016 set VWAP_ENTRY_SLOPE_GATE=false` (the rollback) stores a bool; a non-bool is refused"""
        for text, want in (("VWAP_ENTRY_SLOPE_GATE=false", False), ("VWAP_ENTRY_SLOPE_GATE=true", True)):
            key, value = r016.parse_assignment(text)
            accepted, rejected = r016.validate_assignments({key: value})
            self.assertEqual((accepted, rejected), ({key: want}, {}), text)
            self.assertIs(accepted[key], want)
        for text in ("VWAP_ENTRY_SLOPE_GATE=0", "VWAP_ENTRY_SLOPE_GATE=off", "VWAP_ENTRY_SLOPE_GATE=\"false\""):
            key, value = r016.parse_assignment(text)
            accepted, rejected = r016.validate_assignments({key: value})
            self.assertIn(key, rejected, text)


if __name__ == "__main__":
    unittest.main()
