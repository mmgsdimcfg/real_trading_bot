# -*- coding: utf-8 -*-
"""[2026-12-19] VWAP low rebound entry (r001 VWAP_REBOUND_*, r029 vwap_signal p.rebound): below VWAP, recent 1-minute RSI(14)
oversold, RSI above its 6-bar average and a green last bar; regular session only; default off keeps the trend entry."""
from __future__ import annotations

import os
import sys
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

os.environ.setdefault("AUTO_TRADING_LIVE_OVERRIDES", "0")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))

import r001_define_config as r001  # noqa: E402
import r029_vwap_trade as r029  # noqa: E402
import r030_strategy_trace as r030  # noqa: E402

REB = r029.VwapParams(tick_trigger=False, rebound=True, rebound_rsi_max=25.0, rebound_lookback=5, rebound_below_vwap_pct=1.0)
TREND = r029.VwapParams(tick_trigger=False)


def frame(opens, closes, start="2026-12-18 09:01", vol=1000.0):
    idx = pd.date_range(start, periods=len(closes), freq="1min")
    o, c = np.array(opens, float), np.array(closes, float)
    return pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c, "volume": np.full(len(c), vol)},
                        index=idx)


def selloff_then_bounce(green_last=True):
    """30 bars at 100, 20 bars falling to ~95 (RSI deeply oversold), then one bounce bar"""
    closes = [100.0] * 30 + list(np.linspace(99.7, 95.0, 20))
    opens = [closes[0]] + closes[:-1]
    last_open, last_close = (95.0, 95.3) if green_last else (95.3, 95.0)
    return frame(opens + [last_open], closes + [last_close])


def now_of(raw):
    return (pd.Timestamp(raw.index[-1]) + pd.Timedelta(seconds=3)).to_pydatetime().replace(microsecond=0)


class ConfigTest(unittest.TestCase):
    def test_default_off_and_values_from_r001(self):
        self.assertFalse(r001.VWAP_REBOUND_ENTRY)
        p = r029.VwapParams.from_config(r001)
        self.assertEqual((p.rebound, p.rebound_rsi_max, p.rebound_lookback, p.rebound_below_vwap_pct),
                         (False, float(r001.VWAP_REBOUND_RSI_MAX), int(r001.VWAP_REBOUND_LOOKBACK_BARS), float(r001.VWAP_REBOUND_BELOW_VWAP_PCT)))
        self.assertFalse(r029.VwapParams.from_config(SimpleNamespace()).rebound)
        self.assertFalse(r029.VwapParams.from_config(SimpleNamespace(VWAP_REBOUND_ENTRY="true")).rebound)   # only a real True turns it on
        q = r029.VwapParams.from_config(SimpleNamespace(VWAP_REBOUND_ENTRY=True, VWAP_REBOUND_LOOKBACK_BARS=0, VWAP_REBOUND_BELOW_VWAP_PCT=-1))
        self.assertEqual((q.rebound, q.rebound_lookback, q.rebound_below_vwap_pct), (True, 1, 0.0))

    def test_r016_ranges(self):
        import r016_control as r016
        bad = r016.validate_vwap_live({"VWAP_REBOUND_RSI_MAX": 80.0, "VWAP_REBOUND_LOOKBACK_BARS": 0,
                                       "VWAP_REBOUND_BELOW_VWAP_PCT": 11.0}, {})
        self.assertEqual(set(bad), {"VWAP_REBOUND_RSI_MAX", "VWAP_REBOUND_LOOKBACK_BARS", "VWAP_REBOUND_BELOW_VWAP_PCT"})
        self.assertEqual(r016.validate_vwap_live({"VWAP_REBOUND_RSI_MAX": 25.0, "VWAP_REBOUND_LOOKBACK_BARS": 5,
                                                  "VWAP_REBOUND_BELOW_VWAP_PCT": 1.0}, {}), {})


class SignalTest(unittest.TestCase):
    def test_bounce_below_vwap_after_oversold_buys(self):
        raw = selloff_then_bounce()
        ok, stage, info = r029.vwap_signal(raw, 95.3, now_of(raw), None, REB)
        self.assertEqual((ok, stage, info["entry"]), (True, "signal", "rebound"))
        self.assertLessEqual(info["rsi_min"], 25.0)
        self.assertGreater(info["rsi"], info["rsi_signal"])
        self.assertTrue(r029.rebound_reason("VWAP_SIGNAL_REBOUND", {**info, "tick": "TICK_OFF"}).startswith("VWAP_SIGNAL_REBOUND_gap=-"))

    def test_each_failing_step(self):
        raw = selloff_then_bounce(green_last=False)
        self.assertEqual(r029.vwap_signal(raw, 95.0, now_of(raw), None, REB)[1], "no_rebound")       # red last bar
        steps, c = [], 100.0                    # a slow, choppy slide: well below VWAP but RSI stays around 40
        for i in range(40):
            c += -0.6 if i % 2 == 0 else 0.4
            steps.append(round(c, 2))
        closes = [100.0] * 30 + steps
        slide = frame([closes[0]] + closes[:-1], closes)
        ok, stage, info = r029.vwap_signal(slide, closes[-1], now_of(slide), None, REB)
        self.assertEqual(stage, "no_oversold")
        self.assertGreater(info["rsi_min"], 25.0)
        p = r029.VwapParams(tick_trigger=False, rebound=True, rebound_below_vwap_pct=10.0)
        self.assertEqual(r029.vwap_signal(raw, 95.3, now_of(raw), None, p)[1], "not_below_vwap")
        # the given day VWAP is used (live path): a VWAP at the price is not 1 % below
        self.assertEqual(r029.vwap_signal(raw, 95.3, now_of(raw), None, REB, vwap=95.4)[1], "not_below_vwap")

    def test_guards_and_sessions(self):
        raw = selloff_then_bounce()
        self.assertEqual(r029.vwap_signal(raw, 94.8, now_of(raw), None, REB)[1], "price_drop")        # live price fell after the bar
        self.assertEqual(r029.vwap_signal(raw, 95.3, now_of(raw), None, REB, session="nxt_after")[1], "regular_session_only")
        self.assertEqual(r029.vwap_signal(raw, 95.3, now_of(raw), None, REB, session="nxt_pre")[1], "regular_session_only")
        late = (pd.Timestamp(raw.index[-1]) + pd.Timedelta(seconds=200)).to_pydatetime()
        self.assertEqual(r029.vwap_signal(raw, 95.3, late, None, REB)[1], "stale")
        p = r029.VwapParams(tick_trigger=False, rebound=True, min_open_gap_pct=1.0)
        self.assertEqual(r029.vwap_signal(raw, 95.3, now_of(raw), None, p)[1], "low_gap")

    def test_trend_entry_unchanged_when_off(self):
        rising = frame(list(np.linspace(100, 103, 30)), list(np.linspace(100, 103, 30)))
        ok, stage, info = r029.vwap_signal(rising, 103.0, now_of(rising), None, TREND)
        self.assertEqual((ok, stage), (True, "signal"))
        self.assertNotIn("entry", info)
        self.assertEqual(r029.vwap_signal(rising, 103.0, now_of(rising), None, r029.VwapParams(tick_trigger=False, rebound=True))[1],
                         "not_below_vwap")
        raw = selloff_then_bounce()
        self.assertEqual(r029.vwap_signal(raw, 95.3, now_of(raw), None, TREND)[1], "below_vwap")

    def test_trace_and_reject_stage(self):
        raw = selloff_then_bounce()
        _ok, stage, info = r029.vwap_signal(raw, 95.3, now_of(raw), None, REB)
        t = r029.trace_fields(stage, info)
        self.assertEqual((t["entry"], t["stage"]), ("rebound", "signal"))
        self.assertIn("rsi_min", t)
        for detail, st in (("VWAP_SIGNAL_NOT_BELOW_VWAP", "not_below_vwap"), ("VWAP_SIGNAL_NO_OVERSOLD", "no_oversold"),
                           ("VWAP_SIGNAL_NO_REBOUND", "no_rebound"), ("VWAP_SIGNAL_BELOW_VWAP", "below_vwap")):
            self.assertEqual(r030.reject_stage(9, detail), st)


class RsiTest(unittest.TestCase):
    def test_wilder_rsi_matches_a_plain_loop(self):
        close = pd.Series([10, 11, 10.5, 10.2, 10.8, 10.8, 10.1, 9.9, 10.4, 10.0, 9.5, 9.7, 9.6, 9.0, 9.2, 9.4, 9.1], dtype=float)
        got = r029.rsi_wilder(close)
        a, g, l, want = 1 / 14, None, None, [float("nan")]
        for i in range(1, len(close)):
            d = close[i] - close[i - 1]
            up, dn = max(d, 0.0), max(-d, 0.0)
            g = up if g is None else (1 - a) * g + a * up
            l = dn if l is None else (1 - a) * l + a * dn
            want.append(100.0 if l == 0 else 100 - 100 / (1 + g / l))
        self.assertTrue(np.isnan(got.iloc[0]))
        np.testing.assert_allclose(got.iloc[1:].to_numpy(), np.array(want[1:]), rtol=1e-9)
        self.assertEqual(float(r029.rsi_wilder(pd.Series([1.0, 2.0, 3.0])).iloc[-1]), 100.0)   # no loss yet


if __name__ == "__main__":
    unittest.main()
