# -*- coding: utf-8 -*-
"""[2026-12-24] (user, edge-entry-window-20261224) the Edge AI regular-session buy window is a setting: r001 EDGE_ENTRY_START /
EDGE_ENTRY_END ("HHMM", default 0905 / 1450 = the old fixed window). The paper runner (r022) and the live order check (r003
_side_spec entry_end) read the same values; r016 refuses values outside 09:05 ~ 15:20 or start >= end."""
from __future__ import annotations

import json
import sys
import unittest
from datetime import time as dt_time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live_trading"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data_simulation"))
import _test_env  # noqa: E402,F401  (first: pinned overrides + the live-runtime write guard, before r001 loads)
import r001_define_config as r001  # noqa: E402
import r016_control as r016  # noqa: E402
import r022_edge_only as r022  # noqa: E402
from test_r022_edge_only import Base, frame  # noqa: E402  (Base has no tests of its own)
import test_edge_strategy_mode as esm  # noqa: E402  (module import: its tests are not collected twice)


class WindowValueTest(unittest.TestCase):
    def test_shipped_defaults_are_the_old_window(self):
        self.assertEqual((r016.base_value("EDGE_ENTRY_START"), r016.base_value("EDGE_ENTRY_END")), ("0905", "1450"))
        self.assertEqual(r022.edge_entry_window(SimpleNamespace(EDGE_ENTRY_START="0905", EDGE_ENTRY_END="1450")),
                         (dt_time(9, 5), dt_time(14, 50)))

    def test_set_values_and_fallbacks(self):
        w = r022.edge_entry_window
        self.assertEqual(w(SimpleNamespace(EDGE_ENTRY_START="0930", EDGE_ENTRY_END="14:00")), (dt_time(9, 30), dt_time(14, 0)))
        self.assertEqual(w(SimpleNamespace(EDGE_ENTRY_START="0905", EDGE_ENTRY_END="1520")), (dt_time(9, 5), dt_time(15, 20)))
        default = (r022.ENTRY_START, r022.ENTRY_END)
        for start, end in (("0900", "1450"), ("0905", "1525"), ("1400", "1400"), ("1430", "1000"), ("abc", "1450"),
                           ("0905", None), ("0905", "2460")):
            self.assertEqual(w(SimpleNamespace(EDGE_ENTRY_START=start, EDGE_ENTRY_END=end)), default, (start, end))
        self.assertEqual(w(SimpleNamespace()), default)          # an older r001 without the keys


class RunnerWindowTest(Base):
    def test_runner_buys_only_inside_the_set_window(self):
        r = self.runner(entry_window=(dt_time(9, 30), dt_time(14, 0)))
        r.on_symbol("010060", "x", self.at("09:20"), frame(20), 10300)
        self.assertEqual(r.sym_state["010060"]["stage"], "outside_window")
        r.on_symbol("010060", "x", self.at("09:31"), frame(31), 10300)
        self.assertEqual(r.entries_today, 1)
        self.assertTrue(r.write_status(self.at("09:31"), force=True))
        status = json.loads(r.status_path.read_text(encoding="utf-8"))
        self.assertEqual(status["entry_window"], ["09:30", "14:00"])

    def test_end_is_exclusive(self):
        r = self.runner(entry_window=(dt_time(9, 5), dt_time(9, 30)))
        r.on_symbol("010060", "x", self.at("09:30"), frame(30), 10300)
        self.assertEqual(r.sym_state["010060"]["stage"], "outside_window")
        self.assertEqual(r.entries_today, 0)

    def test_no_window_keeps_the_old_one(self):
        r = self.runner()
        self.assertEqual((r.entry_start, r.entry_end), (dt_time(9, 5), dt_time(14, 50)))


class LiveEndTest(unittest.TestCase):
    def test_live_order_end_follows_the_setting(self):
        import r003_trade_live_execute as r003
        self.assertEqual(r003._side_spec(r003.r023.EDGE).entry_end, dt_time(14, 50))
        with mock.patch.object(r001, "EDGE_ENTRY_END", "1400"):
            self.assertEqual(r003._side_spec(r003.r023.EDGE).entry_end, dt_time(14, 0))
        with mock.patch.object(r001, "EDGE_ENTRY_END", "1600"):                  # refused value -> the default window
            self.assertEqual(r003._side_spec(r003.r023.EDGE).entry_end, dt_time(14, 50))


class LiveSignalWindowTest(unittest.TestCase):
    """(agy review P0) the live Edge signal r005 _e09 (parallel EDGE_LIVE_ORDERS and the "edge" strategy mode) keeps the same
    [start, end) window as the paper runner: the wall clock and the confirmed bar label"""
    ctx = esm.BuySignalTest.ctx
    run_signal = esm.BuySignalTest.run_signal

    def test_default_window_buys_at_10(self):
        c, _ = self.ctx()
        self.assertTrue(self.run_signal(c)[0])

    def test_before_the_start_by_the_clock(self):
        with mock.patch.object(r001, "EDGE_ENTRY_START", "1001"):
            c, logs = self.ctx()
            ok, gate = self.run_signal(c)
        self.assertFalse(ok)
        self.assertIn("EDGE_SIGNAL_OUTSIDE_WINDOW_10:01-14:50_now=10:00:05", logs[-1])
        gate.evaluate.assert_not_called()

    def test_end_is_exclusive_by_the_clock(self):
        with mock.patch.object(r001, "EDGE_ENTRY_END", "1000"):
            c, logs = self.ctx()
            self.assertFalse(self.run_signal(c)[0])
        self.assertIn("EDGE_SIGNAL_OUTSIDE_WINDOW_09:05-10:00_now=", logs[-1])

    def test_bar_before_the_start(self):
        from datetime import datetime
        with mock.patch.object(r001, "EDGE_ENTRY_START", "1000"):
            c, logs = self.ctx(frame=esm.bars(n=59))                        # last bar 09:59, expected at 10:00:01
            c.current_dt = datetime(2026, 11, 12, 10, 0, 1)
            self.assertFalse(self.run_signal(c)[0])
        self.assertIn("EDGE_SIGNAL_OUTSIDE_WINDOW_10:00-14:50_bar=09:59", logs[-1])

    def test_bad_values_keep_the_default_window(self):
        with mock.patch.object(r001, "EDGE_ENTRY_START", "1100"), mock.patch.object(r001, "EDGE_ENTRY_END", "1000"):
            c, _ = self.ctx()
            self.assertTrue(self.run_signal(c)[0])


class ControlValidateTest(unittest.TestCase):
    def v(self, accepted, overrides=None):
        acc = dict(accepted)
        return r016.validate_edge_entry_window(acc, overrides or {}), acc

    def test_accepts_and_normalizes(self):
        rej, acc = self.v({"EDGE_ENTRY_START": "09:30", "EDGE_ENTRY_END": "1400"})
        self.assertEqual(rej, {})
        self.assertEqual(acc, {"EDGE_ENTRY_START": "0930", "EDGE_ENTRY_END": "1400"})
        self.assertEqual(self.v({"EDGE_ENTRY_END": "1520"})[0], {})
        self.assertEqual(self.v({"OTHER": 1})[0], {})

    def test_refuses_out_of_range_and_bad_values(self):
        for v in ("0900", "1521", "25:00", "abc", "", 930):
            self.assertIn("EDGE_ENTRY_START", self.v({"EDGE_ENTRY_START": v})[0], v)

    def test_start_must_be_before_end_with_the_stored_values(self):
        self.assertIn("EDGE_ENTRY_START", self.v({"EDGE_ENTRY_START": "1500"})[0])              # base end 14:50
        self.assertIn("EDGE_ENTRY_END", self.v({"EDGE_ENTRY_END": "1000"}, {"EDGE_ENTRY_START": "1030"})[0])
        self.assertEqual(self.v({"EDGE_ENTRY_START": "1500", "EDGE_ENTRY_END": "1520"})[0], {})

    def test_a_refused_key_keeps_its_stored_value_for_the_order_check(self):
        # (agy review P2) START refused -> END is checked against the stored START, not let through
        rej, _ = self.v({"EDGE_ENTRY_START": "0900", "EDGE_ENTRY_END": "1330"}, {"EDGE_ENTRY_START": "1400", "EDGE_ENTRY_END": "1500"})
        self.assertEqual(set(rej), {"EDGE_ENTRY_START", "EDGE_ENTRY_END"})
        rej, _ = self.v({"EDGE_ENTRY_START": "1430", "EDGE_ENTRY_END": "1530"}, {"EDGE_ENTRY_START": "1000", "EDGE_ENTRY_END": "1400"})
        self.assertEqual(set(rej), {"EDGE_ENTRY_START", "EDGE_ENTRY_END"})
        rej, _ = self.v({"EDGE_ENTRY_START": "1100", "EDGE_ENTRY_END": "1530"}, {"EDGE_ENTRY_END": "1400"})
        self.assertEqual(set(rej), {"EDGE_ENTRY_END"})                        # 11:00 < stored 14:00 is fine


if __name__ == "__main__":
    unittest.main()
