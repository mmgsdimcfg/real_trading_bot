# -*- coding: utf-8 -*-
"""[2026-12-24] (user 2026-12-24: Edge AI 매수 판정 비어 있음) Edge AI paper on 60-tick bars: a watched symbol without a judgeable
60-tick bar (no tick file - outside the 40 tick subscriptions -, few bars, stale ...) writes one timeline trace row a minute with
the reason while a buy could be judged. Record only: the status stage text, the new-bar check and the decisions stay as before."""
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for sub in ("live_trading", "data_simulation", "tests"):
    sys.path.insert(0, str(ROOT / sub))

import r022_edge_only as r022  # noqa: E402,F401
import r030_strategy_trace as r030  # noqa: E402
from test_r022_edge_only import Base  # noqa: E402
from test_20261223_edge_60t import bars60  # noqa: E402


class EdgeNoTickTraceTest(Base):
    def r60(self, **kw):
        r = self.runner(**kw)
        r.bar_basis = "60t"
        r.trace_enabled = True
        return r

    def poll(self, r, hhmm, why="no_tick:no_file", frame=None, code="030530", group="watch"):
        with mock.patch.object(r, "_regular_60t", return_value=(frame, why)), \
                mock.patch.object(r030, "trace", return_value=True) as tr:
            r.on_symbol(code, "원익홀딩스", self.at(hhmm), None, 29300.0, group=group)
        return tr

    def test_no_tick_file_writes_one_row_a_minute(self):
        r = self.r60()
        tr = self.poll(r, "09:30")
        self.assertEqual(tr.call_count, 1)
        args, kw = tr.call_args
        self.assertEqual(args[1], "edge")
        self.assertEqual(args[4:7], ("030530", "paper", "no_tick"))
        self.assertEqual(kw["tick"], "no_tick:no_file")
        self.assertEqual(kw["basis"], "60t")
        self.assertEqual(kw["bar"], "09:30:00")
        self.assertEqual(r.sym_state["030530"]["stage"], "no_tick:no_tick:no_file")   # status text as before
        self.assertEqual(self.poll(r, "09:30").call_count, 0)                           # same minute: no second row
        self.assertEqual(self.poll(r, "09:31").call_count, 1)

    def test_reason_to_stage(self):
        for why, stage in (("few_bars_3", "wait_bars"), ("bar_stale_200s", "stale"), ("invalid_bar", "invalid_bar"),
                           ("no_vwap", "no_vwap"), ("no_tick:no_file", "no_tick"), ("something_else", "no_tick")):
            r = self.r60()
            tr = self.poll(r, "09:40", why=why)
            self.assertEqual(tr.call_args[0][6], stage, why)
            self.assertEqual(tr.call_args[1]["tick"], why)
        self.assertEqual(r.sym_state["030530"]["stage"], "no_tick:something_else")

    def test_stale_bars_with_a_frame_also_get_a_row(self):
        r = self.r60()
        tr = self.poll(r, "09:30", why="bar_stale_200s", frame=bars60("09:00:30", 40))
        self.assertEqual(tr.call_args[0][6], "stale")
        self.assertNotIn("030530", r.positions)

    def test_no_row_outside_the_buy_window(self):
        r = self.r60()
        self.assertEqual(self.poll(r, "09:03").call_count, 0)
        self.assertEqual(self.poll(r, "14:50").call_count, 0)
        self.assertEqual(self.poll(r, "15:10").call_count, 0)

    def test_collector_group_and_trace_off_write_nothing(self):
        r = self.r60()
        self.assertEqual(self.poll(r, "09:30", group="collector").call_count, 0)
        r2 = self.r60()
        r2.trace_enabled = False
        self.assertEqual(self.poll(r2, "09:30").call_count, 0)

    def test_bars_later_are_judged_as_before(self):
        r = self.r60()
        self.poll(r, "09:30")
        self.assertEqual(r.last_bar.get("030530"), None)          # the new-bar check is not touched
        with mock.patch.object(r, "_regular_60t", return_value=(bars60("09:00:30", 40), "")), \
                mock.patch.object(r030, "trace", return_value=True) as tr:
            r.on_symbol("030530", "원익홀딩스", self.at("09:31"), None, 10400.0)
        self.assertEqual(tr.call_args[0][6], "bought")
        self.assertIn("030530", r.positions)


if __name__ == "__main__":
    unittest.main()
