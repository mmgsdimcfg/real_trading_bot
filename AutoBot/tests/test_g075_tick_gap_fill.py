# -*- coding: utf-8 -*-
"""g075 (2026-12-28): holes of a tick file filled from the KIS trade list - collected file untouched, bars aligned again."""
from __future__ import annotations

import csv
import os
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))
sys.path.insert(0, str(ROOT / "data_simulation"))

import g075_tick_gap_fill as g  # noqa: E402
import r009_tick_bars as r009  # noqa: E402

DAY = "20261228"


def day_trades(n=300, per_sec=1, start=9 * 3600):
    """every execution of the day: (hms, price, qty, acml, count)"""
    out, acml = [], 0
    for i in range(n):
        s = start + i // per_sec
        q = i % 3 + 1
        acml += q
        out.append((f"{s // 3600:02d}{s % 3600 // 60:02d}{s % 60:02d}", 1000 + i % 7, q, acml, i + 1))
    return out


def stored(t):
    row = dict.fromkeys(r009.TICK_FILE_COLUMNS, "0")
    row.update(recv_ts=f"2026-12-28T{t[0][:2]}:{t[0][2:4]}:{t[0][4:]}.100", code="000001", bsop_date=DAY, trade_time=t[0], price=str(t[1]),
               cntg_vol=str(t[2]), acml_vol=str(t[3]), seln_cntg_csnu=str(t[4]), shnu_cntg_csnu="0", venue="KRX", session="regular")
    return row


def kis(trades):
    def page(hms):
        rows = [t for t in trades if t[0] <= hms][-30:][::-1]
        return [{"stck_cntg_hour": t[0], "stck_prpr": str(t[1]), "cnqn": str(t[2]), "acml_vol": str(t[3]), "askp": "1", "bidp": "1"} for t in rows]
    return page


class FillTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.src, self.dst = Path(self.tmp.name) / "000001.csv", Path(self.tmp.name) / "filled" / "000001.csv"

    def write(self, trades):
        g.write_csv(self.src, r009.TICK_FILE_COLUMNS, [stored(t) for t in trades])

    def fill(self, trades, nxt=False, end="153100", page=None):
        return g.fill_file(self.src, self.dst, "000001", DAY, nxt, page or kis(trades), end)

    def rows(self):
        with open(self.dst, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def test_head_middle_and_tail_holes(self):
        all_t = day_trades()
        self.write(all_t[20:100] + all_t[190:280])
        before = self.src.read_bytes()
        r = self.fill(all_t)
        self.assertEqual((r["filled"], r["left"], r["gaps"]), (20 + 90 + 20, 0, 2))
        self.assertEqual(self.src.read_bytes(), before)                                  # the collected file is not touched
        self.assertEqual([int(x["acml_vol"]) for x in self.rows()], [t[3] for t in all_t])
        self.assertEqual(sum(not x["recv_ts"] for x in self.rows()), 130)
        self.write(all_t)
        want = r009.build_tick_bars(r009.iter_tick_file(self.src), "000001", 60).bars
        got = r009.build_tick_bars(r009.iter_tick_file(self.dst), "000001", 60).bars
        self.assertEqual([(b.open, b.high, b.low, b.close, b.volume, b.invalid) for b in got][:4],
                         [(b.open, b.high, b.low, b.close, b.volume, b.invalid) for b in want][:4])

    def test_second_run_adds_nothing(self):
        all_t = day_trades()
        self.write(all_t[:100] + all_t[150:])
        self.assertEqual(self.fill(all_t)["filled"], 50)
        one = self.dst.read_bytes()
        self.assertEqual(self.fill(all_t)["filled"], 0)
        self.assertEqual(self.dst.read_bytes(), one)

    def test_more_than_a_page_in_one_second_leaves_a_rest_and_realigns(self):
        all_t = day_trades(per_sec=50)
        self.write(all_t[:60] + all_t[240:])
        r = self.fill(all_t)
        self.assertGreater(r["left"], 0)
        bars = r009.build_tick_bars(r009.iter_tick_file(self.dst), "000001", 60).bars
        self.assertFalse(bars[-1].invalid)
        self.assertEqual(bars[-1].close, all_t[299][1])

    def test_no_hole_writes_no_copy(self):
        all_t = day_trades()
        self.write(all_t)
        self.assertEqual(self.fill(all_t)["filled"], 0)
        self.assertFalse(self.dst.exists())

    def test_other_basis_is_refused(self):
        all_t = day_trades()
        self.write(all_t[:100] + all_t[150:])
        other = [(t[0], t[1] + 5, *t[2:]) for t in all_t]
        with self.assertRaises(g.Mismatch):
            self.fill(all_t, page=kis(other))
        self.assertFalse(self.dst.exists())

    def test_nxt_does_not_pull_the_regular_session(self):
        reg, aft = day_trades(100, start=15 * 3600), day_trades(200, start=15 * 3600 + 40 * 60)
        base = reg[-1][3]
        aft = [(t[0], t[1], t[2], t[3] + base, t[4] + 100) for t in aft]
        self.write(aft[30:120])
        r = self.fill(reg + aft, nxt=True, end="200000")
        self.assertEqual(r["filled"], 30 + 80)
        self.assertGreaterEqual(min(x["trade_time"] for x in self.rows()), "154000")

    def test_network_down_keeps_what_was_filled(self):
        all_t = day_trades()
        self.write(all_t[:50] + all_t[100:150] + all_t[200:])
        page, n = kis(all_t), [0]

        def flaky(hms):
            n[0] += 1
            if n[0] > 3:
                raise g.NoAnswer("down")
            return page(hms)
        r = self.fill(all_t, page=flaky)
        self.assertEqual((r["filled"], r["no_answer"]), (50, 2))
        self.assertGreater(r["left"], 0)


class MainTest(unittest.TestCase):
    def run_main(self, now, argv=()):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"AUTO_TRADING_RUNTIME": d}):
            all_t = day_trades()
            day = Path(d) / "data" / "ticks" / DAY
            g.write_csv(day / "000001.csv", r009.TICK_FILE_COLUMNS, [stored(t) for t in all_t[:100] + all_t[150:]])
            calls = []

            def page(market, code, hms):
                calls.append((market, code))
                return kis(all_t)(hms)
            rc = g.main(["--date", DAY, *argv], page=page, now=now)
            return rc, len(calls), (day / "filled" / "000001.csv").is_file()

    def test_after_the_day_only_and_today_only(self):
        self.assertEqual(self.run_main(datetime(2026, 12, 28, 20, 5))[0::2], (0, True))
        self.assertEqual(self.run_main(datetime(2026, 12, 28, 14, 0)), (0, 0, False))      # r003 may trade: no KIS call
        self.assertEqual(self.run_main(datetime(2026, 12, 29, 20, 5)), (0, 0, False))      # KIS lists today only

    def test_regular_only_hours(self):
        self.assertIsNone(g.too_early(datetime(2026, 12, 28, 15, 40), False))
        self.assertIsNotNone(g.too_early(datetime(2026, 12, 28, 15, 40), True))


if __name__ == "__main__":
    unittest.main()
