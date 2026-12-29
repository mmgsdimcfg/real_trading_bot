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
        self.assertEqual((r["filled"], r["no_answer"]), (50 + 29, 2))        # the page read before the network went down is kept too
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


class LiveFillTest(unittest.TestCase):
    """[2026-12-29] --live: missing rows only, beside a file that still grows"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name) / DAY
        self.src = self.d / "000001.csv"
        self.part = self.d / g.LIVE_FILL / "000001.csv"
        self.all = day_trades()
        p = mock.patch.object(g, "ticks_dir", return_value=self.d)
        p.start()
        self.addCleanup(p.stop)

    def write(self, trades):
        g.write_csv(self.src, r009.TICK_FILE_COLUMNS, [stored(t) for t in trades])

    def run_live(self, hms, page=None, max_s=60.0):
        now = datetime(2026, 12, 28, int(hms[:2]), int(hms[2:4]), int(hms[4:]), tzinfo=g.KST)
        with mock.patch("builtins.print") as out:
            ask = page or kis([t for t in self.all if t[0] <= hms])
            rc = g.live_main("000001", max_s, 3.0, lambda _market, _code, h: ask(h), now)
        return rc, g.json.loads(out.call_args[0][0])

    def acml(self):
        return [int(r["acml_vol"]) for r in g.read_rows(self.part)[1]]

    def test_only_the_missing_rows_and_the_file_untouched(self):
        self.write(self.all[:100] + self.all[180:200])
        before = self.src.read_bytes()
        rc, r = self.run_live("090322")                                   # the last stored execution is 3 s old: no tail asked for
        self.assertEqual((rc, r["ok"], r["filled"], r["left"], r["complete"]), (0, True, 80, 0, True))
        self.assertEqual((r["holes"], r["hole_count"], r["volume"]), ([], 0, self.all[199][3]))
        self.assertEqual(self.acml(), [t[3] for t in self.all[100:180]])
        self.assertEqual(self.src.read_bytes(), before)

    def test_a_quiet_collector_gets_its_tail_and_rows_it_writes_later_are_dropped(self):
        self.write(self.all[:100])
        self.run_live("090500")
        self.assertEqual(self.acml(), [t[3] for t in self.all[100:]])
        self.write(self.all[:100] + self.all[200:])                       # the collector goes on and has some of them itself
        dst = self.d / g.FILLED / "000001.csv"
        r = g.fill_file(self.src, dst, "000001", DAY, False, kis(self.all), "153100")
        self.assertEqual((r["filled"], r["left"]), (0, 0))                # the after-close copy starts from the live rows ...
        self.assertEqual([int(x["acml_vol"]) for x in g.read_rows(dst)[1]], [t[3] for t in self.all])   # ... and is written with them

    def test_rows_of_the_close_copy_are_not_asked_for_again(self):
        self.write(self.all[:100] + self.all[180:200])
        g.write_csv(self.d / g.FILLED / "000001.csv", r009.TICK_FILE_COLUMNS, [stored(t) if i < 100 or i >= 180 else {**stored(t), "recv_ts": ""}
                                                                               for i, t in enumerate(self.all[:200])])
        page = mock.Mock(side_effect=kis(self.all))
        rc, r = self.run_live("090322", page)
        self.assertEqual((rc, r["ok"], r["filled"], r["left"]), (0, True, 0, 0))
        self.assertEqual(page.call_count, 0)

    def test_nxt_file_is_filled_too_and_the_close_copy_goes_on_from_it(self):
        self.write(self.all)                                               # KRX whole
        nx = day_trades(600, start=15 * 3600 + 40 * 60)
        nsrc, npart = self.d / "nxt" / "000001.csv", self.d / g.LIVE_FILL / "nxt" / "000001.csv"
        g.write_csv(nsrc, r009.TICK_FILE_COLUMNS, [{**stored(t), "venue": "NXT"} for t in nx[:100] + nx[400:]])
        before = nsrc.read_bytes()
        asked = []

        def page(market, code, hms):
            asked.append(market)
            return kis(nx if market == "NX" else self.all)(hms)
        with mock.patch.object(g, "ticks_dir", lambda _d: self.d), mock.patch("builtins.print") as out:
            rc = g.live_main("000001", 30.0, 3.0, page, datetime(2026, 12, 28, 15, 50, 5, tzinfo=g.KST))
        r = g.json.loads(out.call_args[0][0])
        self.assertEqual((rc, r["ok"], r["filled"], r["complete"]), (0, True, 300, True))
        self.assertEqual([int(x["acml_vol"]) for x in g.read_rows(npart)[1]], [t[3] for t in nx[100:400]])
        self.assertEqual({x["venue"] for x in g.read_rows(npart)[1]}, {"NXT"})
        self.assertEqual(nsrc.read_bytes(), before)
        self.assertIn("NX", asked)
        dst = self.d / g.FILLED / "nxt" / "000001.csv"
        r = g.fill_file(nsrc, dst, "000001", DAY, True, kis(nx), "200000")
        self.assertEqual(r["filled"], 0)
        self.assertEqual([int(x["acml_vol"]) for x in g.read_rows(dst)[1]], [t[3] for t in nx])

    def test_a_long_hole_in_pieces_is_whole(self):
        self.all = day_trades(3000)                                        # 50 minutes, pieces of 5
        self.write(self.all[:50] + self.all[2900:])
        self.run_live("095000")
        self.assertEqual(self.acml(), [t[3] for t in self.all[50:2900]])

    def test_a_run_cut_short_keeps_what_it_read_and_the_next_one_goes_on(self):
        self.all = day_trades(1200)                                        # one hole of 1,150 executions = 39 pages
        self.write(self.all[:25] + self.all[1175:])
        found = []
        for _ in range(12):
            left = [8]                                                     # KIS stops after 8 pages a run (time limit)

            def ask(hms):
                if left[0] <= 0:
                    raise g.NoAnswer("time limit")
                left[0] -= 1
                return kis(self.all)(hms)
            r = self.run_live("092100", page=ask)[1]
            found.append(len(self.acml()))
            if r["complete"]:
                break
        self.assertGreater(found[0], 0)
        self.assertEqual(sorted(set(found)), sorted(found))                # every run adds some
        self.assertEqual(self.acml(), [t[3] for t in self.all[25:1175]])

    def test_a_burst_kis_cannot_give_is_asked_for_once(self):
        self.all = day_trades(3000, per_sec=100)                           # 100 a second: 30 of each second can be reached
        self.write(self.all[:100] + self.all[1000:])
        calls = []

        def ask(hms):
            calls.append(hms)
            return kis(self.all)(hms)
        a = self.run_live("090031", page=ask)[1]
        n, have = len(calls), self.acml()
        b = self.run_live("090031", page=ask)[1]
        self.assertTrue(a["complete"] and b["complete"] and a["left"] > 0 and n > 0)
        self.assertEqual((len(calls), b["filled"], self.acml()), (n, 0, have))
        self.assertTrue(b["holes"] and all(h["burst"] and h["market"] == "krx" for h in b["holes"]))
        self.assertLessEqual(len(b["holes"]), g.LIVE_HOLES)

    def test_no_kis_call_after_the_time_limit(self):
        k = g.Kis.__new__(g.Kis)
        k.ka, k.gap, k.next, k.calls = mock.Mock(), 0.3, g.time.monotonic() + 5.0, 0
        k.lock, k.deadline = g.threading.Lock(), g.time.monotonic() + 1.0
        with self.assertRaises(g.NoAnswer):
            k.page("J", "000001", "100000")                               # its turn would come after the limit
        k.ka._url_fetch.assert_not_called()

    def test_a_run_out_of_time_is_not_complete_and_no_file_is_an_error(self):
        self.write(self.all[:10] + self.all[290:])
        rc, r = self.run_live("090500", max_s=-1.0)
        self.assertEqual((rc, r["complete"]), (0, False))
        self.src.unlink()
        self.assertEqual(self.run_live("090500")[1]["error"], "no tick file")


if __name__ == "__main__":
    unittest.main()
