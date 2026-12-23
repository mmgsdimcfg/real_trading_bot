# -*- coding: utf-8 -*-
"""[2026-12-24] (user, timeline-eval-skip-20261224 "상한 필터 + 다음 순위로 채움") the ranking composition's VWAP tick cost filter:
VWAP auto codes whose scan close has one tick at / over vwap_tick_max % leave the VWAP (and so the VRM) list, the tick slots they
leave go to the next ranked codes under it. 12-23: 28 of the 40 VWAP / VRM codes were refused by r003 (VWAP_LIVE_MAX_TICK_PCT)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live_trading"))
import r016_control as r016  # noqa: E402
import r031_method_targets as r031  # noqa: E402

DAY = "20261223"
OK = 150_000.0     # tick 100 -> 0.0667 % (under 0.07)
BAD = 100_000.0    # tick 100 -> 0.1 %


def picks(n):
    return [{"code": f"{i:06d}", "name": f"P{i}"} for i in range(1, n + 1)]


def ranked(n, price):
    return [{"rank": i, "code": f"{i:06d}", "name": f"S{i}", "score": 100.0 - i, "price": price(i), "picked": False,
             "eligible": True, "fail": ""} for i in range(1, n + 1)]


def cfg(**kw):
    return {**r031.default_config(), "sizes": {"rule": 30, "edge": 40}, **kw}


class TickPctTest(unittest.TestCase):
    def test_the_krx_table(self):
        self.assertAlmostEqual(r031.tick_pct(150_000), 100 / 150_000 * 100)
        self.assertAlmostEqual(r031.tick_pct(263_000), 500 / 263_000 * 100)      # 034730 SK 0.19 %
        self.assertAlmostEqual(r031.tick_pct(1_700_000), 1_000 / 1_700_000 * 100)
        self.assertAlmostEqual(r031.tick_pct(1_999), 1 / 1_999 * 100)


class RankingFilterTest(unittest.TestCase):
    def test_off_is_the_old_composition(self):
        rk = ranked(200, lambda i: BAD)
        old = r031.compose(picks(3), rk, cfg())
        self.assertEqual(old["vwap_tick_over"], [])
        self.assertEqual(old["vwap_tick_fill"], [])
        self.assertEqual(len(old["lists"]["vwap"]), 40)
        self.assertEqual(r031.compose(picks(3), rk, cfg(), vwap_tick_max=0.0)["digest"], old["digest"])

    def test_over_cap_codes_leave_and_the_free_tick_slots_get_the_next_under_cap_codes(self):
        # A = 1..3, rule extras 4..30, Edge AI extras 31..67 (sizes 30 / 40). Under the cap: even codes of 1..30, 40 and 50, even
        # codes after 67; everything else over it
        under = lambda i: (i % 2 == 0 and (i <= 30 or i > 67)) or i in (40, 50)   # noqa: E731
        rk = ranked(200, lambda i: OK if under(i) else BAD)
        c = r031.compose(picks(3), rk, cfg(), vwap_tick_max=0.07)
        vw = c["lists"]["vwap"]
        self.assertTrue(all(under(int(x)) for x in vw), vw)                    # no over-cap code left
        self.assertIn("000001", c["vwap_tick_over"])
        self.assertEqual(c["lists"]["vrm"], vw)                                # VRM follows VWAP
        # rule / Edge AI lists are not touched
        self.assertEqual(c["lists"]["rule"], r031.compose(picks(3), rk, cfg())["lists"]["rule"])
        self.assertEqual(c["lists"]["edge"], r031.compose(picks(3), rk, cfg())["lists"]["edge"])
        # tick slots: rule 30 (A + rule extras) + the 2 under-cap Edge AI extras VWAP keeps = 32 -> 8 fill codes, the next
        # under-cap ones in rank order after the Edge AI extras
        self.assertEqual(c["vwap_tick_fill"], [f"{i:06d}" for i in range(68, 83, 2)])
        self.assertEqual(len(vw), 15 + 2 + 8)
        tick = [w["code"] for w in c["watch"][:r031.TICK_CAP]]
        self.assertTrue(set(vw) <= set(tick))
        self.assertEqual(c["tick_cut"]["vwap"], [])
        self.assertEqual({c["rows"][x]["src"] for x in c["vwap_tick_fill"]}, {"vwap"})
        self.assertEqual(c["rows"]["000041"]["in"], ["edge"])                 # an over-cap Edge AI extra: Edge AI only, after the fill

    def test_no_room_no_fill(self):
        # the under-cap Edge AI extras already take the 40 tick slots
        rk = ranked(200, lambda i: BAD if i % 2 else OK)
        c = r031.compose(picks(3), rk, cfg(), vwap_tick_max=0.07)
        self.assertEqual(c["vwap_tick_fill"], [])
        # 2..30 even (15) + the Edge AI extras 32..50 even (10) inside the 40 slots (A + rule extras take the first 30)
        self.assertEqual(c["lists"]["vwap"], [f"{i:06d}" for i in range(2, 51, 2)])

    def test_unknown_price_kept_include_kept_exclude_never_filled(self):
        rk = ranked(200, lambda i: None if i == 1 else BAD if i <= 70 else OK)
        conf = cfg(include={"rule": [], "edge": [], "vwap": ["000002"], "vrm": []},
                   exclude={"rule": [], "edge": [], "vwap": ["000071"], "vrm": []})
        c = r031.compose(picks(3), rk, conf, vwap_tick_max=0.07)
        vw = c["lists"]["vwap"]
        self.assertIn("000001", vw)          # no close -> kept (r003 still checks at the buy)
        self.assertIn("000002", vw)          # always include -> kept
        self.assertNotIn("000003", vw)
        self.assertNotIn("000071", vw)       # always exclude never filled
        self.assertEqual(c["vwap_tick_fill"][0], "000072")

    def test_fill_needs_a_known_close(self):
        rk = ranked(200, lambda i: BAD if i <= 70 else None)
        c = r031.compose(picks(3), rk, cfg(), vwap_tick_max=0.07)
        self.assertEqual(c["vwap_tick_fill"], [])
        self.assertEqual(c["lists"]["vwap"], [])


class AgyReviewFixesTest(unittest.TestCase):
    """[2026-12-24] agy review P2 / P3"""

    def test_a_short_list_is_not_grown(self):
        # sizes 10 / 15: the tick-needing part is 3 + 7 + 12 = 22 before the filter. Nothing over the cap -> nothing filled
        rk = ranked(200, lambda i: OK)
        small = cfg(sizes={"rule": 10, "edge": 15})
        c = r031.compose(picks(3), rk, small, vwap_tick_max=0.07)
        self.assertEqual((c["vwap_tick_over"], c["vwap_tick_fill"]), ([], []))
        self.assertEqual(c["digest"], r031.compose(picks(3), rk, small)["digest"])
        # 4 Edge AI extras over the cap (codes 15..18) leave the tick part -> exactly 4 filled, the list keeps its size
        rk = ranked(200, lambda i: BAD if 15 <= i <= 18 else OK)
        c = r031.compose(picks(3), rk, small, vwap_tick_max=0.07)
        self.assertEqual(c["vwap_tick_over"], ["000015", "000016", "000017", "000018"])
        self.assertEqual(c["vwap_tick_fill"], ["000023", "000024", "000025", "000026"])
        self.assertEqual(len(c["lists"]["vwap"]), 22)
        # rule extras over the cap (5..8) leave VWAP but keep their tick slot (the rule trade needs it): nothing freed, nothing filled
        rk = ranked(200, lambda i: BAD if 5 <= i <= 8 else OK)
        c = r031.compose(picks(3), rk, small, vwap_tick_max=0.07)
        self.assertEqual((len(c["vwap_tick_over"]), c["vwap_tick_fill"]), (4, []))

    def test_a_vrm_include_that_left_vwap_keeps_its_tick_slot(self):
        # 000061 is an Edge AI extra over the cap, always included for VRM: before the fill and the other Edge AI codes
        under = lambda i: (i % 2 == 0 and (i <= 30 or i > 67)) or i in (40, 50)   # noqa: E731
        rk = ranked(200, lambda i: OK if under(i) else BAD)
        conf = cfg(include={"rule": [], "edge": [], "vwap": [], "vrm": ["000061"]})
        c = r031.compose(picks(3), rk, conf, vwap_tick_max=0.07)
        self.assertNotIn("000061", c["lists"]["vwap"])
        self.assertIn("000061", c["lists"]["vrm"])
        self.assertEqual(c["tick_cut"]["vrm"], [])
        tick = [w["code"] for w in c["watch"][:r031.TICK_CAP]]
        self.assertIn("000061", tick)
        self.assertEqual(len(c["vwap_tick_fill"]), 7)                           # one slot fewer than without the include

    def test_bad_prices_and_bad_caps(self):
        for bad in (float("nan"), float("inf"), -5.0, 0.0, True, "100"):
            rk = ranked(200, lambda i: BAD if i <= 70 else bad)
            c = r031.compose(picks(3), rk, cfg(), vwap_tick_max=0.07)
            self.assertEqual(c["vwap_tick_fill"], [], bad)
        rk = ranked(200, lambda i: BAD)
        for cap in (float("nan"), -1, True, None):
            c = r031.compose(picks(3), rk, cfg(), vwap_tick_max=cap)
            self.assertEqual((c["vwap_tick_max"], c["vwap_tick_over"]), (0.0, []), cap)


class ScanAllPriceTest(unittest.TestCase):
    def test_the_price_column(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "s.md"
            f.write_text("| rank | picked | code | name | score | price | eligible |\n| --- | --- | --- | --- | --- | --- | --- |\n"
                         "| 1 |  | 000270 | 기아 | 60 | 108900 | Y |\n| 2 |  | 005830 | DB손해보험 | 58 |  | Y |\n"
                         "| 3 |  | 000100 | x | 1 | -5 | N |\n", encoding="utf-8")
            self.assertEqual([r["price"] for r in r031.parse_scan_all(f)], [108900.0, None, None])


class ControlTest(unittest.TestCase):
    """r016 targets_compose passes r001 VWAP_SELECT_MAX_TICK_PCT to the ranking composition"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.paths = r016.ControlPaths(runtime_root=root / "runtime", live_trading_dir=root / "live_trading")
        (root / "live_trading").mkdir()
        day = self.paths.runtime_root / "data" / DAY
        day.mkdir(parents=True)
        (day / f"_{DAY}_picks.txt").write_text("\n".join(f"{i:06d},P{i}" for i in range(1, 4)) + "\n", encoding="utf-8")
        head = "| rank | picked | code | name | score | price | eligible |\n| --- | --- | --- | --- | --- | --- | --- |\n"
        (day / f"_{DAY}_scan_all.md").write_text(
            head + "".join(f"| {i} |  | {i:06d} | S{i} | {200 - i} | {BAD if i % 2 else OK:.0f} | N |\n" for i in range(1, 150)),
            encoding="utf-8")
        self.paths.config_dir.mkdir(parents=True, exist_ok=True)
        r031.save_config(self.paths.config_dir, {**cfg(), "mode": "ranking"}, "test")

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_r001_key(self):
        with mock.patch.object(r016.r001, "VWAP_SELECT_MAX_TICK_PCT", 0.07, create=True):
            c = r016.targets_compose(self.paths, DAY)["composition"]
        self.assertEqual(c["vwap_tick_max"], 0.07)
        self.assertTrue(c["lists"]["vwap"] and all(int(x) % 2 == 0 for x in c["lists"]["vwap"]))
        for bad in (0.0, -1, float("nan"), "x", None, True):
            with mock.patch.object(r016.r001, "VWAP_SELECT_MAX_TICK_PCT", bad, create=True):
                c = r016.targets_compose(self.paths, DAY)["composition"]
            self.assertEqual((c["vwap_tick_max"], c["vwap_tick_over"]), (0.0, []), bad)

    def test_this_runtimes_override_wins(self):
        # (agy P3) the stored override of the runtime composed, before the r001 value of the process
        with mock.patch.object(r016, "read_overrides", return_value={"VWAP_SELECT_MAX_TICK_PCT": 0.0}), \
                mock.patch.object(r016.r001, "VWAP_SELECT_MAX_TICK_PCT", 0.07, create=True):
            self.assertEqual(r016.targets_compose(self.paths, DAY)["composition"]["vwap_tick_max"], 0.0)
        with mock.patch.object(r016, "read_overrides", return_value={"VWAP_SELECT_MAX_TICK_PCT": 0.07}), \
                mock.patch.object(r016.r001, "VWAP_SELECT_MAX_TICK_PCT", 0.0, create=True):
            self.assertEqual(r016.targets_compose(self.paths, DAY)["composition"]["vwap_tick_max"], 0.07)


if __name__ == "__main__":
    unittest.main()
