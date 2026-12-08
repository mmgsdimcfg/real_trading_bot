# -*- coding: utf-8 -*-
"""[2026-12-02] r003 TurnScan / turn_session_key (user request - no rule buy on 11/30 / 12/01, Codex cross-review x2): with 60 - 90
watched symbols a turn took 70 - 90 s, so the second _022 confirmation (within 45 s) never happened. A rule candidate stopped at
_022 1/2 gets one re-check in the same turn after BUY_CONFIRM_RECHECK_SECONDS, dropped after the deadline. Fake clock, no broker."""
from __future__ import annotations

import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import pandas  # noqa: F401  (Codex round 3: a missing pandas must fail here, not look like a missing broker SDK)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))

try:
    import r003_trade_live_execute as r003  # noqa: E402
except ImportError:  # broker SDK missing on this machine
    r003 = None

T0 = datetime(2026, 11, 30, 10, 0, 0)


class Clock:
    def __init__(self, t=T0):
        self.t = t

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += timedelta(seconds=s)

    def adv(self, s):
        self.t += timedelta(seconds=s)


@unittest.skipIf(r003 is None, "r003 needs the broker SDK")
class TurnScanTest(unittest.TestCase):
    def scan(self, codes, clock, delay=15, deadline=43, cap=6, abort=lambda: False):
        return r003.TurnScan(codes, delay, deadline, cap, clock=clock, sleep=clock.sleep, abort=abort)

    def test_plain_turn_is_every_code_once_in_order(self):
        c = Clock()
        s = self.scan(["A", "B", "C"], c)
        got = []
        while (n := s.next()) is not None:
            got.append(n)
        self.assertEqual(got, [("A", False), ("B", False), ("C", False)])

    def test_recheck_due_is_read_only(self):
        # [2026-12-08] the VWAP fast lane asks it between its symbols
        c = Clock()
        s = self.scan(["A", "B"], c)
        self.assertEqual(s.next(), ("A", False))
        self.assertFalse(s.recheck_due())
        self.assertTrue(s.request("A", c()))
        c.adv(10)
        self.assertFalse(s.recheck_due())            # 10 s: not yet
        c.adv(6)
        self.assertTrue(s.recheck_due())
        self.assertTrue(s.recheck_due())             # nothing taken
        self.assertEqual(s.next(), ("A", True))
        self.assertFalse(s.recheck_due())
        s.request("B", c())
        c.adv(60)
        self.assertFalse(s.recheck_due())            # past the deadline: not due (next() drops it)

    def test_recheck_comes_before_the_next_code_once_due(self):
        c = Clock()
        s = self.scan(["A", "B", "C", "D"], c)
        self.assertEqual(s.next(), ("A", False))
        self.assertTrue(s.request("A", c()))         # A stopped at _022 1/2 at 10:00:00
        c.adv(10)
        self.assertEqual(s.next(), ("B", False))     # not due yet
        c.adv(6)
        self.assertEqual(s.next(), ("A", True))      # due (16 s after the first look) - before C
        self.assertEqual(s.next(), ("C", False))

    def test_queue_done_waits_for_the_pending_recheck(self):
        c = Clock()
        s = self.scan(["A"], c)
        s.next()
        s.request("A", c())
        n = s.next()                                 # nothing queued: waits (fake sleep) until due
        self.assertEqual(n, ("A", True))
        self.assertGreaterEqual((c() - T0).total_seconds(), 15)
        self.assertLess((c() - T0).total_seconds(), 16)
        self.assertIsNone(s.next())

    def test_one_recheck_per_code_and_a_cap_per_turn(self):
        c = Clock()
        s = self.scan(["A", "B", "C"], c, cap=2)
        self.assertTrue(s.request("A", c()))
        self.assertFalse(s.request("A", c()))        # a code once
        self.assertTrue(s.request("B", c()))
        self.assertFalse(s.request("C", c()))        # the cap

    def test_past_the_deadline_it_is_dropped(self):
        c = Clock()
        s = self.scan(["A", "B"], c)
        s.next()
        s.request("A", c())
        c.adv(50)                                    # the B look took long: past the 43 s deadline
        self.assertEqual(s.next(), ("B", False))
        self.assertEqual(s.dropped, [("A", "DEADLINE")])
        self.assertIsNone(s.next())

    def test_off_and_abort(self):
        c = Clock()
        self.assertFalse(self.scan(["A"], c, delay=0).request("A", c()))
        self.assertFalse(self.scan(["A"], c, delay=50, deadline=43).request("A", c()))
        s = self.scan(["A"], c, abort=lambda: True)
        s.next()
        s.request("A", c())
        self.assertIsNone(s.next())                  # NXT close pending: no wait
        self.assertEqual(s.dropped, [("A", "ABORT")])

    def test_a_due_recheck_is_dropped_when_the_turn_must_stop(self):
        c = Clock()
        stop = {"v": False}
        s = self.scan(["A", "B"], c, abort=lambda: stop["v"])
        s.next()
        s.request("A", c())
        c.adv(16)
        stop["v"] = True                             # session changed / NXT close pending while A was due
        self.assertEqual(s.next(), ("B", False))     # the ordinary queue still goes on (the caller breaks on its own key)
        self.assertEqual(s.dropped, [("A", "ABORT")])

    def test_turn_session_key_changes_at_the_call_auction_and_the_date(self):
        k = r003.turn_session_key
        self.assertEqual(k(datetime(2026, 11, 30, 10, 0)), k(datetime(2026, 11, 30, 10, 1, 30)))
        self.assertNotEqual(k(datetime(2026, 11, 30, 15, 19, 50)), k(datetime(2026, 11, 30, 15, 20, 10)))
        self.assertNotEqual(k(datetime(2026, 11, 30, 10, 0)), k(datetime(2026, 12, 1, 10, 0)))


@unittest.skipIf(r003 is None, "r003 needs the broker SDK")
class VwapFastLaneTest(unittest.TestCase):
    """[2026-12-02] the VWAP fast lane runs once per minute, 3 s after the minute starts (confirm delay 2 s + 1 s), on the VWAP
    targets of the turn only"""

    def test_once_per_minute_after_the_confirm_delay(self):
        st = {}
        due = lambda h, m, s: r003.vwap_fast_lane_due(datetime(2026, 12, 2, h, m, s), st, 2)
        self.assertFalse(due(9, 30, 2))     # the bar that just closed may not be fetchable yet
        self.assertTrue(due(9, 30, 3))
        self.assertFalse(due(9, 30, 20))    # once a minute
        self.assertFalse(due(9, 31, 1))
        self.assertTrue(due(9, 31, 40))     # a late turn still runs it for that minute

    def test_a_rest_interrupted_by_a_recheck_goes_on_in_the_same_minute_only(self):
        # [2026-12-08] review 20261208: the fast lane yields to a due rule re-check and judges the rest right after it
        st = {}
        at = lambda m, s: datetime(2026, 12, 8, 10, m, s)
        codes = lambda: ["A", "B", "C", "D"]
        got, start, used = r003.vwap_fast_lane_take(at(21, 3), st, 2, True, codes)
        self.assertEqual((got, start, used), (["A", "B", "C", "D"], at(21, 3), 0.0))
        r003.vwap_fast_lane_defer(st, got[2:], start, 8.0)               # re-check due before C, 8 s used
        self.assertEqual(r003.vwap_fast_lane_take(at(21, 13), st, 2, True, codes), (["C", "D"], at(21, 3), 8.0))
        self.assertEqual(r003.vwap_fast_lane_take(at(21, 20), st, 2, True, codes), (None, None, 0.0))   # done for the minute
        r003.vwap_fast_lane_defer(st, ["D"], at(21, 3))
        self.assertEqual(r003.vwap_fast_lane_take(at(22, 4), st, 2, True, codes), (codes(), at(22, 4), 0.0))  # old rest dropped
        r003.vwap_fast_lane_defer(st, ["D"], at(22, 4))
        self.assertEqual(r003.vwap_fast_lane_take(at(22, 10), st, 2, False, codes), (None, None, 0.0))  # off: nothing
        self.assertNotIn("rest", st)

    def test_only_the_vwap_targets_of_the_turn(self):
        self.assertEqual(r003.vwap_fast_lane_codes(["000001", "000002", "000003"], {"000003", "000001", "999999"}),
                         ["000001", "000003"])
        self.assertEqual(r003.vwap_fast_lane_codes(["000001"], set()), [])   # no list = every symbol -> not a fast lane


@unittest.skipIf(r003 is None, "r003 needs the broker SDK")
class ConfirmWithRecheckTest(unittest.TestCase):
    """the _022 rule itself is unchanged: a second look 15 s later in the same 3-min bar confirms; 80 s later does not"""

    def run_022(self, gap_s, bar2=None, price2=10000.0):
        import r005_buy_conditions as r005
        from types import SimpleNamespace
        state = {}
        logs = []
        bar = datetime(2026, 11, 30, 9, 57)

        def ctx(dt, bar_time, price):
            return SimpleNamespace(code="000001", symbol_label="000001_x", current_dt=dt, bar_time=bar_time, price=price,
                                   state=SimpleNamespace(buy_confirm_state=state), log=logs.append,
                                   buy_frame=__import__("pandas").DataFrame([{"BB_MIDDLE": 1.0}]))
        first = r005._022_consecutive_poll_confirm(ctx(T0, bar, 10000.0))
        second = r005._022_consecutive_poll_confirm(ctx(T0 + timedelta(seconds=gap_s), bar2 or bar, price2))
        return first, second

    def test_second_look_after_15s_confirms(self):
        self.assertEqual(self.run_022(15), (False, True))

    def test_next_turn_after_80s_does_not(self):
        self.assertEqual(self.run_022(80), (False, False))


if __name__ == "__main__":
    unittest.main()
