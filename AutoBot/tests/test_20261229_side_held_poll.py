# -*- coding: utf-8 -*-
"""[2026-12-29] r003 _poll_side_held: the live Edge AI / VWAP holdings get their exit judgement every SIDE_HELD_POLL_SECONDS between
two symbols of a turn, through _edge_live_manage only. No broker call."""
from __future__ import annotations

import os
import sys
import unittest
from datetime import datetime, time as dt_time, timedelta
from pathlib import Path
from unittest import mock

os.environ.setdefault("AUTO_TRADING_LIVE_OVERRIDES", "0")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))
sys.path.insert(0, str(ROOT / "tests"))

import r023_bot_holdings as r023  # noqa: E402
from test_edge_live import COSTS, DAY, NOW, _api, r003, row  # noqa: E402

CODES = ("005930", "000660")


def _state(codes=CODES, strategy=r023.VWAP):
    st = r023.new_fill_state()
    for i, c in enumerate(codes, 1):
        st["codes"][c] = {"bot_qty": 0, "manual_qty": 0}
        r023.register_order(st, DAY, str(i), c, "buy", 10, NOW.isoformat(timespec="seconds"), strategy=strategy)
        r023.apply_fill_rows(st, [row(str(i), c, "buy", 10, 10, 10000)], NOW, COSTS)
    return st


@unittest.skipIf(r003 is None, "r003 import failed (broker SDK not available)")
class SideHeldPollTest(unittest.TestCase):
    def setUp(self):
        self.mono = 1000.0
        self.now = NOW
        self.api = _api(_state())
        outer = self

        class _DT(datetime):
            @classmethod
            def now(cls, tz=None):
                return outer.now
        for p in (mock.patch.object(r003.time, "monotonic", side_effect=lambda: self.mono),
                  mock.patch.object(r003, "datetime", _DT), mock.patch.object(r003, "is_nxt_tradeable", return_value=False)):
            p.start()
            self.addCleanup(p.stop)

    def poll(self, **kw):
        return r003._poll_side_held(self.api, {}, {}, **kw)

    def seen(self, steps, dt=2.0, **kw):
        out = []
        with mock.patch.object(r003, "_edge_live_manage", side_effect=lambda _a, c, *_x, **_k: out.append((self.mono, c))):
            for _ in range(steps):
                self.poll(**kw)
                self.mono += dt
        return out

    def test_each_holding_every_ten_seconds_one_per_step(self):
        got = self.seen(15)                                       # 30 s in 2 s steps
        for c in CODES:
            at = [t for t, x in got if x == c]
            self.assertEqual(len(at), 3, got)
            self.assertTrue(all(b - a == 10.0 for a, b in zip(at, at[1:])), got)
        self.assertEqual(len({t for t, _c in got}), len(got))     # never two in one step

    def test_the_turns_own_look_counts(self):
        with mock.patch.object(r003, "fetch_live_price", return_value=10_000.0), \
                mock.patch.object(self.api, "_refresh_bot_fills", return_value=True):
            for c in CODES:
                r003._edge_live_manage(self.api, c, c, NOW)
        self.assertEqual(self.seen(5), [])
        self.assertEqual(len(self.seen(2)), 2)

    def test_off_outside_the_session_stopping_and_nothing_held(self):
        for v in (0, -1, float("nan")):
            self.assertEqual(self.seen(3, every_s=v), [])
        for t in (dt_time(8, 30), dt_time(15, 20), dt_time(15, 30), dt_time(16, 0)):
            self.now = datetime.combine(NOW.date(), t)
            self.assertEqual(self.seen(2), [], t)
        self.now = NOW
        self.api.stopping = True
        self.assertEqual(self.seen(2), [])
        self.api.stopping = False
        self.api._fills = r023.new_fill_state()
        self.assertEqual(self.seen(2), [])
        self.api._fills = None
        self.assertEqual(self.seen(2), [])

    def test_a_rule_holding_is_never_touched(self):
        self.api._fills = r023.new_fill_state()
        self.api.positions = {"035420": {"quantity": 5, "buy_price": 1.0, "current_price": 1.0}}
        self.assertEqual(self.seen(3), [])

    def test_a_stop_goes_out_once_while_the_sell_is_pending(self):
        self.api._fills = _state(CODES[:1])
        self.api.positions = {"005930": {"quantity": 10, "buy_price": 10_000.0, "current_price": 10_000.0}}

        def sell(code, qty, now, reason, *a, **k):
            self.api.pending_orders[code] = {"side": "sell", "quantity": qty, "strategy": r023.VWAP, "submitted_at": now}
            return True
        with mock.patch.object(r003, "fetch_live_price", return_value=9_000.0), \
                mock.patch.object(r003, "side_live_exits_off", return_value=False), \
                mock.patch.object(self.api, "_refresh_bot_fills", return_value=True), \
                mock.patch.object(self.api, "settle_edge_pending_by_ledger"), \
                mock.patch.object(self.api, "_save_fills"), \
                mock.patch.object(self.api, "place_sell_order", side_effect=sell) as so:
            for _ in range(20):
                self.poll()
                self.mono += 3.0
        self.assertEqual(so.call_count, 1)
        self.assertEqual(so.call_args.args[1], 10)

    def test_no_judgement_on_the_accounts_old_price(self):
        self.api._fills = _state(CODES[:1])
        self.api.positions = {"005930": {"quantity": 10, "buy_price": 10_000.0, "current_price": 9_000.0}}
        with mock.patch.object(r003, "fetch_live_price", return_value=None), mock.patch.object(r003, "log"), \
                mock.patch.object(r003, "side_live_exits_off", return_value=False), \
                mock.patch.object(self.api, "_refresh_bot_fills", return_value=True), \
                mock.patch.object(self.api, "_save_fills"), \
                mock.patch.object(self.api, "place_sell_order", return_value=True) as so:
            self.poll()
            self.assertEqual(so.call_count, 0)
            r003._edge_live_manage(self.api, "005930", "x", NOW)   # the turn: as before
            self.assertEqual(so.call_count, 1)

    def test_a_quote_that_comes_back_after_1520_is_not_judged(self):
        self.api._fills = _state(CODES[:1])
        self.api.positions = {"005930": {"quantity": 10, "buy_price": 10_000.0, "current_price": 9_000.0}}
        self.now = datetime.combine(NOW.date(), dt_time(15, 19, 59))

        def slow(*_a):
            self.now = datetime.combine(NOW.date(), dt_time(15, 20, 1))
            return 9_000.0
        with mock.patch.object(r003, "fetch_live_price", side_effect=slow), \
                mock.patch.object(r003, "side_live_exits_off", return_value=False), \
                mock.patch.object(self.api, "_refresh_bot_fills", return_value=True), \
                mock.patch.object(self.api, "place_sell_order", return_value=True) as so:
            self.assertEqual(self.poll(), 1)
        self.assertEqual(so.call_count, 0)

    def test_a_re_check_that_comes_due_soon_is_seen(self):
        t = NOW
        scan = r003.TurnScan.__new__(r003.TurnScan)
        scan.clock, scan.pending = (lambda: t), [(t + timedelta(seconds=4), t + timedelta(seconds=34), "005930")]
        self.assertEqual((scan.recheck_due(), scan.recheck_due(5.0), scan.recheck_due(3.0)), (False, True, False))

    def test_a_part_filled_buy_is_left_to_the_turn_unless_the_mode_is_all(self):
        self.api._fills = _state(CODES[:1])
        self.api.pending_orders = {"005930": {"side": "buy", "quantity": 5, "strategy": r023.VWAP}}
        with mock.patch.object(r003, "_side_sell_mode", return_value="stop_only"):
            self.assertEqual(self.seen(2), [])
        with mock.patch.object(r003, "_side_sell_mode", return_value="all"):
            self.assertEqual(len(self.seen(2)), 1)

    def test_an_error_or_a_slow_broker_does_not_hold_the_loop(self):
        n = []

        def bad(*_a, **_k):
            n.append(self.mono)
            self.mono += 4.0
            raise RuntimeError("timeout")
        with mock.patch.object(r003, "_edge_live_manage", side_effect=bad), mock.patch.object(r003, "log"):
            for _ in range(20):
                self.poll()
                self.mono += 1.0
        self.assertTrue(all(b - a >= 24.0 for a, b in zip(n, n[1:])), n)


if __name__ == "__main__":
    unittest.main()
