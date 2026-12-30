# -*- coding: utf-8 -*-
"""[2026-12-30] (user "VRM, 규칙 매매에도 하락 차단 넣고 손절 지연도 수정해줘") VRM_ / RULE_ENTRY_TREND_GATE, r003 _poll_rule_held, the retry moment of a
failed sell, the capped wait after a slow answer, and the 3-minute trade lock that no longer refuses a rule stop."""
from __future__ import annotations

import dataclasses
import re
import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
LIVE = Path(__file__).resolve().parents[1] / "live_trading"
sys.path.insert(0, str(LIVE))
import _test_env  # noqa: E402,F401
import r001_define_config as r001  # noqa: E402
import r005_buy_conditions as r005  # noqa: E402
import r006_sell_conditions as r006  # noqa: E402
import r027_exit_live as r027  # noqa: E402
import r038_vwap_momentum as r038  # noqa: E402
import r041_tick_basis as r041  # noqa: E402
import r003_trade_live_execute as r003  # noqa: E402

NOW = datetime(2026, 12, 30, 10, 0, 0)



def bars(closes, first="2026-12-30 09:01"):
    return pd.Series(closes, index=pd.date_range(first, periods=len(closes), freq="1min"))


UP = [100 + 0.1 * i for i in range(30)]
DOWN = UP[:25] + [102.2, 102.0, 101.8, 101.6, 101.4]


class RuleGate(unittest.TestCase):
    def test_why(self):
        self.assertEqual(r005.rule_trend_why(bars(UP), 103.0)[0], "")
        self.assertEqual(r005.rule_trend_why(bars(DOWN), 103.0)[0], "ma5_not_rising")
        self.assertEqual(r005.rule_trend_why(bars(UP), 101.0)[0], "below_ma5")
        self.assertEqual(r005.rule_trend_why(bars(UP[:19]), 103.0)[0], "today_bars_19")
        # (agy P1) a gap-up day that falls since the open: the bars of the day before do not count
        self.assertEqual(r005.rule_trend_why(bars(UP, "2026-12-29 15:10"), 103.0)[0], "")
        two = pd.concat([bars([100.0] * 20, "2026-12-29 15:11"), bars([110, 109.8, 109.6, 109.4, 109.2, 109.0])])
        self.assertEqual(r005.rule_trend_why(two, 109.5)[0], "today_bars_6")
        with mock.patch.object(r001, "ENTRY_TREND_TODAY_BARS_ONLY", False):
            self.assertEqual(r005.rule_trend_why(bars(UP[:19]), 103.0)[0], "no_history")
        bounce = bars([110.0] * 20 + [100, 100.1, 100.2, 100.3, 100.4, 100.6])
        self.assertEqual(r005.rule_trend_why(bounce, 101.0)[0], "ma5_below_ma20")

    def test_the_order_after_the_flow_wait(self):
        def ask(closes, price, info=None, **kw):
            end = kw.get("last", datetime(2026, 12, 30, 9, 59))
            sv = SimpleNamespace(get_frame_1min=lambda *a: None if closes is None else pd.DataFrame(
                {"close": closes}, index=[end - timedelta(minutes=len(closes) - 1 - i) for i in range(len(closes))]))
            with mock.patch.object(r001, "RULE_ENTRY_TREND_GATE", True):
                return r005.rule_order_trend_why(sv, "005930", NOW, False, price, info or {"trend_ma5": 102.7, "basis": "1m"})[0]
        self.assertEqual(ask(UP, 103.0), "")
        self.assertEqual(ask(DOWN, 103.0), "ma5_not_rising")
        self.assertEqual(ask(None, 103.0), "no_bars")
        self.assertEqual(ask(UP, 103.0, last=datetime(2026, 12, 30, 9, 57)), "stale_bars")   # (Codex P0) the bar before in the cache
        self.assertEqual(ask(UP, None), "no_price")
        self.assertEqual(ask(DOWN, 103.0, {"trend_ma5": None}), "")            # the signal was not gated
        with mock.patch.object(r041, "frames", return_value=(pd.DataFrame({"close": DOWN[20:]}, index=bars(DOWN).index[20:]), pd.DataFrame({"close": DOWN[:20]}, index=bars(DOWN).index[:20]), "")):
            self.assertEqual(ask(None, 103.0, {"trend_ma5": 1.0, "basis": "60t"}), "ma5_not_rising")
        with mock.patch.object(r041, "frames", return_value=(None, None, "bar_stale")):
            self.assertEqual(ask(None, 103.0, {"trend_ma5": 1.0, "basis": "60t"}), "no_bars:bar_stale")

    def test_defaults(self):
        t = (LIVE / "r001_define_config.py").read_text(encoding="utf-8")
        for k, v in (("RULE_ENTRY_TREND_GATE", "True"), ("VRM_ENTRY_TREND_GATE", "True"), ("RULE_HELD_POLL_SECONDS", "10.0")):
            self.assertTrue(re.search(rf"^{k} = {v}$", t, re.M), k)


class VrmGate(unittest.TestCase):
    def _ask(self, prev, price=103.0, on=True, ma20=100.0):
        got = []
        me = SimpleNamespace(params=dataclasses.replace(r038.VrmParams(), trend_gate=on), _stage=lambda c, s: got.append(s))
        v = SimpleNamespace(values={"close": 103.0, "ma5": 102.0, "ma20": ma20})
        out = r038.VrmPaperRunner._falling(me, "005930", pd.DataFrame({"ma5": [100.0] * 28 + [prev, 102.0]}, index=bars(UP).index), price, v, info := {})
        return out, got, info.get("trend_why"), v.values.get("trend_ma5")

    def test_gate(self):
        self.assertEqual(self._ask(101.0), (False, [], None, 102.0))
        self.assertEqual(self._ask(102.5), (True, ["no_trend"], "ma5_not_rising", None))
        self.assertEqual(self._ask(101.0, price=101.9)[2], "below_ma5")
        self.assertEqual(self._ask(101.0, ma20=102.5)[2], "ma5_below_ma20")
        self.assertTrue(self._ask(float("nan"))[0])
        self.assertEqual(self._ask(102.5, on=False), (False, [], None, None))
        self.assertTrue(r038.VrmParams.from_config(SimpleNamespace(VRM_BAR_BASIS="1m")).trend_gate)
        self.assertFalse(r038.VrmParams.from_config(r001).trend_gate)            # the fixtures' pin

    def test_order_price_under_ma5(self):
        for ma5, ok in ((None, True), (100.0, True), (100.2, False)):
            ctx = SimpleNamespace(trigger_info={"vrm": {"vwap": 100.0, "gap_min": -0.15, "gap_max": 1.5, "trend_ma5": ma5}}, price=100.1,
                                  services=SimpleNamespace(classify_buy_session=lambda n: "regular"), current_dt=NOW, log=lambda m: None,
                                  symbol_label="x")
            self.assertIs(r005._r09_vrm_signal(ctx), ok, ma5)


class Api:
    def __init__(self, codes, side=()):
        self.positions = {c: {"quantity": 1} for c in codes}
        self.side = set(side)

    def get_open_positions(self):
        return self.positions

    def edge_codes(self):
        return self.side


class HeldPoll(unittest.TestCase):
    def setUp(self):
        self.mono, self.now, self.cost = 1000.0, NOW, 0.0
        outer = self

        class _DT(datetime):
            @classmethod
            def now(cls, tz=None):
                return outer.now
        for p in (mock.patch.object(r003.time, "monotonic", side_effect=lambda: self.mono), mock.patch.object(r003, "datetime", _DT),
                  mock.patch.object(r003, "_side_buy_open_stop_only", return_value=False), mock.patch.object(r003, "log")):
            p.start()
            self.addCleanup(p.stop)
        self.retry = {}
        self.mgr = SimpleNamespace(retry_at=self.retry.get)

    def test_a_retry_is_used_up_only_by_a_real_look(self):
        """(Codex P1) no quote at the retry moment: tried again after 5 s; a refused fixed exit of a side strategy retries too"""
        api = Api([], ["A"])
        api.has_pending_order = lambda c: False
        r003._exit_failed(api, "A")
        api._side_managed_at = {"A": self.mono + 1e6}                # the ordinary interval never comes due here
        looks, answers = [], [False, None, None]
        with mock.patch.object(r003, "_edge_live_manage", side_effect=lambda *_a, **_k: looks.append(self.now) or answers[len(looks) - 1]):
            for _ in range(20):
                r003._poll_side_held(api, {}, {"A": False})
                self.now += timedelta(seconds=1)
                api._side_managed_at["A"] = self.mono + 1e6
        self.assertEqual([(t - NOW).total_seconds() for t in looks], [5.0, 10.0])
        api.has_pending_order = lambda c: True                       # out / unknown: never repeated
        api._exit_retry_at.clear()
        r003._exit_failed(api, "A")
        self.assertEqual(api._exit_retry_at, {})

    def run_steps(self, api, n, dt=2.0, mgr="on", eligible=lambda c, t: True, side=False):
        out = []

        def judge(c, *_a, **_k):
            out.append((round(self.mono - 1000.0, 1), c))
            self.mono += self.cost
            self.now += timedelta(seconds=self.cost)
        for _ in range(n):
            if side:
                api._side_exit_mgrs = {"vwap": self.mgr}
                with mock.patch.object(r003, "_edge_live_manage", side_effect=lambda _a, c, *_x, **_k: judge(c)):
                    r003._poll_side_held(api, {}, {"A": False})
            else:
                r003._poll_rule_held(api, self.mgr if mgr == "on" else None, eligible, judge)
            self.mono += dt
            self.now += timedelta(seconds=dt)
        return out

    def test_every_ten_seconds(self):
        self.assertEqual(self.run_steps(Api(["A"]), 11), [(0.0, "A"), (10.0, "A"), (20.0, "A")])

    def test_not_when_off_or_not_eligible_or_closed(self):
        self.assertEqual(self.run_steps(Api(["A"]), 3, mgr=None), [])
        self.assertEqual(self.run_steps(Api(["A"]), 3, eligible=lambda c, t: False), [])
        with mock.patch.object(r003, "RULE_HELD_POLL_SECONDS", 0.0):
            self.assertEqual(self.run_steps(Api(["A"]), 3), [])
        for t in (datetime(2026, 12, 30, 15, 20), datetime(2026, 12, 30, 8, 30)):
            self.now = t
            self.assertEqual(self.run_steps(Api(["A"]), 2), [])

    def test_a_failed_sell_is_tried_again_at_its_time_once(self):
        for side in (False, True):
            self.setUp()
            self.cost = 6.0                                       # the failed order took 6 s (12-30 092200)
            api = Api([] if side else ["A"], ["A"] if side else [])
            self.assertEqual(self.run_steps(api, 1, side=side), [(0.0, "A")])
            self.retry["A"] = self.now + timedelta(seconds=5)
            self.cost = 0.0
            got = self.run_steps(api, 4, side=side)
            self.assertIn(got[-1][0], (12.0, 14.0), got)          # at the retry moment (10.0 = the ordinary interval)
            self.assertLessEqual(len(got), 2)                 # was 6 + 5 x 6 = 36 s (side) / a whole turn (rule)

    def test_a_slow_answer_never_waits_longer_than_one_interval(self):
        for side in (False, True):
            self.setUp()
            self.cost = 3.1
            got = self.run_steps(Api([] if side else ["A", "B"], ["A", "B"] if side else []), 8, side=side)
            self.assertLessEqual(max(b[0] - a[0] for a, b in zip(got, got[1:])), 16.0, got)

    def test_retry_at(self):
        lp = SimpleNamespace(retry_after=NOW)
        me = SimpleNamespace(positions={"k": lp}, by_code={"005930": "k"})
        self.assertEqual(r027.LiveExitManager.retry_at(me, "5930"), NOW)
        self.assertIsNone(r027.LiveExitManager.retry_at(me, "000660"))


class PartSell(unittest.TestCase):
    def test_the_holding_is_the_rest_at_once(self):
        """(agy P0) also when the account answer still shows the old count / cannot be read"""
        for sync in (mock.Mock(), mock.Mock(side_effect=RuntimeError("x"))):
            api = r003.TradingAPI.__new__(r003.TradingAPI)
            api.positions = {"005930": {"quantity": 100}}
            api.pending_orders = {"005930": {}}
            api.live_state = {}
            api.last_sell_fill_price = {}
            api.sync_positions_from_account = sync
            api._refresh_bot_fills = mock.Mock(return_value=True)
            api.persist_live_state = lambda: None
            with mock.patch.object(r003, "log"), mock.patch.object(r003, "_log_trade_block"):
                api._confirm_pending_sell("005930", {"quantity": 30, "buy_price": 100.0, "pre_submit_qty": 100, "strategy": ""},
                                          {"filled_qty": 30, "avg_price": 103.0}, 70)
            sync.assert_called_once_with(force=True)
            self.assertEqual((api.positions["005930"]["quantity"], api.pending_orders), (70, {}))


class RuleStopLock(unittest.TestCase):
    def test_the_buys_trade_lock_does_not_refuse_the_stop(self):
        for ok in (True, False):
            lock = {"005930": NOW + timedelta(minutes=2)}
            seen = []
            api = SimpleNamespace(trade_lock_until=lock, sells_bot_quantity_only=lambda: False, get_pending_order=lambda c: None,
                                  place_sell_order=lambda *a, **k: seen.append(dict(lock)) or ok)
            order = SimpleNamespace(qty=1, reason="STOP", pnl=-2.5, kind="TRAIL", intent=SimpleNamespace(all_remaining=True))
            mgr = SimpleNamespace(decide=lambda *a, **k: order, submitted=lambda *a: None)
            ctx = SimpleNamespace(services=SimpleNamespace(exit_live=mgr, is_stale_live_price_source=lambda s: False,
                                                           is_regular_session=lambda n: True, get_quote_status=None),
                                  api=api, code="005930", price_source="live", current_dt=NOW, name="x", pos={"quantity": 1}, price=97.0,
                                  entry_price=100.0, pnl_pct=-0.03, nxt_tradeable=False, symbol_label="x", log=lambda m: None, bar_time=None,
                                  state=SimpleNamespace(signal_sell_bar={}))
            self.assertTrue(r006._x10_adaptive_exit(ctx))
            self.assertEqual(seen, [{}])
            self.assertEqual("005930" in lock, not ok)
        order.intent.all_remaining = False                       # [2026-12-30] (review P2) a part take-profit too, as the side strategies
        lock["005930"] = NOW + timedelta(minutes=2)
        seen.clear()
        r006._x10_adaptive_exit(ctx)
        self.assertNotIn("005930", seen[0])
        order.intent.all_remaining = True
        # (P2) an order error restores the lock and reaches the engine
        lock["005930"] = NOW + timedelta(minutes=2)
        api.place_sell_order = mock.Mock(side_effect=RuntimeError("x"))
        told = []
        mgr.submitted = lambda o, ok_, unknown, now: told.append((ok_, unknown))
        self.assertTrue(r006._x10_adaptive_exit(ctx))
        self.assertEqual((told, "005930" in lock), ([(False, False)], True))


if __name__ == "__main__":
    unittest.main()
