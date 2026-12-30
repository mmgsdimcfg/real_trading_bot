"""[2026-12-23] (vwap-order-guard, all-methods-60t Codex P1) the VWAP 60-tick live order carries the guard and the deadline of the
bar r005 judged (as VRM): a newer completed 60-tick bar or the signal's deadline (bar + VWAP_TRADE_BAR_STALE_SECONDS) before the
order = no broker order, the _025 slot (traded_today) and its same-bar mark (signal_bar) released, trace "order_late"; an order
hold after a failed answer = trace "order_unknown" (the mark kept); the 1-minute path (VWAP_BAR_BASIS "1m", NXT windows) and Edge AI
carry neither. (Antigravity P2) the real place_buy_order -> _order_cash path (only the broker call stubbed) and the judged key r029
writes vs the guard's key on real tick files."""
from __future__ import annotations

import contextlib
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live_trading"))

import _test_env  # noqa: E402,F401  (first: pinned overrides + the live-runtime write guard, before r001 loads)
import pandas as pd  # noqa: E402
import r001_define_config as r001  # noqa: E402
import r005_buy_conditions as r005  # noqa: E402
import r023_bot_holdings as r023  # noqa: E402
import r029_vwap_trade as r029  # noqa: E402
import r041_tick_basis as r041  # noqa: E402
import test_20261220_vrm_live as _vrm  # noqa: E402  (module imports: their tests are not collected again here)
import test_r041_tick_basis as _t41  # noqa: E402
import test_vwap_live as _vl  # noqa: E402
from test_edge_live import DAY, NOW, _api, r003  # noqa: E402

BAR = pd.Timestamp("2026-11-25 09:59:58")          # the judged 60-tick bar (NOW = 10:00:00)
DEADLINE = (BAR + timedelta(seconds=90)).to_pydatetime()
CODE = "005930"
OK_ANSWER = {"rt_cd": "0", "odno": "0000301", "krx_fwdg_ord_orgno": "91"}


class _Base(unittest.TestCase):
    """_edge_live_try_buy (VWAP, 60-tick basis, regular session) with the buy conditions approved as _025 leaves them"""

    def setUp(self):
        _vl.VwapLiveTest.setUp(self)
        self.known: list = []                       # the newest KNOWN bar of guard read 1, 2, 3 ... (the last one repeats)
        self.reads = 0
        self.on_read: dict = {}                     # guard read number -> a callable run during that read
        self.judged = None                          # r005's side_eval["tick_bar"] (None = not written)
        self.clock = {"t": NOW}
        self.stop = {"on": False}
        self.extra = [mock.patch.object(r001, "VWAP_LIVE_MAX_TICK_PCT", 0.07),
                      mock.patch.object(r001, "VWAP_BAR_BASIS", "60t"),
                      mock.patch.object(r001, "VWAP_TRADE_BAR_STALE_SECONDS", 90.0),
                      mock.patch.object(r041, "last_bar_time", side_effect=self._last_bar),
                      mock.patch.dict(r003._METHOD_TARGETS, {"vwap": frozenset({CODE}), "edge": frozenset({CODE})}),
                      mock.patch.object(r003, "is_regular_session", return_value=True),
                      mock.patch.object(r003, "check_buy_conditions", side_effect=self._decide)]
        for p in self.extra:
            p.start()

    def tearDown(self):
        for p in reversed(self.extra):
            p.stop()
        _vl.VwapLiveTest.tearDown(self)

    def _last_bar(self, code, now, cfg=None, known=False):
        if not known:
            return BAR                              # r003's own read before judging (cut at now)
        self.reads += 1
        hook = self.on_read.get(self.reads)
        if hook is not None:
            hook()
        if not self.known:
            return BAR
        return self.known[min(self.reads, len(self.known)) - 1]

    def _decide(self, ctx, conds):
        ctx.buy_reason, ctx.qty, ctx.session = "TEST", 13, "regular"
        if self.judged is not None:
            ctx.side_eval = {"basis": "60t", "tick_bar": pd.Timestamp(self.judged).isoformat()}
        ctx.state.traded_today.add(str(ctx.code).zfill(6))           # what _025 reserves when the conditions pass ...
        ctx.state.signal_buy_bar[ctx.code] = ctx.bar_time            # ... and its same-bar mark (_004)
        return r005.BuyDecision(approved=True)

    def _run(self, place=None, wall=None, real=False, broker_answer=OK_ANSWER, strategy=r023.VWAP, patch_api=None):
        """place: a stand-in for api.place_buy_order (api, args, kwargs) -> bool; real: the real place_buy_order and _order_cash
        with only the broker call (dsf.order_cash) stubbed; else _order_cash is stubbed (answers OK_ANSWER)"""
        api = _api(r023.new_fill_state())
        logs: list = []
        traded: set = set()
        sent: list = []
        if wall is not None:
            self.clock["t"] = wall

        def order(**kw):
            sent.append((kw, getattr(api, "_order_guard", None), getattr(api, "_order_deadline", None)))
            return dict(OK_ANSWER)

        def broker(**kw):
            sent.append((kw, None, None))
            return dict(broker_answer) if broker_answer is not None else None
        self.edge_live = {"enabled": True, "bar_seen": {}, "confirm": {}, "age": {}, "signal_bar": {}}
        with contextlib.ExitStack() as st:
            st.enter_context(mock.patch.object(api, "get_affordable_buy_qty", return_value=13))
            st.enter_context(mock.patch.object(r003, "get_order_spec", return_value={"exchange": "KRX"}))
            st.enter_context(mock.patch.object(r003, "_fetch_bid_ask_price", return_value=(15_000.0, 15_010.0)))
            st.enter_context(mock.patch.object(api, "persist_live_state"))
            st.enter_context(mock.patch.object(r003, "log", logs.append))
            st.enter_context(mock.patch.object(r003, "_wall_now", side_effect=lambda: self.clock["t"]))
            st.enter_context(mock.patch.object(r003, "_stop_requested", side_effect=lambda: self.stop["on"]))
            if real:
                st.enter_context(mock.patch.object(api, "save_order_holds_if_changed", return_value=True))
                st.enter_context(mock.patch.object(r003.dsf, "order_cash", side_effect=broker))
            else:
                st.enter_context(mock.patch.object(api, "_order_cash", side_effect=order))
            if place is not None:
                st.enter_context(mock.patch.object(api, "place_buy_order", side_effect=lambda *a, **k: place(api, a, k)))
            if patch_api is not None:
                patch_api(api, st)
            trace = st.enter_context(mock.patch.object(r003, "_side_trace"))
            out = r003._edge_live_try_buy(api, self.edge_live, CODE, "삼성전자", "005930_삼성전자", NOW, False, 15_010.0, "live",
                                          NOW, None, {}, traded, set(), set(), set(), None, _vrm._Services(), {}, {},
                                          strategy=strategy)
        return out, api, sent, traded, trace, logs

    def _no_order(self, out, api, sent, traded, trace, stage="order_late"):
        self.assertFalse(out)
        self.assertEqual(sent, [])                                      # nothing reached the broker
        self.assertEqual(api.pending_orders, {})
        self.assertEqual(api._submit_intents, {})
        self.assertEqual(r023.edge_day(api._fills, DAY, r023.VWAP)["entries"], 0)
        self.assertNotIn(CODE, traded)                                  # the _025 slot released ...
        self.assertNotIn(CODE, self.edge_live["signal_bar"])            # ... and its same-bar mark (Antigravity P2)
        self.assertEqual(trace.call_args.kwargs.get("stage"), stage)


class VwapOrderGuard(_Base):
    def test_the_order_carries_the_judged_bar_guard_and_deadline(self):
        out, api, sent, traded, trace, logs = self._run()
        self.assertTrue(out)
        self.assertEqual(len(sent), 1)
        _kw, guard, deadline = sent[0]
        self.assertTrue(callable(guard))
        self.assertIsNone(guard())                                      # still the newest bar
        self.assertEqual(deadline, DEADLINE)
        self.assertEqual(r023.edge_day(api._fills, DAY, r023.VWAP)["entries"], 1)
        self.assertEqual(self.edge_live["signal_bar"].get(CODE), NOW)   # ordered: the mark stays
        self.assertEqual(trace.call_args.kwargs.get("stage"), "ordered")

    def test_a_newer_bar_before_the_order_is_not_ordered(self):
        self.known = [BAR + timedelta(seconds=7)]
        out, api, sent, traded, trace, logs = self._run()
        self._no_order(out, api, sent, traded, trace)
        self.assertTrue(any("새 60틱봉 10:00:05 완성 (판정 봉 09:59:58)" in m for m in logs), logs)
        self.assertEqual(self.edge_live["bar_seen"].get(CODE), ("60t", BAR))   # the judged bar stays judged

    def test_a_newer_bar_during_the_order_is_not_sent(self):
        self.known = [BAR, BAR + timedelta(seconds=7)]                  # the pre-check passes, place_buy_order's guard does not
        out, api, sent, traded, trace, logs = self._run()
        self._no_order(out, api, sent, traded, trace, stage="order_refused")
        self.assertTrue(any("새 60틱봉 10:00:05" in m for m in logs), logs)

    def test_unreadable_bars_at_the_order_are_not_sent(self):
        self.known = [None]
        out, api, sent, traded, trace, logs = self._run()
        self._no_order(out, api, sent, traded, trace)
        self.assertTrue(any("60틱봉 확인 불가" in m for m in logs), logs)

    def test_the_deadline_passed_before_the_order(self):
        out, api, sent, traded, trace, logs = self._run(wall=DEADLINE)
        self._no_order(out, api, sent, traded, trace)
        self.assertTrue(any("신호 기한 10:01:28 지남" in m for m in logs), logs)

    def test_the_bar_r005_judged_is_the_reference(self):
        self.judged = BAR - timedelta(seconds=8)                        # r005 read an older bar than r003's own read
        out, api, sent, traded, trace, logs = self._run()
        self._no_order(out, api, sent, traded, trace)
        self.assertTrue(any("새 60틱봉 09:59:58 완성 (판정 봉 09:59:50)" in m for m in logs), logs)

    def test_no_judged_bar_is_no_order(self):
        with mock.patch.object(r041, "last_bar_time", return_value=None):
            out, api, sent, traded, trace, logs = self._run()
        self._no_order(out, api, sent, traded, trace)
        self.assertTrue(any("60틱 판정 봉 없음" in m for m in logs), logs)

    def test_a_lost_answer_is_traced_as_unknown(self):
        def place(api, a, k):
            api.order_holds = {CODE: {"reason": "answer lost"}}
            return False
        out, api, sent, traded, trace, logs = self._run(place=place)
        self.assertFalse(out)
        self.assertNotIn(CODE, traded)
        self.assertEqual(self.edge_live["signal_bar"].get(CODE), NOW)   # a possible order: the mark stays
        self.assertEqual(trace.call_args.kwargs.get("stage"), "order_unknown")

    def test_a_plain_refusal_stays_order_refused(self):
        out, api, sent, traded, trace, logs = self._run(place=lambda api, a, k: False)
        self.assertFalse(out)
        self.assertNotIn(CODE, self.edge_live["signal_bar"])            # 60-tick: the next bar gets its own verdict
        self.assertEqual(trace.call_args.kwargs.get("stage"), "order_refused")

    def _one_minute(self, place, **kw):
        frame = pd.DataFrame({"close": [15_010.0]}, index=[pd.Timestamp("2026-11-25 09:59")])
        with mock.patch.object(r003, "_get_or_refresh_1min_frame", return_value=frame), \
                mock.patch.object(r003, "_edge_score_for_vwap", return_value=None):
            return self._run(place=place, **kw)

    def test_the_one_minute_path_carries_no_guard(self):
        seen: dict = {}

        def place(api, a, k):
            seen.update(k)
            return True
        with mock.patch.object(r001, "VWAP_BAR_BASIS", "1m"):
            out, api, sent, traded, trace, logs = self._one_minute(place)
        self.assertTrue(out)
        self.assertEqual((seen.get("deadline"), seen.get("guard")), (None, None))
        self.assertEqual(self.reads, 0)                                 # no tick read for the guard
        self.assertEqual(trace.call_args.kwargs.get("stage"), "ordered")
        with mock.patch.object(r001, "VWAP_BAR_BASIS", "1m"):           # a refusal there: the mark stays as before
            self._one_minute(lambda api, a, k: False)
        self.assertEqual(self.edge_live["signal_bar"].get(CODE), NOW)

    def test_the_trend_gate_holds_at_the_order(self):
        """[2026-12-30] (Codex P2) the best ask under the judged MA5, or a replaced 1-minute bar = nothing sent"""
        bar = NOW - timedelta(seconds=20)
        for ma5, end, sent_n in ((15_010.0, bar, 1), (15_020.0, bar, 0), (15_000.0, NOW - timedelta(seconds=71), 0), (15_000.0, None, 0)):
            ev = {"stage": "signal", "trend_ma5": ma5, "bar_end": None if end is None else str(end)}

            def decide(ctx, conds, ev=ev):
                r = self._decide(ctx, conds)
                ctx.side_eval = dict(ev)
                return r
            with mock.patch.object(r001, "VWAP_BAR_BASIS", "1m"), mock.patch.object(r003, "check_buy_conditions", side_effect=decide):
                out, api, sent, *_ = self._one_minute(None, wall=NOW)
            self.assertEqual((bool(out), len(sent)), (bool(sent_n), sent_n), (ma5, end))
            self.assertEqual(r023.edge_day(api._fills, DAY, r023.VWAP)["entries"], sent_n)

    def test_a_resting_limit_under_ma5_is_not_sent(self):
        """[2026-12-30] (Codex P0) the ask is over MA5, the discounted limit is not"""
        api = _api(r023.new_fill_state())
        sent: list = []
        for lim, n in ((None, 1), (14_990.0, 1)):                    # (sent stays 1: the second is refused)
            with mock.patch.object(api, "get_affordable_buy_qty", return_value=5), mock.patch.object(r003, "get_order_spec", return_value={"exchange": "KRX"}), \
                    mock.patch.object(r003, "_fetch_bid_ask_price", return_value=(15_000.0, 15_010.0)), mock.patch.object(api, "persist_live_state"), \
                    mock.patch.object(r003, "vwap_entry_limit", return_value=(lim, 60.0)), mock.patch.object(api, "has_buy_exposure", return_value=False), \
                    mock.patch.object(api, "has_pending_order", return_value=False), mock.patch.object(api, "_in_cooldown", return_value=False), \
                    mock.patch.object(api, "edge_live_block_reason", return_value=""), mock.patch.object(r003, "_wall_now", return_value=NOW), \
                    mock.patch.object(api, "_order_cash", side_effect=lambda **k: sent.append(k) or dict(OK_ANSWER)):
                api.place_buy_order(CODE, 15_010.0, 5, NOW, False, "regular", strategy=r023.VWAP, min_price=15_000.0)
            self.assertEqual(len(sent), n, lim)

    def test_the_nxt_windows_carry_no_guard(self):
        seen: dict = {}

        def place(api, a, k):
            seen.update(k)
            return True
        with mock.patch.object(r003, "is_regular_session", return_value=False), \
                mock.patch.object(r003, "_vwap_nxt_entry_now", return_value=True):
            out, api, sent, traded, trace, logs = self._one_minute(place)
        self.assertTrue(out)
        self.assertEqual((seen.get("deadline"), seen.get("guard")), (None, None))
        self.assertEqual(self.reads, 0)

    def test_edge_ai_carries_no_guard(self):
        seen: dict = {}

        def place(api, a, k):
            seen.update(k)
            return True

        def patch_api(api, st):
            st.enter_context(mock.patch.object(api, "edge_live_block_reason", return_value=""))
        out, api, sent, traded, trace, logs = self._one_minute(place, strategy=r023.EDGE, patch_api=patch_api)
        self.assertTrue(out)
        self.assertEqual(seen.get("strategy"), r023.EDGE)
        self.assertEqual((seen.get("deadline"), seen.get("guard")), (None, None))
        self.assertEqual(self.reads, 0)


class RealOrderPath(_Base):
    """(Antigravity P2) the real place_buy_order -> _order_cash (write-ahead record -> guard -> stop -> deadline -> broker), only
    dsf.order_cash stubbed. Guard reads: 1 = the pre-check, 2 = place_buy_order, 3 = _order_cash"""

    def test_a_newer_bar_at_the_last_check_is_not_sent(self):
        self.known = [BAR, BAR, BAR + timedelta(seconds=7)]
        out, api, sent, traded, trace, logs = self._run(real=True)
        self._no_order(out, api, sent, traded, trace, stage="order_refused")
        self.assertEqual(self.reads, 3)
        self.assertTrue(any("[ORDER BLOCK ]" in m and "새 60틱봉 10:00:05" in m for m in logs), logs)

    def test_a_stop_during_the_last_guard_read_is_not_sent(self):
        self.on_read[3] = lambda: self.stop.update(on=True)
        out, api, sent, traded, trace, logs = self._run(real=True)
        self._no_order(out, api, sent, traded, trace, stage="order_refused")
        self.assertTrue(api.stopping)

    def test_the_deadline_reached_during_the_last_guard_read_is_not_sent(self):
        self.on_read[3] = lambda: self.clock.update(t=DEADLINE)        # the tick read took the clock to the deadline
        out, api, sent, traded, trace, logs = self._run(real=True)
        self._no_order(out, api, sent, traded, trace, stage="order_refused")
        self.assertTrue(any("신호 기한 10:01:28 지남 - 주문하지 않음" in m for m in logs), logs)

    def test_a_lost_broker_answer_is_held_and_counted(self):
        out, api, sent, traded, trace, logs = self._run(real=True, broker_answer=None)
        self.assertFalse(out)
        self.assertEqual(len(sent), 1)                                  # it went to the broker once
        self.assertIn(CODE, api.order_holds)                            # may be at the broker: held ...
        self.assertEqual(r023.edge_day(api._fills, DAY, r023.VWAP)["entries"], 1)   # ... and counted
        self.assertNotIn(CODE, traded)
        self.assertEqual(self.edge_live["signal_bar"].get(CODE), NOW)
        self.assertEqual(trace.call_args.kwargs.get("stage"), "order_unknown")

    def test_a_current_bar_is_sent_once(self):
        out, api, sent, traded, trace, logs = self._run(real=True)
        self.assertTrue(out)
        self.assertEqual(len(sent), 1)
        self.assertEqual((sent[0][0]["pdno"], sent[0][0]["ord_unpr"], sent[0][0]["ord_qty"]), (CODE, "15010", "13"))
        self.assertEqual(self.reads, 3)
        self.assertEqual(r023.edge_day(api._fills, DAY, r023.VWAP)["entries"], 1)
        self.assertEqual(trace.call_args.kwargs.get("stage"), "ordered")


class KeyMatch(unittest.TestCase):
    """(Antigravity P2) on real tick files: the judged key r029 writes (side_eval tick_bar = r041.frames cut at now, its last
    index) is the guard's key (r041.last_bar_time known=True) while no newer bar is complete - also for bars completed in one
    second (+1 s keys); a bar completed after `now` (already read) gives a newer known key: the guard refuses"""

    def _check(self, step_s: float, now: datetime, equal: bool):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            start = datetime(2026, 12, 22, 9, 20, 0)
            _t41.write_ticks(root / "20261222" / "000001.csv", "000001", start, 1500, step_s=step_s)
            cfg = SimpleNamespace(TICK_DATA_DIR=root, TICK_BASIS_FEED_STALE_SECONDS=120.0)
            p = r029.VwapParams(bar_basis="60t")
            r041.reset_feed()
            try:
                _ok, stage, info = r029.tick_vwap_signal("000001", 1000.0, now, None, p, cfg=cfg)
                self.assertIn("tick_bar", info, (stage, info))
                judged = pd.Timestamp(info["tick_bar"])
                known = r041.last_bar_time("000001", now, cfg, known=True)
                self.assertIsNotNone(known)
                if equal:
                    self.assertEqual(known, judged)
                else:
                    self.assertGreater(known, judged)
                return judged, known
            finally:
                r041.reset_feed()

    def test_one_print_a_second(self):
        self._check(1.0, datetime(2026, 12, 22, 9, 45, 30), equal=True)          # the last print 09:44:59

    def test_bars_completed_in_one_second(self):
        # 60 prints in 0.6 s: bars known in the same second get +1 s keys (r041 bars_to_frame), past the last print (09:20:14.99)
        judged, known = self._check(0.01, datetime(2026, 12, 22, 9, 20, 40), equal=True)
        self.assertGreater(known, pd.Timestamp("2026-12-22 09:20:15"))
        self._check(0.01, datetime(2026, 12, 22, 9, 20, 20), equal=False)       # newer keys still ahead of now


class GuardHelper(unittest.TestCase):
    """_vwap_tick_order_guard fails closed"""

    def test_bad_inputs(self):
        with mock.patch.object(r003, "_wall_now", return_value=NOW):
            self.assertIsInstance(r003._vwap_tick_order_guard(CODE, ("60t-none", BAR)), str)
            self.assertIsInstance(r003._vwap_tick_order_guard(CODE, ("60t", None)), str)
            self.assertIsInstance(r003._vwap_tick_order_guard(CODE, ("60t", "bad")), str)
            self.assertIsInstance(r003._vwap_tick_order_guard(CODE, ("60t", pd.Timestamp("2026-11-25 09:59:58", tz="Asia/Seoul"))), str)
            with mock.patch.object(r001, "VWAP_TRADE_BAR_STALE_SECONDS", float("nan")):
                self.assertIsInstance(r003._vwap_tick_order_guard(CODE, ("60t", BAR)), str)
            with mock.patch.object(r041, "last_bar_time", side_effect=RuntimeError("x")):
                self.assertIn("RuntimeError", r003._vwap_tick_order_guard(CODE, ("60t", BAR)))

    def test_the_guard_reads_again_each_call(self):
        reads = iter([BAR, BAR, BAR + timedelta(seconds=3)])
        with mock.patch.object(r003, "_wall_now", return_value=NOW), \
                mock.patch.object(r041, "last_bar_time", side_effect=lambda *a, **k: next(reads)):
            deadline, guard = r003._vwap_tick_order_guard(CODE, ("60t", BAR))
            self.assertEqual(deadline, DEADLINE)
            self.assertIsNone(guard())
            self.assertIn("새 60틱봉", guard())


if __name__ == "__main__":
    unittest.main()
