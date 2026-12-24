# -*- coding: utf-8 -*-
"""[2026-12-22] (user 2026-12-22 "1+2 진행하자. 실전주문은 유지하자", combo-rules-20261222) the VWAP live book's tick cost cap (r001
VWAP_LIVE_MAX_TICK_PCT, r003 side_tick_over): a symbol whose one tick is the cap % of its price or more gets no VWAP / VRM real buy -
checked before the VWAP buy is judged, before the VRM order (live_refused, before the reservation) and in place_buy_order at the
price the order carries (before the day's count). The other fixtures run with the cap off (_test_env pinned values)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live_trading"))
import _test_env  # noqa: E402  (first: pinned overrides + the live-runtime write guard, before r001 loads)
import r001_define_config as r001  # noqa: E402
import r005_buy_conditions as r005  # noqa: E402
import r023_bot_holdings as r023  # noqa: E402
import test_20261220_vrm_live as _vrm  # noqa: E402  (module imports: their tests are not collected again here)
import test_vwap_live as _vl  # noqa: E402
from test_edge_live import DAY, NOW, _api, r003  # noqa: E402


def _cap(value=0.07):
    return mock.patch.object(r001, "VWAP_LIVE_MAX_TICK_PCT", value)


class Defaults(unittest.TestCase):
    def test_shipped_values_and_the_fixtures_pin(self):
        # [2026-12-24] (user, unified-targets-40) shipped 0.07 -> 0 (off); the cap itself stays (tests below patch 0.07)
        self.assertEqual(_test_env.shipped_default("VWAP_LIVE_MAX_TICK_PCT"), 0.0)
        self.assertEqual(_test_env.shipped_default("VWAP_SELECT_MAX_TICK_PCT"), 0.07)
        self.assertEqual(_test_env.shipped_default("RULE_SELECT_MAX_TICK_PCT"), 0.13)     # the rule selection: not this change
        self.assertEqual(r001.VWAP_LIVE_MAX_TICK_PCT, 0.0)                                  # the older fixtures: cap off

    def test_r016_range(self):
        import r016_control as r016
        self.assertEqual(r016.VWAP_LIVE_RANGES["VWAP_LIVE_MAX_TICK_PCT"], (0.0, 1.0))
        for bad in (1.5, -0.01, True, "0.07"):
            self.assertIn("VWAP_LIVE_MAX_TICK_PCT", r016.validate_vwap_live({"VWAP_LIVE_MAX_TICK_PCT": bad}, {}), bad)
        for ok in (0, 0.0, 0.07, 1.0):
            self.assertEqual(r016.validate_vwap_live({"VWAP_LIVE_MAX_TICK_PCT": ok}, {}), {}, ok)


class SideTickOver(unittest.TestCase):
    def test_the_krx_tick_bands(self):
        with _cap():
            for price, pct in ((10_000, 0.1), (1_428, 1 / 1_428 * 100), (14_285, 10 / 14_285 * 100), (20_000, 0.25),
                               (200_000, 0.25), (4_995, 5 / 4_995 * 100), (49_950, 50 / 49_950 * 100)):
                got = r003.side_tick_over(r023.VWAP, price)
                self.assertIsNotNone(got, price)
                self.assertAlmostEqual(got[0], pct, places=9)
                self.assertEqual(got[1], 0.07)
            for price in (1_429, 1_999, 14_286, 19_990, 142_900, 199_900, 1_500_000):
                self.assertIsNone(r003.side_tick_over(r023.VWAP, price), price)

    def test_only_vwap_and_bad_or_off_values_change_nothing(self):
        with _cap():
            self.assertIsNone(r003.side_tick_over(r023.EDGE, 10_000))         # Edge AI has its own EDGE_MAX_TICK_PCT
            self.assertIsNone(r003.side_tick_over("", 10_000))                # the rule trade
            for price in (None, 0, -1, "x", float("nan"), float("inf")):
                self.assertIsNone(r003.side_tick_over(r023.VWAP, price), price)
        for value in (0, 0.0, None, "x", float("nan"), -0.1):
            with _cap(value):
                self.assertIsNone(r003.side_tick_over(r023.VWAP, 10_000), value)
        with _cap(0.13):
            self.assertIsNone(r003.side_tick_over(r023.VWAP, 10_000))         # 0.10 % < 0.13 %
            self.assertEqual(r003.side_tick_over(r023.VWAP, 2_000)[1], 0.13)  # 0.25 %


class VwapPath(unittest.TestCase):
    """_edge_live_try_buy (strategy vwap): returned before the limits and the buy conditions, one log line an hour"""

    def _try(self, price, logs, value=0.07):
        api = mock.Mock()
        api.is_edge_symbol.return_value = False
        api.has_pending_order.return_value = False
        api.edge_live_block_reason.return_value = "STOP_HERE"          # the first thing after the price checks
        with _cap(value), mock.patch.object(r001, "VWAP_LIVE_ORDER_KRW", 700_000), \
                mock.patch.object(r003, "MAX_ORDER_AMOUNT_KRW", 700_000), mock.patch.dict(r003._METHOD_TARGETS, {}), \
                mock.patch.object(r003, "log", logs.append), mock.patch.object(r003, "is_regular_session", return_value=True):
            out = r003._edge_live_try_buy(api, {"enabled": True, "bar_seen": {}}, "005930", "삼성전자", "005930_삼성전자",
                                          NOW, False, price, "live", NOW, None, {}, set(), set(), set(), set(), None, None,
                                          {}, {}, strategy=r023.VWAP)
        return out, api

    def test_an_over_tick_symbol_is_not_judged(self):
        logs: list = []
        out, api = self._try(10_000.0, logs)
        self.assertFalse(out)
        api.edge_live_block_reason.assert_not_called()
        self.assertEqual(len(logs), 1)
        self.assertIn("신규 매수 평가 안 함", logs[0])
        self.assertIn("호가 비용 0.100% >= 상한 0.07%", logs[0])

    def test_under_the_cap_or_off_goes_on(self):
        for price, value in ((15_000.0, 0.07), (10_000.0, 0.0), (10_000.0, 0.13)):
            out, api = self._try(price, [], value)
            self.assertFalse(out)
            api.edge_live_block_reason.assert_called_once()

    def test_the_share_cap_line_comes_first(self):
        logs: list = []
        out, api = self._try(1_311_000.0, logs)                           # over both: one line, the share cap's
        self.assertFalse(out)
        self.assertEqual(len(logs), 1)
        self.assertIn("1회 한도 700,000원", logs[0])


class VrmPath(unittest.TestCase):
    """_vrm_live_try_buy: live_refused before the VWAP limits, the reservation and the order"""

    def setUp(self):
        _vrm.VrmLiveBuy.setUp(self)

    def tearDown(self):
        _vrm.VrmLiveBuy.tearDown(self)

    def _go(self, price):
        api = _api(r023.new_fill_state())

        def decide(ctx, conds):
            ctx.buy_reason, ctx.qty, ctx.session = "VRM", 19, "regular"
            return r005.BuyDecision(approved=True)
        with _cap(), mock.patch.object(api, "is_edge_symbol", return_value=False), \
                mock.patch.object(api, "has_pending_order", return_value=False), \
                mock.patch.object(r003, "side_share_over_cap", return_value=None), \
                mock.patch.object(api, "edge_live_block_reason", return_value="") as block, \
                mock.patch.object(r003, "check_buy_conditions", side_effect=decide), \
                mock.patch.object(api, "place_buy_order", return_value=True) as place:
            runner = _vrm._Runner()
            out = _vrm.VrmLiveBuy.call(self, api, runner, price=price)
        return out, runner, block, place

    def test_an_over_tick_signal_is_refused_before_the_reservation(self):
        out, runner, block, place = self._go(10_040.0)
        self.assertFalse(out)
        self.assertEqual((block.call_count, place.call_count, runner.reserved), (0, 0, 0))
        self.assertEqual(runner.results[0][0], "live_refused")
        self.assertIn("호가 비용 0.100% >= 상한 0.07%", runner.results[0][1])

    def test_under_the_cap_the_order_goes_out(self):
        out, runner, block, place = self._go(15_040.0)
        self.assertTrue(out)
        self.assertEqual((block.call_count, place.call_count, runner.reserved), (1, 1, 1))
        self.assertEqual(runner.results[0][0], "live_ordered")


class PlaceBuyOrder(unittest.TestCase):
    """the last check at the price the order carries (the best ask): not sent, the day's entries not counted"""

    def setUp(self):
        _vl.VwapLiveTest.setUp(self)

    def tearDown(self):
        _vl.VwapLiveTest.tearDown(self)

    def _buy(self, ask, strategy=r023.VWAP):
        api = _api(r023.new_fill_state())
        logs: list = []
        with _cap(), mock.patch.object(r003, "log", logs.append):
            ok, sent = _vl.VwapLiveTest._buy(self, api, {"rt_cd": "0", "odno": "0000301", "krx_fwdg_ord_orgno": "91"}, strategy,
                                             ask=ask)
        return api, ok, sent, logs

    def test_an_ask_over_a_tick_band_edge_is_not_ordered(self):
        api, ok, sent, logs = self._buy(20_000.0)                         # tick 50: 0.25 % (the signal 10,020 is not judged here)
        self.assertFalse(ok)
        self.assertEqual(sent, [])
        self.assertEqual(r023.edge_day(api._fills, DAY, r023.VWAP)["entries"], 0)
        self.assertTrue(any("호가 비용 0.250% >= 상한 0.07%" in m and "주문가 20,000" in m for m in logs), logs)

    def test_an_ask_under_the_cap_is_ordered(self):
        api, ok, sent, logs = self._buy(15_010.0)                         # tick 10: 0.067 %
        self.assertTrue(ok)
        self.assertEqual(len(sent), 1)
        self.assertEqual((sent[0][0]["ord_unpr"], sent[0][0]["ord_qty"]), ("15010", "13"))   # 200,000 // 15,010
        self.assertEqual(r023.edge_day(api._fills, DAY, r023.VWAP)["entries"], 1)


class CallerRelease(unittest.TestCase):
    """(Codex P2) the signal price passes (19,990: tick 10 = 0.05 %), the best ask does not (20,000: tick 50 = 0.25 %) - the real
    place_buy_order refuses it and each caller frees what it held: no broker order, no pending order, no day's count, no ledger
    save, the _025 slot (traded_today) released; VRM: the reservation handed back as live_refused (r038 live_result frees it,
    test_r038_vwap_momentum test_live_reservation_release_unknown_and_broken_record)"""

    def setUp(self):
        _vl.VwapLiveTest.setUp(self)
        import pandas as pd
        import r041_tick_basis as r041
        self.extra = [_cap(), mock.patch.object(r001, "VWAP_BAR_BASIS", "60t"),
                      mock.patch.object(r041, "last_bar_time", return_value=pd.Timestamp("2026-11-25 09:59:58")),
                      mock.patch.dict(r003._METHOD_TARGETS, {"vwap": frozenset({"005930"}), "vrm": frozenset({"005930"})}),
                      mock.patch.object(r003, "is_regular_session", return_value=True),
                      mock.patch.object(r003, "check_buy_conditions", side_effect=self._decide)]
        for p in self.extra:
            p.start()

    def tearDown(self):
        for p in reversed(self.extra):
            p.stop()
        _vl.VwapLiveTest.tearDown(self)

    @staticmethod
    def _decide(ctx, conds):
        ctx.buy_reason, ctx.qty, ctx.session = "TEST", 50, "regular"
        ctx.state.traded_today.add(str(ctx.code).zfill(6))           # what _025 reserves when the conditions pass
        return r005.BuyDecision(approved=True)

    def _run(self, call):
        import contextlib
        api = _api(r023.new_fill_state())
        logs: list = []
        traded: set = set()
        with contextlib.ExitStack() as st:
            st.enter_context(mock.patch.object(api, "get_affordable_buy_qty", return_value=50))
            st.enter_context(mock.patch.object(r003, "get_order_spec", return_value={"exchange": "KRX"}))
            st.enter_context(mock.patch.object(r003, "_fetch_bid_ask_price", return_value=(19_990.0, 20_000.0)))
            st.enter_context(mock.patch.object(api, "persist_live_state"))
            st.enter_context(mock.patch.object(r003, "log", logs.append))
            order = st.enter_context(mock.patch.object(api, "_order_cash"))
            save = st.enter_context(mock.patch.object(api, "_save_fills", wraps=api._save_fills))
            trace = st.enter_context(mock.patch.object(r003, "_side_trace"))
            out = call(api, traded)
        self.assertFalse(out)
        order.assert_not_called()
        save.assert_not_called()
        self.assertEqual(api.pending_orders, {})
        self.assertEqual(r023.edge_day(api._fills, DAY, r023.VWAP)["entries"], 0)
        self.assertNotIn("005930", traded)
        self.assertTrue(any("호가 비용 0.250% >= 상한 0.07%" in m and "주문가 20,000" in m for m in logs), logs)
        return trace

    def test_the_vwap_caller_releases_its_slot(self):
        def call(api, traded):
            edge_live = {"enabled": True, "bar_seen": {}, "confirm": {}, "age": {}, "signal_bar": {}}
            return r003._edge_live_try_buy(api, edge_live, "005930", "삼성전자", "005930_삼성전자", NOW, False, 19_990.0, "live",
                                           NOW, None, {}, traded, set(), set(), set(), None, _vrm._Services(), {}, {},
                                           strategy=r023.VWAP)
        trace = self._run(call)
        self.assertEqual(trace.call_args.kwargs.get("stage"), "order_refused")

    def test_the_vrm_caller_hands_its_reservation_back(self):
        runner = _vrm._Runner()
        seen: dict = {}
        _result = runner.live_result

        def result(code, now, sig, stage, why=""):
            seen.setdefault("reserved_at_result", sig.get("reserved"))
            _result(code, now, sig, stage, why)
        runner.live_result = result

        def call(api, traded):
            state = {"enabled": True, "confirm": {}, "age": {}, "signal_bar": {}}
            return r003._vrm_live_try_buy(api, state, runner, "005930", "삼성전자", "005930_삼성전자", NOW, False, 19_990.0, "live",
                                          None, None, None, traded, set(), set(), set(), None, _vrm._Services())
        self._run(call)
        self.assertEqual(runner.reserved, 1)                              # reserved before the order ...
        self.assertTrue(seen["reserved_at_result"])                       # ... and handed back marked reserved
        self.assertEqual(runner.results, [("live_refused", "주문 접수 안 됨")])


if __name__ == "__main__":
    unittest.main()
