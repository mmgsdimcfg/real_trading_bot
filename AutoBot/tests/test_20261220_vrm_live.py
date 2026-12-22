# -*- coding: utf-8 -*-
"""[2026-12-20] VWAP recovery momentum live orders (user "실전매매 항목도 추가", decision: the VWAP live book / limits shared):
r003 _vrm_live_try_buy / _vrm_live_config_ok / side_live_exits_off / _bot_last_sell_today and r005 _r09_vrm_signal. No broker
call, no file outside a temp folder."""
from __future__ import annotations

import dataclasses
import json
import os
import sys
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("AUTO_TRADING_LIVE_OVERRIDES", "0")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live_trading"))
sys.path.insert(0, str(ROOT / "tests"))

import _test_env  # noqa: E402,F401  (first: pinned overrides + the live-runtime write guard, before r001 loads)
import pandas as pd  # noqa: E402

import r001_define_config as r001  # noqa: E402
import r005_buy_conditions as r005  # noqa: E402
import r023_bot_holdings as r023  # noqa: E402
from test_edge_live import NOW, _api, r003  # noqa: E402

SIG = {"bar_end": pd.Timestamp("2026-11-25 09:59"), "bar": "09:59", "reason": "VRM_gap=+0.50%/live+0.40%_RSI=60.0>SIG=55.0",
       "name": "삼성전자", "vwap": 10_000.0, "price": 10_040.0, "gap_min": -0.15, "gap_max": 1.5,
       "deadline": datetime(2100, 1, 1)}   # far ahead of the real wall clock (tests that check the deadline set their own)


@dataclasses.dataclass
class _Services:
    log: object = print
    is_new_entry_allowed: object = None


class _Runner:
    """stands in for the r038 runner: one handed-over signal, the outcomes recorded"""
    live = True

    def __init__(self, sig=None):
        self.sig = dict(SIG) if sig is None else sig
        self.results: list[tuple[str, str]] = []

    def take_live_signal(self, code, wall):
        s, self.sig = self.sig, None
        return s

    reserve_ok = True
    reserved = 0

    def live_reserve(self, code, now, sig):
        if self.reserve_ok:
            self.reserved += 1
            sig["reserved"] = True
        return self.reserve_ok

    def live_result(self, code, now, sig, stage, why=""):
        self.results.append((stage, why))

    stale = None                      # [2026-12-22] r038 signal_current: None = the 60-tick signal bar is still the newest

    def signal_current(self, code, sig, wall):
        return self.stale


def _vrm_switch(on=True, mode="live"):
    return mock.patch.multiple(r001, create=True, VRM_ENABLED=on, VRM_MODE=mode)


@unittest.skipIf(r003 is None, "r003 needs the broker SDK")
class VrmLiveConfig(unittest.TestCase):
    def test_switch_and_config(self):
        with _vrm_switch(False):
            self.assertFalse(r003._vrm_live_switch_on())
            self.assertEqual(r003._vrm_live_config_ok()[0], False)
        with _vrm_switch(True, "paper"):
            self.assertFalse(r003._vrm_live_switch_on())
        for odd in ("LIVE", " live "):                   # (Codex live review 5) the exact string, like r016 and the app
            with _vrm_switch(True, odd):
                self.assertFalse(r003._vrm_live_switch_on(), odd)
        with _vrm_switch(True, "live"), mock.patch.object(r003, "TRADING_STRATEGY_MODE", "normal"), \
                mock.patch.object(r003, "_side_sell_mode", return_value="all"):
            self.assertTrue(r003._vrm_live_switch_on())
            ok, why = r003._vrm_live_config_ok()
            self.assertTrue(ok, why)
            # the VWAP live switch itself is not needed
            with mock.patch.object(r001, "VWAP_TRADE_LIVE_ORDERS", False):
                self.assertTrue(r003._vrm_live_config_ok()[0])
        with _vrm_switch(True, "live"), mock.patch.object(r003, "TRADING_STRATEGY_MODE", "normal"), \
                mock.patch.object(r003, "_side_sell_mode", return_value="stop_only"):
            self.assertFalse(r003._vrm_live_config_ok()[0])

    def test_setup_refuses_dry_run_and_no_ledger(self):
        with _vrm_switch(True, "live"), mock.patch.object(r003, "_vrm_live_config_ok", return_value=(True, "")):
            api = _api(r023.new_fill_state())
            self.assertTrue(r003._vrm_live_setup(api)["enabled"])
            api.dry_run = True
            st = r003._vrm_live_setup(api)
            self.assertEqual((st["enabled"], st["refused"]), (False, "dry_run"))
            api.dry_run = False
            api._fills = None
            self.assertEqual(r003._vrm_live_setup(api)["refused"], "fills_ledger")
        with _vrm_switch(False):
            self.assertEqual(r003._vrm_live_setup(_api(r023.new_fill_state()))["refused"], "off")
        # (Codex VRM live review 14) switches on, refused by the strategy mode: a setting problem, not "off"
        with _vrm_switch(True, "live"), mock.patch.object(r003, "TRADING_STRATEGY_MODE", "edge_only"):
            st = r003._vrm_live_setup(_api(r023.new_fill_state()))
            self.assertEqual((st["enabled"], st["refused"]), (False, "config"))

    def test_r003_vrm_lines_use_the_runner_or_setting_tag(self):
        # (Codex VRM live review 15) r003's VRM error lines: the runner's tag, else the live switch
        self.assertEqual(r003._vrm_tag(SimpleNamespace(tag="[VRM LIVE    ]")), "[VRM LIVE    ]")
        self.assertEqual(r003._vrm_tag(SimpleNamespace(tag="[VRM PAPER   ]")), "[VRM PAPER   ]")
        with _vrm_switch(True, "live"):
            self.assertEqual(r003._vrm_tag(), "[VRM LIVE    ]")
            self.assertEqual(r003._vrm_tag(SimpleNamespace()), "[VRM LIVE    ]")
        with _vrm_switch(True, "paper"):
            self.assertEqual(r003._vrm_tag(), "[VRM PAPER   ]")
        with _vrm_switch(False):
            self.assertEqual(r003._vrm_tag(), "[VRM PAPER   ]")

    def test_vwap_book_exits_stay_on_while_vrm_is_live(self):
        V = r023.VWAP
        off = dict(VWAP_TRADE_LIVE_ORDERS=False, VWAP_TRADE_MODE="paper", VWAP_LIVE_EXIT_WHEN_OFF=False)
        with mock.patch.multiple(r001, create=True, **off):
            with _vrm_switch(False):
                self.assertTrue(r003.side_live_exits_off(V))          # as before: the user manages them
            with _vrm_switch(True, "live"):
                self.assertFalse(r003.side_live_exits_off(V))         # VRM buys into the VWAP book: its exits go on
            with _vrm_switch(True, "paper"):
                self.assertTrue(r003.side_live_exits_off(V))

    def test_last_sell_today(self):
        st = r023.new_fill_state()
        today = datetime.now().replace(second=0, microsecond=0)
        r023.register_order(st, today.strftime("%Y%m%d"), "11", "005930", "sell", 3, today.replace(hour=9, minute=40).isoformat(timespec="seconds"))
        r023.register_order(st, today.strftime("%Y%m%d"), "12", "005930", "sell", 3, today.replace(hour=10, minute=5).isoformat(timespec="seconds"))
        r023.register_order(st, today.strftime("%Y%m%d"), "13", "005930", "buy", 3, today.replace(hour=11).isoformat(timespec="seconds"))
        r023.register_order(st, "20200101", "14", "000660", "sell", 3, "2020-01-01T10:00:00")
        api = SimpleNamespace(_fills=st)
        self.assertEqual(r003._bot_last_sell_today(api, "5930"), pd.Timestamp(today.replace(hour=10, minute=5)))
        self.assertIsNone(r003._bot_last_sell_today(api, "000660"))     # not today
        self.assertIsNone(r003._bot_last_sell_today(None, "005930"))

    def test_last_sell_today_recovered_orders(self):
        # (Codex VRM live review 38) an order recovered after a restart has no "at": its fill / end time today, else now
        st = r023.new_fill_state()
        now = datetime(2026, 12, 18, 10, 30)
        r023.register_order(st, "20261218", "21", "005930", "sell", 3, "2026-12-18T09:40:00")
        r023.register_order(st, "20261218", "22", "005930", "sell", 3, "")          # recovered, filled at 10:12
        st["registry"]["20261218:22"]["last_change"] = "2026-12-18T10:12:00"
        api = SimpleNamespace(_fills=st)
        self.assertEqual(r003._bot_last_sell_today(api, "005930", now), pd.Timestamp("2026-12-18 10:12"))
        r023.register_order(st, "20261218", "23", "000660", "sell", 3, "")          # recovered, no time known: first look
        with mock.patch.dict(r003._RECOVERED_SELL_SEEN, clear=True):
            self.assertEqual(r003._bot_last_sell_today(api, "000660", now), pd.Timestamp(now))
            later = datetime(2026, 12, 18, 11, 5)                                  # (Codex VRM live review 39) kept per order
            self.assertEqual(r003._bot_last_sell_today(api, "000660", later), pd.Timestamp(now))
        r023.register_order(st, "20261217", "24", "035420", "sell", 3, "")          # an earlier day's order: not today
        self.assertIsNone(r003._bot_last_sell_today(api, "035420", now))
        r023.register_order(st, "20261217", "25", "035720", "sell", 3, "")          # earlier order, filled yesterday
        st["registry"]["20261217:25"]["last_change"] = "2026-12-17T15:00:00"
        self.assertIsNone(r003._bot_last_sell_today(api, "035720", now))


@unittest.skipIf(r003 is None, "r003 needs the broker SDK")
class VrmLiveBuy(unittest.TestCase):
    def setUp(self):
        # [2026-12-21] a ledger save (place_buy_order -> _save_fills) goes to a temp folder: without this patch the test wrote
        # an empty test ledger over the live <runtime>/data/live_runtime/bot_fill_ledger.json (2026-12-21 09:44)
        import tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self._lrd = mock.patch.object(r003, "LIVE_RUNTIME_DIR", Path(self._tmp.name))
        self._lrd.start()
        # [2026-12-21] (Codex High) an empty VRM list = no VRM buys: the symbol of these tests is on the list
        self._vt = mock.patch.dict(r003._METHOD_TARGETS, {"vrm": frozenset({"005930"})})
        self._vt.start()

    def tearDown(self):
        self._vt.stop()
        self._lrd.stop()
        self._tmp.cleanup()

    def call(self, api, runner, enabled=True, price=10_040.0, now=NOW):
        state = {"enabled": enabled, "confirm": {}, "age": {}, "signal_bar": {}}
        return r003._vrm_live_try_buy(api, state, runner, "005930", "삼성전자", "005930_삼성전자", now, False, price, "live",
                                      None, None, None, set(), set(), set(), set(), None,
                                      _Services())

    def test_off_takes_nothing(self):
        runner = _Runner()
        self.assertFalse(self.call(_api(r023.new_fill_state()), runner, enabled=False))
        self.assertIsNotNone(runner.sig)                              # the signal was not taken
        self.assertEqual(runner.results, [])

    def test_held_by_a_side_strategy_is_refused(self):
        st = r023.new_fill_state()
        st["codes"]["005930"] = {"bot_qty": 0, "manual_qty": 0}
        api = _api(st)
        with mock.patch.object(api, "is_edge_symbol", return_value=True):
            runner = _Runner()
            self.assertFalse(self.call(api, runner))
        self.assertEqual(runner.results[0][0], "live_refused")

    def test_limits_refuse(self):
        api = _api(r023.new_fill_state())
        with mock.patch.object(api, "is_edge_symbol", return_value=False), mock.patch.object(api, "has_pending_order", return_value=False), \
                mock.patch.object(r003, "side_share_over_cap", return_value=None), \
                mock.patch.object(api, "edge_live_block_reason", return_value="MAX_ENTRIES_PER_DAY_10/10") as block:
            runner = _Runner()
            self.assertFalse(self.call(api, runner))
        self.assertEqual(block.call_args[0][2], r023.VWAP)            # the VWAP live limits
        self.assertIn("MAX_ENTRIES_PER_DAY", runner.results[0][1])

    def test_order_goes_out_as_a_vwap_live_order(self):
        api = _api(r023.new_fill_state())
        seen = {}

        def decide(ctx, conds):
            seen["conds"], seen["sig"] = conds, ctx.trigger_info["vrm"]
            ctx.buy_reason, ctx.qty, ctx.session = "VRM_gap=+0.50%_order+0.40%", 19, "regular"
            return r005.BuyDecision(approved=True)
        with mock.patch.object(api, "is_edge_symbol", return_value=False), mock.patch.object(api, "has_pending_order", return_value=False), \
                mock.patch.object(r003, "side_share_over_cap", return_value=None), \
                mock.patch.object(api, "edge_live_block_reason", return_value=""), \
                mock.patch.object(r003, "check_buy_conditions", side_effect=decide), \
                mock.patch.object(api, "place_buy_order", return_value=True) as place:
            runner = _Runner()
            self.assertTrue(self.call(api, runner))
        self.assertIs(seen["conds"], r005.VRM_BUY_CONDITIONS)
        self.assertEqual(seen["sig"]["vwap"], 10_000.0)
        args, kw = place.call_args
        self.assertEqual((args[0], args[2], kw["strategy"]), ("005930", 19, r023.VWAP))
        self.assertEqual(kw["deadline"], SIG["deadline"])              # (Codex live review 7) always passed
        self.assertEqual(runner.reserved, 1)                           # reserved before the order
        self.assertTrue(kw["buy_detail"].startswith("VWAP_LIVE VRM_gap="))
        self.assertEqual(runner.results, [("live_ordered", runner.results[0][1])])
        # [2026-12-22] (Codex 60t P0) the bar check goes to the broker call too (place_buy_order guard -> submit)
        self.assertIsNone(kw["guard"]())
        runner.stale = "새 60틱봉 10:00:09 완성"
        self.assertEqual(kw["guard"](), "새 60틱봉 10:00:09 완성")

    def test_a_newer_tick_bar_after_the_conditions_sends_no_order(self):
        """[2026-12-22] (Codex 60t P0) the 60-tick signal bar is no longer the newest after the buy conditions: live_late,
        no reservation, no order, the _025 slot released"""
        api = _api(r023.new_fill_state())

        def decide(ctx, conds):
            ctx.buy_reason, ctx.qty, ctx.session = "VRM", 19, "regular"
            return r005.BuyDecision(approved=True)
        with mock.patch.object(api, "is_edge_symbol", return_value=False), mock.patch.object(api, "has_pending_order", return_value=False), \
                mock.patch.object(r003, "side_share_over_cap", return_value=None), \
                mock.patch.object(api, "edge_live_block_reason", return_value=""), \
                mock.patch.object(r003, "check_buy_conditions", side_effect=decide), \
                mock.patch.object(api, "place_buy_order", return_value=True) as place:
            runner = _Runner()
            runner.stale = "새 60틱봉 10:00:09 완성"
            self.assertFalse(self.call(api, runner))
        self.assertEqual((place.call_count, runner.reserved), (0, 0))
        self.assertEqual(runner.results[0][0], "live_late")
        self.assertIn("새 60틱봉", runner.results[0][1])

    def test_no_order_without_a_real_deadline(self):
        # (Codex live review 7) missing / NaT / tz-aware deadline: refused before any check, no reservation, no order
        import datetime as _dt
        for bad in (None, pd.NaT, "10:01", datetime(2026, 11, 25, 10, 1, tzinfo=_dt.timezone.utc)):
            api = _api(r023.new_fill_state())
            sig = dict(SIG)
            if bad is None:
                sig.pop("deadline")
            else:
                sig["deadline"] = bad
            with mock.patch.object(api, "place_buy_order", return_value=True) as place, \
                    mock.patch.object(r003, "check_buy_conditions") as conds:
                runner = _Runner(sig)
                self.assertFalse(self.call(api, runner))
            self.assertEqual((place.call_count, conds.call_count, runner.reserved), (0, 0, 0), bad)
            self.assertEqual(runner.results[0][0], "live_refused")
            self.assertIn("신호 기한", runner.results[0][1])

    def test_refused_order_releases_the_slot(self):
        api = _api(r023.new_fill_state())
        traded = {"005930"}

        def decide(ctx, conds):
            ctx.buy_reason, ctx.qty, ctx.session = "VRM", 1, "regular"
            return r005.BuyDecision(approved=True)
        state = {"enabled": True, "confirm": {}, "age": {}, "signal_bar": {}}
        with mock.patch.object(api, "is_edge_symbol", return_value=False), mock.patch.object(api, "has_pending_order", return_value=False), \
                mock.patch.object(r003, "side_share_over_cap", return_value=None), \
                mock.patch.object(api, "edge_live_block_reason", return_value=""), \
                mock.patch.object(r003, "check_buy_conditions", side_effect=decide), \
                mock.patch.object(api, "place_buy_order", return_value=False):
            runner = _Runner()
            ok = r003._vrm_live_try_buy(api, state, runner, "005930", "삼성전자", "005930_삼성전자", NOW, False, 10_040.0, "live",
                                        None, None, None, traded, set(), set(), set(), None, _Services())
        self.assertFalse(ok)
        self.assertNotIn("005930", traded)
        self.assertEqual(runner.results[0], ("live_refused", "주문 접수 안 됨"))


    def _approved(self, api, place_result=False, holds=None, reserve_ok=True, deadline=None, wall=None):
        def decide(ctx, conds):
            ctx.buy_reason, ctx.qty, ctx.session = "VRM", 1, "regular"
            return r005.BuyDecision(approved=True)
        sig = dict(SIG, **({"deadline": deadline} if deadline else {}))
        runner = _Runner(sig)
        runner.reserve_ok = reserve_ok
        api.order_holds = holds or {}
        import contextlib
        with contextlib.ExitStack() as st:
            st.enter_context(mock.patch.object(api, "is_edge_symbol", return_value=False))
            st.enter_context(mock.patch.object(api, "has_pending_order", return_value=False))
            st.enter_context(mock.patch.object(r003, "side_share_over_cap", return_value=None))
            st.enter_context(mock.patch.object(api, "edge_live_block_reason", return_value=""))
            st.enter_context(mock.patch.object(r003, "check_buy_conditions", side_effect=decide))
            place = st.enter_context(mock.patch.object(api, "place_buy_order", return_value=place_result))
            if wall is not None:
                st.enter_context(mock.patch.object(r003, "_wall_now", return_value=wall))
            self.call(api, runner)
        return runner, place

    def test_unknown_answer_stays_counted(self):
        runner, _ = self._approved(_api(r023.new_fill_state()), holds={"005930": {"why": "A2"}})
        self.assertEqual(runner.results[0][0], "live_unknown")

    def test_reservation_failure_sends_no_order(self):
        runner, place = self._approved(_api(r023.new_fill_state()), reserve_ok=False)
        self.assertEqual(place.call_count, 0)
        self.assertEqual(runner.results[0][0], "live_refused")

    def test_deadline_checked_after_the_conditions_and_passed_to_the_order(self):
        dl = datetime(2026, 11, 25, 10, 0, 59)
        runner, place = self._approved(_api(r023.new_fill_state()), deadline=dl, wall=datetime(2026, 11, 25, 10, 1, 0))
        self.assertEqual(place.call_count, 0)
        self.assertEqual(runner.results[0][0], "live_late")
        self.assertEqual(runner.reserved, 0)
        runner, place = self._approved(_api(r023.new_fill_state()), place_result=True, deadline=dl, wall=datetime(2026, 11, 25, 10, 0, 30))
        self.assertEqual(place.call_args[1]["deadline"], dl)

    def test_place_buy_order_refuses_past_the_deadline(self):
        api = _api(r023.new_fill_state())
        with mock.patch.object(r003, "_wall_now", return_value=datetime(2026, 11, 25, 10, 1, 1)), \
                mock.patch.object(r003, "get_order_spec", return_value={"exchange": "KRX"}), \
                mock.patch.object(r003, "_fetch_bid_ask_price", return_value=(10_000.0, 10_050.0)), \
                mock.patch.object(api, "get_affordable_buy_qty", return_value=5), \
                mock.patch.object(api, "_order_cash") as order, mock.patch.object(api, "persist_live_state"):
            ok = api.place_buy_order("005930", 10_020.0, 5, NOW, False, "regular", buy_detail="VWAP_LIVE VRM", code_name="삼성전자",
                                     strategy=r023.VWAP, deadline=datetime(2026, 11, 25, 10, 1, 0))
        self.assertFalse(ok)
        self.assertEqual(order.call_count, 0)
        self.assertEqual(r023.edge_day(api._fills, "20261125", r023.VWAP)["entries"], 0)   # the day's slot is given back

    def test_order_cash_refuses_past_the_deadline_after_the_intent_save(self):
        # (Codex VRM live review 2) the write-ahead save took the time: nothing reaches the broker, the intent is removed
        api = _api(r023.new_fill_state())
        api._submit_intents = {}
        api._order_deadline = datetime(2026, 11, 25, 10, 1, 0)
        with mock.patch.object(api, "save_order_holds_if_changed", return_value=True), \
                mock.patch.object(r003, "_stop_requested", return_value=False), \
                mock.patch.object(r003, "_wall_now", return_value=datetime(2026, 11, 25, 10, 1, 0)), \
                mock.patch.object(r003.dsf, "order_cash") as broker:
            res = api._order_cash(pdno="005930", ord_dv="buy", ord_qty="5")
        self.assertEqual(broker.call_count, 0)
        self.assertEqual(res["msg_cd"], "R003DEADLINE")
        self.assertEqual(api._submit_intents, {})
        self.assertNotIn("_order_deadline", api.__dict__)          # one order only
        with mock.patch.object(api, "save_order_holds_if_changed", return_value=True), \
                mock.patch.object(r003, "_stop_requested", return_value=False), \
                mock.patch.object(r003.dsf, "order_cash", return_value=None) as broker:
            api._order_cash(pdno="005930", ord_dv="buy", ord_qty="5")   # no deadline: sent as before
        self.assertEqual(broker.call_count, 1)

    def test_order_cash_guard_then_the_deadline_last(self):
        """[2026-12-22] (Codex 60t re-review 3 P2) the guard runs first; a guard that answers "still current" but takes the clock
        to the deadline: nothing reaches the broker (the deadline is the last check), the intent is removed. A guard that says
        stale: not sent either."""
        clock = {"t": datetime(2026, 11, 25, 10, 0, 30)}
        deadline = datetime(2026, 11, 25, 10, 1, 0)

        def slow_guard():
            clock["t"] = deadline                                      # the tick read took the time to the deadline
            return None
        for guard, why in ((slow_guard, "R003DEADLINE"), (lambda: "새 60틱봉 10:00:41 완성", "R003DEADLINE")):
            clock["t"] = datetime(2026, 11, 25, 10, 0, 30)
            api = _api(r023.new_fill_state())
            api._submit_intents = {}
            api._order_deadline = deadline
            api._order_guard = guard
            with mock.patch.object(api, "save_order_holds_if_changed", return_value=True), \
                    mock.patch.object(r003, "_stop_requested", return_value=False), \
                    mock.patch.object(r003, "_wall_now", side_effect=lambda: clock["t"]), \
                    mock.patch.object(r003.dsf, "order_cash") as broker:
                res = api._order_cash(pdno="005930", ord_dv="buy", ord_qty="5")
            self.assertEqual(broker.call_count, 0)
            self.assertEqual(res["msg_cd"], why)
            self.assertEqual(api._submit_intents, {})
            self.assertNotIn("_order_guard", api.__dict__)
        # (Codex 60t re-review 4 P0) a stop requested while the guard read the ticks: not sent, the intent removed
        stop = {"on": False}

        def guard_then_stop():
            stop["on"] = True
            return None
        api = _api(r023.new_fill_state())
        api._submit_intents = {}
        api._order_deadline, api._order_guard = deadline, guard_then_stop
        with mock.patch.object(api, "save_order_holds_if_changed", return_value=True), \
                mock.patch.object(r003, "_stop_requested", side_effect=lambda: stop["on"]), \
                mock.patch.object(r003, "_wall_now", return_value=datetime(2026, 11, 25, 10, 0, 30)), \
                mock.patch.object(r003.dsf, "order_cash") as broker:
            res = api._order_cash(pdno="005930", ord_dv="buy", ord_qty="5")
        self.assertEqual(broker.call_count, 0)
        self.assertEqual(res["msg_cd"], r003._ORDER_BLOCKED["msg_cd"])
        self.assertEqual(api._submit_intents, {})
        self.assertTrue(api.stopping)
        # a guard that says current, inside the deadline: sent
        api = _api(r023.new_fill_state())
        api._submit_intents = {}
        api._order_deadline, api._order_guard = deadline, (lambda: None)
        with mock.patch.object(api, "save_order_holds_if_changed", return_value=True), \
                mock.patch.object(r003, "_stop_requested", return_value=False), \
                mock.patch.object(r003, "_wall_now", return_value=datetime(2026, 11, 25, 10, 0, 30)), \
                mock.patch.object(r003.dsf, "order_cash", return_value=None) as broker:
            api._order_cash(pdno="005930", ord_dv="buy", ord_qty="5")
        self.assertEqual(broker.call_count, 1)

    def test_live_orders_report(self):
        live_runner = SimpleNamespace(live=True)
        self.assertEqual(r003._vrm_live_report({"enabled": True}, live_runner), {"vrm": True, "vrm_refused": ""})
        self.assertEqual(r003._vrm_live_report({"enabled": True}, None), {"vrm": False, "vrm_refused": "runner"})
        self.assertEqual(r003._vrm_live_report({"enabled": False, "refused": "dry_run"}, None), {"vrm": False, "vrm_refused": "dry_run"})
        # (Codex live review 3) a runner that refuses every live signal (record problem) is not shown as live
        bad = SimpleNamespace(live=True, record_broken="", restore_problem="신호 기록 불일치")
        self.assertEqual(r003._vrm_live_report({"enabled": True}, bad), {"vrm": False, "vrm_refused": "record"})

    def test_close_time_record_failure_reaches_both_snapshots(self):
        # (Codex VRM live review 44) a trade-record failure in session_close / poll_orphans (record_broken): the report is
        # refreshed right after the call (finally) - r003_running.json and r003_last_run.json both say vrm off ("record")
        import inspect
        import re
        import tempfile
        src = inspect.getsource(r003.run)
        for call in (r"vrm_paper\.session_close\(datetime\.now\(\), final=True", r"vrm_paper\.session_close\(datetime\.now\(\)\)",
                     r"vrm_paper\.poll_orphans\("):
            m = re.search(call + r"[\s\S]{0,400}?finally:[^\n]*\n\s*_vrm_live_report_refresh\(vrm_live, vrm_paper\)", src)
            self.assertIsNotNone(m, call)
        runner = _Runner()
        runner.record_broken, runner.restore_problem = "거래 기록 쓰기 실패 (OSError)", ""
        with tempfile.TemporaryDirectory() as td:
            snap, last, wl = Path(td) / "r003_running.json", Path(td) / "r003_last_run.json", Path(td) / "r004.txt"
            wl.write_text("005930,x\n", encoding="utf-8")
            args = {"dry_run": False, "env_dv": "real", "watch_file": wl, "code_count": 1}
            with mock.patch.object(r003, "R003_RUNNING_SNAPSHOT_PATH", snap), mock.patch.object(r003, "R003_LAST_RUN_PATH", last), \
                    mock.patch.dict(r003._RUN_SNAPSHOT, {"started_at": "2026-12-18T08:00:00", "args": args, "retry": False}), \
                    mock.patch.dict(r003._RUN_LIVE_ORDERS, {"vrm": True, "vrm_refused": ""}, clear=True):
                r003._vrm_live_report_refresh({"enabled": True}, runner)
                for f in (snap, last):
                    lo = json.loads(f.read_text(encoding="utf-8"))["live_orders"]
                    self.assertEqual((lo["vrm"], lo["vrm_refused"]), (False, "record"), f.name)

    def test_record_failure_during_the_run_turns_the_report_off(self):
        runner = _Runner()
        runner.record_broken, runner.restore_problem = "", ""
        with mock.patch.dict(r003._RUN_LIVE_ORDERS, {"vrm": True, "vrm_refused": ""}, clear=True):
            r003._vrm_live_report_refresh({"enabled": True}, runner)
            self.assertTrue(r003._RUN_LIVE_ORDERS["vrm"])
            runner.record_broken = "주문 결과 기록 실패 (OSError)"
            with mock.patch.dict(r003._RUN_SNAPSHOT, {"args": {"dry_run": False}}), \
                    mock.patch.object(r003, "_write_running_snapshot", return_value=True) as snap:
                r003._vrm_live_report_refresh({"enabled": True}, runner)
                self.assertEqual(r003._RUN_LIVE_ORDERS, {"vrm": False, "vrm_refused": "record"})
                self.assertEqual(snap.call_count, 1)                 # (Codex live review 4) written at once, not at the next start
                r003._vrm_live_report_apply({"vrm": False, "vrm_refused": "record"})
                self.assertEqual(snap.call_count, 1)                 # unchanged: not rewritten


class VrmSignalCondition(unittest.TestCase):
    def ctx(self, price=10_040.0, session="regular", sig=SIG):
        logs: list = []
        services = SimpleNamespace(classify_buy_session=lambda _now: session)
        return SimpleNamespace(code="005930", symbol_label="005930_X", current_dt=NOW, price=price, services=services, log=logs.append,
                               trigger_info=None if sig is None else {"vrm": dict(sig)}, trigger_flag="", steps_text="",
                               buy_reason=""), logs

    def test_gap_recheck_and_reason(self):
        c, _ = self.ctx()
        self.assertTrue(r005._r09_vrm_signal(c))
        self.assertTrue(c.buy_reason.startswith("VRM_gap=") and c.buy_reason.endswith("_order+0.40%"))
        c, logs = self.ctx(price=10_160.0)                            # +1.6 % > 1.5 %
        self.assertFalse(r005._r09_vrm_signal(c))
        self.assertIn("GAP_RECHECK", logs[-1])
        c, _ = self.ctx(price=9_980.0)                                # -0.2 % < -0.15 %
        self.assertFalse(r005._r09_vrm_signal(c))

    def test_fail_closed(self):
        for kw, why in (({"sig": None}, "MISSING"), ({"session": "morning_nxt"}, "REGULAR_SESSION_ONLY"),
                        ({"sig": {**SIG, "vwap": None}}, "BAD_SIGNAL"), ({"sig": {**SIG, "vwap": 0}}, "BAD_PRICE")):
            c, logs = self.ctx(**kw)
            self.assertFalse(r005._r09_vrm_signal(c), why)
            self.assertIn(why, logs[-1])

    def test_conditions_are_the_vwap_live_ones_with_the_vrm_signal(self):
        nos = [c.no for c in r005.VRM_BUY_CONDITIONS]
        self.assertEqual(nos, [c.no for c in r005.VWAP_BUY_CONDITIONS])
        for a, b in zip(r005.VRM_BUY_CONDITIONS, r005.VWAP_BUY_CONDITIONS):
            if a.no != 9:
                self.assertIs(a, b)
        self.assertEqual(next(c for c in r005.VRM_BUY_CONDITIONS if c.no == 9).func_name, "_r09_vrm_signal")


class VrmR016EnableGuard(unittest.TestCase):
    def test_enable_alone_never_starts_live(self):
        import r016_control as r016
        stored_live = {"VRM_ENABLED": False, "VRM_MODE": "live"}
        self.assertIn("VRM_ENABLED", r016.validate_vrm({"VRM_ENABLED": True}, stored_live))     # an older app's "가상으로 켜기"
        self.assertEqual(r016.validate_vrm({"VRM_ENABLED": True, "VRM_MODE": "paper"}, stored_live), {})
        self.assertEqual(r016.validate_vrm({"VRM_ENABLED": True, "VRM_MODE": "live"}, stored_live), {})
        self.assertEqual(r016.validate_vrm({"VRM_ENABLED": True}, {"VRM_ENABLED": True, "VRM_MODE": "live"}), {})   # already on
        self.assertEqual(r016.validate_vrm({"VRM_ENABLED": True}, {}), {})                      # stored paper (default)


if __name__ == "__main__":
    unittest.main()
